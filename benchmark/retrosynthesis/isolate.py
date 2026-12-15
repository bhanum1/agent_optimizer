"""Launch an evaluator without the submitting user's home, credentials or network."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from prepare_assets import FILES

HERE = Path(__file__).resolve().parent


def interpreter_roots():
    """The install root of every symlink hop between the venv's python and the real binary.
    uv links the venv interpreter through an unversioned alias directory that resolves to the
    versioned one, and only the latter is sys.base_prefix. Binding just the two prefixes leaves
    the alias missing inside the sandbox, so the link dangles and bwrap cannot exec python."""
    roots, link, seen = {}, Path(sys.executable), set()
    while link not in seen:
        seen.add(link)
        roots[str(link.parent.parent)] = None
        if not link.is_symlink():
            break
        target = Path(os.readlink(link))
        link = target if target.is_absolute() else link.parent / target
    return list(roots)


def elf_interpreter(binary):
    """The dynamic loader named in a binary's PT_INTERP header, or None if it is not an ELF.

    Binding the interpreter's install roots is not always enough: Alliance's CVMFS Gentoo stack
    keeps python under .../usr/bin but ld-linux under .../lib64, outside every root. A missing
    loader makes execvp fail with ENOENT, which reads as though the binary itself were absent."""
    with open(binary, "rb") as handle:
        header = handle.read(64)
        if header[:4] != b"\x7fELF" or header[4] != 2:
            return None
        order = "little" if header[5] == 1 else "big"
        offset = int.from_bytes(header[32:40], order)
        size = int.from_bytes(header[54:56], order)
        count = int.from_bytes(header[56:58], order)
        handle.seek(offset)
        table = handle.read(size * count)
        for index in range(count):
            entry = table[index * size:(index + 1) * size]
            if int.from_bytes(entry[0:4], order) == 3:  # PT_INTERP
                handle.seek(int.from_bytes(entry[8:16], order))
                return handle.read(int.from_bytes(entry[32:40], order)).rstrip(b"\0").decode()
    return None


def stack_root():
    """The tree a relocated interpreter lives in, or None for a system one.

    CVMFS installs python under <stack>/usr but keeps ld-linux in <stack>/lib64 and its own
    ld.so.cache in <stack>/etc. Binding the prefix alone leaves the loader unable to resolve
    even libgcc_s. Returns None for "/usr", whose parent is "/" and would defeat the sandbox."""
    root = Path(sys.base_prefix).parent
    return None if sys.base_prefix == "/usr" or str(root) == "/" else str(root)


def evaluate(assets, program, settings, output, targets, trial, workers, image=None, share_net=False):
    mounts = [(HERE / "evaluate.py", "/app/evaluate.py"), (targets, "/app/targets.csv"),
              (trial, "/app/trial.json"), (program, "/app/rescorer.py"),
              (settings, "/app/settings.json")]
    mounts.extend((assets / name, "/assets/" + name) for name in FILES)
    command = ["/app/evaluate.py", "--assets", "/assets", "--targets", "/app/targets.csv",
            "--trial", "/app/trial.json", "--rescorer", "/app/rescorer.py",
            "--settings", "/app/settings.json", "--workers", str(workers), "--out", "/out"]
    return isolated(mounts, output, command, image, share_net)


def isolated(mounts, output, command, image, share_net=False):
    """share_net leaves the candidate on the host network namespace.

    Only for batch nodes that refuse to create one: Trillium exhausts max_net_namespaces, and
    both backends fail there. Those nodes have no route off the cluster, so the isolation lost
    is from in-cluster services, not the internet. Everywhere else, keep the default."""
    output.mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
           "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
           "MPLCONFIGDIR": "/tmp/mpl", "XDG_CACHE_HOME": "/tmp/cache"}
    if image:
        engine = shutil.which("apptainer")
        if not engine:
            raise RuntimeError("The --image option needs Apptainer")
        cmd = [engine, "exec", "--cleanenv", "--containall", "--no-home",
               *([] if share_net else ["--net", "--network", "none"]),
               "--no-mount", "hostfs,cwd,bind-paths", "--pwd", "/tmp"]
        for key, val in env.items():
            if key != "PATH":
                cmd += ["--env", f"{key}={val}"]
        for src, dst in mounts:
            cmd += ["--bind", f"{src.resolve()}:{dst}:ro"]
        cmd += ["--bind", f"{output.resolve()}:/out:rw", str(image.resolve()), "/opt/venv/bin/python"]
    else:
        engine = shutil.which("bwrap")
        if not engine:
            raise RuntimeError("Install bubblewrap with user namespaces enabled or supply --image")
        cmd = [engine, "--die-with-parent", "--new-session", "--unshare-all",
               *(["--share-net"] if share_net else []), "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", "/tmp"]
        loader = elf_interpreter(os.path.realpath(sys.executable))
        for path in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/alternatives",
                     sys.base_prefix, sys.prefix, *interpreter_roots(),
                     *filter(None, [loader, stack_root()])]:
            if Path(path).exists() and path not in cmd:
                cmd += ["--ro-bind", path, path]
        cmd += ["--dir", "/app", "--dir", "/assets"]
        for src, dst in mounts:
            cmd += ["--ro-bind", str(src.resolve()), dst]
        cmd += ["--bind", str(output.resolve()), "/out", sys.executable]
    with (output.parent / "evaluator.log").open("ab") as log:
        return subprocess.run(cmd + command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log).returncode
