"""Where the agent's jobs run: Slurm on Trillium over SSH, or this machine.

    python -m aobench.labs.trillium setup     # once, and whenever skill/uv.lock changes
    python -m aobench.labs.trillium check

Both executors offer the same operations to the campaign (aobench.labs.__main__):
submit a job (a snapshot of the agent's work/ folder and a command), poll the jobs'
states, cancel one, and fetch what a job has written so far into the workspace's
jobs/<name>/.

**Slurm.** The agent never touches the cluster: the harness submits for it. A job's
folder on the cluster is $SCRATCH/aobench_labs/ws/<workspace id>/jobs/<name>/, with
code/ (the snapshot, where the command runs), out/ (LABS_OUT) and slurm.out. SSH goes
through your own connection (Trillium needs MFA): open it with `ssh -fN trillium`, a
ControlMaster with ControlPersist as in ~/.ssh/config. Every call uses BatchMode, so
nothing waits on an MFA prompt: if the connection is gone the harness waits and says
so every few minutes while the jobs run on, and carries on once you reconnect.
`--host local` runs the same code with no SSH, for tests with stand-ins for sbatch,
squeue and scancel on PATH.

**GPUs.** `--gpu` sends jobs to Trillium's GPU subcluster instead: whole nodes with 4 H100s
(`compute_full_node`, `debug_full_node`) or 8 B200s (`compute_b200_full_node`), 96 cores each.
Its Slurm is reached from the CPU login node by an inner `ssh trig-login01` (no MFA inside the
cluster), so the same connection serves both; the file system ($SCRATCH) is shared.

**Local.** Jobs run here, one node (this machine), inside the agent's sandbox when the
agent is Claude, with the job folder in the workspace itself.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..agent import SKILL, sandbox, skill_python

SSH_DOWN = 255  # ssh's exit code when it cannot connect
MAX_JOB_MINUTES = 24 * 60  # Trillium's longest wall time
def warning(minutes: int) -> int:
    """Seconds before a job's time limit that SIGTERM is sent: a minute, or a tenth of a short job."""
    return int(min(60, max(5, minutes * 6)))


THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}


class Disconnected(RuntimeError):
    pass


def job_env(job, python: str, cores: str) -> dict:
    """What a job's command finds in its environment (BRIEF.md lists it)."""
    n = {"LABS_N": str(job.n)} if isinstance(job.n, int) else \
        {"LABS_N_MIN": str(job.n[0]), "LABS_N_MAX": str(job.n[1])}  # a frontier campaign: claims of any length
    return {**n, "LABS_JOB": job.name, "LABS_OUT": job.out, "LABS_PYTHON": python,
            "LABS_NODES": str(job.nodes), "LABS_CORES": cores, "LABS_GPUS": str(job.gpus),
            "LABS_MINUTES": str(job.minutes), **THREADS}


# ---- Slurm ---------------------------------------------------------------------------------------
PARTITION_NOTES = {  # Trillium's rules, as its sbatch enforces them (seen 2026-12-08)
    "compute": "`compute`: time limit at least 15 minutes, at most 24 hours.",
    "debug": "`debug`: at most 60 minutes and one job at a time (it starts fast: use it to test).",
    "compute_full_node": "`compute_full_node`: a whole node with 4 NVIDIA H100 80GB (sm_90) and 96 cores; "
                         "at most 24 hours.",
    "compute_b200_full_node": "`compute_b200_full_node`: a whole node with 8 NVIDIA B200 (sm_100) and 96 cores; "
                              "at most 24 hours.",
    "debug_full_node": "`debug_full_node`: like compute_full_node (4 H100), at most 45 minutes (its QOS caps "
                       "a job at 180 GPU-minutes) and one job at a time (a second submission is refused); it usually "
                       "starts sooner: use it to test.",
}
GPU_MINUTES = {"debug_full_node": 180}  # most GPU-minutes per job (QOS MaxTRESMinsPerJob gres/gpu); more never starts
GPUS = {"compute_full_node": 4, "debug_full_node": 4, "compute_b200_full_node": 8}  # GPUs per node
GPU_LOGIN = "trig-login01"  # the GPU subcluster's login node, reached from the CPU one
GPU_PARTITIONS = ["compute_full_node", "compute_b200_full_node", "debug_full_node"]
CUDA_MODULES = "StdEnv/2023 gcc/12.3 cuda/12.9"  # nvcc for sm_90 and sm_100 (B200 needs CUDA 12.8 or later)


class Slurm:
    def __init__(self, host: str | None = "trillium", root: str = "$SCRATCH/aobench_labs",
                 partitions: list[str] | None = None, account: str | None = None, modules: str = "",
                 cores: int = 192, max_size: str = "2G", patience: float = 12 * 3600, login: str | None = None):
        self.host, self.partitions, self.account, self.modules = host, partitions or [], account, modules
        self.login = login  # run Slurm commands on this login node, through `host` (the GPU subcluster)
        self.cores, self.max_size, self.patience = cores, max_size, patience
        self.poll_seconds = 30 if host else 2
        self.root = self.sh(f"echo {root}").stdout.strip()  # expanded on the cluster
        if not self.root.startswith("/"):
            raise RuntimeError(f"cannot resolve the remote folder {root!r}: got {self.root!r}")

    def describe(self) -> str:
        parts = f" Partitions you may choose: {', '.join(self.partitions)} (default {self.partitions[0]})." \
            if self.partitions else ""
        notes = " ".join(PARTITION_NOTES[p] for p in self.partitions if p in PARTITION_NOTES)
        return (f"Jobs run as Slurm jobs on Trillium compute nodes: Linux x86-64, {self.cores} cores per node, whole "
                f"nodes only, no internet.{parts} {notes}").strip()

    # transport
    def _retry(self, command: list[str], what: str, timeout: float) -> subprocess.CompletedProcess:
        waited, told = 0.0, -math.inf
        while True:
            if self.host is not None and not self.connected():
                # Never dial without the ControlMaster: BatchMode logins fail every 30 s, and the login
                # node's firewall then blocks this machine (seen 2026-12-08 on trillium-gpu).
                out = subprocess.CompletedProcess(command, SSH_DOWN, "", "no ControlMaster connection")
            else:
                try:
                    out = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
                except subprocess.TimeoutExpired:
                    out = subprocess.CompletedProcess(command, SSH_DOWN, "", "timed out")
            if self.host is None or out.returncode != SSH_DOWN:
                return out
            if waited >= self.patience:
                raise Disconnected(f"{self.host} unreachable for {waited / 3600:.1f} h ({what})")
            if waited - told >= 300:
                told = waited
                print(f"[slurm] cannot reach {self.host} ({out.stderr.strip()[-200:]}). Reconnect with "
                      f"`ssh -fN {self.host}`; waiting ({waited / 60:.0f} min so far).", flush=True)
            time.sleep(30)
            waited += 30

    def connected(self) -> bool:
        """Whether the ControlMaster to the host is up (a local check: it opens no connection)."""
        return subprocess.run(["ssh", "-O", "check", self.host], capture_output=True).returncode == 0

    def sh(self, script: str, timeout: float = 300, check: bool = True) -> subprocess.CompletedProcess:
        """A shell script on the login node (a login shell, so `module` works)."""
        command = (["bash", "-lc", script] if self.host is None else
                   ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", self.host, "bash -lc " + shlex.quote(script)])
        out = self._retry(command, script.split()[0], timeout)
        if check and out.returncode != 0:
            raise RuntimeError(f"on {self.host or 'localhost'}: {script}\n{out.stdout}{out.stderr}")
        return out

    def slurm(self, script: str, timeout: float = 300, check: bool = True) -> subprocess.CompletedProcess:
        """A Slurm command (sbatch, squeue, sacct, scancel) on the cluster whose jobs these are."""
        if self.login:
            script = (f"ssh -o BatchMode=yes -o ConnectTimeout=20 {self.login} "
                      + shlex.quote("bash -lc " + shlex.quote(script)))
        return self.sh(script, timeout, check)

    def gpus(self, partition: str | None) -> int:
        return GPUS.get(partition or (self.partitions[0] if self.partitions else ""), 0)

    def remote(self, path: str) -> str:
        return path if self.host is None else f"{self.host}:{path}"

    def rsync(self, src: str, dst: str, *flags: str) -> None:
        command = ["rsync", "-a", *flags, "-e", "ssh -o BatchMode=yes -o ConnectTimeout=20", src, dst]
        out = self._retry(command, "rsync", 3600)
        if out.returncode not in (0, 24):  # 24: files vanished while copying (a running job's)
            raise RuntimeError(f"rsync {src} {dst} failed:\n{out.stdout}{out.stderr}")

    # setup
    @staticmethod
    def lock_hash() -> str:
        return hashlib.sha256((SKILL / "uv.lock").read_bytes()).hexdigest()[:16]

    def load(self) -> str:
        return f"module load {self.modules} &&" if self.modules else ""

    def setup(self) -> None:
        """Build the skill's Python environment on the cluster (the login node has internet; compute nodes do not).
        Jobs get it as LABS_PYTHON: numpy, scipy, pandas, torch and the rest of the skill's runtime."""
        self.sh(f"mkdir -p {self.root}/skill")
        self.rsync(f"{SKILL}/", self.remote(f"{self.root}/skill/"), "--delete",
                   "--exclude", ".venv", "--exclude", "__pycache__", "--exclude", ".pytest_cache")
        uv = self.sh("command -v uv || ls ~/.local/bin/uv", check=False).stdout.strip().splitlines()
        if not uv:
            raise RuntimeError("uv is not installed on the cluster: install it there "
                               "(https://docs.astral.sh/uv/), then run setup again")
        self.sh(f"{self.load()} cd {self.root}/skill && UV_PROJECT_ENVIRONMENT={self.root}/venv "
                f"{uv[0]} sync --frozen --no-dev && echo {self.lock_hash()} > {self.root}/venv.lock", timeout=3600)
        info = self.sh(f"{self.load()} {self.root}/venv/bin/python -V; gcc --version | head -1; "
                       f"sinfo -h -o '%P %l %D' | head", check=False)
        print(info.stdout, info.stderr)

    def check(self) -> None:
        lock = self.sh(f"cat {self.root}/venv.lock", check=False).stdout.strip()
        if lock != self.lock_hash():
            raise RuntimeError("the cluster's Python environment is missing or out of date: "
                               "run `python -m aobench.labs.trillium setup`")

    # jobs
    def dir(self, c, job) -> str:
        return f"{self.root}/ws/{c.workspace.name}/jobs/{job.name}"

    def submit(self, c, job) -> str:
        remote = self.dir(c, job)
        job.out = f"{remote}/out"
        self.sh(f"mkdir -p {remote}/code {remote}/out")
        self.rsync(f"{c.workspace / 'work'}/", self.remote(f"{remote}/code/"))
        env = job_env(job, f"{self.root}/venv/bin/python", "${SLURM_CPUS_ON_NODE:-$(nproc)}")
        lines = ["#!/bin/bash", f"#SBATCH --job-name=labs{c.label}-{job.name}", f"#SBATCH --nodes={job.nodes}",
                 f"#SBATCH --time={job.minutes}", f"#SBATCH --signal=B:TERM@{warning(job.minutes)}", f"#SBATCH --output={remote}/slurm.out"]
        if job.partition:
            lines.append(f"#SBATCH --partition={job.partition}")
        if job.gpus:
            lines.append(f"#SBATCH --gpus-per-node={job.gpus}")
        if self.account:
            lines.append(f"#SBATCH --account={self.account}")
        if self.modules:
            lines.append(f"module load {self.modules}")
        lines += [f'export {k}="{v}"' for k, v in env.items()]
        lines += ['export LABS_DEADLINE=$(( $(date +%s) + LABS_MINUTES * 60 ))', f"cd {remote}/code",
                  f"exec bash -c {shlex.quote(job.command)}"]
        (job.local / "job.sh").write_text("\n".join(lines) + "\n")
        self.rsync(str(job.local / "job.sh"), self.remote(f"{remote}/job.sh"))
        # On the command line too: it beats SBATCH_ACCOUNT, which a ~/.bashrc may set (and which beats #SBATCH).
        account = f" --account={shlex.quote(self.account)}" if self.account else ""
        out = self.slurm(f"sbatch --parsable{account} {remote}/job.sh", check=False)
        if out.returncode != 0:  # Slurm refused it (a partition's rules): the agent is told why
            errors = [l.strip() for l in (out.stdout + out.stderr).splitlines()
                      if l.strip() and not l.startswith("SBATCH")]
            raise ValueError("Slurm refused it: " + " ".join(errors)[:600])
        return out.stdout.strip().splitlines()[-1].split(";")[0]

    def poll(self, jobs: list) -> dict[str, str]:
        """Slurm's state of each active job; a job no longer queued gets its final state (sacct), or ENDED."""
        ids = ",".join(j.id for j in jobs)
        listed = {}
        for line in self.slurm(f"squeue -h -j {ids} -o '%i %T'", check=False).stdout.splitlines():
            parts = line.split()
            if len(parts) == 2:
                listed[parts[0]] = parts[1]
        states = {}
        for j in jobs:
            if j.id in listed:
                states[j.id] = listed[j.id]
            else:
                final = self.slurm(f"sacct -n -X -P -j {j.id} -o State", check=False).stdout.split()
                states[j.id] = "ENDED:" + (final[0] if final else "UNKNOWN")
        return states

    def cancel(self, job) -> None:
        self.slurm(f"scancel {job.id}", check=False)

    def fetch(self, c, job) -> None:
        self.rsync(self.remote(f"{self.dir(c, job)}/"), f"{job.local}/", "--exclude", "code/",
                   f"--max-size={self.max_size}", "--safe-links")


# ---- this machine ---------------------------------------------------------------------------------
class Local:
    def __init__(self, sandboxed: bool, cores: int | None = None):
        self.sandboxed, self.cores = sandboxed, cores or os.cpu_count()
        self.partitions, self.poll_seconds = [], 2
        self.login = None
        self.processes: dict[str, subprocess.Popen] = {}
        self.timers: dict[str, list[threading.Timer]] = {}

    def describe(self) -> str:
        return (f"Jobs run on this machine ({platform.system()} {platform.machine()}, {self.cores} cores): one node, "
                "shared by the jobs running at once.")

    def check(self) -> None:
        pass

    def gpus(self, partition: str | None) -> int:
        return len(sandbox.gpus()) if self.sandboxed else 0  # the sandbox lets jobs use them; shared by all

    def submit(self, c, job) -> str:
        code, out = job.local / "code", job.local / "out"
        shutil.copytree(c.workspace / "work", code, dirs_exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        job.out = str(out)
        python = str(skill_python())
        env = job_env(job, python, str(job.cores or self.cores))
        env["LABS_DEADLINE"] = str(int(time.time() + job.minutes * 60))
        command = ["bash", "-c", job.command]
        if self.sandboxed:
            # on Linux the workspace is mounted at /work and the box starts there: use the paths it sees
            inside = sandbox.root(c.workspace)
            env["LABS_OUT"] = str(inside / out.relative_to(c.workspace))
            command = ["bash", "-c", f"cd {shlex.quote(str(inside / code.relative_to(c.workspace)))} && {job.command}"]
            command, base = sandbox.sandboxed(c.workspace, command, {}, gpu=True)
            env["LABS_PYTHON"] = base["AOPT_PYTHON"]
        else:
            base = {**os.environ}
        log = open(job.local / "slurm.out", "w")
        p = subprocess.Popen(command, cwd=code, env={**base, **env}, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        log.close()
        self.processes[str(p.pid)] = p
        limit = job.minutes * 60
        self.timers[str(p.pid)] = [threading.Timer(limit - warning(job.minutes), self._signal, (p, signal.SIGTERM)),
                                   threading.Timer(limit, self._signal, (p, signal.SIGKILL))]
        for t in self.timers[str(p.pid)]:
            t.daemon = True
            t.start()
        return str(p.pid)

    @staticmethod
    def _signal(p: subprocess.Popen, sig) -> None:
        try:
            os.killpg(p.pid, sig) if sig == signal.SIGKILL else os.kill(p.pid, sig)
        except ProcessLookupError:
            pass

    def poll(self, jobs: list) -> dict[str, str]:
        states = {}
        for j in jobs:
            p = self.processes[j.id]
            code = p.poll()
            if code is None:
                states[j.id] = "RUNNING"
            else:
                for t in self.timers.pop(j.id, []):
                    t.cancel()
                states[j.id] = "ENDED:" + ("COMPLETED" if code == 0 else f"FAILED({code})")
        return states

    def cancel(self, job) -> None:
        self._signal(self.processes[job.id], signal.SIGTERM)
        threading.Timer(60, self._signal, (self.processes[job.id], signal.SIGKILL)).start()

    def fetch(self, c, job) -> None:
        pass  # the job writes into the workspace directly


# ---- CLI ------------------------------------------------------------------------------------------
def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="trillium", help="ssh alias of the cluster's login node ('local': no ssh, tests)")
    p.add_argument("--remote-root", default="$SCRATCH/aobench_labs")
    p.add_argument("--partitions", nargs="*", help="partitions the agent may choose, the first the default")
    p.add_argument("--account", default="ctb-moosavi5", help="Slurm account for jobs (default ctb-moosavi5)")
    p.add_argument("--modules", default="", help="modules to load in jobs and at setup, e.g. 'gcc/13.3'")
    p.add_argument("--node-cores", type=int, help="cores per cluster node (default 192, or 96 with --gpu)")
    p.add_argument("--gpu", action="store_true",
                   help=f"use the GPU subcluster (through {GPU_LOGIN}); partitions default to {GPU_PARTITIONS}")


def from_args(a) -> Slurm:
    gpu = getattr(a, "gpu", False)
    if gpu and a.partitions and not set(a.partitions) <= set(GPUS):
        raise SystemExit(f"--gpu takes GPU partitions only: {sorted(GPUS)}")
    s = Slurm(None if a.host == "local" else a.host, a.remote_root, a.partitions or (GPU_PARTITIONS if gpu else None),
              a.account, a.modules, a.node_cores or (96 if gpu else 192),
              login=GPU_LOGIN if gpu and a.host != "local" else None)
    if s.login and s.sh("hostname", check=False).stdout.strip().split(".")[0] == s.login:
        s.login = None  # the host is the GPU login node itself (e.g. the trillium-gpu alias): no second hop
    return s


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m aobench.labs.trillium", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["setup", "check"])
    add_arguments(p)
    a = p.parse_args(argv)
    s = from_args(a)
    if a.command == "setup":
        s.setup()
    else:
        s.check()
        print(s.slurm("squeue -u $USER", check=False).stdout or "environment ok")


if __name__ == "__main__":
    sys.exit(main())
