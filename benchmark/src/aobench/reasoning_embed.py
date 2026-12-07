"""Windows of the agent's written reasoning, embedded and projected to 2-D by PCA.

  python -m aobench.reasoning_embed embed --window 128 --stride 64
  python -m aobench.reasoning_embed plot --table benchmark/runs/reasoning_embed/<tag>/windows.csv \
      --color task condition block_frac mode start_field --out fig.png

The corpus is the CheapestLunch reasoning export (cheapestlunch_reasoning/, not in git): 12 runs,
two tasks (mix_1, mat_5) by two conditions (anonymous, domain-context) by three seeds. The model's
thinking blocks were saved without their text, so the reasoning used is what the agent wrote:

  decisions  one unit per "## Block N" section of workspace/.agentoptimizer/decisions.md, its
             bold fields (Question, Mode, Gain, Evidence, Decision, ...) without the proposal JSON
  context    one unit per private/context_NNN.md, the agent's running notes after call N

Each unit is cut into windows of --window tokens every --stride tokens (cl100k_base, the
tokenizer of OpenAI's text-embedding-3 models); a unit shorter than a window is one window. With
--unit field each field of a decisions block is windowed on its own instead. Every window is
embedded with OpenAI (OPENAI_API_KEY from the environment or the repository's .env). Vectors are
cached by model and text in benchmark/runs/reasoning_embed/cache/, so changing the window size
only embeds the new windows.

PCA is fit on all windows together (or per task with --pca-per-task). windows.csv holds one row per
window: its keys, the columns to colour by and PC1-PC5. The concept_* columns are 1 when the window
mentions a term of that concept: the six method concepts of fig_4b's concept_terms.json, shared by
both tasks, and each task's own domain concepts. box sums them up: "black box" when the window
mentions only optimization concepts, "grey box" only domain concepts, "both" or "neither". phase
is what most of the window's tokens are, by the decision-log field they come from: observe
(Evidence), reason (Question, Mode, Gain) or design (Decision, Hyperparameters, Block length,
Review). reasoning_classify adds llm_concept, each window's main concept as Claude reads it. extremes.md lists the
windows at both ends of PC1 and PC2, to read what the axes mean.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = [ROOT / "cheapestlunch_reasoning", ROOT / "sup_rct1_reasoning"]  # exports, not in git
TERMS = Path(__file__).resolve().parent / "reasoning_concepts"  # domain terms when an export has none
OUT = ROOT / "benchmark" / "runs" / "reasoning_embed"
SKIP_FIELDS = {"Budget"}  # numbers only, the same in every block but for the counts
# The agent's own decision-log fields, grouped into what it observed, how it reasoned about the
# next step and what it designed: a window's phase is the one most of its tokens belong to.
PHASE = {"Evidence": "observe", "Question": "reason", "Mode": "reason", "Gain": "reason",
         "Decision": "design", "Hyperparameters": "design", "Block length": "design",
         "Review": "design", "Context": "context"}
N_PCS = 5

BLOCK_RE = re.compile(r"^## Block (\d+) \(after (\d+) of (\d+) measurements\)\s*$", re.M)
FIELD_RE = re.compile(r"^\*\*([A-Za-z ]+):\*\*\s*", re.M)


# ---------------------------------------------------------------- corpus

def find_runs(data, tasks=None):
    """Yield (task, condition, seed, run_dir) for every run in the exports, at any depth below
    runs/tasks/<task>/ (some sit in a budget_N folder)."""
    for root in data:
        for run in sorted(root.glob("runs/tasks/**/campaigns/run-*")):
            parts = run.relative_to(root).parts
            task = parts[2]
            if tasks and task not in tasks:
                continue
            seed = next(p for p in parts if p.startswith("seed_"))
            yield dict(task=task,
                       condition="domain-context" if any("domain_context" in p for p in parts)
                       else "anonymous",
                       seed=int(seed.split("_")[1]), run=run.name), run


def first_word(text, allowed):
    w = re.match(r"[a-z]+", text.strip().lower())
    return w.group(0) if w and w.group(0) in allowed else "other"


def parse_decisions(path):
    """The blocks of one decisions.md: number, budget and [(field, text)]."""
    text = path.read_text()
    heads = list(BLOCK_RE.finditer(text))
    blocks = []
    for i, m in enumerate(heads):
        body = text[m.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        body = body.split("\nProposal:", 1)[0]
        body = "\n".join(line for line in body.splitlines() if not line.startswith("Runner:"))
        marks = list(FIELD_RE.finditer(body))
        fields = []
        for j, f in enumerate(marks):
            value = body[f.end(): marks[j + 1].start() if j + 1 < len(marks) else len(body)].strip()
            fields.append((f.group(1).strip(), value))
        blocks.append(dict(block=int(m.group(1)), after=int(m.group(2)), total=int(m.group(3)),
                           fields=fields))
    return blocks


def block_records(run):
    """block number -> (label, script) from the runner's blocks/NNN_label.json."""
    out = {}
    for f in (run / "workspace/.agentoptimizer/blocks").glob("*.json"):
        d = json.loads(f.read_text())
        out[int(d.get("block", f.name[:3]))] = (d.get("label", ""), Path(d.get("script", "")).stem)
    return out


def load_units(data, sources, tasks=None):
    """One dict per unit of reasoning, with its metadata and [(field, text)]."""
    units = []
    for keys, run in find_runs(data, tasks):
        blocks = parse_decisions(run / "workspace/.agentoptimizer/decisions.md")
        records = block_records(run)
        meta = {}
        n_blocks = len(blocks)
        for b in blocks:
            fields = dict(b["fields"])
            label, script = records.get(b["block"], ("", ""))
            meta[b["block"]] = dict(
                keys, block=b["block"], n_blocks=n_blocks,
                block_frac=(b["block"] - 1) / max(n_blocks - 1, 1),
                after=b["after"], total=b["total"], budget_frac=b["after"] / b["total"],
                label=label, script=script,
                mode=first_word(fields.get("Mode", ""), {"explore", "exploit", "both"}))
            if "decisions" in sources:
                units.append(dict(meta[b["block"]], source="decisions",
                                  fields=[(k, v) for k, v in b["fields"] if k not in SKIP_FIELDS]))
        if "context" in sources:
            for f in sorted((run / "private").glob("context_*.md")):
                n = int(f.stem.split("_")[1])
                body = re.sub(r"^# Context \(call \d+\)\s*", "", f.read_text()).strip()
                m = meta.get(n, dict(keys, block=n, n_blocks=n_blocks, block_frac=math.nan,
                                     after=math.nan, total=math.nan, budget_frac=math.nan,
                                     label="", script="", mode="other"))
                units.append(dict(m, source="context", fields=[("Context", body)]))
    return units


# ---------------------------------------------------------------- windows

def spans(n, window, stride):
    if n <= window:
        return [(0, n)]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] + window < n:
        starts.append(n - window)
    return [(s, s + window) for s in starts]


def make_windows(units, window, stride, unit_kind):
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    rows = []
    for u in units:
        fields = u.pop("fields")
        if unit_kind == "field" and u["source"] == "decisions":
            groups = [[f] for f in fields]
        else:
            groups = [fields]
        for group in groups:
            tokens, owner = [], []
            for name, value in group:
                piece = enc.encode((f"{name}: " if u["source"] == "decisions" else "") + value + "\n")
                tokens += piece
                owner += [name] * len(piece)
            if not tokens:
                continue
            ws = spans(len(tokens), window, stride)
            for i, (a, b) in enumerate(ws):
                names, counts = np.unique(owner[a:b], return_counts=True)
                phases, pcounts = np.unique([PHASE.get(o, "other") for o in owner[a:b]],
                                            return_counts=True)
                rows.append(dict(u, window=i, n_windows=len(ws),
                                 win_pos=i / (len(ws) - 1) if len(ws) > 1 else 0.0,
                                 start_field=owner[a], main_field=names[np.argmax(counts)],
                                 phase=phases[np.argmax(pcounts)],
                                 n_tokens=b - a, text=enc.decode(tokens[a:b]).strip()))
    for i, r in enumerate(rows):
        r["id"] = i
    return rows


def add_concepts(rows, data):
    """concept_<label> = 1 when the window mentions one of the concept's terms: the method
    concepts shared by both tasks, then the task's own domain concepts (0 for the other task)."""
    names, black, grey = [], set(), set()
    bases = [d / "paper/figures/fig_4b" for d in data]
    shared = json.loads(next(b / "concept_terms.json" for b in bases
                             if (b / "concept_terms.json").exists()).read_text())
    for task in sorted({r["task"] for r in rows}):
        paths = [b / "tasks" / task / "concept_terms.json" for b in bases] + [TERMS / f"{task}.json"]
        path = next((q for q in paths if q.exists()), None)
        own = json.loads(path.read_text()) if path else []
        for c in shared + [c for c in own if c["label"] not in {s["label"] for s in shared}]:
            col = "concept_" + re.sub(r"\W+", "_", c["label"].replace("\n", " ").lower()).strip("_")
            if col not in names:
                names.append(col)
            (black if c in shared else grey).add(col)
            pats = [r"(?<![A-Za-z0-9])" + r"[\s_-]+".join(map(re.escape, t.split())) + r"(?![A-Za-z0-9])"
                    for t in c["terms"]]
            rx = re.compile("|".join(pats), re.I)
            # case_terms: short symbols (element names) matched with their case, so "Hg" but not "hg"
            cs = [r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![a-z0-9])" for t in c.get("case_terms", [])]
            rx_case = re.compile("|".join(cs)) if cs else None
            for r in rows:
                if r["task"] == task:
                    hit = rx.search(r["text"]) or (rx_case and rx_case.search(r["text"]))
                    r[col] = max(r.get(col, 0), int(bool(hit)))
    for r in rows:
        for col in names:
            r.setdefault(col, 0)
        b, g = any(r[c] for c in black), any(r[c] for c in grey)
        r["box"] = "both" if b and g else "black box" if b else "grey box" if g else "neither"
    return names


# ---------------------------------------------------------------- embeddings

def load_env():
    env = ROOT / ".env"
    if "OPENAI_API_KEY" in os.environ or not env.exists():
        return
    for line in env.read_text().splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if m and m.group(1) == "OPENAI_API_KEY":
            os.environ["OPENAI_API_KEY"] = m.group(2).strip().strip("'\"")


def embed(texts, model, dimensions, cache_dir, batch=128):
    """Unit-norm OpenAI embeddings of texts, through an on-disk cache."""
    tag = model + (f"_d{dimensions}" if dimensions else "")
    path = cache_dir / f"{tag}.npz"
    cache = {}
    if path.exists():
        z = np.load(path)
        cache = dict(zip(z["keys"].tolist(), z["vectors"]))
    key = lambda t: hashlib.sha256(t.encode()).hexdigest()
    missing = list(dict.fromkeys(t for t in texts if key(t) not in cache))
    if missing:
        load_env()
        from openai import OpenAI
        client = OpenAI()
        extra = {"dimensions": dimensions} if dimensions else {}
        for i in range(0, len(missing), batch):
            chunk = missing[i: i + batch]
            resp = client.embeddings.create(model=model, input=chunk, **extra)
            for t, d in zip(chunk, resp.data):
                cache[key(t)] = np.asarray(d.embedding, dtype=np.float32)
            print(f"  embedded {min(i + batch, len(missing))}/{len(missing)}", flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
    print(f"{len(texts)} windows, {len(missing)} newly embedded ({tag})")
    v = np.stack([cache[key(t)] for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pca(x, k=N_PCS):
    xc = x - x.mean(0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    ratio = s ** 2 / (s ** 2).sum()
    scores = xc @ vt[:k].T
    # fix the sign so the result does not depend on the SVD: the larger end is positive
    signs = np.sign(np.sum(scores ** 3, axis=0))
    signs[signs == 0] = 1
    return scores * signs, ratio[:k]


# ---------------------------------------------------------------- commands

def cmd_embed(a):
    units = load_units(a.data, set(a.source), a.tasks)
    rows = make_windows(units, a.window, a.stride, a.unit)
    concepts = add_concepts(rows, a.data)
    vectors = embed([r["text"] for r in rows], a.model, a.dimensions, OUT / "cache")

    groups = sorted({r["task"] for r in rows}) if a.pca_per_task else [None]
    variance = {}
    for g in groups:
        idx = [i for i, r in enumerate(rows) if g is None or r["task"] == g]
        scores, ratio = pca(vectors[idx])
        variance[g or "all"] = ratio.round(4).tolist()
        for i, s in zip(idx, scores):
            for k in range(N_PCS):
                rows[i][f"pc{k + 1}"] = float(s[k])

    tag = a.tag or "_".join(["+".join(sorted(a.source)), a.unit, a.model, f"w{a.window}",
                             f"s{a.stride}"] + (["pertask"] if a.pca_per_task else []))
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "source", "task", "condition", "seed", "run", "block", "n_blocks", "block_frac",
            "after", "total", "budget_frac", "label", "script", "mode", "window",
            "n_windows", "win_pos", "start_field", "main_field", "phase", "n_tokens", "box"] \
        + [f"pc{k + 1}" for k in range(N_PCS)] + concepts + ["text"]
    with open(out / "windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    np.save(out / "vectors.npy", vectors)
    (out / "pca.json").write_text(json.dumps(dict(
        model=a.model, dimensions=a.dimensions, window=a.window, stride=a.stride, unit=a.unit,
        source=sorted(a.source), n_windows=len(rows), explained_variance=variance), indent=1))
    write_extremes(rows, out / "extremes.md", a.extremes)
    for g, r in variance.items():
        print(f"explained variance {g}: " + ", ".join(f"PC{i + 1} {v:.1%}" for i, v in enumerate(r)))
    print(f"wrote {out}")


def write_extremes(rows, path, n):
    lines = ["# Windows at the ends of each axis\n"]
    for pc in ("pc1", "pc2"):
        order = sorted(rows, key=lambda r: r[pc])
        for end, sel in (("low", order[:n]), ("high", order[::-1][:n])):
            lines.append(f"\n## {pc.upper()} {end}\n")
            for r in sel:
                text = " ".join(r["text"].split())
                lines.append(f"- **{r[pc]:+.3f}** {r['task']} {r['condition']} s{r['seed']} "
                             f"B{r['block']} [{r['start_field']}]: {text[:400]}")
    path.write_text("\n".join(lines) + "\n")


def read_table(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            cols[k] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            cols[k] = np.array(vals, dtype=object)
    return cols


# Categories with set colours, drawn and listed in this order. In llm_concept the optimization
# concepts are cool colours and the domain concepts warm, as black box and grey box are in box.
FIXED = {
    "box": {"black box": "#2b6cb0", "grey box": "#dd8452", "both": "#8e44ad", "neither": "0.8"},
    "llm_concept": {"surrogate model": "#1f4e79", "acquisition and selection": "#4a90c8",
                    "validation and diagnostics": "#8ccbe0", "budget and strategy": "#2e8b6e",
                    "viscosity": "#c0392b", "mixture chemistry": "#f0a030",
                    "CO2 uptake": "#c0392b", "framework chemistry and pores": "#f0a030",
                    "critical temperature": "#c0392b", "superconductor chemistry": "#f0a030",
                    "reaction yield": "#c0392b", "reaction components": "#f0a030",
                    "target property": "#c0392b", "domain chemistry": "#f0a030"},
    # one hue per dataset, used in every panel that splits by dataset
    "dataset": {"Mixtures": "#3a6fb5", "MOFs": "#e8891d", "Superconductors": "#2e9c5a",
                "Reactions": "#8e4fb8"},
    "concept_kind": {"black box": "#222222", "grey box: Mixtures": "#3a6fb5",
                     "grey box: MOFs": "#e8891d", "grey box: Superconductors": "#2e9c5a",
                     "grey box: Reactions": "#8e4fb8"},
    # reasoning_topics' k=4 clusters of the strict black-box windows, in campaign order
    "bb_topic": {"Initial design and optimizer setup": "#111111",
                 "Surrogate model cross-validation": "#c0392b",
                 "Block settings and review plan": "#e6c229",
                 "Late-stage improvement odds": "#9aa5a6"},
    # anonymous runs in black; domain-context runs in their dataset's hue
    "run_kind": {"black-box runs (all tasks)": "#222222", "Mixtures, grey-box runs": "#3a6fb5",
                 "MOFs, grey-box runs": "#e8891d", "Superconductors, grey-box runs": "#2e9c5a",
                 "Reactions, grey-box runs": "#8e4fb8"},
    # each dataset's hue, dark for its target property, light for its chemistry
    "domain_concept": {"Mixtures: viscosity": "#1d4a8a", "Mixtures: mixture chemistry": "#8fb6ea",
                       "MOFs: CO2 uptake": "#a85a00", "MOFs: framework chemistry and pores": "#f7c27a",
                       "Superconductors: critical temperature": "#17663a",
                       "Superconductors: superconductor chemistry": "#8fd6a6",
                       "Reactions: reaction yield": "#5a2a80", "Reactions: reaction components": "#cba6e8"},
    "phase": {"observe": "#2a9d8f", "reason": "#e9c46a", "design": "#9b5de5", "context": "0.6"},
}
# With more than one task on a plot, each task's two domain concepts become one pair, so the
# panel keeps six colours.
# Panels c and d: what each kind of run reasons about. Black-box windows (strict label) by their
# topic, grey-box windows by their dataset and kind of domain knowledge.
FIXED["anon_view"] = dict(FIXED["bb_topic"])
# grey-box runs, strict label: general-purpose optimization in black, domain knowledge in the
# dataset's hue
FIXED["domain_view"] = {"general-purpose optimization": "#222222",
                        "domain knowledge: Mixtures": "#3a6fb5", "domain knowledge: MOFs": "#e8891d",
                        "domain knowledge: Superconductors": "#2e9c5a",
                        "domain knowledge: Reactions": "#8e4fb8"}
# grey-box runs, three ways: windows without domain knowledge (strict label), and windows with it
# split by whether they also use optimization terms (term lists): light shade both, dark domain only
FIXED["domain_view3"] = {"optimization only": "#222222",
                         "Mixtures: both": "#8fb6ea", "Mixtures: domain only": "#1d4a8a",
                         "MOFs: both": "#f7c27a", "MOFs: domain only": "#a85a00",
                         "Superconductors: both": "#8fd6a6", "Superconductors: domain only": "#17663a",
                         "Reactions: both": "#cba6e8", "Reactions: domain only": "#5a2a80"}
GENERAL = {"viscosity": "target property", "CO2 uptake": "target property",
           "critical temperature": "target property", "reaction yield": "target property",
           "superconductor chemistry": "domain chemistry", "reaction components": "domain chemistry",
           "mixture chemistry": "domain chemistry", "framework chemistry and pores": "domain chemistry"}
# Short names of the tasks, for the dataset column.
DATASET = {"mix_1": "Mixtures", "mat_5": "MOFs", "sup": "Superconductors", "rct_1": "Reactions"}
# The LLM's main concept of a window: the four optimization concepts are black box, the task's
# two domain concepts grey box.
OPT = ["surrogate model", "acquisition and selection", "validation and diagnostics",
       "budget and strategy"]
TITLES = {"anon_view": "Black-box runs: what the agent reasons about",
          "domain_view": "Grey-box runs: optimization vs domain knowledge",
          "domain_view3": "Grey-box runs: optimization, domain or both", "dataset": "Dataset", "run_kind": "Black-box runs vs grey-box runs", "concept_kind": "Black box vs grey box",
          "opt_concept": "Optimization language", "bb_topic": "Inside black-box reasoning", "domain_concept": "Inside grey-box reasoning", "box": "Concept type (term lists)", "budget_frac": "Time in campaign",
          "block_frac": "Block in campaign", "llm_concept": "Main concept (LLM)",
          "phase": "Observe / reason / design"}
CBAR = {"budget_frac": "fraction of budget used", "block_frac": "block / last block"}


def draw(ax, x, y, values, name, fig, max_levels=12):
    import matplotlib.pyplot as plt
    levels_num = np.unique(values[~np.isnan(values)]) if values.dtype != object else None
    flag = levels_num is not None and set(levels_num) <= {0.0, 1.0} and name.startswith("concept_")
    if levels_num is not None and not flag and len(levels_num) <= 6:  # a few levels, e.g. seed
        values = np.array([f"{v:g}" for v in values], dtype=object)
    if values.dtype != object and not flag:
        ok = ~np.isnan(values)
        ax.scatter(x[~ok], y[~ok], s=8, c="0.85", lw=0)
        sc = ax.scatter(x[ok], y[ok], c=values[ok], s=10, cmap="viridis", lw=0, alpha=0.8)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label=CBAR.get(name, name))
    elif flag:  # 0/1 flag, e.g. a concept: matches on top of the rest in grey
        on = values == 1
        ax.scatter(x[~on], y[~on], s=8, c="0.85", lw=0, label="no")
        ax.scatter(x[on], y[on], s=10, c="#d1495b", lw=0, alpha=0.85, label=f"yes ({on.sum()})")
        ax.legend(fontsize=7, loc="best", frameon=False, markerscale=1.5)
    elif name in FIXED:  # categories with set colours, drawn in their set order
        rest = ~np.isin(values.astype(str), list(FIXED[name]))  # other windows, faint behind
        ax.scatter(x[rest], y[rest], s=6, c="0.93", lw=0)
        for lev, col in FIXED[name].items():
            m = values.astype(str) == lev
            if not m.any():
                continue
            ax.scatter(x[m], y[m], s=12, lw=0, alpha=0.85, c=[col], label=f"{lev} ({m.sum()})")
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                  markerscale=1.5)
    else:
        levels, counts = np.unique(values.astype(str), return_counts=True)
        levels = list(levels[np.argsort(-counts)])
        keep = levels[: max_levels - 1] if len(levels) > max_levels else levels
        lab = np.array([v if v in keep else "other" for v in values.astype(str)])
        cmap = plt.get_cmap("tab10" if len(keep) <= 10 else "tab20")
        for i, lev in enumerate(keep + (["other"] if len(keep) < len(levels) else [])):
            m = lab == lev
            ax.scatter(x[m], y[m], s=10, lw=0, alpha=0.8, label=lev,
                       c=["0.7"] if lev == "other" else [cmap(i % cmap.N)])
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                  markerscale=1.5)
    ax.set_title(TITLES.get(name, name), fontsize=10)


def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = read_table(a.table)
    mask = np.ones(len(t["id"]), bool)
    for f in a.only:
        k, v = f.split("=", 1)
        mask &= t[k].astype(str) == v
    t = {k: v[mask] for k, v in t.items()}
    t["dataset"] = np.array([DATASET.get(v, v) for v in t["task"].astype(str)], dtype=object)
    t["run_kind"] = np.array(["black-box runs (all tasks)" if c == "anonymous" else f"{d}, grey-box runs"
                              for c, d in zip(t["condition"], t["dataset"])], dtype=object)
    if "llm_box" in t:  # the strict split: grey-box windows by the kind of domain knowledge
        t["domain_concept"] = np.array([f"{d}: {v[len('grey box: '):]}" if v.startswith("grey box")
                                        else "" for d, v in zip(t["dataset"], t["llm_box"].astype(str))],
                                       dtype=object)
    if "bb_topic" in t and "domain_concept" in t:
        anon = t["condition"].astype(str) == "anonymous"
        topic, dom = t["bb_topic"].astype(str), t["domain_concept"].astype(str)
        t["anon_view"] = np.where(anon, topic, "").astype(object)
        box = t["llm_box"].astype(str)
        t["domain_view"] = np.array(["" if a else "general-purpose optimization" if b == "black box"
                                     else f"domain knowledge: {d}"
                                     for a, b, d in zip(anon, box, t["dataset"])], dtype=object)
        opt_terms = np.isin(t["box"].astype(str), ["black box", "both"])
        t["domain_view3"] = np.array(["" if a else "optimization only" if b == "black box"
                                      else f"{d}: both" if o else f"{d}: domain only"
                                      for a, b, d, o in zip(anon, box, t["dataset"], opt_terms)],
                                     dtype=object)
    if "llm_concept" in t:  # from the task's own labels, before they are merged below
        raw = t["llm_concept"].astype(str)
        t["concept_kind"] = np.array(["black box" if v in OPT else f"grey box: {d}" if v else ""
                                      for d, v in zip(t["dataset"], raw)], dtype=object)
        t["opt_concept"] = np.array([v if v in OPT else "" for v in raw], dtype=object)
        if "llm_box" not in t:
            t["domain_concept"] = np.array([f"{d}: {v}" if v and v not in OPT else ""
                                            for d, v in zip(t["dataset"], raw)], dtype=object)
    if "llm_concept" in t and len(set(t["task"].astype(str))) > 1:
        t["llm_concept"] = np.array([GENERAL.get(v, v) for v in t["llm_concept"]], dtype=object)
    colors = a.color
    if colors == ["concepts"]:
        colors = [k for k in t if k.startswith("concept_")]
    meta = json.loads((Path(a.table).parent / "pca.json").read_text())
    var = meta["explained_variance"]
    proj = "umap" if a.umap else a.proj
    xk, yk = (f"{proj}1", f"{proj}2") if proj != "pca" else (f"pc{a.pcs[0]}", f"pc{a.pcs[1]}")
    NAMES = {"umap": "UMAP", "tsne": "t-SNE"}
    ncol = min(a.cols, len(colors))
    nrow = math.ceil(len(colors) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(a.width * ncol, 4.2 * nrow), squeeze=False)
    for i, (ax, c) in enumerate(zip(axes.flat, colors)):
        draw(ax, t[xk], t[yk], t[c], c, fig)
        ax.set_xticks([]), ax.set_yticks([])
        if a.letters:
            ax.text(-0.04, 1.04, "abcdefghijkl"[i], transform=ax.transAxes, fontsize=13,
                    fontweight="bold", va="bottom", ha="right")
    for ax in list(axes.flat)[len(colors):]:
        ax.axis("off")
    tasks = set(t["task"].astype(str))
    v = var.get("all") or (var.get(tasks.pop()) if len(tasks) == 1 else None)
    lab = (lambda i: f"PC{i} ({v[i - 1]:.0%})") if v else (lambda i: f"PC{i} (per task)")
    for ax in axes[-1]:
        ax.set_xlabel(f"{NAMES[proj]} 1" if proj != "pca" else lab(a.pcs[0]))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{NAMES[proj]} 2" if proj != "pca" else lab(a.pcs[1]))
    um, ts = meta.get("umap", {}), meta.get("tsne", {})
    head = {"umap": f"UMAP (cosine, {um.get('n_neighbors')} neighbours, min_dist {um.get('min_dist')}) of ",
            "tsne": f"t-SNE (cosine, perplexity {ts.get('perplexity')}) of ", "pca": ""}[proj]
    fig.suptitle(head + f"{'+'.join(meta['source'])} windows ({meta['unit']}), {meta['model']}, "
                 f"W={meta['window']} S={meta['stride']}, n={mask.sum()}"
                 + (f"  [{' '.join(a.only)}]" if a.only else ""), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}")


def cmd_umap(a):
    """Add umap1, umap2 (or tsne1, tsne2) to an existing windows.csv, from its vectors.npy,
    keeping every column."""
    table = Path(a.table)
    with open(table) as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    vectors = np.load(table.parent / "vectors.npy")
    if a.cmd == "umap":
        import umap
        xy = umap.UMAP(n_neighbors=a.n_neighbors, min_dist=a.min_dist, metric="cosine",
                       random_state=a.seed).fit_transform(vectors)
        settings = dict(n_neighbors=a.n_neighbors, min_dist=a.min_dist, metric="cosine", seed=a.seed)
    else:
        from sklearn.manifold import TSNE
        xy = TSNE(2, perplexity=a.perplexity, metric="cosine", init="pca",
                  random_state=a.seed).fit_transform(vectors)
        settings = dict(perplexity=a.perplexity, metric="cosine", seed=a.seed)
    cols = (f"{a.cmd}1", f"{a.cmd}2")
    for k in cols:
        if k not in fields:
            fields.insert(fields.index("pc1"), k)
    for r, (u, v) in zip(rows, xy):
        r[cols[0]], r[cols[1]] = float(u), float(v)
    with open(table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    meta_path = table.parent / "pca.json"
    meta = json.loads(meta_path.read_text())
    meta[a.cmd] = settings
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"wrote {cols[0]}, {cols[1]} into {table}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="window, embed and project the reasoning")
    e.add_argument("--data", type=Path, nargs="+", default=DATA, help="export folders")
    e.add_argument("--tasks", nargs="*", default=None, help="only these tasks (default all)")
    e.add_argument("--source", nargs="+", choices=["decisions", "context"], default=["decisions"])
    e.add_argument("--unit", choices=["block", "field"], default="block",
                   help="window each decisions block whole, or each of its fields on its own")
    e.add_argument("--window", type=int, default=128, help="window length in tokens")
    e.add_argument("--stride", type=int, default=64, help="tokens between window starts")
    e.add_argument("--model", default="text-embedding-3-large")
    e.add_argument("--dimensions", type=int, default=None, help="shorten the embeddings")
    e.add_argument("--pca-per-task", action="store_true")
    e.add_argument("--extremes", type=int, default=6, help="windows listed per axis end")
    e.add_argument("--tag", default=None, help="output folder name (default from the settings)")
    e.set_defaults(func=cmd_embed)
    q = sub.add_parser("plot", help="2-D PCA scatter, one panel per colouring")
    q.add_argument("--table", required=True)
    q.add_argument("--color", nargs="+", default=["task", "condition", "block_frac", "mode"],
                   help="columns to colour by, one panel each; 'concepts' for every concept")
    q.add_argument("--only", nargs="*", default=[], help="filters like task=mat_5")
    q.add_argument("--pcs", nargs=2, type=int, default=[1, 2])
    q.add_argument("--cols", type=int, default=3)
    q.add_argument("--width", type=float, default=5.2, help="inches per panel column")
    q.add_argument("--letters", action="store_true", help="label the panels a, b, c, ...")
    q.add_argument("--out", required=True)
    q.add_argument("--proj", choices=["pca", "umap", "tsne"], default="pca",
                   help="axes: the PCs, or a projection added by the umap / tsne subcommands")
    q.add_argument("--umap", action="store_true", help="same as --proj umap")
    q.set_defaults(func=cmd_plot)
    u = sub.add_parser("umap", help="add a 2-D UMAP of the embeddings to a windows.csv")
    u.add_argument("--table", required=True)
    u.add_argument("--n-neighbors", type=int, default=15)
    u.add_argument("--min-dist", type=float, default=0.1)
    u.add_argument("--seed", type=int, default=0)
    u.set_defaults(func=cmd_umap)
    ts = sub.add_parser("tsne", help="add a 2-D t-SNE of the embeddings to a windows.csv")
    ts.add_argument("--table", required=True)
    ts.add_argument("--perplexity", type=float, default=30)
    ts.add_argument("--seed", type=int, default=0)
    ts.set_defaults(func=cmd_umap)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
