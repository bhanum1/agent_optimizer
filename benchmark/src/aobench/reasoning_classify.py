"""Each reasoning window's main concept, as Claude reads it: the llm_concept column of windows.csv.

  python -m aobench.reasoning_classify --table benchmark/runs/reasoning_embed/<tag>/windows.csv \
      --task mix_1

The windows come from aobench.reasoning_embed. Claude gets 20 windows a request and names, for
each, the one concept the window is mostly about, from six: four optimization concepts shared by
the tasks and two about the task's domain (MIX-1: viscosity, mixture chemistry; MAT-5: CO2 uptake,
framework chemistry and pores; SUP: critical temperature, superconductor chemistry; RCT-1:
reaction yield, reaction components). The answer is constrained by a JSON schema, so every label is one of the list.
Labels are cached by model and window text in benchmark/runs/reasoning_embed/cache/, so running
again costs nothing; the column is written back into windows.csv (blank for other tasks). The
client logs in as aobench.llm_opt does, from the ANTHROPIC_* settings of the repository's .env.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "benchmark" / "runs" / "reasoning_embed" / "cache"

# Six concepts a task: four optimization concepts shared by both tasks, then two about the task's
# domain. The order here is the order of the legend.
OPTIMIZATION = {
    "surrogate model": "the model of y and what goes into it: GP, kernels, lengthscales, "
    "hierarchical or latent models and their fitting settings; features, descriptors, transforms "
    "such as rank or log y, PCA, scaling",
    "acquisition and selection": "how the next points are chosen: EI, UCB, PI, Thompson, greedy or "
    "trust-region picks, explore vs exploit, the list of candidates to measure",
    "validation and diagnostics": "checking how good a model is: LOO, cross-validation, rank "
    "correlation, RMSE, calibration, over- or under-confidence",
    "budget and strategy": "planning the campaign: budget used and left, block length, progress "
    "or stagnation, continuing, switching or stopping, what to review next",
}
CATEGORIES = {
    "mix_1": dict(OPTIMIZATION, **{
        "viscosity": "the target property itself: viscosity values, low-viscosity goals, pure-"
        "component viscosities, viscosity priors from chemistry or literature",
        "mixture chemistry": "the solvents and how they mix: molecule identities and classes "
        "(alcohols, ethers, alkanes, ...), functional groups, H-bonding, polarity; component "
        "pairs, mole fractions, mixing rules, log-ideal mixing, nonideal interactions",
    }),
    "mat_5": dict(OPTIMIZATION, **{
        "CO2 uptake": "the target property itself: CO2 uptake values, units such as mol/kg, the "
        "adsorption conditions (298 K, 0.15 bar), uptake goals and uptake priors",
        "framework chemistry and pores": "what the materials are and why they adsorb: metals, "
        "linkers, functional groups, MOF families; pore size, surface area, void fraction, density; "
        "binding sites and adsorption-mechanism hypotheses",
    }),
    "sup": dict(OPTIMIZATION, **{
        "critical temperature": "the target property itself: Tc values in kelvin, high-Tc goals, "
        "record or known critical temperatures, Tc priors from physics or literature",
        "superconductor chemistry": "what the materials are and why they superconduct: elements and "
        "compositions, cuprates, hydrides, pnictides, oxygen content, stoichiometry; elemental "
        "descriptors such as atomic mass, radius, valence, electronegativity, thermal conductivity",
    }),
    "rct_1": dict(OPTIMIZATION, **{
        "reaction yield": "the target property itself: yield values, high-yield goals, conversion, "
        "yield priors from chemistry or literature",
        "reaction components": "the reaction and its parts: electrophiles, nucleophiles, ligands, "
        "bases, solvents, the palladium catalyst; leaving groups, phosphines, coupling mechanism "
        "(oxidative addition, transmetalation), which combinations work and why",
    }),
}
TASKS = {
    "mix_1": "find a two-component liquid mixture with the lowest viscosity, choosing which "
    "mixtures to measure in blocks. In some runs it was told the domain (solvent mixtures, "
    "viscosity)",
    "mat_5": "find the metal-organic framework (MOF) with the highest CO2 uptake (298 K, 0.15 bar) "
    "in a pool of candidates, choosing which to measure in blocks. In some runs it was told the "
    "domain (MOFs, CO2 adsorption, what the descriptors mean)",
    "sup": "find the material with the highest superconducting critical temperature (Tc) in a pool "
    "of candidates described by composition descriptors, choosing which to measure in blocks. In "
    "some runs it was told the domain (superconductors, Tc, what the descriptors mean)",
    "rct_1": "find the reaction conditions with the highest yield for a palladium-catalysed C-C "
    "coupling, choosing among combinations of electrophile, nucleophile, ligand, base and solvent "
    "in blocks. In some runs it was told the domain (the reaction and its components)",
}

# The strict split: a window is grey box as soon as it uses what the problem is about, so black
# box is only reasoning that would read the same on an anonymous problem. The two grey-box labels
# say whether the domain knowledge is about the target or about the inputs.
BOX_BLACK = ("reasoning that uses only the data, the models, the measurements and the budget, and "
             "would read the same if the problem were anonymous: surrogates, kernels, validation, "
             "acquisition, candidate ids and descriptor columns treated as numbers, block planning")
BOX = {
    "mix_1": ("viscosity", "mixture chemistry"),
    "mat_5": ("CO2 uptake", "framework chemistry and pores"),
    "sup": ("critical temperature", "superconductor chemistry"),
    "rct_1": ("reaction yield", "reaction components"),
}
BOX_GREY = {
    0: "uses knowledge of what the target property is: its physical meaning, units, typical or "
    "record values from chemistry, physics or literature, what makes it high or low",
    1: "uses knowledge of what the inputs are: naming or grouping candidates by chemical or "
    "material family, using physical or chemical priors to choose, narrow or hand-pick candidates "
    "or to build features or models, interpreting descriptors by their physical meaning",
}


def box_categories(task):
    target, inputs = BOX[task]
    return {"black box": BOX_BLACK, f"grey box: {target}": BOX_GREY[0],
            f"grey box: {inputs}": BOX_GREY[1]}


SYSTEM_BOX = """You label excerpts of an optimization agent's written reasoning.

The agent ran a campaign to {task}; in others the problem was anonymous. Each excerpt is a window of about 128 tokens from its decision log, so it can start or end mid-sentence. It may contain field names such as "Evidence:" or "Decision:"; ignore them.

Decide whether each excerpt is black-box or grey-box reasoning. It is grey box as soon as it uses knowledge of what the problem is about in any way, even to narrow a search region, pick a family of candidates or justify a modelling choice; it is black box only if it would read the same on an anonymous problem. Merely quoting measured values or candidate ids is not domain knowledge. For a grey-box excerpt, say which kind of domain knowledge it uses most.

Categories:
{categories}"""

SYSTEM = """You label excerpts of an optimization agent's written reasoning.

The agent ran a campaign to {task}; in others the problem was anonymous. Each excerpt is a window \
of about 128 tokens from its decision log, so it can start or end mid-sentence. It may contain \
field names such as "Evidence:" or "Decision:"; ignore them.

For every excerpt, pick the ONE category that is most central to it: the concept the excerpt is \
mostly about, not every concept it touches. If an excerpt uses domain knowledge to justify a \
modelling choice, decide which of the two it spends more of its words on.

Categories:
{categories}"""


def classify(texts, task, model, effort, batch, scheme="concept"):
    """{text: label} for every text, through the cache."""
    cats = CATEGORIES[task] if scheme == "concept" else box_categories(task)
    system = (SYSTEM if scheme == "concept" else SYSTEM_BOX).format(task=TASKS[task], categories="\n".join(f"- {k}: {v}" for k, v in cats.items()))
    tag = hashlib.sha256((model + effort + system).encode()).hexdigest()[:12]
    path = CACHE / f"classify_{model}_{tag}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    key = lambda t: hashlib.sha256(t.encode()).hexdigest()
    todo = list(dict.fromkeys(t for t in texts if key(t) not in cache))
    if todo:
        from .llm_opt import make_client
        client = make_client()
        schema = {
            "type": "object",
            "properties": {"labels": {"type": "array", "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"},
                               "category": {"type": "string", "enum": list(cats)}},
                "required": ["id", "category"], "additionalProperties": False}}},
            "required": ["labels"], "additionalProperties": False}
        CACHE.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(todo), batch):
            chunk = todo[start: start + batch]
            body = "\n\n".join(f"<excerpt id={i}>\n{t}\n</excerpt>" for i, t in enumerate(chunk))
            response = client.messages.create(
                model=model, max_tokens=4096, system=system,
                output_config={"effort": effort,
                               "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content":
                           f"Label each of these {len(chunk)} excerpts.\n\n{body}"}])
            if response.stop_reason == "refusal":
                raise RuntimeError(f"refused: {response.stop_details}")
            text = next(b.text for b in response.content if b.type == "text")
            got = {d["id"]: d["category"] for d in json.loads(text)["labels"]}
            missing = [i for i in range(len(chunk)) if i not in got]
            if missing:
                raise RuntimeError(f"no label for excerpts {missing} in batch at {start}")
            for i, t in enumerate(chunk):
                cache[key(t)] = got[i]
            path.write_text(json.dumps(cache))  # after every batch, so a failure keeps the rest
            print(f"  labelled {min(start + batch, len(todo))}/{len(todo)}", flush=True)
    print(f"{len(texts)} windows, {len(todo)} newly labelled ({model}, effort {effort})")
    return {t: cache[key(t)] for t in texts}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--task", default="mix_1", choices=list(CATEGORIES))
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="low", help="low is enough for one label per excerpt")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--scheme", choices=["concept", "box"], default="concept",
                   help="concept: the six concepts (llm_concept); box: the strict black / grey box "
                   "split (llm_box)")
    a = p.parse_args(argv)
    col = "llm_concept" if a.scheme == "concept" else "llm_box"

    with open(a.table) as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    mine = [r for r in rows if r["task"] == a.task]
    labels = classify([r["text"] for r in mine], a.task, a.model, a.effort, a.batch, a.scheme)
    if col not in fields:
        fields.insert(fields.index("text"), col)
    for r in rows:
        r[col] = labels[r["text"]] if r["task"] == a.task else r.get(col, "")
    with open(a.table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in mine:
        key = (r["condition"], r[col])
        counts[key] = counts.get(key, 0) + 1
    for k, n in sorted(counts.items()):
        print(f"  {k[0]:<15} {k[1]}: {n}")
    print(f"wrote {col} into {a.table}")


if __name__ == "__main__":
    main()
