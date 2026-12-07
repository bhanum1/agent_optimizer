"""What the agent's black-box reasoning is about: clusters of the optimization windows, named by Claude.

  python -m aobench.reasoning_topics --table benchmark/runs/reasoning_embed/<tag>/windows.csv -k 6

The windows are those reasoning_classify --scheme box labelled black box: reasoning that uses no
knowledge of what the problem is about.
Their embeddings (vectors.npy beside windows.csv) are clustered with k-means, so each topic is a
region of the embedding space rather than a category chosen in advance. Claude reads the windows
nearest each cluster's centre, all clusters at once, and gives each a short distinct name. The
names are cached like the labels; the bb_topic column (blank for domain windows) is written back
into windows.csv, and topics.md lists each topic's name, description and example windows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .reasoning_classify import CACHE, OPTIMIZATION

SYSTEM = """You read excerpts of an optimization agent's written reasoning. The agent ran \
black-box optimization campaigns (choosing which experiments to measure in blocks) on several \
tasks. The excerpts below are grouped into clusters by their embeddings; all of them are pure \
black-box reasoning: they use only the data, models, measurements and budget, never knowledge of \
what the problem is about.

For each cluster, give a name of two to four words and one sentence on what the agent is doing in \
it. Name the kind of reasoning that sets the cluster apart from the others (for example what the \
agent is doing at that point of the campaign), not what every excerpt has in common. The names \
must be distinct and plain, readable in a figure legend by a scientist who is not an expert in \
Bayesian optimization."""


def name_clusters(examples, model, effort):
    """[(name, description)] for each cluster, from its example windows, through the cache."""
    body = "\n\n".join(f"<cluster id={c}>\n" + "\n---\n".join(ex) + "\n</cluster>"
                       for c, ex in enumerate(examples))
    key = hashlib.sha256((model + effort + SYSTEM + body).encode()).hexdigest()[:16]
    path = CACHE / f"topics_{model}_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    from .llm_opt import make_client
    schema = {"type": "object", "properties": {"clusters": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"},
                                         "description": {"type": "string"}},
        "required": ["id", "name", "description"], "additionalProperties": False}}},
        "required": ["clusters"], "additionalProperties": False}
    response = make_client().messages.create(
        model=model, max_tokens=4096, system=SYSTEM,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": f"Name each of these {len(examples)} clusters."
                   f"\n\n{body}"}])
    text = next(b.text for b in response.content if b.type == "text")
    got = {d["id"]: (d["name"], d["description"]) for d in json.loads(text)["clusters"]}
    out = [got[c] for c in range(len(examples))]
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("-k", type=int, default=6, help="number of topics")
    p.add_argument("--examples", type=int, default=25, help="windows shown to Claude a cluster")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--where", default="llm_box=black box",
                   help="column=value picking the windows to cluster (llm_box=black box: the strict "
                   "split; 'llm_concept in optimization' with --where concept)")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium")
    a = p.parse_args(argv)
    from sklearn.cluster import KMeans

    with open(a.table) as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    vectors = np.load(a.table.parent / "vectors.npy")
    if a.where == "concept":
        idx = [i for i, r in enumerate(rows) if r.get("llm_concept") in OPTIMIZATION]
    else:
        k, v = a.where.split("=", 1)
        idx = [i for i, r in enumerate(rows) if r.get(k) == v]
    X = vectors[idx]
    km = KMeans(a.k, n_init=20, random_state=a.seed).fit(X)
    dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    examples = []
    for c in range(a.k):
        members = np.where(km.labels_ == c)[0]
        near = members[np.argsort(dist[members])][: a.examples]
        examples.append([rows[idx[j]]["text"] for j in near])
    names = name_clusters(examples, a.model, a.effort)

    if "bb_topic" not in fields:
        fields.insert(fields.index("text"), "bb_topic")
    for r in rows:
        r["bb_topic"] = ""
    for j, c in zip(idx, km.labels_):
        rows[j]["bb_topic"] = names[c][0]
    with open(a.table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    lines = [f"# Black-box topics (k-means, k={a.k}, {len(idx)} windows)\n"]
    for c in range(a.k):
        members = [idx[j] for j in np.where(km.labels_ == c)[0]]
        by_task = {}
        for j in members:
            by_task[rows[j]["task"]] = by_task.get(rows[j]["task"], 0) + 1
        frac = np.mean([float(rows[j]["budget_frac"]) for j in members])
        lines += [f"## {names[c][0]} ({len(members)} windows)\n", names[c][1] + "\n",
                  f"tasks: {by_task}; mean budget fraction {frac:.2f}\n"]
        lines += [f"> {t[:400]}\n" for t in examples[c][:4]]
        print(f"{names[c][0]:<40} {len(members):4d}  budget {frac:.2f}  {by_task}")
    (a.table.parent / "topics.md").write_text("\n".join(lines))
    print(f"wrote bb_topic into {a.table}")


if __name__ == "__main__":
    main()
