"""The LLM as the optimizer: one model call per evaluation, and what it costs.

Each step sends the model the problem definition (the same PROBLEM.md the agent harness
writes, so the function's identity is withheld) and every measurement so far, and asks for
the next point. The harness evaluates that point, appends it, and asks again, until the
budget is spent. There are no tools and no memory between calls: each call is a fresh,
stateless prompt, and the model's earlier reasoning is not passed on.

The prompt is append-only, so the Messages API's prompt cache can serve everything up to
the previous call's last row: each row is its own text block, the cache breakpoint sits on
the last row, and the only text after it is a short line saying how much budget is left.

Every attempt is logged with its full `usage` (uncached input, cache writes, cache reads,
output, which includes the billed thinking tokens), its request id and its price, so the
cost can be re-priced later. Failed attempts (no parsable point, a point outside the box,
a refusal, a truncated reply) are logged and billed too, and are asked again.

    .venv/bin/python -m aobench.llm_opt --out benchmark/runs/llm_opt --task few_evals_10d --seed 0
    .venv/bin/python -m aobench.llm_opt --out benchmark/runs/llm_opt --budget-frac 0.1   # told, and given, 30
    .venv/bin/python -m aobench.llm_opt --out benchmark/runs/try --agent fake      # no model calls

With `--budget` or `--budget-frac` the campaign is shorter, and the prompt states that budget;
the method's name gets `_b<budget>`.

Per campaign it writes, in `<out>/<task>/<method>/`:
- `seed_<s>.csv`: `eval, y, regret`, the same format as the baselines;
- `seed_<s>/config.json`: model, effort, prompts, the price table;
- `seed_<s>/calls.jsonl`: one line per attempt (usage, price, time, the point, any error);
- `seed_<s>/calls/NNN_aK.{prompt.txt,reply.md}`: each attempt's prompt and reply (with the
  summarized reasoning);
- `seed_<s>/summary.json`: token and dollar totals, and why the campaign ended.

An interrupted campaign resumes: the measured points in `calls.jsonl` are replayed through
the task (which replays the noise stream too) and the loop carries on.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .agent.problem import problem_md
from .tasks import SPECS, make_task

REPO = Path(__file__).resolve().parents[3]

# USD per million tokens. Opus 5.5 list prices (Anthropic first-party API); cache writes are
# 1.25x input (5-minute TTL) and 2x input (1-hour TTL). Stored in config.json with the run.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20,
                        "cache_write_5m": 5.00, "cache_write_1h": 8.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10,
                          "cache_write_5m": 2.50, "cache_write_1h": 4.00},
}

SYSTEM = """You are the optimizer in a black-box optimization campaign. Each time you are called, \
you are given the problem and every measurement made so far, and you choose the single next \
point to measure. You cannot run code; reason about the data yourself.

The campaign's result is the lowest y measured, once the budget is spent.

End your reply with the point, on its own line, in exactly this form, with one value per \
variable in order x0, x1, ..., each within the variable's bounds:
<x>[v0, v1, ...]</x>"""

DECIMALS = 6  # points are rounded to this many decimals, so what is shown is what was measured
MAX_ATTEMPTS = 3  # per evaluation, before the campaign ends as `failures`


# ---------------------------------------------------------------- the prompt

def header(task) -> str:
    names = ", ".join(f"x{i}" for i in range(task.dim))
    return (problem_md(task).strip() + "\n\n# Measurements so far\n\n"
            f"One line per measurement, in the order made: n, {names}, y\n\n")


def row(n: int, x, y: float) -> str:
    return f"{n}, " + ", ".join(f"{v:.{DECIMALS}f}" for v in x) + f", {y:.8g}\n"


def tail(n_done: int, budget: int) -> str:
    left = budget - n_done
    head = "(none yet)\n\n" if n_done == 0 else "\n"
    return (head + f"{n_done} of {budget} measurements used, {left} left. "
            f"Choose measurement {n_done + 1}.")


def user_content(task, rows: list[str], cache: bool) -> list[dict]:
    """The user message: the problem and table header, one block per row, then the budget line.
    The cache breakpoint is on the last row (or the header), so the next call, whose prompt
    is this one plus one row, reads all of it from the cache."""
    blocks = [{"type": "text", "text": header(task)}] + [{"type": "text", "text": r} for r in rows]
    if cache:
        blocks[-1]["cache_control"] = {"type": "ephemeral"}
    blocks.append({"type": "text", "text": tail(len(rows), task.spec.budget)})
    return blocks


def parse_point(text: str, dim: int):
    """The point in the last <x>[...]</x> of a reply, rounded; or (None, why)."""
    found = re.findall(r"<x>\s*\[([^\]]*)\]\s*</x>", text)
    if not found:
        return None, "no <x>[...]</x> in the reply"
    try:
        x = [float(v) for v in found[-1].split(",") if v.strip()]
    except ValueError:
        return None, f"not numbers: {found[-1][:200]}"
    if len(x) != dim:
        return None, f"{len(x)} values, expected {dim}"
    if not all(np.isfinite(x)):
        return None, "non-finite value"
    x = [round(v, DECIMALS) for v in x]
    if any(v < -5 or v > 5 for v in x):
        return None, f"outside [-5, 5]: {x}"
    return x, None


# ---------------------------------------------------------------- the model

def make_client():
    """An Anthropic client from the repository's .env (as the agent harness logs in): an API key,
    or a gateway URL with its key sent as a Bearer token."""
    import anthropic
    from .agent.claude import read_dotenv

    env = {**os.environ, **{k: v for k, v in read_dotenv(REPO / ".env").items() if k.startswith("ANTHROPIC_")}}
    base, key = env.get("ANTHROPIC_BASE_URL"), env.get("ANTHROPIC_API_KEY")
    if base and "api.anthropic.com" not in base:
        return anthropic.Anthropic(base_url=base, auth_token=key, api_key=None, max_retries=4, timeout=1800)
    return anthropic.Anthropic(api_key=key, max_retries=4, timeout=1800)


def call_model(client, model: str, effort: str, content: list[dict]) -> dict:
    """One streamed request. Returns the reply text, summarized reasoning, stop reason, request id
    and the raw usage dict."""
    with client.messages.stream(
        model=model,
        max_tokens=64000,
        system=SYSTEM,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort},
        messages=[{"role": "user", "content": content}],
    ) as stream:
        msg = stream.get_final_message()
    text = "".join(b.text for b in msg.content if b.type == "text")
    thinking = "\n\n".join(b.thinking for b in msg.content if b.type == "thinking" and b.thinking)
    return {"text": text, "thinking": thinking, "stop_reason": msg.stop_reason,
            "request_id": getattr(msg, "_request_id", None), "model_served": msg.model,
            "usage": msg.usage.to_dict()}


def call_fake(task, rows, rng, first_try: bool) -> dict:
    """A stand-in with no model call: a random point, and made-up usage, to test the loop."""
    x = rng.uniform(-5, 5, task.dim)
    n_in = 600 + 45 * len(rows)
    usage = {"input_tokens": 60, "cache_creation_input_tokens": 45, "cache_read_input_tokens": n_in - 105,
             "output_tokens": 900, "cache_creation": {"ephemeral_5m_input_tokens": 45, "ephemeral_1h_input_tokens": 0}}
    if len(rows) == 3 and first_try:  # exercise the retry path once
        return {"text": "I am not sure.", "thinking": "", "stop_reason": "end_turn", "request_id": None,
                "model_served": "fake", "usage": usage}
    return {"text": "Fake reply.\n<x>[" + ", ".join(f"{v:.6f}" for v in x) + "]</x>", "thinking": "fake reasoning",
            "stop_reason": "end_turn", "request_id": None, "model_served": "fake", "usage": usage}


def price(usage: dict, p: dict) -> dict:
    """Dollar cost of one attempt from its usage, and what it would have cost with no cache."""
    uncached = usage.get("input_tokens") or 0
    read = usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or 0
    detail = usage.get("cache_creation") or {}
    w1h = detail.get("ephemeral_1h_input_tokens") or 0
    w5m = detail.get("ephemeral_5m_input_tokens", write - w1h) or 0
    out = usage.get("output_tokens") or 0
    M = 1e6
    parts = {"input_usd": uncached * p["input"] / M, "cache_read_usd": read * p["cache_read"] / M,
             "cache_write_usd": (w5m * p["cache_write_5m"] + w1h * p["cache_write_1h"]) / M,
             "output_usd": out * p["output"] / M}
    total_in = uncached + read + write
    return {**parts, "cost_usd": sum(parts.values()),
            "cost_no_cache_usd": total_in * p["input"] / M + parts["output_usd"],
            "total_input_tokens": total_in}


# ---------------------------------------------------------------- the campaign

def run(out: Path, task_key: str, seed: int, agent: str, model: str, effort: str, cache: bool,
        max_calls: int | None, method: str | None, budget: int | None = None) -> Path:
    task = make_task(task_key, seed=seed)
    full = task.spec.budget
    if budget is not None and budget != full:  # a shorter campaign: the prompt states this budget
        task.spec = replace(task.spec, budget=budget)
    budget = task.spec.budget
    method = method or ("llm_fake" if agent == "fake" else f"llm_{model.removeprefix('claude-')}_{effort}")
    if budget != full:
        method += f"_b{budget}"
    base = out / task_key / method
    logdir = base / f"seed_{seed}"
    (logdir / "calls").mkdir(parents=True, exist_ok=True)
    log_path, csv_path = logdir / "calls.jsonl", base / f"seed_{seed}.csv"
    if (logdir / "summary.json").exists() and json.loads((logdir / "summary.json").read_text())["end"] == "budget":
        print(f"{csv_path} is finished")
        return csv_path
    prices = PRICES.get(model) if agent != "fake" else PRICES["claude-opus-5-5"]
    if prices is None:
        raise SystemExit(f"No price table for {model}: add it to PRICES")
    config = {"task": task_key, "seed": seed, "agent": agent, "model": model, "effort": effort, "cache": cache,
              "thinking": {"type": "adaptive", "display": "summarized"}, "max_tokens": 64000,
              "max_attempts": MAX_ATTEMPTS, "decimals": DECIMALS, "prices_usd_per_mtok": prices,
              "system": SYSTEM, "header": header(task), "budget": budget}
    (logdir / "config.json").write_text(json.dumps(config, indent=1))

    # Resume: replay the measured points through the task, so the noise stream is where it was.
    rows, xs, ys, records = [], [], [], []
    if log_path.exists():
        records = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
        for r in records:
            if r.get("x") is not None:
                ev = task.evaluate(r["x"])
                assert abs(ev.y - r["y"]) <= 1e-9 * max(1.0, abs(ev.y)), "replay does not match the log"
                xs.append(r["x"]); ys.append(ev.y); rows.append(row(len(rows) + 1, r["x"], ev.y))
        if rows:
            print(f"resumed at {len(rows)} measurements, {len(records)} attempts")
    client = make_client() if agent != "fake" else None
    rng = np.random.default_rng(seed)
    n_attempts = len(records)
    end, fails = "budget", 0

    with open(log_path, "a") as log:
        while len(rows) < budget:
            if max_calls is not None and n_attempts >= max_calls:
                end = "calls"
                break
            content = user_content(task, rows, cache)
            prompt_text = SYSTEM + "\n\n=== user ===\n" + "".join(b["text"] for b in content)
            t0 = time.time()
            reply, api_error = None, None
            for wait in [30, 60, 120, 240, 480, 900, 900, 900]:  # outages are waited out, not counted
                try:
                    reply = call_fake(task, rows, rng, fails == 0) if agent == "fake" else call_model(client, model, effort, content)
                    break
                except Exception as e:  # noqa: BLE001 - logged, and retried below if transient
                    api_error = f"{type(e).__name__}: {e}"
                    status = getattr(e, "status_code", None)
                    if status is not None and status < 500 and status not in (408, 409, 429):
                        break  # a bad request does not improve with waiting
                    print(f"API error, waiting {wait} s: {api_error[:200]}")
                    time.sleep(wait + random.uniform(0, 5))
            elapsed = time.time() - t0
            tag = f"{len(rows) + 1:03d}_a{fails + 1}"
            (logdir / "calls" / f"{tag}.prompt.txt").write_text(prompt_text)
            rec = {"attempt": n_attempts + 1, "eval": len(rows) + 1, "try": fails + 1, "time": time.time(),
                   "duration_s": round(elapsed, 3), "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
                   "prompt_chars": len(prompt_text)}
            if reply is None:
                rec.update(error=f"api: {api_error}", usage=None, cost_usd=0.0, cost_no_cache_usd=0.0, x=None, y=None)
                log.write(json.dumps(rec) + "\n"); log.flush()
                end = "api"
                break
            (logdir / "calls" / f"{tag}.reply.md").write_text(
                "## Reasoning (summarized)\n\n" + reply["thinking"] + "\n\n## Reply\n\n" + reply["text"] + "\n")
            x, why = parse_point(reply["text"], task.dim)
            if reply["stop_reason"] not in ("end_turn", "stop_sequence"):
                x, why = None, f"stop_reason {reply['stop_reason']}"
            rec.update(request_id=reply["request_id"], model_served=reply["model_served"],
                       stop_reason=reply["stop_reason"], usage=reply["usage"], **price(reply["usage"], prices),
                       reply_chars=len(reply["text"]), thinking_chars=len(reply["thinking"]))
            n_attempts += 1
            if x is None:
                rec.update(error=why, x=None, y=None)
                log.write(json.dumps(rec) + "\n"); log.flush()
                fails += 1
                print(f"eval {len(rows) + 1} try {fails}: {why}")
                if fails >= MAX_ATTEMPTS:
                    end = "failures"
                    break
                continue
            ev = task.evaluate(x)
            rec.update(error=None, x=x, y=ev.y, y_true=ev.y_true)
            log.write(json.dumps(rec) + "\n"); log.flush()
            records.append(rec)
            xs.append(x); ys.append(ev.y); rows.append(row(len(rows) + 1, x, ev.y))
            fails = 0
            best = min(range(len(ys)), key=ys.__getitem__)
            print(f"eval {len(rows):3d}  y={ev.y:.6g}  best={ys[best]:.6g}  "
                  f"in={rec['total_input_tokens']} (read {rec['usage'].get('cache_read_input_tokens') or 0}) "
                  f"out={rec['usage'].get('output_tokens')}  ${rec['cost_usd']:.4f}  {elapsed:.0f} s")

    # The result, in the baselines' format: the true regret of the best point observed.
    all_recs = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    measured = [r for r in all_recs if r.get("x") is not None]
    out_rows, best_y, regret = [], np.inf, np.inf
    for i, r in enumerate(measured):
        if r["y"] < best_y:
            best_y, regret = r["y"], r["y_true"] - task.f_opt
        out_rows.append((i + 1, r["y"], regret))
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eval", "y", "regret"])
        w.writerows(out_rows)
    write_summary(logdir, all_recs, end, regret, len(measured), budget)
    return csv_path


def write_summary(logdir: Path, recs: list[dict], end: str, regret: float, n: int, budget: int) -> None:
    keys = ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"]
    billed = [r for r in recs if r.get("usage")]
    tok = {k: sum(r["usage"].get(k) or 0 for r in billed) for k in keys}
    usd = {k: sum(r.get(k, 0.0) for r in billed)
           for k in ["input_usd", "cache_read_usd", "cache_write_usd", "output_usd", "cost_usd", "cost_no_cache_usd"]}
    summary = {"end": end, "evaluations": n, "budget": budget, "final_regret": regret,
               "attempts": len(recs), "failed_attempts": sum(1 for r in recs if r.get("x") is None),
               "tokens": {**tok, "total_input_tokens": sum(r.get("total_input_tokens", 0) for r in billed)},
               "usd": usd, "usd_per_evaluation": usd["cost_usd"] / max(n, 1),
               "wall_time_s": sum(r.get("duration_s", 0) for r in recs)}
    (logdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", default="few_evals_10d", choices=sorted(SPECS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agent", default="claude", choices=["claude", "fake"])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--no-cache", action="store_true", help="no prompt caching")
    ap.add_argument("--max-calls", type=int, help="stop after this many attempts in all (for a smoke test)")
    ap.add_argument("--budget", type=int, help="evaluations, stated in the prompt and spent (default: the task's)")
    ap.add_argument("--budget-frac", type=float, help="the budget as a fraction of the task's, e.g. 0.1")
    ap.add_argument("--method", help="the results folder's name (default llm_<model>_<effort>)")
    a = ap.parse_args()
    budget = a.budget if a.budget_frac is None else round(a.budget_frac * SPECS[a.task].budget)
    run(a.out, a.task, a.seed, a.agent, a.model, a.effort, not a.no_cache, a.max_calls, a.method, budget)


if __name__ == "__main__":
    main()
