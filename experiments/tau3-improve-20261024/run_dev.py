#!/usr/bin/env python3
"""Dev-loop runner for tau3 banking_knowledge: full transcripts + reward breakdown.

Unlike tau3-knowledge-20261023/run.py (A/B experiment), this runner exists to
support the iterative-improvement loop:

  run a batch of tasks -> dump FULL conversation + reward breakdown per task
  -> failure analysis on real transcripts -> harness/prompt improvement
  -> re-run the same batch and compare.

Usage:
  python run_dev.py --label base --tasks task_001 ... task_020
  python run_dev.py --label fix1 --tasks-file ids.txt

Outputs (under this directory):
  transcripts/<label>/<task>.json   full messages + reward_info breakdown
  results-<label>.jsonl             one line per task

Episode validity: any task whose agent had a failed model call
(metadata["model_failed"] — retries exhausted, brain answered with a
fallback action) is marked "invalid": true in its results row and is
EXCLUDED from the summary denominator. Invalid episodes measure
infrastructure, not the agent; old result files are not retro-fixed.
The same applies to NL-assertion judge failures (the judge could not
produce a complete verdict): judge_failures > 0 marks the row invalid.
Rows from runs without judge failures keep the exact historical shape
(judge_failures is only written when nonzero).

Call guard (default off): set SWAYBOT_TAU3_CALL_GUARD=ids,names,give (or
"all") to enable the deterministic guard; each row records the per-switch
intervention counts under "guard_counts" (blocks for ids/names, argument
strips for give).

KB preserve (default off): set SWAYBOT_TAU3_KB_PRESERVE=summ,procedure,
persist,hints (or "all") to enable the KB information-preservation switches
(benchmarks/tau3bench/kb_preserve.py); interventions surface under
"kb_preserve_counts" (documents annotated / preserved, tools tracked, raw
hints queued).

Product calc (default off): set SWAYBOT_TAU3_PRODUCT_CALC=on to expose the
local compare_products / compute_amount helper tools
(benchmarks/tau3bench/product_calc.py); each episode's calls surface under
"product_calc_calls" (per-tool counts), only when nonzero.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RUN_DIR = Path(__file__).parent
REPO_ROOT = RUN_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

DOMAIN = "banking_knowledge"


def _env_from_dotenv():
    for line in Path(os.environ.get("SWAYBOT_ENV", REPO_ROOT / ".env")).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


def _setup(domain: str, retrieval: str | None):
    _env_from_dotenv()
    model = os.environ["SWAYBOT_MODEL"]
    os.environ["OPENAI_API_KEY"] = os.environ["SWAYBOT_API_KEY"]
    os.environ["OPENAI_API_BASE"] = os.environ["SWAYBOT_API_BASE"]
    os.environ["TAU2_DATA_DIR"] = os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    )
    os.environ.setdefault("SWAYBOT_LITELLM_TIMEOUT", "180")

    from benchmarks.tau3bench import registry  # noqa: F401
    from benchmarks.tau3bench.adapter import set_current_task, take_model_failures
    from benchmarks.tau3bench.call_guard import take_guard_counts
    from benchmarks.tau3bench.judge import take_judge_failures
    from benchmarks.tau3bench.kb_preserve import take_kb_preserve_counts
    from tau2.data_model.simulation import TextRunConfig
    from tau2.run import get_tasks, run_single_task

    def make_config():
        kwargs = {}
        if retrieval:
            kwargs["retrieval_config"] = retrieval
        return TextRunConfig(
            domain=domain,
            agent="swaybot",
            user="user_simulator",
            llm_agent=model,
            llm_user=f"openai/{model}",
            max_steps=int(os.environ.get("SWAYBOT_MAX_STEPS", "50")),
            num_trials=1,
            seed=0,
            **kwargs,
        )

    tasks = {t.id: t for t in get_tasks(domain)}
    return (make_config, run_single_task, tasks, set_current_task,
            take_model_failures, take_guard_counts, take_judge_failures,
            take_kb_preserve_counts)


def _dump_reward_info(info) -> dict:
    if info is None:
        return {}
    try:
        return json.loads(info.model_dump_json(exclude_none=True))
    except Exception:
        return {"reward": float(getattr(info, "reward", 0.0))}


def _dump_messages(result) -> list[dict]:
    out = []
    for m in getattr(result, "messages", None) or []:
        entry = {"role": getattr(m, "role", "?")}
        tc = getattr(m, "tool_calls", None) or []
        if tc:
            entry["tool_calls"] = [
                {
                    "name": getattr(c, "name", ""),
                    "arguments": getattr(c, "arguments", {}),
                    "requestor": getattr(c, "requestor", ""),
                }
                for c in tc
            ]
        content = getattr(m, "content", "")
        if isinstance(content, str) and content:
            entry["content"] = content
        out.append(entry)
    return out


def result_row(
    *,
    task: str,
    reward: float,
    seconds: float,
    model_failures: int = 0,
    judge_failures: int = 0,
    guard_counts: dict[str, int] | None = None,
    kb_preserve_counts: dict[str, int] | None = None,
    product_calc_counts: dict[str, int] | None = None,
    error: str | None = None,
) -> dict:
    """Build one results-jsonl row.

    ``model_failures > 0`` marks the episode invalid: part of the agent's
    decisions were fallback actions substituted by the brain after the
    model backend died (retries exhausted), so the reward would measure
    infrastructure noise, not the agent. ``judge_failures > 0`` marks it
    invalid for the same reason one level up: the NL-assertion judge could
    not produce a complete verdict, so the NL reward component (and with
    it the whole reward) measures judge failure. Invalid episodes are
    excluded from summary denominators (see summarize()).

    ``guard_counts`` records the call-guard interventions for the episode
    (switch -> count); it is added to the row only when non-empty, so
    guard-off runs keep the exact row shape of the official stack.
    ``kb_preserve_counts`` records the kb-preserve interventions the same
    way (annotated / preserved docs, tools tracked, hints queued).
    ``judge_failures`` likewise is written only when nonzero.
    """
    row = {
        "task": task,
        "reward": reward,
        "seconds": seconds,
        "model_failures": model_failures,
        "invalid": model_failures > 0 or judge_failures > 0,
    }
    if judge_failures:
        row["judge_failures"] = judge_failures
    if guard_counts:
        row["guard_counts"] = dict(guard_counts)
    if kb_preserve_counts:
        row["kb_preserve_counts"] = dict(kb_preserve_counts)
    if product_calc_counts:
        row["product_calc_calls"] = dict(product_calc_counts)
    if error:
        row["error"] = error
    return row


def summarize(rows: list[dict]) -> dict:
    """Aggregate result rows.

    New convention: invalid episodes (model-call failures or judge
    failures) do not enter the denominator at all — they are reported
    separately. ``invalid_judge`` is only present when at least one episode
    failed on the judge, so judge-free runs keep the historical shape.
    """
    valid = [r for r in rows if not r.get("invalid")]
    invalid = [r for r in rows if r.get("invalid")]
    invalid_judge = [r for r in invalid if r.get("judge_failures")]
    avg = sum(r["reward"] for r in valid) / len(valid) if valid else 0.0
    passes = sum(1 for r in valid if r["reward"] >= 1.0)
    summary = {
        "tasks": len(rows),
        "valid": len(valid),
        "invalid": len(invalid),
        "passes": passes,
        "avg_valid": round(avg, 4),
    }
    if invalid_judge:
        summary["invalid_judge"] = len(invalid_judge)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="run label, e.g. base / fix1")
    ap.add_argument("--domain", default=DOMAIN)
    ap.add_argument("--retrieval", default="bm25",
                    help="retrieval_config; pass 'none' to omit (airline/retail)")
    ap.add_argument("--tasks", nargs="*", default=[], help="task ids")
    ap.add_argument("--tasks-file", type=Path, default=None)
    ap.add_argument("--guidance", type=Path, default=None,
                    help="optional extra-guidance file (SWAYBOT_EXTRA_GUIDANCE_FILE)")
    ap.add_argument("--limit", type=int, default=None, help="first N tasks of the domain")
    args = ap.parse_args()

    retrieval = None if args.retrieval == "none" else args.retrieval
    (make_config, run_single_task, tasks, set_current_task,
     take_model_failures, take_guard_counts, take_judge_failures,
     take_kb_preserve_counts) = _setup(args.domain, retrieval)

    ids = list(args.tasks)
    if args.tasks_file:
        ids += [ln.strip() for ln in args.tasks_file.read_text().splitlines() if ln.strip()]
    if args.limit:
        ids += sorted(tasks)[: args.limit]
    missing = [i for i in ids if i not in tasks]
    if missing:
        sys.exit(f"unknown task ids: {missing}")

    if args.guidance:
        os.environ["SWAYBOT_EXTRA_GUIDANCE_FILE"] = str(args.guidance)
    else:
        os.environ.pop("SWAYBOT_EXTRA_GUIDANCE_FILE", None)

    tdir = RUN_DIR / "transcripts" / args.label
    tdir.mkdir(parents=True, exist_ok=True)
    rfile = RUN_DIR / f"results-{args.label}.jsonl"

    rows: list[dict] = []
    from benchmarks.tau3bench.product_calc import (
        take_product_calc_counts, take_product_calc_log,
    )

    for tid in ids:
        set_current_task(tid)
        t0 = time.perf_counter()
        try:
            result = run_single_task(make_config(), tasks[tid])
            info = getattr(result, "reward_info", None)
            reward = float(getattr(info, "reward", 0.0)) if info else 0.0
            seconds = round(time.perf_counter() - t0, 1)
            model_failures = take_model_failures(tid)
            judge_failures = take_judge_failures(tid)
            guard_counts = take_guard_counts(tid)
            kb_counts = take_kb_preserve_counts(tid)
            calc_counts = take_product_calc_counts(tid)
            dump = {
                "task": tid,
                "reward": reward,
                "seconds": seconds,
                "model_failures": model_failures,
                "invalid": model_failures > 0 or judge_failures > 0,
                "reward_info": _dump_reward_info(info),
                "messages": _dump_messages(result),
                "product_calc_log": take_product_calc_log(tid),
            }
            if judge_failures:
                dump["judge_failures"] = judge_failures
            row = result_row(task=tid, reward=reward, seconds=seconds,
                             model_failures=model_failures,
                             judge_failures=judge_failures,
                             guard_counts=guard_counts,
                             kb_preserve_counts=kb_counts,
                             product_calc_counts=calc_counts)
        except Exception as exc:  # noqa: BLE001
            print(f"[{args.label}] {tid}: ERROR {type(exc).__name__}: {exc}", flush=True)
            reward = 0.0
            seconds = round(time.perf_counter() - t0, 1)
            model_failures = take_model_failures(tid)
            judge_failures = take_judge_failures(tid)
            guard_counts = take_guard_counts(tid)
            kb_counts = take_kb_preserve_counts(tid)
            calc_counts = take_product_calc_counts(tid)
            dump = {
                "task": tid,
                "reward": 0.0,
                "seconds": seconds,
                "model_failures": model_failures,
                "invalid": model_failures > 0 or judge_failures > 0,
                "error": f"{type(exc).__name__}: {exc}",
                "messages": [],
                "product_calc_log": take_product_calc_log(tid),
            }
            if judge_failures:
                dump["judge_failures"] = judge_failures
            row = result_row(task=tid, reward=0.0, seconds=seconds,
                             model_failures=model_failures,
                             judge_failures=judge_failures,
                             guard_counts=guard_counts,
                             kb_preserve_counts=kb_counts,
                             product_calc_counts=calc_counts,
                             error=f"{type(exc).__name__}: {exc}")
        (tdir / f"{tid}.json").write_text(
            json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        with rfile.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        if model_failures:
            invalid_note = " [INVALID: model call failed]"
        elif judge_failures:
            invalid_note = " [INVALID: judge failed]"
        else:
            invalid_note = ""
        guard_note = (
            f" guard={guard_counts}" if any(guard_counts.values()) else ""
        )
        kb_note = f" kb={kb_counts}" if any(kb_counts.values()) else ""
        calc_note = f" calc={calc_counts}" if any(calc_counts.values()) else ""
        print(f"[{args.label}] {tid}: reward={reward:.2f} "
              f"({dump['seconds']}s, model_failures={model_failures}, "
              f"judge_failures={judge_failures})"
              f"{guard_note}{kb_note}{calc_note}{invalid_note}",
              flush=True)

    s = summarize(rows)
    cause = f", judge: {s['invalid_judge']}" if s.get("invalid_judge") else ""
    print(f"== {args.label}: passes/valid = {s['passes']}/{s['valid']} "
          f"avg={s['avg_valid']:.3f} (invalid: {s['invalid']}{cause}) ==",
          flush=True)


if __name__ == "__main__":
    main()
