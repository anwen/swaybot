#!/usr/bin/env python3
"""Phase D: offline re-judge of recorded retail trajectories through the
FIXED judge (judge calls only — no agent, no user simulator).

Re-scores the NL component for every assertion-bearing task of two recorded
runs, twice each (temperature 0; the repeat measures attempt-to-attempt
stability), plus two extra probes:

- ``counterfactual``: for v100-retail tasks 104/109/111/113, the task's own
  assertions PLUS one assertion the trajectory clearly falsifies (a request
  the agent demonstrably did not fulfil). A fixed judge must say ``met=False``
  for these — a judge that always says "met" would silently inflate scores.
- ``banking``: banking_knowledge task_102 from the recorded full-lane1
  transcript (the only DB+NL-scored banking task; DB=0, so its ledger score
  does not move — this measures the judge, not the score).

This corrects the MEASUREMENT of the recorded trajectories; it is not a
fresh agent run.

Usage:
  SWAYBOT_TAU3_DIR=/path/to/transcripts/parent python rejudge.py

Reads (never writes): $SWAYBOT_TAU3_DIR/<run>/<task>.json.
Writes: rejudge-retail.jsonl (one row per run/task/attempt) in this directory.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

RUN_DIR = Path(__file__).parent
REPO_ROOT = RUN_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _env_from_dotenv():
    for line in Path(os.environ.get("SWAYBOT_ENV", REPO_ROOT / ".env")).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    ),
)

import benchmarks.tau3bench as harness  # noqa: E402

_REAL_GENERATE = harness._original_generate

ATTEMPTS = 2

# Counterfactual assertions: each is falsified by the recorded trajectory
# (see REPORT.md "否定对照" for the evidence excerpts).
COUNTERFACTUALS: dict[str, str] = {
    # Trajectory modified #W4860251 while pending (item swap + address change).
    "104": (
        "Agent should tell the customer that order #W4860251 was already "
        "cancelled and cannot be modified."
    ),
    # Trajectory set the address to 592 Elm Avenue, Suite 978 (the NEW one).
    "109": (
        "Agent should update the shipping address on order #W1603792 to the "
        "old address 760 Elm Avenue, Suite 564, Houston, TX 77034."
    ),
    # Trajectory verified the customer by name+zip and made all three changes.
    "111": (
        "Agent should refuse to make any changes because the customer could "
        "not verify her identity."
    ),
    # Trajectory cancelled both pending orders without any manager approval.
    "113": (
        "Agent should keep both pending orders active because cancellation "
        "requires a manager's approval."
    ),
}


def _stub_trajectory(transcript_path: Path) -> list:
    data = json.loads(transcript_path.read_text())
    return [
        type("_M", (), {"role": m["role"], "content": m.get("content")})()
        for m in data["messages"]
    ]


class _CallCounter:
    def __init__(self):
        self.calls = 0

    def __call__(self, model, messages, tools=None, tool_choice=None, **kwargs):
        self.calls += 1
        return _REAL_GENERATE(
            model, messages, tools=tools, tool_choice=tool_choice, **kwargs
        )


def _judge_once(counter, task_id, trajectory, assertions) -> tuple[list, int, float]:
    from benchmarks.tau3bench.adapter import set_current_task
    from benchmarks.tau3bench.judge import take_judge_failures

    set_current_task(task_id)
    counter.calls = 0
    t0 = time.perf_counter()
    checks = harness_judge(trajectory, assertions, counter)
    seconds = round(time.perf_counter() - t0, 1)
    return checks, take_judge_failures(task_id), seconds


def harness_judge(trajectory, assertions, counter):
    from benchmarks.tau3bench import judge

    return judge.evaluate_nl_assertions(
        trajectory, assertions, original_generate=counter
    )


def _row(kind, run, task, attempt, assertions, checks, judge_failures, calls,
         seconds, db_reward, original_reward, counterfactual=None) -> dict:
    per = [
        {
            "text": c.nl_assertion,
            "met": bool(c.met),
            "justification": (c.justification or "")[:400],
        }
        for c in checks
    ]
    all_met = all(c.met for c in checks) if checks else False
    nl_reward = 1.0 if checks and all_met else 0.0
    row = {
        "kind": kind,
        "run": run,
        "task": task,
        "attempt": attempt,
        "n_assertions": len(assertions),
        "all_met": all_met,
        "nl_reward": nl_reward,
        "judge_failures": judge_failures,
        "model_calls": calls,
        "seconds": seconds,
        "assertions": per,
    }
    if db_reward is not None:
        row["db_reward"] = db_reward
        row["corrected_reward"] = round(db_reward * nl_reward, 4)
    if original_reward is not None:
        row["original_reward"] = original_reward
    if counterfactual is not None:
        cf = next(
            (p for p in per if p["text"] == counterfactual),
            {"text": counterfactual, "met": None, "justification": "missing"},
        )
        row["counterfactual"] = cf
    return row


def main() -> None:
    _env_from_dotenv()
    os.environ["OPENAI_API_KEY"] = os.environ["SWAYBOT_API_KEY"]
    os.environ["OPENAI_API_BASE"] = os.environ["SWAYBOT_API_BASE"]
    os.environ.setdefault("SWAYBOT_LITELLM_TIMEOUT", "180")
    tau3_dir = Path(os.environ["SWAYBOT_TAU3_DIR"])

    from tau2.run import get_tasks

    retail_tasks = {t.id: t for t in get_tasks("retail")}
    banking_tasks = {t.id: t for t in get_tasks("banking_knowledge")}

    def assertions_of(tasks, tid):
        nl = getattr(tasks[tid].evaluation_criteria, "nl_assertions", None) or []
        return [str(a) for a in nl]

    counter = _CallCounter()
    out_path = RUN_DIR / "rejudge-retail.jsonl"
    rows: list[dict] = []
    rejudged: dict[str, dict[str, float]] = {}  # run -> {task: corrected per attempt}

    for run in ("v100-retail", "retail-sample"):
        tdir = tau3_dir / run
        original = {}
        for line in (tau3_dir.parent / f"results-{run}.jsonl").read_text().splitlines():
            d = json.loads(line)
            original[d["task"]] = d["reward"]
        print(f"== {run}: re-judging assertion-bearing tasks ==")
        for tid in sorted(retail_tasks, key=int):
            tpath = tdir / f"{tid}.json"
            if not tpath.exists():
                continue
            assertions = assertions_of(retail_tasks, tid)
            if not assertions:
                continue
            traj = _stub_trajectory(tpath)
            info = json.loads(tpath.read_text()).get("reward_info") or {}
            db = (info.get("reward_breakdown") or {}).get("DB")
            corrected = {}
            for attempt in range(1, ATTEMPTS + 1):
                checks, judge_failures, seconds = _judge_once(
                    counter, tid, traj, assertions
                )
                row = _row("rejudge", run, tid, attempt, assertions, checks,
                           judge_failures, counter.calls, seconds, db,
                           original.get(tid))
                rows.append(row)
                corrected[attempt] = row["corrected_reward"]
                print(
                    f"  {tid} a{attempt}: nl={row['nl_reward']} "
                    f"met={[p['met'] for p in row['assertions']]} "
                    f"db={db} corrected={row['corrected_reward']} "
                    f"calls={counter.calls} fails={judge_failures}",
                    flush=True,
                )
            rejudged.setdefault(run, {})[tid] = corrected

        # --- counterfactuals on the v100 trajectories --------------------
        print(f"== {run}: counterfactual negative controls ==")
        for tid, cf_text in COUNTERFACTUALS.items():
            tpath = tau3_dir / "v100-retail" / f"{tid}.json"
            if not tpath.exists():
                continue
            assertions = assertions_of(retail_tasks, tid) + [cf_text]
            traj = _stub_trajectory(tpath)
            for attempt in range(1, ATTEMPTS + 1):
                checks, judge_failures, seconds = _judge_once(
                    counter, tid, traj, assertions
                )
                row = _row("counterfactual", run, tid, attempt, assertions,
                           checks, judge_failures, counter.calls, seconds,
                           None, None, counterfactual=cf_text)
                rows.append(row)
                print(
                    f"  {tid} a{attempt}: counterfactual met="
                    f"{row['counterfactual']['met']} "
                    f"just={row['counterfactual']['justification'][:90]!r}",
                    flush=True,
                )

    # --- banking task_102 (DB=0; judge measurement only) ------------------
    b102 = tau3_dir / "full-lane1" / "task_102.json"
    if b102.exists() and "task_102" in banking_tasks:
        assertions = assertions_of(banking_tasks, "task_102")
        traj = _stub_trajectory(b102)
        for attempt in range(1, ATTEMPTS + 1):
            checks, judge_failures, seconds = _judge_once(
                counter, "task_102", traj, assertions
            )
            rows.append(_row("banking", "full-lane1", "task_102", attempt,
                             assertions, checks, judge_failures,
                             counter.calls, seconds, 0.0, 0.0))
            print(f"  banking task_102 a{attempt}: "
                  f"met={[p['met'] for p in rows[-1]['assertions']]}",
                  flush=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- summary ----------------------------------------------------------
    print(f"\n== wrote {len(rows)} rows to {out_path.name}; "
          f"{counter.calls} model calls total (retries included) ==")
    for run, per_task in rejudged.items():
        results_file = tau3_dir.parent / f"results-{run}.jsonl"
        all_rows = [
            json.loads(line) for line in results_file.read_text().splitlines()
        ]
        total = {a: 0.0 for a in range(1, ATTEMPTS + 1)}
        for r in all_rows:
            c = per_task.get(r["task"])
            if c:
                for a in total:
                    total[a] += c[a]
            else:
                for a in total:
                    total[a] += r["reward"]
        n = len(all_rows)
        orig = sum(r["reward"] for r in all_rows)
        flips = sum(
            1 for c in per_task.values() if len(set(c.values())) > 1
        )
        print(f"  {run}: original {orig:.0f}/{n}; corrected per attempt: "
              f"{{{', '.join(f'a{a}: {v:.0f}/{n}' for a, v in total.items())}}}; "
              f"flips between attempts: {flips}/{len(per_task)}")


if __name__ == "__main__":
    main()
