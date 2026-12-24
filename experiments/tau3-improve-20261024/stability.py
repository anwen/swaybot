#!/usr/bin/env python3
"""Per-task pass frequency across every full banking run on disk (offline).

Reads the committed ``results-*.jsonl`` files, keeps the runs that cover all
97 tasks, and prints how stable each task is: how many tasks never passed,
which of the newest run's passes were first-timers, how the newest run
agrees with the 10-28 run task by task, and the per-run record of a task
list (default: the product-calc A/B's 12 strict tasks). Zero model calls.
The stability numbers quoted in the BENCHES.md banking rows come from here.

Usage:  python stability.py [--newest cur] [--tasks task_002 ...]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# label -> result files; a run counts only if its files cover all 97 tasks
RUNS = {
    "v2": ["results-full-lane1-v2.jsonl", "results-full-lane2-v2.jsonl"],
    "v4": ["results-full-lane1-v4.jsonl", "results-full-lane2-v4.jsonl"],
    "v5": ["results-full-lane1-v5.jsonl", "results-full-lane2-v5.jsonl"],
    "v7f": ["results-full-lane1-v7f.jsonl", "results-full-lane2-v7f.jsonl"],
    "v7s": ["results-full-lane1-v7s.jsonl", "results-full-lane2-v7s.jsonl"],
    "v100": ["results-full-lane1.jsonl", "results-full-lane2.jsonl"],  # 2026-10-28
    "cur": ["results-cur-bank-l1.jsonl", "results-cur-bank-l2.jsonl"],  # 2026-12-24
}
STRICT_12 = [
    "task_002", "task_003", "task_024", "task_075", "task_098", "task_101",
    "task_072", "task_073", "task_093", "task_094", "task_095", "task_097",
]


def load_run(files: list[str]) -> dict[str, float]:
    rows: dict[str, float] = {}
    for name in files:
        for line in (HERE / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["task"]] = float(row["reward"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--newest", default="cur")
    ap.add_argument("--tasks", nargs="*", default=STRICT_12)
    args = ap.parse_args()

    runs = {label: load_run(files) for label, files in RUNS.items()}
    full = [label for label, rows in runs.items() if len(rows) == 97]
    newest, old = runs[args.newest], runs["v100"]
    assert len(newest) == 97, f"{args.newest} covers {len(newest)} tasks"

    passes = lambda rows, task: rows.get(task) == 1.0  # noqa: E731
    count = collections.Counter(
        sum(passes(runs[r], t) for r in full) for t in sorted(newest)
    )
    print(f"full runs on disk ({len(full)}): {full}")
    for label in full:
        print(f"  {label:>5}: {sum(passes(runs[label], t) for t in runs[label])}/97")
    print("\npass-count over the full runs -> tasks:")
    print("  " + "  ".join(f"{k}/{len(full)}: {count[k]}" for k in sorted(count, reverse=True)))
    never = [t for t in sorted(newest) if not any(passes(runs[r], t) for r in full)]
    print(f"never passed in {len(full)} full runs: {len(never)}")
    first = [t for t in sorted(newest) if passes(newest, t)
             and not any(passes(runs[r], t) for r in full if r != args.newest)]
    print(f"first-time passers in {args.newest}: {first}")

    both = sorted(set(newest) & set(old))
    agree = sum(1 for t in both if passes(newest, t) == passes(old, t))
    print(f"\n{args.newest} vs v100: agreement {agree}/{len(both)}")
    print("  gained:", [t for t in both if passes(newest, t) and not passes(old, t)])
    print("  lost:  ", [t for t in both if passes(old, t) and not passes(newest, t)])

    print(f"\nper-run record of the task list (order {full}):")
    for task in args.tasks:
        print(f"  {task}  " + "".join("P" if passes(runs[r], task) else "F" for r in full))


if __name__ == "__main__":
    main()
