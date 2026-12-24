#!/usr/bin/env python3
"""Judge the second switch-on full run by the rules in PRODUCTCALC.md section 15.

The rules were written before the run started. This script only computes
them from the result files, so the verdict does not depend on how the
numbers are read by eye:

  full gain       mean of the two switch-on totals against the switch-off
                  mean (15.75 over v7f, v7s, v100, cur).
                    >= 18.5   reproduced
                    16.5-18   positive, smaller than the first run
                    <  16.5   not reproduced; 21 was a one-run high
                  The strict-task confirmation (17/36 vs 6/36) is not
                  reopened by this reading.
  non-strict      switch-on passes over the 85 non-strict tasks in both
                  runs (170 episodes) against the switch-off rate 52/340
                  (26.0 expected per 170 episodes).
                    <  16     regression signal
                    >= 16     no regression signal
  incomplete      more than 3 invalid episodes in a lane after re-runs.

The rest is descriptive, as pre-registered: total, strict-task passes,
helper calls and rejected calls, the per-task flips against the first
switch-on run.

Offline, no model calls.
Usage:  python pc_second_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ON_RUNS = {
    "switch-on run 1": ["results-pc-bank-l1.jsonl", "results-pc-bank-l2.jsonl"],
    "switch-on run 2": ["results-pc2-bank-l1.jsonl", "results-pc2-bank-l2.jsonl"],
}
OFF_RUNS = {
    "v7f": ["results-full-lane1-v7f.jsonl", "results-full-lane2-v7f.jsonl"],
    "v7s": ["results-full-lane1-v7s.jsonl", "results-full-lane2-v7s.jsonl"],
    "v100": ["results-full-lane1.jsonl", "results-full-lane2.jsonl"],
    "cur": ["results-cur-bank-l1.jsonl", "results-cur-bank-l2.jsonl"],
}
STRICT = [
    "task_002", "task_003", "task_024", "task_075", "task_098", "task_101",
    "task_072", "task_073", "task_093", "task_094", "task_095", "task_097",
]
REPRODUCE_AT, UNDERSHOOT_BELOW = 18.5, 16.5      # on a two-run mean
REGRESSION_BELOW = 16                            # passes over 170 episodes
MAX_INVALID_PER_LANE = 3


def load(files: list[str]) -> tuple[dict[str, dict], list[int]]:
    """First valid attempt per task, plus the invalid-row count per file
    (one file per lane, so the per-lane rule can be applied exactly)."""
    first: dict[str, dict] = {}
    invalid: list[int] = []
    for name in files:
        path = HERE / name
        invalid.append(0)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("invalid"):
                invalid[-1] += 1
            elif row["task"] not in first:
                first[row["task"]] = row
    return first, invalid


def passes(rows: dict[str, dict], tasks=None) -> list[str]:
    wanted = set(tasks) if tasks is not None else None
    return sorted(t for t, r in rows.items()
                  if r.get("reward") == 1.0 and (wanted is None or t in wanted))


def verdict_full(on_mean: float) -> str:
    if on_mean >= REPRODUCE_AT:
        return "REPRODUCED: the full-run gain holds over two switch-on runs"
    if on_mean < UNDERSHOOT_BELOW:
        return ("NOT REPRODUCED: 21 was a one-run high; the strict-task "
                "confirmation (17/36 vs 6/36) stands, the case for flipping "
                "the default weakens")
    return ("POSITIVE, SMALLER THAN THE FIRST RUN: the full-run gain holds "
            "but is below run 1's 21")


def verdict_regression(on_nonstrict: int, expected: float) -> str:
    if on_nonstrict < REGRESSION_BELOW:
        return (f"REGRESSION SIGNAL: {on_nonstrict} non-strict passes over 170 "
                f"episodes vs {expected:.1f} expected from the switch-off rate")
    return (f"NO REGRESSION SIGNAL: {on_nonstrict} non-strict passes over 170 "
            f"episodes ({expected:.1f} expected from the switch-off rate)")


def main() -> None:
    on: dict[str, dict[str, dict]] = {}
    on_invalid: dict[str, list[int]] = {}
    for label, files in ON_RUNS.items():
        on[label], on_invalid[label] = load(files)

    off_totals, off_nonstrict, off_nonstrict_episodes = [], 0, 0
    for label, files in OFF_RUNS.items():
        rows, _ = load(files)
        passed = passes(rows)
        nonstrict = [t for t in passed if t not in STRICT]
        off_totals.append(len(passed))
        off_nonstrict += len(nonstrict)
        off_nonstrict_episodes += sum(1 for t in rows if t not in STRICT)
        print(f"switch off {label:<5}: {len(rows)} tasks, {len(passed)} pass "
              f"({len(nonstrict)} non-strict)")

    on_totals, on_strict, on_nonstrict = [], 0, 0
    for label in ON_RUNS:
        rows = on[label]
        if not rows:
            print(f"\n{label}: no rows on disk yet")
            continue
        passed = passes(rows)
        strict = [t for t in passed if t in STRICT]
        nonstrict = [t for t in passed if t not in STRICT]
        called = sum(1 for r in rows.values() if r.get("product_calc_calls"))
        on_totals.append(len(passed))
        on_strict += len(strict)
        on_nonstrict += len(nonstrict)
        print(f"\n{label}: {len(rows)} tasks scored, invalid rows per lane {on_invalid[label]}")
        print(f"  total {len(passed)} | strict {len(strict)} pass {strict}")
        print(f"  non-strict {len(nonstrict)} pass | helper called on {called} tasks")

    if len(on_totals) < 2 or any(len(on[label]) < 97 for label in ON_RUNS):
        print("\nNO READING YET: both switch-on runs need all 97 tasks scored")
        return

    off_mean = sum(off_totals) / len(off_totals)
    on_mean = sum(on_totals) / len(on_totals)
    print(f"\nfull-run totals: switch on {on_totals} (mean {on_mean:.2f}) vs "
          f"switch off {off_totals} (mean {off_mean:.2f})")
    print(f"VERDICT full gain (section 15): {verdict_full(on_mean)}")
    expected = off_nonstrict / off_nonstrict_episodes * 170
    print(f"\nnon-strict tasks: switch on {on_nonstrict} passes over 170 episodes "
          f"(strict passes: {on_strict} of 24) vs switch off {off_nonstrict} over "
          f"{off_nonstrict_episodes} ({expected:.1f} expected per 170)")
    print(f"VERDICT regression (section 15): "
          f"{verdict_regression(on_nonstrict, expected)}")
    bad_lanes = [f"{label} lane {i + 1}" for label, lanes in on_invalid.items()
                 for i, n in enumerate(lanes) if n > MAX_INVALID_PER_LANE]
    if bad_lanes:
        print(f"\nSAMPLE INCOMPLETE: more than {MAX_INVALID_PER_LANE} invalid "
              f"episodes in {bad_lanes}; every verdict above carries this caveat")

    first, second = on["switch-on run 1"], on["switch-on run 2"]
    p1, p2 = set(passes(first)), set(passes(second))
    print("\nper-task flips between the two switch-on runs:")
    print(f"  only in run 1: {sorted(p1 - p2)}")
    print(f"  only in run 2: {sorted(p2 - p1)}")
    print(f"  in both: {len(p1 & p2)}")


if __name__ == "__main__":
    main()
