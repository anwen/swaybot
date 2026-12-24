#!/usr/bin/env python3
"""Judge the product-calc full-run confirmation by its pre-registered rule.

Reads the switch-on run (``results-pc-bank-l1/l2.jsonl``) and the switch-off
run on the same stack (``results-cur-bank-l1/l2.jsonl``) and applies the
rule recorded in PRODUCTCALC.md section 12, so the verdict is computed:

  primary   passes among the 12 strict tasks, switch on
              >= 5 AND total >= the off run's total   CONFIRMED
              <= 3 (no more than the off run managed)  NOT REPRODUCED
              exactly 4, or >= 5 with a lower total    UNDETERMINED
                                                        (rerun the strict 12)
  missing   tasks without a valid attempt are left out and the verdict is
            printed as PROVISIONAL only

The rest is descriptive, as pre-registered: which of the off run's passers
survived (most of them pass only occasionally, so a drop is not by itself a
regression), how the helper was used on the other 85 tasks, and the per-task
flips against the off run.

Offline, no model calls.
Usage:  python pc_confirm_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ON_FILES = ["results-pc-bank-l1.jsonl", "results-pc-bank-l2.jsonl"]
OFF_FILES = ["results-cur-bank-l1.jsonl", "results-cur-bank-l2.jsonl"]
# the strict-task rerun (its pooling rule was committed, a304df8, before the
# first full run had finished)
RERUN_ON, RERUN_OFF = "results-pc-strict-on.jsonl", "results-pc-strict-off.jsonl"
POOL_CONFIRM, POOL_REPRODUCE_FAIL = 10, 7  # passes over 24 switch-on episodes
STRICT = [
    "task_002", "task_003", "task_024", "task_075", "task_098", "task_101",
    "task_072", "task_073", "task_093", "task_094", "task_095", "task_097",
]
CONFIRM_STRICT, REPRODUCE_FAIL_STRICT = 5, 3


def load(files: list[str]) -> tuple[dict[str, dict], int]:
    """First valid attempt per task, plus the number of invalid rows."""
    first: dict[str, dict] = {}
    invalid = 0
    for name in files:
        path = HERE / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("invalid"):
                invalid += 1
            elif row["task"] not in first:
                first[row["task"]] = row
    return first, invalid


def verdict_of(strict_on: int, total_on: int, total_off: int) -> str:
    if strict_on >= CONFIRM_STRICT and total_on >= total_off:
        return "CONFIRMED: the A/B's gain holds on the full run"
    if strict_on <= REPRODUCE_FAIL_STRICT:
        return "NOT REPRODUCED: no more strict tasks pass than with the switch off"
    if strict_on >= CONFIRM_STRICT:
        return (f"UNDETERMINED: {strict_on} strict tasks pass but the total is lower "
                f"({total_on} vs {total_off}); add a second off run before reading it")
    return (f"UNDETERMINED: exactly {strict_on} strict tasks pass; "
            "rerun the strict 12 with the switch on before deciding")


def main() -> None:
    on, on_invalid = load(ON_FILES)
    off, off_invalid = load(OFF_FILES)
    passes = lambda rows, tasks: sorted(t for t in tasks if rows.get(t, {}).get("reward") == 1.0)  # noqa: E731
    called = lambda row: sum((row.get("product_calc_calls") or {}).values())  # noqa: E731

    on_pass, off_pass = passes(on, on), passes(off, off)
    strict_on, strict_off = passes(on, STRICT), passes(off, STRICT)
    print(f"switch on : {len(on)} tasks scored, {len(on_pass)} pass, invalid rows {on_invalid}")
    print(f"switch off: {len(off)} tasks scored, {len(off_pass)} pass, invalid rows {off_invalid}")
    print(f"\nstrict 12, switch on : {len(strict_on)} pass  {strict_on}")
    print(f"strict 12, switch off: {len(strict_off)} pass  {strict_off}")
    print("strict 12, A/B treatment arm: 6 pass (PRODUCTCALC.md section 11)")

    both = sorted(set(on) & set(off))
    gained = [t for t in both if t in on_pass and t not in off_pass]
    lost = [t for t in both if t in off_pass and t not in on_pass]
    kept = [t for t in off_pass if t in on_pass]
    non_strict_passers = [t for t in off_pass if t not in STRICT]
    print(f"\nagainst the off run on {len(both)} common tasks:")
    print(f"  gained (off fail -> on pass): {gained}")
    print(f"  lost   (off pass -> on fail): {lost}")
    print(f"  off run's passers kept: {len(kept)}/{len(off_pass)} "
          f"(non-strict {sum(1 for t in kept if t not in STRICT)}/{len(non_strict_passers)}; "
          "about 6.3 of 12 expected even with no regression)")

    others = [t for t in both if t not in STRICT]
    users = [t for t in others if called(on[t])]
    print(f"\nhelper use on the {len(others)} non-strict tasks: {len(users)} called it")
    by_tool: dict[str, int] = {}
    for t in others:
        for tool, n in (on[t].get("product_calc_calls") or {}).items():
            by_tool[tool] = by_tool.get(tool, 0) + n
    print(f"  calls by tool: {by_tool}")
    print(f"  pass rate: callers {sum(1 for t in users if t in on_pass)}/{len(users)}, "
          f"non-callers {sum(1 for t in others if t not in users and t in on_pass)}/"
          f"{len(others) - len(users)}")

    missing = sorted(set(STRICT) - set(on))
    if missing:
        # the primary readout counts strict tasks: with some of them not run
        # yet, any verdict would be an artefact of the run order
        print(f"\nNO READING YET: {len(missing)} of the 12 strict tasks are not scored: {missing}")
        return
    if len(on) < 97:
        print(f"\nPROVISIONAL only: {len(on)}/97 tasks scored (all strict tasks in)")
        print(f"  provisional reading: {verdict_of(len(strict_on), len(on_pass), len(off_pass))}")
        return
    print(f"\nVERDICT on the first full run (pre-registered, PRODUCTCALC.md section 12): "
          f"{verdict_of(len(strict_on), len(on_pass), len(off_pass))}")

    if not (HERE / RERUN_ON).exists():
        return
    rerun_on, _ = load([RERUN_ON])
    if not all(t in rerun_on for t in STRICT):
        return
    rerun_pass = passes(rerun_on, STRICT)
    pooled = len(strict_on) + len(rerun_pass)
    print(f"\nstrict-task rerun, switch on: {len(rerun_pass)} pass  {rerun_pass}")
    print(f"pooled over both switch-on samples ({2 * len(STRICT)} episodes): {pooled} passes")
    if pooled >= POOL_CONFIRM:
        pooled_verdict = "CONFIRMED"
    elif pooled <= POOL_REPRODUCE_FAIL:
        pooled_verdict = "NOT REPRODUCED"
    else:
        pooled_verdict = "DIRECTIONALLY POSITIVE, NOT CONFIRMED (default stays off; the user decides)"
    print(f"VERDICT by the pooling rule (PRODUCTCALC.md section 12, written before the "
          f"first run finished): {pooled_verdict}")

    if (HERE / RERUN_OFF).exists():
        off2, _ = load([RERUN_OFF])
        if all(t in off2 for t in STRICT):
            off2_pass = set(passes(off2, STRICT))
            print(f"same-day control, switch off: {len(off2_pass)} pass  {sorted(off2_pass)}")
            print(f"  conversions (off fail -> on pass): {sorted(set(rerun_pass) - off2_pass)}")
            print(f"  losses     (off pass -> on fail): {sorted(off2_pass - set(rerun_pass))}")


if __name__ == "__main__":
    main()
