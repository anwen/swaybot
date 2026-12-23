#!/usr/bin/env python3
"""Judge the product-calc A/B by its pre-registered rule (offline, no calls).

Reads ``results-pcab.jsonl`` (written by ``pc_ab.py``) and applies the decision
rule recorded in PRODUCTCALC.md Phase 2, so the verdict is computed rather
than eyeballed:

  main metric  paired conversion difference over the 12 strict tasks
               = #(B passes where A fails) - #(A passes where B fails)
  win          diff >= +4 AND zero of the 5 sentinel tasks flip to fail
  ambiguous    diff in {+1, +2, +3}: do not merge, rerun the strict 12 A/B
  negative     diff <= 0: keep the switch off by default, record as-is
  never ship   more than 1 sentinel task flips to fail, whatever the diff;
               a single sentinel flip also blocks shipping (the rule text:
               win requires ZERO sentinel flips)

Helper usage is attributed, not judged: treatment episodes where the model
never called the helper are valid outcomes ("calc_not_called"), counted in
the denominator as unconverted. The report lists them because they bound the
mechanism: a helper that is never called converts nothing.

Per task and arm the first VALID attempt counts (invalid rows are excluded
the same way run_dev excludes them). A task whose arm has no valid attempt is
"missing": it is left out of the difference and listed, because a missing pair
weakens the verdict rather than helping either side — the verdict is printed
as PROVISIONAL while pairs are missing.

Usage:  python pc_ab_report.py [results-pcab.jsonl]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

STRICT = [
    "task_002", "task_003", "task_024", "task_075", "task_098", "task_101",
    "task_072", "task_073", "task_093", "task_094", "task_095", "task_097",
]
SENTINEL = ["task_001", "task_007", "task_025", "task_016", "task_050"]
GROUP = {t: "strict" for t in STRICT} | {t: "sentinel" for t in SENTINEL}
CONTROL, TREATMENT = "A", "B"

WIN_DIFF = 4  # pre-registered: diff >= +4 with zero sentinel flips


def load(path: Path) -> list[dict]:
    rows: dict[tuple[str, str, int], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.setdefault((row["task"], row["arm"], int(row.get("attempt", 1))), row)
    return list(rows.values())


def first_valid(rows: list[dict], task: str, arm: str) -> dict | None:
    attempts = sorted(
        (r for r in rows if r["task"] == task and r["arm"] == arm),
        key=lambda r: int(r.get("attempt", 1)),
    )
    return next((r for r in attempts if not r.get("invalid")), None)


def calc_total(row: dict | None) -> int:
    if row is None:
        return 0
    return sum((row.get("product_calc_calls") or {}).values())


def judge(rows: list[dict]) -> dict:
    table, missing = [], []
    for task in STRICT + SENTINEL:
        a, b = first_valid(rows, task, CONTROL), first_valid(rows, task, TREATMENT)
        reasons = sorted({
            str(r.get("invalid_reason", "invalid"))
            for r in rows if r["task"] == task and r.get("invalid")
        })
        if a is None or b is None:
            missing.append(task)
        table.append({
            "task": task,
            "group": GROUP[task],
            "control": None if a is None else a["reward"] == 1.0,
            "treatment": None if b is None else b["reward"] == 1.0,
            "calc_calls": calc_total(b),
            "calc_not_called": bool(b is not None and b.get("calc_not_called")),
            "control_s": None if a is None else round(float(a["seconds"])),
            "treatment_s": None if b is None else round(float(b["seconds"])),
            "reasons": reasons,
        })
    scored = [t for t in table if t["control"] is not None and t["treatment"] is not None]
    conversions = [t["task"] for t in scored
                   if t["group"] != "sentinel" and t["treatment"] and not t["control"]]
    losses = [t["task"] for t in scored
              if t["group"] != "sentinel" and t["control"] and not t["treatment"]]
    regressions = [t["task"] for t in scored
                   if t["group"] == "sentinel" and t["control"] and not t["treatment"]]
    not_called = [t["task"] for t in scored
                  if t["group"] != "sentinel" and t["treatment"] is False
                  and t["calc_not_called"]]
    diff = len(conversions) - len(losses)
    if len(regressions) > 1:
        verdict = "NEVER SHIP: more than 1 sentinel task flipped to fail"
    elif regressions:
        verdict = ("BLOCKED: a sentinel task flipped to fail "
                   f"({', '.join(regressions)}); shipping requires zero")
    elif diff >= WIN_DIFF:
        verdict = "WIN: switch the default on"
    elif diff >= 1:
        verdict = "AMBIGUOUS: rerun the strict 12 A/B before deciding"
    else:
        verdict = "NEGATIVE: keep the switch off by default"
    return {
        "table": table, "missing": missing, "conversions": conversions,
        "losses": losses, "regressions": regressions,
        "not_called": not_called,
        "diff": diff, "verdict": verdict, "episodes": len(rows),
        "invalid": sum(1 for r in rows if r.get("invalid")),
    }


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results-pcab.jsonl"
    if not path.exists():
        sys.exit(f"no results file at {path}; run pc_ab.py first")
    result = judge(load(path))
    print(f"episodes recorded: {result['episodes']} (invalid {result['invalid']})")
    print(f"{'task':>10} {'group':<9} {'A':>4} {'B':>4} {'calc':>5} {'nc':>3} "
          f"{'A sec':>6} {'B sec':>6}  invalid reasons")

    def cell(value):
        return "-" if value is None else ("pass" if value else "FAIL")

    for t in result["table"]:
        print(f"{t['task']:>10} {t['group']:<9} {cell(t['control']):>4} "
              f"{cell(t['treatment']):>4} {t['calc_calls']:>5} "
              f"{'Y' if t['calc_not_called'] else '-':>3} "
              f"{t['control_s'] if t['control_s'] is not None else '-':>6} "
              f"{t['treatment_s'] if t['treatment_s'] is not None else '-':>6}  "
              f"{','.join(t['reasons'])}")
    print(f"\nconversions (A fail -> B pass): {result['conversions']}")
    print(f"losses      (A pass -> B fail): {result['losses']}")
    print(f"sentinel regressions          : {result['regressions']}")
    print(f"strict tasks where B never called the helper: {result['not_called']}")
    print(f"paired conversion difference  : {result['diff']:+d}")
    print(f"missing pairs (no valid arm)  : {result['missing']}")
    scored = len(result["table"]) - len(result["missing"])
    if result["missing"]:
        # A missing pair could move the difference either way: never present a
        # provisional number as the pre-registered verdict.
        print(f"\nPROVISIONAL only ({scored}/{len(result['table'])} pairs scored): "
              f"{result['verdict']}")
        print("NOTE: missing pairs are excluded from the difference; resolve "
              "them before acting.")
        return
    print(f"\nVERDICT: {result['verdict']}")


if __name__ == "__main__":
    main()
