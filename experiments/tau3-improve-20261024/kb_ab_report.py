#!/usr/bin/env python3
"""Judge the KB-preservation A/B by its pre-registered rule (offline, no calls).

Reads ``results-kbab.jsonl`` (written by ``kb_ab.py``) and applies the decision
rule recorded in KB-PRESERVE.md section 8, so the verdict is computed rather
than eyeballed:

  main metric  paired conversion difference over the 15 failing tasks
               = #(B passes where A fails) - #(A passes where B fails)
  win          diff >= +3 AND zero of the 5 regression tasks flip to fail
  ambiguous    diff in {+1, +2}: do not merge, rerun the tight 10 A/B
  negative     diff <= 0: keep the switch off by default, record as-is
  never ship   more than 1 regression task flips to fail, whatever the diff

Per task and arm the first VALID attempt counts (invalid rows are excluded the
same way run_dev excludes them). A task whose arm has no valid attempt is
"missing": it is left out of the difference and listed, because a missing pair
weakens the verdict rather than helping either side.

Usage:  python kb_ab_report.py [results-kbab.jsonl]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

TIGHT = ["task_029", "task_039", "task_043", "task_047", "task_074",
         "task_083", "task_084", "task_085", "task_087", "task_091"]
LOOSE = ["task_081", "task_069", "task_086", "task_082", "task_049"]
REGRESSION = ["task_001", "task_032", "task_076", "task_007", "task_050"]
FAILING = TIGHT + LOOSE
GROUP = {t: "tight" for t in TIGHT} | {t: "loose" for t in LOOSE} | {
    t: "regression" for t in REGRESSION
}
CONTROL, TREATMENT = "A", "B"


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


def judge(rows: list[dict]) -> dict:
    table, missing = [], []
    for task in FAILING + REGRESSION:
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
            "persist": 0 if b is None else int(b.get("kb_preserve_counts", {}).get("persist", 0)),
            "control_s": None if a is None else round(float(a["seconds"])),
            "treatment_s": None if b is None else round(float(b["seconds"])),
            "reasons": reasons,
        })
    scored = [t for t in table if t["control"] is not None and t["treatment"] is not None]
    conversions = [t["task"] for t in scored
                   if t["group"] != "regression" and t["treatment"] and not t["control"]]
    losses = [t["task"] for t in scored
              if t["group"] != "regression" and t["control"] and not t["treatment"]]
    regressions = [t["task"] for t in scored
                   if t["group"] == "regression" and t["control"] and not t["treatment"]]
    diff = len(conversions) - len(losses)
    if len(regressions) > 1:
        verdict = "NEVER SHIP: more than 1 regression task flipped to fail"
    elif diff >= 3:
        verdict = "WIN: switch the default on" if not regressions else (
            "AMBIGUOUS: diff >= +3 but a regression task flipped to fail"
        )
    elif diff >= 1:
        verdict = "AMBIGUOUS: rerun the tight 10 A/B before deciding"
    else:
        verdict = "NEGATIVE: keep the switch off by default"
    return {
        "table": table, "missing": missing, "conversions": conversions,
        "losses": losses, "regressions": regressions, "diff": diff,
        "verdict": verdict, "episodes": len(rows),
        "invalid": sum(1 for r in rows if r.get("invalid")),
    }


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results-kbab.jsonl"
    result = judge(load(path))
    print(f"episodes recorded: {result['episodes']} (invalid {result['invalid']})")
    print(f"{'task':>10} {'group':<10} {'A':>4} {'B':>4} {'persist':>7} {'A sec':>6} {'B sec':>6}  invalid reasons")

    def cell(value):
        return "-" if value is None else ("pass" if value else "FAIL")

    for t in result["table"]:
        print(f"{t['task']:>10} {t['group']:<10} {cell(t['control']):>4} {cell(t['treatment']):>4} "
              f"{t['persist']:>7} {t['control_s'] if t['control_s'] is not None else '-':>6} "
              f"{t['treatment_s'] if t['treatment_s'] is not None else '-':>6}  {','.join(t['reasons'])}")
    print(f"\nconversions (A fail -> B pass): {result['conversions']}")
    print(f"losses      (A pass -> B fail): {result['losses']}")
    print(f"regressions on passing tasks : {result['regressions']}")
    print(f"paired conversion difference  : {result['diff']:+d}")
    print(f"missing pairs (no valid arm)  : {result['missing']}")
    scored = len(result["table"]) - len(result["missing"])
    if result["missing"]:
        # A missing pair could move the difference either way: never present a
        # provisional number as the pre-registered verdict.
        print(f"\nPROVISIONAL only ({scored}/{len(result['table'])} pairs scored): {result['verdict']}")
        print("NOTE: missing pairs are excluded from the difference; resolve them before acting.")
        return
    print(f"\nVERDICT: {result['verdict']}")
    not_fired = [t["task"] for t in result["table"] if t["persist"] == 0 and t["treatment"] is not None]
    if not_fired:
        print(f"NOTE: treatment arm valid but persist never fired on {not_fired} "
              "(the switch was a no-op there: the pair measures run-to-run noise only).")


if __name__ == "__main__":
    main()
