#!/usr/bin/env python3
"""Copy the per-call product-calc helper log out of run transcripts (offline).

Each episode transcript (gitignored, ``transcripts/<label>/<task>.json``)
carries ``product_calc_log``: every helper call the brain made, with its
arguments and the helper's full result. This script writes those calls to
committed JSONL so that the ledger's statements about what the helper
recommended -- "the winner matched golden", "097 returned 220.84 three
times" -- can be re-derived from committed files alone.

One row per call: ``task``, the episode's ``reward``, ``step``, ``tool``,
``args``, and a ``result`` summary holding the decision fields (``winner``
reduced to its name, ``eligible_winners``, ``tau2_params``, the amounts)
plus the ranked names and ``kb_missing``. A rejected call keeps its error.
The full result text stays in the transcript. The 097 file also carries
``run`` (r1 / r2 / r3).

Written next to this script:
  results-pc-bank-helper.jsonl       from pc-bank-l1, pc-bank-l2  (switch-on full run 1)
  results-pc2-bank-helper.jsonl      from pc2-bank-l1, pc2-bank-l2 (switch-on full run 2)
  results-pc-strict-on-helper.jsonl  from pc-strict-on            (strict-task rerun)
  results-pc097v2-helper.jsonl       from pc097v2-r1, r2, r3      (after the rounding fix)

Usage:  python pc_helper_log.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRANSCRIPTS = HERE / "transcripts"

# output file -> (transcript subdirectories, whether to add a ``run`` column)
SPECS = [
    ("results-pc-bank-helper.jsonl", ["pc-bank-l1", "pc-bank-l2"], False),
    ("results-pc2-bank-helper.jsonl", ["pc2-bank-l1", "pc2-bank-l2"], False),
    ("results-pc-strict-on-helper.jsonl", ["pc-strict-on"], False),
    ("results-pc097v2-helper.jsonl", ["pc097v2-r1", "pc097v2-r2", "pc097v2-r3"], True),
]


def name_of(entry) -> str | None:
    """A ranking row reduced to the product's name."""
    if isinstance(entry, dict):
        for key in ("card_type", "account_type"):
            if key in entry:
                return entry[key]
        return None
    return entry


def summarize(result) -> dict:
    """The decision fields of one helper result, by kind."""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            return {"error": result[:200]}
    if not isinstance(result, dict):
        return {"error": str(result)[:200]}
    kind = result.get("kind")
    if "error" in result or kind is None:
        return {"error": result.get("error") or "no kind in result"}
    out: dict = {"kind": kind, "kb_missing": result.get("kb_missing") or []}
    if "winner" in result:
        out["winner"] = name_of(result["winner"])
    if kind in ("credit_card", "business_credit_card"):
        out["ranking"] = [name_of(r) for r in result.get("ranking") or []]
    elif kind == "referral":
        out["scope"] = result.get("scope")
        out["objective"] = result.get("objective")
        out["eligible_winners"] = result.get("eligible_winners")
        out["ranking"] = [{"account_type": name_of(r), "objective_bonus": r.get("objective_bonus"),
                           "eligible": r.get("eligible")}
                          for r in result.get("ranking") or [] if isinstance(r, dict)]
        out["tau2_params"] = result.get("tau2_params")
    elif kind == "checking_foreign_atm":
        out["zero_fee_accounts"] = result.get("zero_fee_accounts")
    elif kind == "fee_refund":
        out["total_refund_str"] = result.get("total_refund_str")
        out["tau2_params"] = result.get("tau2_params")
    elif kind == "apy_shortfall":
        out["expected_apy"] = result.get("expected_apy")
        out["relationship_bonus_apy"] = result.get("relationship_bonus_apy")
        out["expected_interest"] = result.get("expected_interest")
        out["amount_difference_str"] = result.get("amount_difference_str")
        out["tau2_params"] = result.get("tau2_params")
    return out


def rows_for(subdir: Path, run: str | None) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(subdir.glob("*.json")):
        data = json.loads(path.read_text())
        for call in data.get("product_calc_log") or []:
            row = {"task": data.get("task") or path.stem,
                   "reward": data.get("reward"),
                   "step": call.get("step"),
                   "tool": call.get("tool"),
                   "args": call.get("args")}
            if run is not None:
                row = {"run": run, **row}
            row["result"] = summarize(call.get("result"))
            rows.append(row)
    return rows


def main() -> None:
    for out_name, subdirs, with_run in SPECS:
        rows: list[dict] = []
        for sub in subdirs:
            rows += rows_for(TRANSCRIPTS / sub, sub.rsplit("-", 1)[-1] if with_run else None)
        target = HERE / out_name
        target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{out_name}: {len(rows)} calls over {len({r['task'] for r in rows})} tasks")


if __name__ == "__main__":
    main()
