#!/usr/bin/env python3
"""Attribute each product-calc A/B episode: did the product/amount-bearing action land?

Reads ``results-pcab.jsonl`` (committed) and the episode transcripts under
``transcripts/pcab/`` (not committed) and writes ``results-pcab-attrib.jsonl``
(committed), one row per attempt. For every golden action of the episode the
row records whether the agent issued a matching call, so the A/B's auxiliary
metric — "the product or the amount itself was written correctly, even when
the task still fails elsewhere" — is the match flag of the golden WRITE
actions, separated from the procedure around it.

Three failure kinds fall out of that for a treatment episode:
  calc_not_called        the model never used the helper
  write_matched          the helper was used and the product/amount action is
                         right; the task fails on other obstacles
  write not matched      used, but the product/amount action is wrong or was
                         never issued (what was issued instead is in
                         ``submitted``)

Offline, no model calls. The transcripts of the A/B itself carry no
``product_calc_log`` (that field was added after the run started), so the
helper's own answer is not available here — only whether it was called.

Usage:  python pc_ab_attrib.py            # writes results-pcab-attrib.jsonl
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results-pcab.jsonl"
TRANSCRIPTS = HERE / "transcripts" / "pcab"
OUT = HERE / "results-pcab-attrib.jsonl"


def load_attempts() -> dict[tuple[str, str, int], dict]:
    rows: dict[tuple[str, str, int], dict] = {}
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.setdefault((row["task"], row["arm"], int(row.get("attempt", 1))), row)
    return rows


# argument keys that carry the product choice or the computed amount
DECISION_KEYS = ("card_type", "account_type", "account_class", "credit_type", "amount")


def is_decision(action: dict) -> bool:
    """True for the golden action that carries the product choice or the amount.

    The key may sit inside a nested JSON string (``call_discoverable_agent_tool``
    passes its real arguments as text), so allow an escaped closing quote.
    """
    args = json.dumps(action.get("arguments") or {}, ensure_ascii=False)
    return any(re.search(rf'\\?"{key}\\?":', args) for key in DECISION_KEYS)


def attribute(row: dict) -> dict | None:
    path = TRANSCRIPTS / f"{row['task']}-{row['arm']}.json"
    if not path.exists():
        return None
    dump = json.loads(path.read_text(encoding="utf-8"))
    info = dump.get("reward_info") or {}
    golden = [
        {"name": c["action"]["name"], "type": c.get("tool_type"),
         "decision": is_decision(c["action"]),
         "match": bool(c.get("action_match"))}
        for c in info.get("action_checks", [])
    ]
    write_names = {g["name"] for g in golden if g["type"] == "write"}
    submitted = [
        {"name": tc.get("name"), "args": tc.get("arguments")}
        for m in dump.get("messages", []) if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or []) if tc.get("name") in write_names
    ]
    writes = [g["match"] for g in golden if g["type"] == "write"]
    decisions = [g["match"] for g in golden if g["decision"]]
    out = {
        "task": row["task"], "arm": row["arm"], "attempt": int(row.get("attempt", 1)),
        "reward": row["reward"], "invalid": bool(row.get("invalid")),
        "seconds": row.get("seconds"),
        "product_calc_calls": row.get("product_calc_calls") or {},
        "calc_not_called": bool(row.get("calc_not_called")),
        "reward_basis": info.get("reward_basis"),
        "db_match": (info.get("db_check") or {}).get("db_match"),
        "golden": golden,
        "write_matched": [sum(writes), len(writes)],
        # the auxiliary metric: the product/amount action itself is right
        "decision_matched": [sum(decisions), len(decisions)],
        "submitted": submitted[:12],
    }
    log = dump.get("product_calc_log")
    if log is not None:  # transcripts of runs started after the log was added
        out["helper_log"] = [
            {"tool": e.get("tool"), "step": e.get("step"),
             "args": e.get("args"),
             "result_head": (e.get("result") or "")[:400]}
            for e in log
        ]
    return out


def main() -> None:
    attempts = load_attempts()
    out, missing = [], []
    for key in sorted(attempts):
        attributed = attribute(attempts[key])
        if attributed is None:
            missing.append(key)
        else:
            out.append(attributed)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                   encoding="utf-8")
    print(f"wrote {len(out)} rows to {OUT.name}"
          + (f"; no transcript for {missing}" if missing else ""))
    print(f"{'task':>10} {'arm':>3} {'rew':>4} {'calc':>5} {'dec':>5}  golden (* = carries the product/amount) / submitted")
    for r in out:
        if r["invalid"]:
            continue
        calc = sum(r["product_calc_calls"].values())
        mark = "nc" if r["calc_not_called"] else ("  " if calc else "- ")
        gold = " ".join(
            ("*" if g["decision"] else "") + ("+" if g["match"] else "-") + g["name"]
            for g in r["golden"]
        )
        sub = "; ".join(json.dumps(s["args"], ensure_ascii=False)[:110] for s in r["submitted"])
        print(f"{r['task']:>10} {r['arm']:>3} {r['reward']:>4.1f} {calc:>3}{mark} "
              f"{r['decision_matched'][0]:>2}/{r['decision_matched'][1]:<2} {gold}"
              + (f"  => {sub}" if sub else ""))


if __name__ == "__main__":
    main()
