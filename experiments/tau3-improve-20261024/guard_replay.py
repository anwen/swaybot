#!/usr/bin/env python3
"""Offline replay: apply the tau3 call guard to the official 97-task run.

Pure offline (no LLM calls, nothing written outside this directory). Walks
each transcript in session order, feeds the guard exactly what the production
adapter would observe (non-error results of AGENT tool calls + USER text
messages; user-side tool calls never pass through the agent), and evaluates
each AGENT tool call against every switch IN ISOLATION (one SessionGuard per
switch, so blocks attribute cleanly; each pass rebuilds the same observation
state).

For every interception it also checks "would the fix have been executable":
- ids: are the golden action's own *_id values already in the guard's seen
  set at block time (i.e. the error message could name the right candidate)?
- names: is the golden action's tool name among the known names the error
  would list?
- give: does the stripped give still match a golden give action, and do the
  prefilled arguments equal any golden user-call arguments (if yes, stripping
  is potentially harmful)?

Outputs (next to this script):
  guard-replay.jsonl   one line per task
  stdout summary       the phase-1 numbers

Usage:
  python guard_replay.py            # replay all 97 tasks
  python guard_replay.py task_040   # dump one task's detail
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# official transcripts live only in the main worktree (untracked; read-only)
MAIN = Path(os.environ.get("SWAYBOT_TAU3_DIR") or HERE)
TRANSCRIPTS = {
    "lane1": MAIN / "transcripts" / "full-lane1",
    "lane2": MAIN / "transcripts" / "full-lane2",
}

os.environ["TAU2_DATA_DIR"] = os.path.expanduser(
    "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
)
sys.path.insert(0, str(HERE.parents[1]))  # worktree repo root

from benchmarks.tau3bench.call_guard import (  # noqa: E402
    WRAPPER_NAME_KEYS,
    SessionGuard,
    walk_id_values,
)


def norm(v):
    """Normalize a value for comparison (same semantics as census.py)."""
    if isinstance(v, (bool, int, float)) or v is None:
        return v
    s = str(v).strip()
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except ValueError:
        return s.lower()


def build_events(messages: list[dict]) -> list[tuple]:
    """Session-order events, in the adapter's view of the conversation.

    ("agent_call", name, args, result_text, is_error)  -- agent tool calls
    ("tool_result", text, is_error)                    -- surplus results
    ("user_text", text)                                -- plain user messages
    """
    events: list[tuple] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        tcs = m.get("tool_calls") or []
        if tcs and m["role"] == "assistant":
            results = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                results.append(messages[j].get("content") or "")
                j += 1
            for k, tc in enumerate(tcs):
                res = results[k] if k < len(results) else ""
                events.append((
                    "agent_call", tc.get("name", ""),
                    tc.get("arguments") or {}, res,
                    res.lstrip().lower().startswith("error"),
                ))
            for r in results[len(tcs):]:
                events.append(("tool_result", r, r.lstrip().lower().startswith("error")))
            i = j
            continue
        if tcs and m["role"] == "user":
            # user-side tool calls + their results: never seen by the agent
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                j += 1
            i = j
            continue
        if m["role"] == "user":
            events.append(("user_text", m.get("content") or ""))
        i += 1
    return events


def effective_tool(name: str, args: dict) -> str:
    """Inner tool name for wrapper calls, else the call name itself."""
    key = WRAPPER_NAME_KEYS.get(name)
    if key and name in ("call_discoverable_agent_tool", "call_discoverable_user_tool"):
        return str(args.get(key) or "?")
    return name


def golden_actions(tdef) -> list[dict]:
    actions = getattr(tdef, "evaluation_criteria", None)
    out = []
    for a in getattr(actions, "actions", None) or []:
        out.append(json.loads(a.model_dump_json()))
    return out


def golden_ids_for(actions: list[dict], tool: str) -> list[str]:
    """All *_id values in golden actions whose effective tool matches *tool*."""
    values: list[str] = []
    for a in actions:
        exp = a.get("arguments") or {}
        if effective_tool(a.get("name", ""), exp) != tool:
            continue
        values.extend(v for _, v in walk_id_values(exp))
    return sorted(set(values))


def golden_targets(actions: list[dict]) -> list[str]:
    """Discoverable tool names named by golden actions (unlock/call/give)."""
    out = set()
    for a in actions:
        exp = a.get("arguments") or {}
        for key in ("agent_tool_name", "discoverable_tool_name"):
            if exp.get(key):
                out.add(str(exp[key]).strip())
        if a.get("name") in WRAPPER_NAME_KEYS and not exp:
            out.add(str(exp))
    return sorted(out)


def env_match(golden_args: dict, call_args: dict, compare_args) -> bool:
    """tau2 compare_with_tool_call semantics (census-verified)."""
    if compare_args is not None:
        keys = list(compare_args)
        if not keys:
            return True
        return all(
            k in call_args and norm(call_args[k]) == norm(golden_args.get(k))
            for k in keys
        )
    keys = list(call_args.keys())
    if not keys:
        return True
    ok = all(norm(call_args[k]) == norm(golden_args[k]) for k in call_args if k in golden_args)
    return ok and set(call_args) <= set(golden_args)


def replay_task(transcript: dict, actions: list[dict]) -> dict:
    events = build_events(transcript.get("messages") or [])
    row: dict = {"ids": {"blocks": 0, "values": []},
                 "names": {"blocks": 0, "values": []},
                 "give": {"strips": 0, "calls": []}}

    for switch in ("ids", "names"):
        guard = SessionGuard({switch})
        for ev in events:
            if ev[0] == "agent_call":
                _, name, args, res, err = ev
                block = guard.check_call(name, args)
                if block is not None:
                    slot = row[switch]
                    slot["blocks"] += 1
                    value = block.value
                    detail = {"tool": name, "value": value, "candidates": list(block.candidates)}
                    if switch == "ids":
                        detail["key"] = block.key
                        gids = golden_ids_for(actions, effective_tool(name, args))
                        detail["golden_ids_for_tool"] = gids
                        detail["golden_id_seen_at_block"] = (
                            [g for g in gids if guard.has_seen(g)] if gids else None
                        )
                    else:
                        gt = golden_targets(actions)
                        detail["golden_targets"] = gt
                        detail["golden_target_in_known"] = (
                            value in guard.known_tool_names() if gt else None
                        )
                    slot["values"].append(detail)
                guard.observe(res, is_error=err)
            elif ev[0] == "tool_result":
                guard.observe(ev[1], is_error=ev[2])
            else:
                guard.observe(ev[1])
    # any-switch union for the touched-task count (blocks only)
    row["any_block"] = bool(row["ids"]["blocks"] or row["names"]["blocks"])

    # give pass: strip + golden comparisons
    guard = SessionGuard({"give"})
    golden_gives = [a for a in actions if a.get("name") == "give_discoverable_user_tool"
                    and (a.get("requestor") or "assistant") == "assistant"]
    golden_user_calls = [a for a in actions
                         if a.get("name") == "call_discoverable_user_tool"
                         and a.get("requestor") == "user"]
    for ev in events:
        if ev[0] == "agent_call":
            _, name, args, res, err = ev
            if name == "give_discoverable_user_tool" and isinstance(args, dict):
                pre = args.get("arguments")
                has_args = "arguments" in args and str(pre or "").strip() not in ("", "{}")
                stripped, changed = guard.strip_give_arguments(name, args)
                if changed:
                    row["give"]["strips"] += 1
                    matches_user_call = None
                    if has_args:
                        matches_user_call = any(
                            norm(pre) == norm((a.get("arguments") or {}).get("arguments"))
                            for a in golden_user_calls
                        )
                    bare_match = any(
                        env_match(a.get("arguments") or {}, stripped, a.get("compare_args"))
                        for a in golden_gives
                    ) if golden_gives else None
                    row["give"]["calls"].append({
                        "tool": stripped.get("discoverable_tool_name", "?"),
                        "arguments": str(pre),
                        "had_nonempty_arguments": has_args,
                        "matches_golden_user_call": matches_user_call,
                        "n_golden_user_calls": len(golden_user_calls),
                        "bare_give_would_match_golden": bare_match,
                        "n_golden_gives": len(golden_gives),
                    })
            guard.observe(res, is_error=err)
        elif ev[0] == "tool_result":
            guard.observe(ev[1], is_error=ev[2])
        else:
            guard.observe(ev[1])
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="dump one task's replay detail")
    args = ap.parse_args()

    from tau2.run import get_tasks

    tdefs = {t.id: t for t in get_tasks("banking_knowledge")}

    rows = []
    for lane, tdir in TRANSCRIPTS.items():
        for f in sorted(tdir.glob("task_*.json")):
            d = json.loads(f.read_text())
            tid = d["task"]
            row = replay_task(d, golden_actions(tdefs[tid]))
            out = {
                "task": tid,
                "lane": lane,
                "reward": d.get("reward"),
                "passed": d.get("reward", 0) >= 1.0,
                **row,
            }
            if args.task and args.task != tid:
                continue
            rows.append(out)

    out_path = HERE / "guard-replay.jsonl"
    if not args.task:
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out_path} ({len(rows)} rows)")
    print(json.dumps(rows, ensure_ascii=False, indent=1) if args.task else summary(rows))


def summary(rows: list[dict]) -> str:
    lines = []

    def agg(switch, key):
        return sum(r[switch][key] for r in rows)

    lines.append("=== per-switch interception totals (97 tasks) ===")
    for switch in ("ids", "names", "give"):
        key = "blocks" if switch != "give" else "strips"
        n = agg(switch, key)
        tasks = sum(1 for r in rows if r[switch][key])
        lines.append(f"{switch}: {n} {'blocks' if switch != 'give' else 'strips'} in {tasks} tasks")

    for switch in ("ids", "names"):
        passed_hit = [r["task"] for r in rows if r["passed"] and r[switch]["blocks"]]
        fail_hit = [r["task"] for r in rows if not r["passed"] and r[switch]["blocks"]]
        lines.append(f"{switch}: passing tasks touched = {len(passed_hit)} {passed_hit}")
        lines.append(f"{switch}: failing tasks touched = {len(fail_hit)}")
        lines.append("  " + " ".join(sorted(fail_hit)))
    give_passed = [r["task"] for r in rows if r["passed"] and r["give"]["strips"]]
    lines.append(f"give: passing tasks touched = {len(give_passed)} {give_passed}")

    any_hit_fail = sorted(r["task"] for r in rows if not r["passed"] and r["any_block"])
    lines.append(f"ids+names union: failing tasks with >=1 block = {len(any_hit_fail)}")
    lines.append("  " + " ".join(any_hit_fail))

    lines.append("=== ids fix-executability (per block) ===")
    for r in rows:
        for v in r["ids"]["values"]:
            g_seen = v["golden_id_seen_at_block"]
            lines.append(
                f"{r['task']} {'PASS' if r['passed'] else 'fail'} {v['tool'][:34]} "
                f"{v['key']}={v['value'][:36]} golden_ids={v['golden_ids_for_tool']} "
                f"golden_seen={g_seen}"
            )
    lines.append("=== names fix-executability (per block) ===")
    for r in rows:
        for v in r["names"]["values"]:
            lines.append(
                f"{r['task']} {'PASS' if r['passed'] else 'fail'} {v['tool'][:30]} "
                f"target={v['value'][:40]} golden_targets={v['golden_targets']} "
                f"golden_in_known={v['golden_target_in_known']}"
            )
    lines.append("=== give strips vs golden (per strip) ===")
    for r in rows:
        for c in r["give"]["calls"]:
            lines.append(
                f"{r['task']} {'PASS' if r['passed'] else 'fail'} {c['tool'][:36]} "
                f"args={c['arguments'][:60]} match_golden_user_call="
                f"{c['matches_golden_user_call']} (n_golden_user_calls="
                f"{c['n_golden_user_calls']}) bare_match_golden_give="
                f"{c['bare_give_would_match_golden']} (n_golden_gives={c['n_golden_gives']})"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
