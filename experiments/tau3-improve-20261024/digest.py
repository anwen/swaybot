#!/usr/bin/env python3
"""Compact human-readable digest of one transcript, for manual validation.

Usage: python digest.py <task_id> [--msgs]
Reads only; prints: census row summary, tool-call sequence, KB queries,
golden-action statuses, last messages.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).parent
MAIN = Path("/Users/askender/aix1/swaybot/experiments/tau3-improve-20261024")
TRANSCRIPTS = {"lane1": MAIN / "transcripts/full-lane1", "lane2": MAIN / "transcripts/full-lane2"}

tid = sys.argv[1]
row = None
for line in (HERE / "census-v100.jsonl").read_text().splitlines():
    d = json.loads(line)
    if d["task"] == tid:
        row = d
        break
assert row, f"{tid} not in census"
print(f"== {tid} lane={row['lane']} reward={row['reward']} label={row['label']} combo={row['combo']}")
print(f"   ending={row['ending']} msgs={row['n_msgs']} turns={row['n_agent_turns']} kbq={row['n_kb_queries']} missing_docs={row['n_missing_docs']}/{row['n_required_docs']}")
print(f"   error_kinds={row['error_kinds']}")
print(f"   unlocked={row['unlocked']}")
print(f"   given={row['given_user_tools']} user_called={row['user_called']}")
print("   actions:")
for a in row["actions"]:
    mark = {True: "OK ", False: "FAIL", None: " - "}[a["action_match"]]
    print(f"     {mark} {a['action_id']} {a['requestor'][:4]} {a['tool'][:52]} type={a['tool_type']} att={a['attempted']} err={a['attempt_error']}")
    if a["args_diff"] and (a["args_diff"].get("wrong") or a["args_diff"].get("extra") or a["args_diff"].get("missing")):
        print("        diff:", json.dumps(a["args_diff"], ensure_ascii=False)[:220])
for name, ev in row["evidence"].items():
    if name == "D":
        print("   D extra_writes:", json.dumps(ev.get("extra_writes", []), ensure_ascii=False)[:400])
    elif name == "F":
        print("   F flags:", ev)
    elif name == "E":
        print("   E:", ev)

lane = row["lane"]
tr = json.loads((TRANSCRIPTS[lane] / f"{tid}.json").read_text())
print("\n-- tool calls --")
for i, m in enumerate(tr["messages"]):
    for tc in m.get("tool_calls") or []:
        args = json.dumps(tc.get("arguments"), ensure_ascii=False)[:130]
        res = tr["messages"][i+1].get("content", "") if i+1 < len(tr["messages"]) else ""
        flag = "ERR" if res.strip().lower().startswith("error") else "ok "
        print(f"  [{i:3}] {m['role'][:4]:4} {flag} {tc['name'][:40]:40} {args}")
        if flag == "ERR":
            print(f"          -> {res[:110]}")
print("\n-- last 3 messages --")
for m in tr["messages"][-3:]:
    print(f"  {m['role']}: {(m.get('content') or '')[:300]}")
if "--msgs" in sys.argv:
    print("\n-- all message contents (truncated) --")
    for i, m in enumerate(tr["messages"]):
        c = (m.get("content") or "").replace("\n", " ")
        if m.get("tool_calls") or m["role"] == "tool":
            continue
        print(f"  [{i:3}] {m['role'][:4]} {c[:260]}")
