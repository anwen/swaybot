#!/usr/bin/env python3
"""Offline failure census for banking_knowledge official run (v7 stack, 100 steps).

Pure offline: no LLM API calls, no experiments. Reads the official full-run
transcripts (untracked, live in the MAIN worktree) + task definitions from the
local tau2 data snapshot, and mechanically extracts per-task failure evidence.

Outputs (next to this script):
  census-v100.jsonl   one line per task (all 97; classification only for failures)
  stdout summary      class counts + task-id lists + stability cross-check

Usage:
  python census.py            # write census-v100.jsonl + print summary
  python census.py --task task_039 --full   # dump full evidence for one task
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# official transcripts + results live only in the main worktree (untracked);
# this census only READS them.
MAIN = Path("/Users/askender/aix1/swaybot/experiments/tau3-improve-20261024")
TRANSCRIPTS = {
    "lane1": MAIN / "transcripts" / "full-lane1",
    "lane2": MAIN / "transcripts" / "full-lane2",
}
RESULTS = {
    "lane1": MAIN / "results-full-lane1.jsonl",
    "lane2": MAIN / "results-full-lane2.jsonl",
}
# other runs of the same 97 tasks (or subsets) for stability cross-check
OTHER_RUNS = {
    "v7f-lane1": MAIN / "results-full-lane1-v7f.jsonl.bak",
    "v7f-lane2": MAIN / "results-full-lane2-v7f.jsonl.bak",
    "v9-lane1": HERE / "results-v9-lane1.jsonl",
    "v9-lane2": HERE / "results-v9-lane2.jsonl",
    "v9-rest1": HERE / "results-v9-rest1.jsonl",
    "v9-rest2": HERE / "results-v9-rest2.jsonl",
    "think1": HERE / "results-think1.jsonl",
    "think2": HERE / "results-think2.jsonl",
}

os.environ["TAU2_DATA_DIR"] = os.path.expanduser(
    "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
)
sys.path.insert(0, str(HERE.parents[1]))  # worktree repo root

DOC_ID_RE = re.compile(r"ID:\s*(doc_\S+)")
# error signatures seen in tool results
ERROR_SIGS = [
    ("user_tool_not_given", re.compile(r"Tool '(.+?)' has not been given to you by the agent")),
    ("agent_tool_not_unlocked", re.compile(r"Tool '(.+?)' has not been unlocked")),
    ("unknown_discoverable_tool", re.compile(r"Unknown discoverable tool '(.+?)'")),
    ("unknown_agent_tool", re.compile(r"Unknown agent tool '(.+?)'")),
    ("invalid_arguments", re.compile(r"Error: Invalid arguments")),
    ("domain_rule", re.compile(r"Error: ")),  # domain-level refusal (balance, eligibility, ...)
]
WRITE_PREFIXES = (
    "open_", "close_", "apply_", "submit_", "file_", "freeze_", "unfreeze_",
    "change_", "send_", "redeem_", "renew_", "waive_", "unblock_", "block_",
    "activate_", "deactivate_", "cancel_", "transfer_", "reset_", "set_",
)
READ_PREFIXES = ("get_", "search_", "lookup_", "find_", "check_", "log_")


def norm(v):
    """Normalize an argument value for comparison."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip()
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except ValueError:
        return s.lower()


def args_diff(expected: dict, actual: dict) -> dict:
    """Compare expected vs actual args; return structured diff."""
    diff = {"missing": [], "wrong": [], "extra": []}
    for k, v in (expected or {}).items():
        if k not in (actual or {}):
            diff["missing"].append({"key": k, "expected": v})
        elif norm(actual[k]) != norm(v):
            diff["wrong"].append({"key": k, "expected": v, "actual": actual[k]})
    for k, v in (actual or {}).items():
        if k not in (expected or {}):
            diff["extra"].append({"key": k, "actual": v})
    return diff


def classify_error(content: str):
    """Return (kind, name) for an error tool result, else (None, None)."""
    for kind, rx in ERROR_SIGS:
        m = rx.search(content or "")
        if m:
            return kind, (m.group(1) if m.groups() else None)
    return (None, None)


def load_task_defs():
    from tau2.run import get_tasks  # noqa: import after TAU2_DATA_DIR is set
    return {t.id: t for t in get_tasks("banking_knowledge")}


def parse_call(tc: dict) -> dict:
    """Normalize a tool call into (real_tool, args) with discoverable unwrapping."""
    name, args = tc["name"], tc.get("arguments") or {}
    wrapper = None
    inner_args = args
    if name == "call_discoverable_agent_tool":
        wrapper, name = "call_discoverable_agent_tool", args.get("agent_tool_name", "?")
    elif name == "call_discoverable_user_tool":
        wrapper, name = "call_discoverable_user_tool", args.get("discoverable_tool_name", "?")
    elif name == "unlock_discoverable_agent_tool":
        wrapper = "unlock"
    elif name == "give_discoverable_user_tool":
        wrapper = "give"
    if wrapper in ("call_discoverable_agent_tool", "call_discoverable_user_tool", "give"):
        raw = args.get("arguments")
        if isinstance(raw, str):
            try:
                inner_args = json.loads(raw)
            except Exception:
                inner_args = {"_raw": raw}
        elif isinstance(raw, dict):
            inner_args = raw
        elif isinstance(args.get("arguments"), dict):
            inner_args = args["arguments"]
        else:
            inner_args = {}
    return {"wrapper": wrapper, "tool": name, "args": inner_args,
            "raw_args": args}


def extract(transcript: dict, tdef) -> dict:
    """Mechanically extract everything we need from one transcript."""
    msgs = transcript.get("messages") or []
    calls = []          # normalized, with result status
    kb_docs = set()
    kb_queries = []
    i = 0
    unpaired = 0
    while i < len(msgs):
        m = msgs[i]
        tcs = m.get("tool_calls") or []
        if tcs:
            # consume the following tool-result messages (one per call, in order)
            results = []
            j = i + 1
            while j < len(msgs) and msgs[j].get("role") == "tool" and len(results) < len(tcs):
                results.append(msgs[j].get("content") or "")
                j += 1
            if len(results) < len(tcs):
                unpaired += len(tcs) - len(results)
            for k, tc in enumerate(tcs):
                pc = parse_call(tc)
                res = results[k] if k < len(results) else None
                err_kind, err_name = (None, None)
                if res is None:
                    status = "no_result"
                elif res.lstrip().lower().startswith("error"):
                    status = "error"
                    err_kind, err_name = classify_error(res)
                else:
                    status = "ok"
                calls.append({
                    "role": m["role"], "wrapper": pc["wrapper"], "tool": pc["tool"],
                    "args": pc["args"], "status": status,
                    "error_kind": err_kind, "error_name": err_name,
                    "result_head": (res or "")[:160],
                })
                if pc["tool"] == "KB_search":
                    kb_queries.append(pc["args"].get("query", ""))
                    if res and status == "ok":
                        kb_docs.update(DOC_ID_RE.findall(res))
            i = j
            continue
        i += 1

    n_msgs = len(msgs)
    n_asst = sum(1 for m in msgs if m["role"] == "assistant")
    n_user = sum(1 for m in msgs if m["role"] == "user")

    # ending
    tail = msgs[-3:] if len(msgs) >= 3 else msgs
    tail_text = " ".join((m.get("content") or "") for m in tail)
    if "###STOP###" in tail_text:
        ending = "stop"
    elif "###TRANSFER###" in tail_text:
        ending = "transfer"
    else:
        ending = "truncated"
    tail_summary = [
        {"role": m["role"],
         "tools": [tc["name"] for tc in (m.get("tool_calls") or [])],
         "content": (m.get("content") or "")[:200]}
        for m in msgs[-3:]
    ]

    # discoverable lifecycle
    unlocked = [c["tool"] for c in calls if c["wrapper"] == "unlock" and c["status"] == "ok"]
    unlock_failed = [c for c in calls if c["wrapper"] == "unlock" and c["status"] != "ok"]
    agent_called = [c for c in calls if c["wrapper"] == "call_discoverable_agent_tool"]
    given = [c for c in calls if c["wrapper"] == "give" and c["status"] == "ok"]
    user_called = [c for c in calls if c["role"] == "user"]

    # KB docs
    required_docs = list(getattr(tdef, "required_documents", None) or [])
    missing_docs = [d for d in required_docs if d not in kb_docs]

    # golden actions vs actual
    actions = []
    ri = transcript.get("reward_info") or {}
    checks = {(c["action"]["action_id"]): c for c in ri.get("action_checks") or []}
    for a in (tdef.evaluation_criteria.actions or []):
        aj = json.loads(a.model_dump_json())
        exp = aj
        act_candidates = [
            c for c in calls
            if c["tool"] == exp["name"]
            and ((exp["requestor"] == "user" and c["role"] == "user")
                 or (exp["requestor"] == "agent" and c["role"] == "assistant"))
        ]
        ok_candidates = [c for c in act_candidates if c["status"] == "ok"]
        best = None
        if ok_candidates:
            def score(c):
                d = args_diff(exp.get("arguments") or {}, c["args"] or {})
                return -(len(d["missing"]) + len(d["wrong"]))
            best = max(ok_candidates, key=score)
        elif act_candidates:
            best = act_candidates[-1]
        diff = args_diff(exp.get("arguments") or {}, best["args"] or {}) if best else None
        actions.append({
            "action_id": exp["action_id"],
            "requestor": exp["requestor"],
            "tool": exp["name"],
            "expected_args": exp.get("arguments") or {},
            "action_match": checks.get(exp["action_id"], {}).get("action_match"),
            "attempted": best is not None,
            "attempt_ok": bool(best and best["status"] == "ok"),
            "attempt_error": best["error_kind"] if best else None,
            "args_diff": diff,
            "n_attempts": len(act_candidates),
        })

    return {
        "calls": calls, "kb_docs": sorted(kb_docs), "kb_queries": kb_queries,
        "n_msgs": n_msgs, "n_asst": n_asst, "n_user": n_user,
        "ending": ending, "tail_summary": tail_summary,
        "unlocked": unlocked, "unlock_failed": unlock_failed,
        "given": [c["tool"] for c in given],
        "user_called": [c["tool"] for c in user_called],
        "required_docs": required_docs, "missing_docs": missing_docs,
        "actions": actions, "unpaired_results": unpaired,
        "db_match": (ri.get("db_check") or {}).get("db_match"),
        "reward_basis": ri.get("reward_basis") or [],
    }


def classify(ext: dict) -> dict:
    """Assign failure causes per mechanically-checkable criteria."""
    causes = Counter()
    ev = {}

    # A: required docs never retrieved
    if ext["missing_docs"]:
        causes["A_missing_doc"] += 1
        ev["A"] = {"missing": ext["missing_docs"]}

    # per-action analysis -> B / C
    b_tools, c_actions = [], []
    for a in ext["actions"]:
        if a["action_match"] is False or (a["action_match"] is None and not a["attempt_ok"]):
            if not a["attempted"]:
                b_tools.append(a)
            elif not a["attempt_ok"]:
                b_tools.append(a)
            elif a["args_diff"] and (a["args_diff"]["missing"] or a["args_diff"]["wrong"]):
                c_actions.append(a)
    if b_tools:
        causes["B_tool_not_established"] += 1
        ev["B"] = [{
            "tool": a["tool"], "requestor": a["requestor"],
            "attempt_error": a["attempt_error"],
        } for a in b_tools]
    if c_actions:
        causes["C_wrong_args"] += 1
        ev["C"] = [{
            "tool": a["tool"], "requestor": a["requestor"],
            "diff": a["args_diff"],
        } for a in c_actions]

    # extra write (D evidence): successful write calls not in golden set
    golden_tools = {a["tool"] for a in ext["actions"]}
    extra_writes = [
        {"tool": c["tool"], "role": c["role"]}
        for c in ext["calls"]
        if c["status"] == "ok" and c["role"] == "assistant"
        and c["tool"].startswith(WRITE_PREFIXES) and c["tool"] not in golden_tools
    ]
    if extra_writes:
        ev["D_extra_write"] = extra_writes

    # E: ended without user STOP/TRANSFER
    if ext["ending"] == "truncated":
        causes["E_truncated"] += 1

    # F user-side proxies
    f_flags = []
    if any(c["role"] == "user" and c["tool"] == "request_human_agent_transfer"
           for c in ext["calls"]):
        f_flags.append("user_requested_transfer")
    user_err_loop = sum(1 for c in ext["calls"]
                        if c["role"] == "user" and c["status"] == "error")
    if user_err_loop >= 3:
        f_flags.append(f"user_error_loop_x{user_err_loop}")
    if f_flags:
        ev["F"] = f_flags

    return dict(causes), ev, extra_writes


def primary_label(cause_counts: Counter, ext: dict, db_true: bool) -> str:
    if db_true:
        return "G_action_detail_only"
    structural = [c for c in ("A_missing_doc", "B_tool_not_established",
                              "C_wrong_args") if c in cause_counts]
    if len(structural) == 1 and "E_truncated" not in cause_counts:
        return structural[0]
    if len(structural) == 1 and "E_truncated" in cause_counts:
        return "H_multi"  # structural cause + truncation
    if len(structural) >= 2:
        return "H_multi"
    if len(structural) == 0:
        if "E_truncated" in cause_counts:
            return "E_truncated"
        if "F" in ext and ext.get("F"):
            return "F_user_side"
        return "D_unexplained"
    return "H_multi"


def load_rewards() -> dict:
    out = {}
    for lane, path in RESULTS.items():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            out[d["task"]] = {"reward": d["reward"], "lane": lane,
                              "seconds": d.get("seconds")}
    return out


def load_other_runs() -> dict:
    passes = {}
    for name, path in OTHER_RUNS.items():
        if not path.exists():
            passes[name] = {"missing": True, "pass_ids": set()}
            continue
        ids = set()
        for line in path.read_text().splitlines():
            d = json.loads(line)
            if d.get("reward", 0) >= 1.0:
                ids.add(d["task"])
        passes[name] = {"missing": False, "pass_ids": ids, "n": len(
            [1 for _ in path.read_text().splitlines()])}
    return passes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    tdefs = load_task_defs()
    rewards = load_rewards()

    rows = []
    for lane, tdir in TRANSCRIPTS.items():
        for f in sorted(tdir.glob("task_*.json")):
            d = json.loads(f.read_text())
            tid = d["task"]
            tdef = tdefs[tid]
            ext = extract(d, tdef)
            causes, ev, extra_writes = classify(ext)
            passed = d["reward"] >= 1.0
            label = "PASS" if passed else primary_label(
                causes, ev, db_true=(ext["db_match"] is True))
            row = {
                "task": tid, "lane": lane,
                "reward": d["reward"], "seconds": d.get("seconds"),
                "passed": passed,
                "label": label,
                "causes": dict(causes),
                "evidence": ev,
                "ending": ext["ending"],
                "n_msgs": ext["n_msgs"], "n_agent_turns": ext["n_asst"],
                "n_kb_queries": len(ext["kb_queries"]),
                "n_required_docs": len(ext["required_docs"]),
                "n_missing_docs": len(ext["missing_docs"]),
                "db_match": ext["db_match"],
                "reward_basis": ext["reward_basis"],
                "unlocked": ext["unlocked"],
                "given_user_tools": ext["given"],
                "user_called": ext["user_called"],
                "n_tool_errors": sum(1 for c in ext["calls"] if c["status"] == "error"),
                "error_kinds": dict(Counter(c["error_kind"] for c in ext["calls"]
                                            if c["error_kind"])),
                "actions": [
                    {k: a[k] for k in ("action_id", "requestor", "tool",
                                       "action_match", "attempted", "attempt_ok",
                                       "attempt_error", "args_diff")}
                    for a in ext["actions"]
                ],
                "extra_writes": extra_writes,
                "tail": ext["tail_summary"],
                "unpaired_tool_results": ext["unpaired_results"],
            }
            if args.full:
                row["kb_queries"] = ext["kb_queries"]
                row["kb_docs_retrieved"] = ext["kb_docs"]
                row["calls"] = [
                    {k: c[k] for k in ("role", "wrapper", "tool", "status",
                                       "error_kind", "args")}
                    for c in ext["calls"]
                ]
            if args.task and args.task != tid:
                continue
            rows.append(row)

    if args.task:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return

    out = HERE / "census-v100.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")

    # ---- summary ----
    fails = [r for r in rows if not r["passed"]]
    print(f"\n=== {len(fails)} failed / {len(rows)} total ===")
    by_label = Counter(r["label"] for r in fails)
    for lab, n in by_label.most_common():
        ids = [r["task"] for r in fails if r["label"] == lab]
        print(f"\n{lab}: {n}")
        print("  " + " ".join(sorted(ids)))

    # ---- stability ----
    other = load_other_runs()
    print("\n=== stability cross-check ===")
    for name, info in other.items():
        if info.get("missing"):
            print(f"{name}: MISSING")
        else:
            print(f"{name}: {len(info['pass_ids'])} passes / {info['n']} rows")
    union_pass = set()
    for name, info in other.items():
        if not info.get("missing"):
            union_pass |= info["pass_ids"]
    stable = [r["task"] for r in fails if r["task"] not in union_pass]
    unstable = [r["task"] for r in fails if r["task"] in union_pass]
    print(f"\nstable fail (never passed in any other run): {len(stable)}")
    print("  " + " ".join(sorted(stable)))
    print(f"unstable (passed somewhere else): {len(unstable)}")
    print("  " + " ".join(sorted(unstable)))


if __name__ == "__main__":
    main()
