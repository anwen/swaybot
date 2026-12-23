#!/usr/bin/env python3
"""Offline failure census for banking_knowledge official run (v7 stack, 100 steps).

Pure offline: no LLM API calls, no experiments. Reads the official full-run
transcripts (untracked, live in the MAIN worktree; read-only) + task
definitions from the local tau2 data snapshot, and mechanically extracts
per-task failure evidence.

Scoring facts this script relies on (verified in tau2 source):
- reward_basis for banking_knowledge is DB for 83 tasks, ACTION for 9, none 4,
  DB+NL_ASSERTION 1.  For DB tasks the scored check is exact final-DB hash
  equality; action_checks are diagnostics (unless basis includes ACTION).
- ActionCheck semantics (tau2/evaluator/evaluator_action.py +
  data_model/tasks.py::compare_with_tool_call): a golden action matches a
  predicted call iff names equal and, over the PREDICTED call's key set
  (compare_args=None), all key/value pairs equal.  I.e. predicted calls with
  EXTRA keys never match; predicted calls MISSING golden keys still match.

Outputs (next to this script):
  census-v100.jsonl   one line per task (all 97; classification only for failures)
  stdout summary      class counts + task-id lists + stability cross-check

Usage:
  python census.py                       # write census-v100.jsonl + print summary
  python census.py --task task_039       # dump full evidence for one task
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
# The official transcripts are untracked, so they only exist in the checkout
# where the runs were made. Point SWAYBOT_TAU3_DIR there when this script
# lives somewhere else (e.g. in a git worktree).
MAIN = Path(os.environ.get("SWAYBOT_TAU3_DIR") or HERE)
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
    "v7f-lane1": MAIN / "results-full-lane1-v7f.jsonl",
    "v7f-lane2": MAIN / "results-full-lane2-v7f.jsonl",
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
WRAPPER_NAMES = {
    "unlock_discoverable_agent_tool",
    "call_discoverable_agent_tool",
    "give_discoverable_user_tool",
    "call_discoverable_user_tool",
}
NAME_KEYS = {"agent_tool_name", "discoverable_tool_name"}
ENTITY_KEYS = {
    "account_id", "card_id", "transaction_id", "user_id",
    "credit_card_account_id", "source_account_id", "destination_account_id",
    "debit_card_id", "referral_id",
}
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
    "activate_", "deactivate_", "cancel_", "reset_", "pay_", "order_",
)


def norm(v):
    """Normalize an argument value for comparison."""
    if isinstance(v, (bool, int, float)) or v is None:
        return v
    s = str(v).strip()
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except ValueError:
        return s.lower()


def as_dict(v):
    """Parse an arguments JSON string into a dict (best effort)."""
    if isinstance(v, str):
        try:
            d = json.loads(v)
            return d if isinstance(d, dict) else {"_raw": v}
        except Exception:
            return {"_raw": v}
    return v if isinstance(v, dict) else {}


def env_match(golden_name, golden_args, call_name, call_args_raw,
              compare_args=None) -> bool:
    """Replicate tau2 compare_with_tool_call semantics.

    compare_args=None -> compare over the PREDICTED call's key set (extra
    predicted keys break the match; golden keys missing from the call are
    ignored).  compare_args==[] -> any call with the same name matches.
    compare_args=[k...] -> only those keys must be present and equal.
    """
    if golden_name != call_name:
        return False
    ga = golden_args or {}
    ca = call_args_raw or {}
    if compare_args is not None:
        keys = list(compare_args)
        if len(keys) == 0:
            return True
        return all(k in ca and norm(ca[k]) == norm(ga.get(k)) for k in keys)
    keys = list(ca.keys())
    if len(keys) == 0:
        return True
    return all(norm(ca[k]) == norm(ga[k]) for k in ca if k in ga) and set(ca) <= set(ga)


def args_diff(expected: dict, actual: dict) -> dict:
    """Human-readable diff between expected golden args and actual call args."""
    diff = {"missing": [], "wrong": [], "extra": []}
    for k, v in (expected or {}).items():
        if k not in (actual or {}):
            continue  # env ignores golden keys missing from the call
        elif norm(actual[k]) != norm(v):
            diff["wrong"].append({"key": k, "expected": v, "actual": actual[k]})
    for k, v in (actual or {}).items():
        if k not in (expected or {}):
            diff["extra"].append({"key": k, "actual": v})
    return diff


def classify_error(content: str):
    for kind, rx in ERROR_SIGS:
        m = rx.search(content or "")
        if m:
            return kind, (m.group(1) if m.groups() else None)
    return (None, None)


def load_task_defs():
    from tau2.run import get_tasks
    return {t.id: t for t in get_tasks("banking_knowledge")}


def parse_call(tc: dict) -> dict:
    """Normalize a tool call; keep both wrapper-level and inner arg views."""
    name, raw = tc["name"], tc.get("arguments") or {}
    wrapper = None
    inner_args = {}
    if name == "call_discoverable_agent_tool":
        wrapper = "call_agent"
        name = raw.get("agent_tool_name", "?")
        inner_args = as_dict(raw.get("arguments"))
    elif name == "call_discoverable_user_tool":
        wrapper = "call_user"
        name = raw.get("discoverable_tool_name", "?")
        inner_args = as_dict(raw.get("arguments"))
    elif name == "unlock_discoverable_agent_tool":
        wrapper = "unlock"
    elif name == "give_discoverable_user_tool":
        wrapper = "give"
    return {"wrapper": wrapper, "tool": name, "raw_args": raw,
            "inner_args": inner_args}


def extract(transcript: dict, tdef) -> dict:
    msgs = transcript.get("messages") or []
    calls = []
    kb_docs, kb_queries = set(), []
    i, unpaired = 0, 0
    while i < len(msgs):
        m = msgs[i]
        tcs = m.get("tool_calls") or []
        if tcs:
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
                err_kind = err_name = None
                if res is None:
                    status = "no_result"
                elif res.lstrip().lower().startswith("error"):
                    status = "error"
                    err_kind, err_name = classify_error(res)
                else:
                    status = "ok"
                calls.append({
                    "role": m["role"], "wrapper": pc["wrapper"],
                    "tool": pc["tool"], "raw_args": pc["raw_args"],
                    "inner_args": pc["inner_args"], "status": status,
                    "error_kind": err_kind, "error_name": err_name,
                })
                if tc["name"] == "KB_search":
                    kb_queries.append(pc["raw_args"].get("query", ""))
                    if status == "ok":
                        kb_docs.update(DOC_ID_RE.findall(res or ""))
            i = j
            continue
        i += 1

    n_msgs = len(msgs)
    n_asst = sum(1 for m in msgs if m["role"] == "assistant")
    n_user = sum(1 for m in msgs if m["role"] == "user")

    tail = msgs[-3:]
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

    unlocked = {c["raw_args"].get("agent_tool_name") for c in calls
                if c["wrapper"] == "unlock" and c["status"] == "ok"}
    given = {c["raw_args"].get("discoverable_tool_name") for c in calls
             if c["wrapper"] == "give" and c["status"] == "ok"}
    agent_called_inner = [c for c in calls if c["wrapper"] == "call_agent"]
    user_called = [c for c in calls if c["role"] == "user"]

    required_docs = list(getattr(tdef, "required_documents", None) or [])
    missing_docs = [d for d in required_docs if d not in kb_docs]

    # golden actions vs actual calls, with env-faithful matching
    ri = transcript.get("reward_info") or {}
    checks = {c["action"]["action_id"]: c for c in ri.get("action_checks") or []}
    actions = []
    for a in (tdef.evaluation_criteria.actions or []):
        aj = json.loads(a.model_dump_json())
        want_role = "user" if aj["requestor"] == "user" else "assistant"
        all_cands = []
        for c in calls:
            if c["role"] != want_role:
                continue
            if tc_name(c) != aj["name"]:
                continue
            all_cands.append(c)
        cands = list(all_cands)
        # for wrapper-encoded goldens, prefer diffing against calls of the
        # same inner tool (the interesting comparison) when one exists
        exp_args0 = aj.get("arguments") or {}
        inner_t = exp_args0.get("agent_tool_name") or exp_args0.get("discoverable_tool_name")
        if inner_t and aj["name"] in ("call_discoverable_agent_tool",
                                      "call_discoverable_user_tool"):
            same_inner = [c for c in cands if c["tool"] == inner_t]
            if same_inner:
                cands = same_inner
        # user-simulator ###TRANSFER### acts as a request_human_agent_transfer
        # pseudo-call with no args (tau2 records it as a matched transfer)
        if (aj["name"] == "request_human_agent_transfer" and want_role == "user"
                and not cands and ext["ending"] == "transfer"):
            cands.append({"role": "user", "wrapper": None, "tool": aj["name"],
                          "raw_args": {}, "inner_args": {}, "status": "ok",
                          "error_kind": None, "error_name": None})
        ok_cands = [c for c in cands if c["status"] == "ok"]

        def dscore(c):
            d = args_diff(aj.get("arguments") or {}, c["raw_args"] or {})
            return -(len(d["wrong"]) + len(d["extra"]))

        best = None
        pool = ok_cands or cands
        if pool:
            scored = [(dscore(c), idx, c) for idx, c in enumerate(pool)]
            best = max(scored, key=lambda t: (t[0], -t[1]))[2]
        diff = args_diff(aj.get("arguments") or {}, best["raw_args"] or {}) if best else None
        cmp_args = aj.get("compare_args")
        my_match = any(env_match(aj["name"], aj.get("arguments") or {},
                                 tc_name(c), c["raw_args"],
                                 compare_args=cmp_args) for c in all_cands)
        actions.append({
            "action_id": aj["action_id"], "requestor": aj["requestor"],
            "tool": aj["name"], "expected_args": aj.get("arguments") or {},
            "tool_type": checks.get(aj["action_id"], {}).get("tool_type"),
            "action_match": checks.get(aj["action_id"], {}).get("action_match"),
            "my_match": my_match,
            "attempted": best is not None,
            "attempt_ok": bool(best and best["status"] == "ok"),
            "attempt_error": best["error_kind"] if best else None,
            "args_diff": diff,
            "n_attempts": len(all_cands),
        })

    return {
        "calls": calls, "kb_docs": sorted(kb_docs), "kb_queries": kb_queries,
        "n_msgs": n_msgs, "n_asst": n_asst, "n_user": n_user,
        "ending": ending, "tail_summary": tail_summary,
        "unlocked": sorted(x for x in unlocked if x), "given": sorted(x for x in given if x),
        "agent_called_inner": agent_called_inner, "user_called": user_called,
        "required_docs": required_docs, "missing_docs": missing_docs,
        "actions": actions, "unpaired_results": unpaired,
        "db_match": (ri.get("db_check") or {}).get("db_match"),
        "reward_basis": ri.get("reward_basis") or [],
    }


def tc_name(c):
    """Effective tool name at wrapper level (for wrapper-name golden actions)."""
    wrap_tool = {
        "call_agent": "call_discoverable_agent_tool",
        "call_user": "call_discoverable_user_tool",
        "unlock": "unlock_discoverable_agent_tool",
        "give": "give_discoverable_user_tool",
    }
    if c["wrapper"]:
        return wrap_tool.get(c["wrapper"])
    return c["tool"]


def classify(ext: dict) -> dict:
    """Assign failure causes per mechanically-checkable criteria.

    Classes (components; a task can carry several):
      A_missing_doc   required KB docs never retrieved
      B_tool_never    golden actions never attempted (subtypes recorded)
      C_args          golden attempted but env-exact match impossible (subtypes)
      D_db_only       all golden actions matched yet DB hash differs (extra/hidden writes)
      E_truncated     conversation never reached user STOP/TRANSFER; n_checks==0
                      marks hard step/loop truncation (env never evaluated)
      F_user_side     user-initiated transfer / user error loop / given-tool-never-called
      G_db_ok         DB hash matched; only ACTION-basis detail failed
    """
    causes, ev = Counter(), {}

    if ext["missing_docs"]:
        causes["A_missing_doc"] += 1
        ev["A"] = {"missing": ext["missing_docs"]}

    b, c, d_write = [], [], []
    for a in ext["actions"]:
        matched = a["action_match"] or a["my_match"]
        if matched:
            continue
        # inner tool target for wrapper-encoded golden actions
        exp = a["expected_args"] or {}
        inner_target = exp.get("agent_tool_name") or exp.get("discoverable_tool_name")
        inner_called = False
        if inner_target:
            want_role = "user" if a["requestor"] == "user" else "assistant"
            pool = ext["agent_called_inner"] if want_role == "assistant" else ext["user_called"]
            inner_called = any(c["tool"] == inner_target for c in pool)
        if not a["attempted"]:
            sub = "never_attempted"
            if inner_target and not inner_called:
                sub = "wrapper_tool_never_called"  # wrapper used, wrong inner tool
            elif inner_target and inner_called:
                sub = "inner_called_args_never_exact"
            elif a["tool"] in ext["unlocked"]:
                sub = "unlocked_not_called"
            elif a["requestor"] == "user" and a["tool"] != "call_discoverable_user_tool" \
                    and a["tool"] in ext["given"]:
                sub = "given_not_called"
            b.append({"action_id": a["action_id"], "tool": a["tool"],
                      "requestor": a["requestor"], "tool_type": a["tool_type"],
                      "subtype": sub})
        elif not a["attempt_ok"]:
            sub = f"attempt_error:{a['attempt_error']}"
            b.append({"action_id": a["action_id"], "tool": a["tool"],
                      "requestor": a["requestor"], "tool_type": a["tool_type"],
                      "subtype": sub})
        else:
            d = a["args_diff"] or {}
            name_wrong = any(w["key"] in NAME_KEYS and w["key"] in exp
                             and w["expected"] != w["actual"] for w in d["wrong"])
            if name_wrong and not inner_called:
                # wrapper used for other tools; the needed inner tool was never
                # called -> B-family (tool never established), not a param error
                b.append({"action_id": a["action_id"], "tool": a["tool"],
                          "requestor": a["requestor"], "tool_type": a["tool_type"],
                          "subtype": "needed_tool_never_called"})
                continue
            if name_wrong and inner_called:
                sub = "right_tool_called_name_field_off"
            elif not d["wrong"] and d["extra"]:
                sub = "extra_args_only"
            elif d["wrong"]:
                sub = "wrong_value"
                # look inside wrapper 'arguments' strings: which field differs?
                val_diff = next((w for w in d["wrong"] if w["key"] == "arguments"), None)
                if val_diff:
                    ea, aa = as_dict(val_diff["expected"]), as_dict(val_diff["actual"])
                    inner = args_diff(ea, aa)
                    if any(w["key"] in ENTITY_KEYS for w in inner["wrong"]) \
                            or any(m["key"] in ENTITY_KEYS for m in inner["missing"]):
                        sub = "wrong_entity"
                    elif any(w["key"] in ("card_type", "account_type", "reason",
                                          "credit_type", "dispute_reason")
                             for w in inner["wrong"] + inner["missing"]):
                        sub = "wrong_product_or_reason"
                    d = {"wrapper_inner_diff": inner}
            else:
                sub = "other_diff"
            c.append({"action_id": a["action_id"], "tool": a["tool"],
                      "requestor": a["requestor"], "tool_type": a["tool_type"],
                      "subtype": sub, "diff": d})
    if b:
        causes["B_tool_never"] += 1
        ev["B"] = b
    if c:
        causes["C_args"] += 1
        ev["C"] = c

    # D: every golden action matched but DB still differs -> extra/hidden writes
    scored_actions = ext["actions"]
    all_matched = all((a["action_match"] or a["my_match"]) for a in scored_actions) \
        and bool(scored_actions)
    golden_tools = {a["tool"] for a in ext["actions"]}
    extra_writes = [
        {"tool": c["tool"], "role": c["role"], "args": c["inner_args"] or c["raw_args"]}
        for c in ext["calls"]
        if c["status"] == "ok" and c["tool"].startswith(WRITE_PREFIXES)
        and c["tool"] not in golden_tools
    ]
    if all_matched and not ext["db_match"]:
        causes["D_db_only"] += 1
        ev["D"] = {"extra_writes": extra_writes}
    elif extra_writes:
        ev["D_extra_writes"] = extra_writes

    # E: truncation. n checks==0 means env never evaluated (hard truncation)
    n_checks = sum(1 for a in ext["actions"] if a["action_match"] is not None)
    if ext["ending"] == "truncated":
        causes["E_truncated"] += 1
        ev["E"] = {"env_evaluated": n_checks > 0}

    # F user-side proxies
    f_flags = []
    if any(c["role"] == "user" and c["tool"] == "request_human_agent_transfer"
           for c in ext["calls"]):
        f_flags.append("user_requested_transfer")
    uerr = sum(1 for c in ext["calls"] if c["role"] == "user" and c["status"] == "error")
    if uerr >= 3:
        f_flags.append(f"user_error_loop_x{uerr}")
    if f_flags:
        causes["F_user_flag"] += 1
        ev["F"] = f_flags

    return causes, ev


PRIMARY_ORDER = ["G_db_ok", "D_db_only", "E_truncated_hard", "E_truncated",
                 "C_args", "B_tool_never", "A_missing_doc", "F_user_flag"]


def primary_label(causes: Counter, ev: dict, db_true: bool, n_checks: int) -> str:
    """Single dominant class, by documented precedence."""
    if db_true:
        return "G_db_ok"
    if "D_db_only" in causes:
        return "D_db_only"
    if "E_truncated" in causes and n_checks == 0:
        return "E_truncated_hard"
    structural = [c for c in ("C_args", "B_tool_never", "A_missing_doc")
                  if c in causes]
    if len(structural) == 1:
        return structural[0]
    if len(structural) == 0:
        if "F_user_flag" in causes:
            return "F_user_flag"
        return "D_unexplained"
    return "H_multi(" + "+".join(c[0] for c in structural) + ")"


def combo_label(causes: Counter) -> str:
    if not causes:
        return "none"
    parts = []
    for c in ("A_missing_doc", "B_tool_never", "C_args", "D_db_only",
              "E_truncated", "F_user_flag"):
        if c in causes:
            parts.append(c.split("_")[0])
    return "+".join(parts)


def load_rewards():
    out = {}
    for lane, path in RESULTS.items():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            out[d["task"]] = {"reward": d["reward"], "lane": lane,
                              "seconds": d.get("seconds")}
    return out


def load_other_runs():
    passes = {}
    for name, path in OTHER_RUNS.items():
        if not path.exists():
            passes[name] = {"missing": True, "pass_ids": set(), "n": 0}
            continue
        ids, n = set(), 0
        for line in path.read_text().splitlines():
            d = json.loads(line)
            n += 1
            if d.get("reward", 0) >= 1.0:
                ids.add(d["task"])
        passes[name] = {"missing": False, "pass_ids": ids, "n": n}
    return passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    tdefs = load_task_defs()
    rewards = load_rewards()

    rows = []
    agree = Counter()
    for lane, tdir in TRANSCRIPTS.items():
        for f in sorted(tdir.glob("task_*.json")):
            d = json.loads(f.read_text())
            tid = d["task"]
            tdef = tdefs[tid]
            ext = extract(d, tdef)
            causes, ev = classify(ext)
            passed = d["reward"] >= 1.0
            n_checks = sum(1 for a in ext["actions"] if a["action_match"] is not None)
            label = "PASS" if passed else primary_label(
                causes, ev, db_true=(ext["db_match"] is True), n_checks=n_checks)
            for a in ext["actions"]:
                if a["action_match"] is not None:
                    agree[("agree" if a["action_match"] == a["my_match"] else "differ")] += 1
            row = {
                "task": tid, "lane": lane,
                "reward": d["reward"], "seconds": d.get("seconds"),
                "passed": passed,
                "label": label,
                "combo": "PASS" if passed else combo_label(causes),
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
                "user_called": [c["tool"] for c in ext["user_called"]],
                "n_tool_errors": sum(1 for c in ext["calls"] if c["status"] == "error"),
                "error_kinds": dict(Counter(c["error_kind"] for c in ext["calls"]
                                            if c["error_kind"])),
                "actions": [
                    {k: a[k] for k in ("action_id", "requestor", "tool",
                                       "tool_type", "action_match", "my_match",
                                       "attempted", "attempt_ok", "attempt_error",
                                       "args_diff")}
                    for a in ext["actions"]
                ],
                "tail": ext["tail_summary"],
                "unpaired_tool_results": ext["unpaired_results"],
            }
            if args.full:
                row["kb_queries"] = ext["kb_queries"]
                row["kb_docs_retrieved"] = ext["kb_docs"]
                row["calls"] = [
                    {k: c[k] for k in ("role", "wrapper", "tool", "status",
                                       "error_kind", "raw_args")}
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
    tot = agree["agree"] + agree["differ"]
    print(f"env action_match re-derivation agreement: {agree['agree']}/{tot}")

    fails = [r for r in rows if not r["passed"]]
    print(f"\n=== {len(fails)} failed / {len(rows)} total ===")
    by_label = Counter(r["label"] for r in fails)
    for lab, n in by_label.most_common():
        ids = [r["task"] for r in fails if r["label"] == lab]
        print(f"\n{lab}: {n}")
        print("  " + " ".join(sorted(ids)))

    print("\n--- combo labels ---")
    for lab, n in Counter(r["combo"] for r in fails).most_common():
        print(f"  {lab}: {n}")

    other = load_other_runs()
    print("\n=== stability cross-check ===")
    union_pass = set()
    for name, info in other.items():
        if info.get("missing"):
            print(f"{name}: MISSING")
        else:
            union_pass |= info["pass_ids"]
            print(f"{name}: {len(info['pass_ids'])} passes / {info['n']} rows")
    stable = sorted(r["task"] for r in fails if r["task"] not in union_pass)
    unstable = sorted(r["task"] for r in fails if r["task"] in union_pass)
    print(f"\nstable fail (never passed in any other run): {len(stable)}")
    print("  " + " ".join(stable))
    print(f"unstable (passed somewhere else): {len(unstable)}")
    print("  " + " ".join(unstable))


if __name__ == "__main__":
    main()
