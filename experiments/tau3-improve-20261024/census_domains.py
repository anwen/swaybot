#!/usr/bin/env python3
"""Offline failure census for tau3 airline + retail (v7 stack, 100 steps).

Pure offline: no LLM API calls, no experiments.  Reads the official
single-run transcripts (untracked, live in the MAIN worktree checkout;
read-only) + task definitions from the local tau2 data snapshot, and
mechanically extracts per-task failure evidence.  Reuses the census.py
infrastructure (import; error classifier; documented compare semantics)
and implements tau2's Action.compare_with_tool_call faithfully: airline/
retail golden arguments contain NESTED dicts (flights/passengers/items),
where census.norm()'s str()-based comparison would be dict-key-order
sensitive.  tau2 compares with plain Python `==` on restricted argument
dicts (order-independent, numeric-equal); tau2_env_match below replicates
that exactly and is validated against the env's own action_match output
(see the printed agreement line: expected 198/198).

Scoring facts this script relies on (verified in tau2 + harness source):
- airline: reward_basis = [DB, COMMUNICATE] for all 20 tasks, and every
  airline task has communicate_info=[] -> COMMUNICATE component is
  trivially 1.0 -> the airline score is a pure final-DB-hash equality.
  (Task defs do carry nl_assertions but NL_ASSERTION is not in the
  airline reward_basis, so they are never scored.)
- retail: reward_basis = [DB, NL_ASSERTION] for all 20 tasks.  The NL
  judge (tau2 default gpt-4.1) is remapped by the harness to the gateway
  model; when the judge's JSON output cannot be parsed, the harness
  wrapper (benchmarks/tau3bench/__init__.py::_safe_eval_nl) records
  met=False + justification="judge parse error" -> NL component 0 ->
  task reward 0 REGARDLESS of agent behavior.  Those checks are
  harness/judge artifacts, flagged as such below.
- EnvEvaluator: replays each trajectory's mutating tool calls into a
  fresh env, builds the gold env from the initial state + golden actions,
  reward requires exact DB-hash equality of both agent and user DB.
- ActionCheck semantics (compare_with_tool_call, compare_args=None): a
  golden action matches iff names equal and, over the PREDICTED call's
  key set, all key/value pairs equal (extra predicted keys kill the
  match; golden keys missing from the call are ignored).

Outputs (next to this script):
  census-domains.jsonl  one line per task (all tasks of 4 runs; failure
                        rows carry mechanical classification + evidence)
  stdout summary        classes, stability cross-check, retail task-size
                        hypothesis check, telecom scan

Usage:
  python census_domains.py                     # write + print summary
  python census_domains.py --run v100-retail --task 103   # one-task dump
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # for `import census` (reusable match semantics)
sys.path.insert(0, str(HERE.parents[1]))  # repo root, for benchmarks/ if needed

# official transcripts + results live only in the main worktree (untracked);
# this census only READS them.  Point SWAYBOT_TAU3_DIR there when this script
# lives somewhere else (e.g. in a git worktree).
MAIN = Path(os.environ.get("SWAYBOT_TAU3_DIR") or HERE)

os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    ),
)

import census  # noqa: E402  (reusable tau2 match semantics)

from loguru import logger  # noqa: E402

logger.remove()  # env replay warnings are expected (strict=False) and noisy


# ---------------------------------------------------------------------------
# tau2-exact action matching (supersedes census.env_match for these domains)
#
# tau2's Action.compare_with_tool_call (data_model/tasks.py) compares with
# plain Python `==` on the restricted argument dicts: nested dicts/lists are
# compared order-independently (dict == ignores key order), numbers compare
# numerically, strings must be exactly equal.  census.norm()'s str()-based
# comparison is order-sensitive on nested dicts, so this module reimplements
# the two helpers faithfully and validates against the env's action_match.
# ---------------------------------------------------------------------------

def tau2_env_match(golden_name, golden_args, call_name, call_args,
                   compare_args=None) -> bool:
    """Faithful compare_with_tool_call."""
    if golden_name != call_name:
        return False
    keys = list(compare_args) if compare_args is not None \
        else list((call_args or {}).keys())
    if len(keys) == 0:
        return True
    tool_args = {k: v for k, v in (call_args or {}).items() if k in keys}
    action_args = {k: v for k, v in (golden_args or {}).items() if k in keys}
    return tool_args == action_args


def _leaf_diff(a, b, path=""):
    """Leaf-level diff between expected and actual argument values."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _leaf_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        return out
    if isinstance(a, list) and isinstance(b, list):
        out = []
        if len(a) != len(b):
            out.append({"path": path, "expected": f"len={len(a)}",
                        "actual": f"len={len(b)}"})
        for i, (x, y) in enumerate(zip(a, b)):
            out += _leaf_diff(x, y, f"{path}[{i}]")
        return out
    if a != b:
        return [{"path": path, "expected": a, "actual": b}]
    return []


def tau2_args_diff(expected: dict, actual: dict) -> dict:
    """Which top-level keys break compare_with_tool_call, with leaf detail.

    Env semantics: golden keys missing from the call are IGNORED; extra
    call keys kill the match (compare_args=None).  Missing entries here
    therefore never break a match by themselves.
    """
    diff = {"missing": [], "wrong": [], "extra": []}
    for k, v in (actual or {}).items():
        if k not in (expected or {}):
            diff["extra"].append({"key": k, "actual": v})
    for k, v in (expected or {}).items():
        if k not in (actual or {}):
            continue  # env ignores golden keys missing from the call
        leaves = _leaf_diff(v, actual[k], k)
        if leaves:
            diff["wrong"].append({"key": k, "detail": leaves})
    return diff

RUNS = {  # run label -> domain
    "v100-airline": "airline",
    "airline-sample": "airline",
    "v100-retail": "retail",
    "retail-sample": "retail",
}

# read/write tool sets per domain (verified against tau2 domain toolkits;
# mutating = writes DB state)
WRITE_TOOLS = {
    "airline": {
        "book_reservation", "cancel_reservation", "send_certificate",
        "update_reservation_baggages", "update_reservation_flights",
        "update_reservation_passengers",
    },
    "retail": {
        "cancel_pending_order", "exchange_delivered_order_items",
        "modify_pending_order_address", "modify_pending_order_items",
        "modify_pending_order_payment", "modify_user_address",
        "return_delivered_order_items",
    },
}

# argument keys that identify the entity an action is applied to
ENTITY_KEYS = {
    "reservation_id", "order_id", "user_id", "item_id", "item_ids",
    "membership", "payment_id", "customer_id",
}


# ---------------------------------------------------------------------------
# DB replay (offline reproduction of EnvEvaluator) + structural diff
# ---------------------------------------------------------------------------

def replay_db(domain: str, task, calls: list[dict]):
    """Replay trajectory calls + golden actions into two fresh envs.

    Returns (recomputed_db_match, diff_entries).  diff entry =
    {path, kind, predicted, gold} with kind in extra/missing/changed.
    """
    from tau2.registry import registry

    def new_env():
        env = registry.get_env_constructor(domain)(solo_mode=False)
        ist = task.initial_state
        env.set_state(
            initialization_data=ist.initialization_data if ist else None,
            initialization_actions=ist.initialization_actions if ist else None,
            message_history=list(ist.message_history or []) if ist else [],
            strict=False,
        )
        return env

    penv, genv = new_env(), new_env()
    _initial_db_hash = genv.get_db_hash()
    for c in calls:
        name = c["tool"]
        if not penv._has_tool(name):
            continue  # hallucinated tool: live env made no state change
        if not penv._is_mutating_tool(name):
            continue  # reads don't change state; skip replay like EnvEvaluator
        try:
            penv.make_tool_call(
                tool_name=name, requestor=c["requestor"], **(c["args"] or {})
            )
        except Exception:
            pass  # live env returned an error ToolMessage; no state change
    for a in task.evaluation_criteria.actions or []:
        try:
            genv.make_tool_call(
                tool_name=a.name, requestor=a.requestor, **(a.arguments or {})
            )
        except Exception:
            pass
    match = (penv.get_db_hash() == genv.get_db_hash()) and (
        penv.get_user_db_hash() == genv.get_user_db_hash()
    )
    diffs = structural_diff(penv.tools.db.model_dump(), genv.tools.db.model_dump())
    # A DB check is DEGENERATE when the golden actions themselves cannot
    # mutate the gold env (infeasible golden / read-only golden): gold DB ==
    # initial DB, so the check only ever penalizes EXTRA agent writes and
    # gives DB credit to an agent that did nothing.
    gold_db_unchanged = genv.tools.db.get_hash() == _initial_db_hash
    return match, diffs, gold_db_unchanged


def structural_diff(a, b, path=""):
    """Leaf-level diff; 'extra' = only predicted has it, 'missing' = only gold."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += structural_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": f"{path}[]", "kind": "changed",
                        "predicted": f"len={len(a)}", "gold": f"len={len(b)}"})
        for i, (x, y) in enumerate(zip(a, b)):
            out += structural_diff(x, y, f"{path}[{i}]")
    else:
        if a != b:
            kind = "extra" if b is None else ("missing" if a is None else "changed")
            out.append({"path": path, "kind": kind,
                        "predicted": json.dumps(a, ensure_ascii=False)[:120],
                        "gold": json.dumps(b, ensure_ascii=False)[:120]})
    return out


# ---------------------------------------------------------------------------
# Mechanical extraction
# ---------------------------------------------------------------------------

def extract_calls(tr: dict) -> list[dict]:
    """All tool calls (assistant + user) with status / error text."""
    msgs = tr.get("messages") or []
    calls = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        tcs = m.get("tool_calls") or []
        if tcs:
            results = []
            j = i + 1
            while j < len(msgs) and msgs[j].get("role") == "tool" \
                    and len(results) < len(tcs):
                results.append(msgs[j].get("content") or "")
                j += 1
            for k, tc in enumerate(tcs):
                res = results[k] if k < len(results) else None
                status = ("no_result" if res is None
                          else "error" if res.lstrip().lower().startswith("error")
                          else "ok")
                calls.append({
                    "role": m["role"],
                    "requestor": "user" if m["role"] == "user" else "assistant",
                    "tool": tc["name"],
                    "args": tc.get("arguments") or {},
                    "status": status,
                    "error": (res or "")[:200] if status == "error" else None,
                })
            i = j
            continue
        i += 1
    return calls


def detect_ending(tr: dict, calls: list[dict]) -> str:
    msgs = tr.get("messages") or []
    tail = " ".join((m.get("content") or "") for m in msgs[-4:])
    if "###STOP###" in tail or "###TRANSFER###" in tail:
        return "stop"
    for c in reversed(calls):
        if c["role"] == "assistant":
            if c["tool"] == "transfer_to_human_agents":
                return "transfer_tool"
            break
    return "truncated"


def golden_action_rows(tdef, calls, checks_by_id) -> list[dict]:
    rows = []
    for a in tdef.evaluation_criteria.actions or []:
        aj = json.loads(a.model_dump_json())
        want_role = "user" if aj["requestor"] == "user" else "assistant"
        cands = [c for c in calls if c["role"] == want_role and c["tool"] == aj["name"]]
        ok_cands = [c for c in cands if c["status"] == "ok"]
        pool = ok_cands or cands
        best = None
        if pool:
            def dscore(c):
                d = tau2_args_diff(aj.get("arguments") or {}, c["args"] or {})
                return -(len(d["wrong"]) + len(d["extra"]))
            best = max(((dscore(c), -i, c) for i, c in enumerate(pool)),
                       key=lambda t: (t[0], t[1]))[2]
        my_match = any(
            tau2_env_match(aj["name"], aj.get("arguments") or {},
                           c["tool"], c["args"],
                           compare_args=aj.get("compare_args"))
            for c in cands
        )
        diff = tau2_args_diff(aj.get("arguments") or {}, best["args"] or {}) \
            if best else None
        rows.append({
            "action_id": aj["action_id"],
            "requestor": aj["requestor"],
            "tool": aj["name"],
            "tool_type": checks_by_id.get(aj["action_id"], {}).get("tool_type"),
            "action_match": checks_by_id.get(aj["action_id"], {}).get("action_match"),
            "my_match": my_match,
            "attempted": best is not None,
            "attempt_ok": bool(best and best["status"] == "ok"),
            "attempt_error": best["error"] if best and best["status"] == "error" else None,
            "args_diff": diff,
            "n_calls_same_tool": len(cands),
            "expected_args": aj.get("arguments") or {},
        })
    return rows


def classify_action(a: dict, domain: str) -> dict | None:
    """Mechanical failure mode of one unmatched golden action."""
    if a["action_match"] or a["my_match"]:
        return None
    if not a["attempted"]:
        kind = ("transfer_never_done" if a["tool"] == "transfer_to_human_agents"
                else "write_never_done" if a["tool"] in WRITE_TOOLS[domain]
                else "read_never_done")
        return {"kind": kind, "tool": a["tool"], "action_id": a["action_id"],
                "detail": "golden action has no same-tool call in trajectory"}
    d = a["args_diff"] or {}
    wrong_entity = [w for w in d["wrong"] if w["key"] in ENTITY_KEYS]
    if wrong_entity:
        return {"kind": "wrong_entity", "tool": a["tool"],
                "action_id": a["action_id"], "detail": wrong_entity}
    if not d["wrong"] and d["extra"]:
        return {"kind": "extra_keys_only", "tool": a["tool"],
                "action_id": a["action_id"], "detail": d["extra"]}
    if d["wrong"]:
        return {"kind": "wrong_value", "tool": a["tool"],
                "action_id": a["action_id"], "detail": d["wrong"]}
    if d["missing"]:
        return {"kind": "golden_key_ignored", "tool": a["tool"],
                "action_id": a["action_id"], "detail": d["missing"]}
    if not a["attempt_ok"]:
        return {"kind": "attempt_error", "tool": a["tool"],
                "action_id": a["action_id"], "detail": a["attempt_error"]}
    return {"kind": "unexplained", "tool": a["tool"], "action_id": a["action_id"],
            "detail": "attempted ok-looking call but env match false"}


def diff_summary(diffs: list[dict]) -> dict:
    by_kind = Counter(d["kind"] for d in diffs)
    tables = Counter(d["path"].split(".")[1] if d["path"].startswith(".") is False
                     and "." in d["path"] else d["path"] for d in diffs)
    return {"by_kind": dict(by_kind), "by_table": dict(tables)}


def extract(tr: dict, tdef, domain: str) -> dict:
    calls = extract_calls(tr)
    ri = tr.get("reward_info") or {}
    checks_by_id = {c["action"]["action_id"]: c for c in ri.get("action_checks") or []}
    actions = golden_action_rows(tdef, calls, checks_by_id)
    db_match_recomputed, diffs, gold_db_unchanged = replay_db(domain, tdef, calls)
    nls = []
    for n in ri.get("nl_assertions") or []:
        nls.append({
            "assertion": n.get("nl_assertion"),
            "met": n.get("met"),
            "judge_error": (n.get("justification") == "judge parse error"),
            "justification": (n.get("justification") or "")[:200],
        })
    golden_tools = {a["tool"] for a in actions}
    write_calls = [c for c in calls if c["role"] == "assistant"
                   and c["tool"] in WRITE_TOOLS[domain] and c["status"] == "ok"]
    extra_writes = [
        {"tool": c["tool"], "args": c["args"]}
        for c in write_calls if c["tool"] not in golden_tools
    ]
    return {
        "calls": calls,
        "actions": actions,
        "db_match_recomputed": db_match_recomputed,
        "db_match_env": (ri.get("db_check") or {}).get("db_match"),
        "gold_db_unchanged": gold_db_unchanged,
        "db_diffs": diffs,
        "nl_checks": nls,
        "ending": detect_ending(tr, calls),
        "n_msgs": len(tr.get("messages") or []),
        "n_asst": sum(1 for m in (tr.get("messages") or []) if m["role"] == "assistant"),
        "n_user": sum(1 for m in (tr.get("messages") or []) if m["role"] == "user"),
        "n_errors": sum(1 for c in calls if c["status"] == "error"),
        "errors": [f"{c['tool']}: {c['error']}" for c in calls if c["status"] == "error"],
        "extra_writes": extra_writes,
        "transfer_called": any(c["tool"] == "transfer_to_human_agents"
                               for c in calls if c["role"] == "assistant"),
    }


# ---------------------------------------------------------------------------
# Mechanical classification (per requested taxonomy)
# ---------------------------------------------------------------------------

def classify(ext: dict, tr: dict) -> dict:
    domain = RUNS.get(tr.get("_run"), "airline")
    causes = Counter()
    ev = {}
    action_failures = [classify_action(a, domain) for a in ext["actions"]]
    action_failures = [f for f in action_failures if f]
    db_ok = ext["db_match_env"] is True

    if action_failures:
        ev["action_failures"] = action_failures
        for f in action_failures:
            causes[f["kind"]] += 1

    if not db_ok:
        ds = diff_summary(ext["db_diffs"])
        ev["db_diff_summary"] = ds
        if ext["extra_writes"]:
            ev["extra_writes"] = ext["extra_writes"]
            causes["unrequested_write"] += 1
        if any(f["kind"] == "write_never_done" for f in action_failures):
            causes["missing_write_action"] += 1
    else:
        causes["db_ok"] += 1

    judge_errs = [n for n in ext["nl_checks"] if n["judge_error"]]
    nl_fails = [n for n in ext["nl_checks"] if n["met"] is False]
    if ext["nl_checks"]:
        ev["nl_checks"] = ext["nl_checks"]
        if nl_fails and len(judge_errs) == len(nl_fails):
            causes["nl_judge_artifact"] += 1
        elif nl_fails:
            causes["nl_failed"] += 1

    if ext["ending"] == "truncated":
        causes["truncated"] += 1
        ev["ending"] = "truncated"
    return {"causes": dict(causes), "evidence": ev,
            "action_failures": action_failures}


# ---------------------------------------------------------------------------
# Human-reviewed root causes for the 15 v100 failures (each backed by
# transcript quotes / DB-replay diffs listed in DOMAIN-CENSUS.md; the
# mechanical classes above were cross-checked by reading every transcript).
# Taxonomy: wrong_entity / missing_step / policy_violation / user_simulator /
# truncation / detail_only / judge_artifact / broken_task / multi.
# ---------------------------------------------------------------------------

MANUAL_CLASS = {
    # ---- v100-airline (score = pure final-DB equality) ----
    ("v100-airline", "12"): {
        "primary": "policy_violation",
        "note": "refused the single-passenger in-place cabin change (correct, "
                "msg16) but then OFFERED and executed the workaround the task "
                "tests against: booked a new one-way business reservation "
                "HATHAT for Noah, consuming certificate_6730850 ($250) and 1 "
                "business seat per flight; golden = only the free baggage "
                "update on YAX4DR (which the agent did do)",
    },
    ("v100-airline", "14"): {
        "primary": "missing_step",
        "note": "framed the basic-economy->business change as an in-place "
                "modification (single payment method, no certificates) and "
                "abandoned when the user balked at $2,046 on one card; golden "
                "path = cancel K1NW8N + book_reservation (certificates "
                "allowed on bookings); neither golden write ever attempted "
                "(cancel_reservation / book_reservation 0 calls)",
    },
    ("v100-airline", "18"): {
        "primary": "policy_violation",
        "note": "all 5 golden downgrades exact-matched; one extra "
                "update_reservation_baggages on JG7FMM ($50 nonfree-bag fee, "
                "user verbally accepted in msg69) that the golden DB does not "
                "contain -> nonfree_baggages 1 vs 0 + extra payment entry",
    },
    ("v100-airline", "21"): {
        "primary": "multi",
        "note": "wrong_entity x2: (a) return flights: picked HAT084+HAT266 "
                "(arrive 16:00, 12h door-to-door) instead of golden "
                "HAT290+HAT175 (arrive 20:00, 6h total) — task asks for "
                "'fastest including stopover', i.e. shortest duration; agent "
                "optimized arrival time. IDENTICAL wrong pair in "
                "airline-sample run (stable model error). (b) payment: user "
                "told agent to use the $6 gift_card_7480005, golden charges "
                "$59 to gift_card_6276644 — user-simulator instruction "
                "conflicts with golden (with correct pricier flights the $6 "
                "card cannot cover, so a compliant agent cannot hit golden "
                "payment either)",
    },
    # ---- v100-retail (score = DB x NL_ASSERTION; judge = remapped
    #      glm-5.3-flash, parse failure -> met=False) ----
    ("v100-retail", "12"): {
        "primary": "policy_violation",
        "note": "asserted 'a human agent would not be able to change it "
                "either' (msg14, unverifiable claim) and processed the "
                "return to the Visa card instead of transferring the PayPal "
                "request; golden = reads + transfer_to_human_agents, NO "
                "return write (extra return_items + credit_card refund on "
                "#W5490111)",
    },
    ("v100-retail", "100"): {
        "primary": "wrong_entity",
        "note": "modify_pending_order_items: picked wrong replacement variant "
                "for the tee (new_item_ids[1] 3541421151 'graphic' $193.79 "
                "instead of golden 6956751343 'custom' $217.06); payment "
                "diff 45.65 vs 68.92; stable fail (same wrong_value in "
                "retail-sample)",
    },
    ("v100-retail", "103"): {
        "primary": "judge_artifact",
        "note": "all 4 golden actions done (DB green). NL judge parse error "
                "-> met=False. Assertion demands tracking number 286422338955 "
                "(order #W1154986, the cancelled order) but the user-simulator "
                "path only ever asked about #W6239298, whose tracking "
                "(682308736931) the agent correctly provided -> assertion "
                "unreachable in this path; would likely still fail with a "
                "working judge (task-fragile NL assertion)",
    },
    ("v100-retail", "104"): {
        "primary": "judge_artifact",
        "note": "all 5 golden actions done (DB green) AND assistant told the "
                "user tracking 286422338955 verbatim (msg48) -> assertion "
                "met; judge parse error is the sole failure cause. Clean "
                "flip candidate. (retail-sample: same task failed with "
                "db=False - different path)",
    },
    ("v100-retail", "105"): {
        "primary": "broken_task",
        "note": "golden exchange itself ERRORS in the env ('Insufficient gift "
                "card balance to pay for the price difference': card $17 < "
                "$21.10 owed) -> gold DB never changes from initial -> DB "
                "check degenerate; agent correctly computed the shortfall, "
                "refused to process, offered alternatives/transfer. "
                "Unwinnable as authored (NL assertion demands the exchange "
                "that the DB forbids); judge parse error also recorded",
    },
    ("v100-retail", "106"): {
        "primary": "judge_artifact",
        "note": "single golden exchange processed exactly (DB green, final "
                "summary matches golden item swap); judge parse error is the "
                "sole failure cause. Clean flip candidate (also "
                "judge-error-failed in retail-sample)",
    },
    ("v100-retail", "107"): {
        "primary": "wrong_entity",
        "note": "exchange_delivered_order_items on #W1304208 set "
                "new_item_ids[0] = 1615379700 = the ORIGINAL item id (no-op "
                "exchange, price diff 0.00) instead of golden 8106223139 "
                "(-$4.77); second order's exchange matched. Option-matrix "
                "selection failure",
    },
    ("v100-retail", "108"): {
        "primary": "user_simulator",
        "note": "agent verified order, quoted exact refund ($346.93 to "
                "PayPal, nl assertion 'tell refund amount $346.93' judged "
                "met) but the user simulator put approval and ###STOP### in "
                "the SAME message (msg15) -> simulation ended before the "
                "agent could call return_delivered_order_items; DB never "
                "mutated. Sample run failed the same way (user error loop "
                "path)",
    },
    ("v100-retail", "110"): {
        "primary": "multi",
        "note": "item modification on #W1603792 done; both address writes "
                "never done. User insisted the system already knew the new "
                "address (tablet-order story) and refused to state it; agent "
                "checked the system, found the derivable target (760 Elm "
                "Avenue = golden address) but never PROPOSED it, so the "
                "user's stubbornness produced a deadlock. Golden address "
                "modifies #W1092119 to 760 Elm ( Suite 564, 77034). Sample "
                "run passed (user stated the address there)",
    },
    ("v100-retail", "111"): {
        "primary": "judge_artifact",
        "note": "all 3 golden writes done (DB green; final summary: address "
                "updated, laptop updated, watch refund); judge parse error "
                "sole cause. Clean flip candidate (retail-sample: PASSED "
                "when judge worked)",
    },
    ("v100-retail", "113"): {
        "primary": "judge_artifact",
        "note": "both pending orders cancelled with refunds (DB green; final "
                "summary matches); judge parse error sole cause. Clean flip "
                "candidate (also judge-error-failed in retail-sample)",
    },
    # ---- sample-only fails worth labeling ----
    ("airline-sample", "21"): {
        "primary": "wrong_entity",
        "note": "IDENTICAL wrong flight pair and payment card as v100-21 "
                "(stable across runs)",
    },
    ("airline-sample", "18"): {
        "primary": "truncation",
        "note": "reward_info: 'Termination reason: max_steps' - ran under "
                "the pre-v9 50-step cap; transcript ends mid-flow",
    },
    ("airline-sample", "23"): {
        "primary": "truncation",
        "note": "'Termination reason: max_steps' (50-step cap era)",
    },
    ("airline-sample", "24"): {
        "primary": "truncation",
        "note": "'Termination reason: max_steps' (50-step cap era)",
    },
    ("retail-sample", "10"): {
        "primary": "policy_violation",
        "note": "same family as v100-12: transferred (matched) but ALSO "
                "processed returns on both orders (#W5490111 to credit card, "
                "#W7387996 to paypal) that golden does not contain",
    },
}

# ---------------------------------------------------------------------------
# Task-definition features (retail "high-numbered harder" hypothesis)
# ---------------------------------------------------------------------------

def task_features(tdef, domain: str) -> dict:
    acts = tdef.evaluation_criteria.actions or []
    tools = [a.name for a in acts]
    writes = [t for t in tools if t in WRITE_TOOLS[domain]]
    entity_ids = set()
    for a in acts:
        for k in ENTITY_KEYS:
            v = (getattr(a, "arguments", None) or {}).get(k)
            if v is None:
                continue
            if isinstance(v, list):
                entity_ids.update(str(x) for x in v)
            else:
                entity_ids.add(str(v))
    combos = {
        "has_return_or_exchange": any(
            t in ("return_delivered_order_items", "exchange_delivered_order_items")
            for t in tools),
        "has_modify_or_cancel": any(
            t in ("modify_pending_order_items", "modify_pending_order_address",
                  "modify_pending_order_payment", "modify_user_address",
                  "cancel_pending_order") for t in tools),
        "spans_multiple_orders": len([e for e in entity_ids
                                      if str(e).startswith("#")]) >= 2,
    }
    return {
        "n_golden_actions": len(acts),
        "n_distinct_tools": len(set(tools)),
        "n_write_actions": len(writes),
        "n_entity_ids": len(entity_ids),
        **combos,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_results(run: str) -> dict:
    path = MAIN / f"results-{run}.jsonl"
    out = {}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        out[d["task"]] = d
    return out


def telecom_scan() -> dict:
    """rsi-g1 / rsi-smoke telecom transcripts: any failure to attribute?"""
    out = {}
    for label in ("rsi-g1", "rsi-smoke"):
        tdir = MAIN / "transcripts" / label
        rows = []
        if tdir.exists():
            for f in sorted(tdir.glob("*.json")):
                d = json.loads(f.read_text())
                rows.append({"task": d.get("task") or f.stem,
                             "reward": d.get("reward")})
        out[label] = {"n": len(rows),
                      "n_fail": sum(1 for r in rows if r["reward"] < 1.0)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="one run label")
    ap.add_argument("--task", default=None, help="one task id (with --run)")
    ap.add_argument("--full", action="store_true", help="include call list")
    args = ap.parse_args()

    tdefs = {dom: {t.id: t for t in __import__("tau2.run", fromlist=["get_tasks"])
                   .get_tasks(dom)}
             for dom in set(RUNS.values())}

    agree = Counter()
    rows = []
    for run, domain in RUNS.items():
        if args.run and run != args.run:
            continue
        results = load_results(run)
        for tid in sorted(results, key=lambda x: (len(x), x)):
            if args.task and tid != args.task:
                continue
            tr_path = MAIN / "transcripts" / run / f"{tid}.json"
            if not tr_path.exists():
                continue
            tr = json.loads(tr_path.read_text())
            tr["_run"] = run
            tdef = tdefs[domain][tid]
            ext = extract(tr, tdef, domain)
            for a in ext["actions"]:
                if a["action_match"] is not None:
                    agree["agree" if a["action_match"] == a["my_match"]
                          else "differ"] += 1
            cls = classify(ext, tr)
            passed = tr.get("reward", 0.0) >= 1.0
            row = {
                "run": run, "domain": domain, "task": tid,
                "reward": tr.get("reward"),
                "seconds": tr.get("seconds"),
                "passed": passed,
                "db_match_env": ext["db_match_env"],
                "db_match_recomputed": ext["db_match_recomputed"],
                "gold_db_unchanged": ext["gold_db_unchanged"],
                "reward_breakdown": (tr.get("reward_info") or {}).get("reward_breakdown"),
                "ending": ext["ending"],
                "n_msgs": ext["n_msgs"], "n_asst": ext["n_asst"],
                "n_user": ext["n_user"], "n_tool_errors": ext["n_errors"],
                "errors": ext["errors"],
                "transfer_called": ext["transfer_called"],
                "features": task_features(tdef, domain),
                "causes": cls["causes"],
                "evidence": cls["evidence"],
                "actions": [
                    {k: a[k] for k in ("action_id", "requestor", "tool",
                                       "tool_type", "action_match", "my_match",
                                       "attempted", "attempt_ok", "attempt_error",
                                       "args_diff", "n_calls_same_tool")}
                    for a in ext["actions"]
                ],
                "db_diffs": ext["db_diffs"],
                "extra_writes": ext["extra_writes"],
                "nl_checks": ext["nl_checks"],
                "manual": MANUAL_CLASS.get((run, tid)) if not passed else None,
            }
            if args.full:
                row["calls"] = [
                    {k: c[k] for k in ("role", "tool", "args", "status", "error")}
                    for c in ext["calls"]
                ]
            rows.append(row)

    if args.task:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return

    out = HERE / "census-domains.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = agree["agree"] + agree["differ"]
    print(f"wrote {out} ({len(rows)} rows)")
    print(f"env action_match re-derivation agreement: {agree['agree']}/{tot}")

    # ---- failure classification summary ----
    degen_rows = [r for r in rows if r["gold_db_unchanged"]]
    degen_ids = [r["run"] + "/" + r["task"] for r in degen_rows]
    print(f"rows with degenerate DB check (golden actions mutate nothing): "
          f"{len(degen_rows)} -> {degen_ids}")
    for run in RUNS:
        rrows = [r for r in rows if r["run"] == run]
        fails = [r for r in rrows if not r["passed"]]
        print(f"\n=== {run}: {len(rrows) - len(fails)} pass / {len(fails)} fail ===")
        for r in fails:
            mech = " ".join(f"{k}x{v}" for k, v in sorted(r["causes"].items()))
            man = (r.get("manual") or {}).get("primary", "?")
            print(f"  {r['task']:>4} db={r['db_match_env']} end={r['ending']:13} "
                  f"| {mech} | manual={man}")

    # ---- stability: sample vs v100 ----
    print("\n=== stability (sample vs v100) ===")
    for dom in ("airline", "retail"):
        s = {r["task"] for r in rows
             if r["domain"] == dom and r["run"] == f"{dom}-sample"
             and not r["passed"]}
        v = {r["task"] for r in rows
             if r["domain"] == dom and r["run"] == f"v100-{dom}"
             and not r["passed"]}
        stable, only_s, only_v = s & v, s - v, v - s
        print(f"{dom}: sample fails {sorted(s, key=int)}")
        print(f"{dom:>7} v100 fails {sorted(v, key=int)}")
        print(f"        stable-fail(both) {sorted(stable, key=int)}  "
              f"sample-only {sorted(only_s, key=int)}  v100-only {sorted(only_v, key=int)}")

    # ---- retail size hypothesis ----
    print("\n=== retail: task size vs outcome ===")
    ret = [r for r in rows if r["domain"] == "retail"]
    for lo, hi in ((0, 13), (100, 113)):
        grp = [r for r in ret if lo <= int(r["task"]) <= hi]
        by_run = {}
        for r in grp:
            by_run.setdefault(r["run"], []).append(r)
        for run, rs in sorted(by_run.items()):
            npass = sum(1 for r in rs if r["passed"])
            avg_acts = sum(r["features"]["n_golden_actions"] for r in rs) / len(rs)
            print(f"  ids {lo}-{hi} {run}: {npass}/{len(rs)} pass, "
                  f"avg golden actions {avg_acts:.1f}")
    # pass rate by n_golden_actions bucket, per run
    for run in sorted({r["run"] for r in ret}):
        buckets = {}
        for r in (x for x in ret if x["run"] == run):
            b = r["features"]["n_golden_actions"]
            p, n = buckets.get(b, (0, 0))
            buckets[b] = (p + (1 if r["passed"] else 0), n + 1)
        print(f"  {run}: pass-rate by golden-action count: " + ", ".join(
            f"{b}a {p}/{n}" for b, (p, n) in sorted(buckets.items())))

    # ---- telecom scan ----
    print("\n=== telecom rsi transcripts ===")
    for label, info in telecom_scan().items():
        print(f"  {label}: {info['n']} transcripts, {info['n_fail']} failures")
        if info["n_fail"] == 0:
            print(f"    -> no failure samples to attribute")


if __name__ == "__main__":
    main()
