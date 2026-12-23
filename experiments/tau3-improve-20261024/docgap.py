#!/usr/bin/env python3
"""Offline document-gap analysis: WHY were the needed KB documents not retrieved?

Third stage of the banking_knowledge failure trilogy, fully offline (zero model
calls, read-only on transcripts/results):

  census.py       -> WHAT failed per task (A missing-doc / B tool-never / C args)
  guard_replay.py -> what a deterministic call guard would intercept
  docgap.py       -> for every golden agent-side action targeting a discoverable
                     tool: was the KB document that NAMES that tool ever (a)
                     searched for before the point of need, (b) ranked inside
                     what the retriever returned, (c) shown to the agent by the
                     harness summarizer, (d) still in the agent's context view
                     at the moment of need?  The first funnel stage that failed
                     classifies the gap:

    never_searched      no KB_search call at all before the point of need
    query_miss          searches happened but the naming doc never ranks in the
                        top 200 of any of them (BM25 replay over the same
                        corpus, order, tokenization and scorer tau2 uses)
    cut_by_k            best pre-need replay rank is in (10, 200]: inside
                        retrieval reach but beyond the fixed top-10 the bm25
                        variant returns (KB_search has no k parameter; pipeline
                        top_k=10, so neither agent nor harness chose it)
    dropped_by_harness  doc WAS in a raw result the agent received, but the
                        tool name never reached the agent's working view:
                        the adapter's per-document summary cap cut the naming
                        text (summarization_cut), or the 60k-char context trim
                        evicted the result before the point of need
                        (context_evicted)
    retrieved_unused    the naming doc's tool name was in the agent's view at
                        the point of need and the tool was still never
                        established
    established         (control) the tool was successfully unlocked/given/
                        called somewhere in the session
    no_naming_doc       no document in the corpus names the tool (does not
                        occur in banking_knowledge: verified for all 43 tools)

A tool's class is the BEST (funnel-furthest) stage reached by ANY of its
naming documents; per-document classes are also recorded.

Method facts verified in the installed tau2 source (file:line):
  - official run used retrieval variant "bm25" (run_dev.py --retrieval default;
    tau2/runner/build.py:344-350 -> environment get_environment
    retrieval_variant). Its KB_search(query) has NO k parameter
    (tau2/domains/banking_knowledge/retrieval_mixins.py:63-74) and the variant
    fixes top_k=10 (tau2/domains/banking_knowledge/retrieval.py:304
    PipelineSpec default; :562-568 bm25 registry entry), applied by
    BM25Retriever.retrieve (tau2/knowledge/retrievers/bm25_retriever.py:42-47).
  - corpus: doc.content tokenized `text.lower().split()` in
    knowledge_base.documents.values() order (tau2/knowledge/
    document_preprocessors/bm25_indexer.py:39-43; docs built in
    tau2/domains/banking_knowledge/retrieval.py:145-156). Scorer:
    rank_bm25.BM25Okapi, query tokenized `query.lower().split()`, stable
    descending sort (bm25_indexer.py:40, bm25_retriever.py:39-47).
  - harness visibility: every KB result passes _summarize_kb_search
    (benchmarks/tau3bench/adapter.py:730-796; per-doc cap 1200 chars, 1800 for
    procedure-looking docs; the `ID: doc_...` line is dropped, title + content
    prefix kept), and the brain's view is trimmed by
    _trim_messages_for_context (adapter.py:798-866; 60k chars / 60 messages).
    Both are deterministic pure functions of the raw text; this replay calls
    those exact static methods instead of reimplementing them.
  - user-side tool calls and their results never pass through the agent
    (tau2 orchestrator routes user->env->user; same visibility rule as
    guard_replay.build_events).

Reproducibility: re-running regenerates docgap.jsonl next to this script
byte-for-byte (verified). Transcripts/results are read-only and live only in
the checkout that made the official run; point SWAYBOT_TAU3_DIR there when
running from a worktree. census-v100.jsonl (committed) is joined for labels.

Usage:
  python docgap.py                 # write docgap.jsonl + print summary
  python docgap.py --task task_018 # dump one task's full detail
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # import census.py next to this script

os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    ),
)
sys.path.insert(0, str(HERE.parents[1]))  # worktree repo root

import census  # noqa: E402  (shared helpers + transcript paths)

# adapter static replay targets (imported read-only; harness is NOT modified)
from benchmarks.tau3bench.adapter import SwayBotHalfDuplexAgent  # noqa: E402
from benchmarks.tau3bench._helpers import summarize_tool_content  # noqa: E402

SUMMARIZE_KB = SwayBotHalfDuplexAgent._summarize_kb_search
TRIM_VIEW = SwayBotHalfDuplexAgent._trim_messages_for_context

_HARNESS_K = 10          # bm25-variant pipeline top_k (KB_search has no k arg)
_RANK_DEPTH = 200        # replay ranking depth for cut_by_k vs query_miss

TARGET_ARG_KEYS = ("agent_tool_name", "discoverable_tool_name")
WRAPPERS = {
    "unlock_discoverable_agent_tool",
    "call_discoverable_agent_tool",
    "give_discoverable_user_tool",
    "call_discoverable_user_tool",
}

CLASS_ORDER = [
    "established",
    "retrieved_unused",
    "dropped_by_harness",
    "cut_by_k",
    "query_miss",
    "never_searched",
    "no_naming_doc",
]
CLASS_RANK = {c: i for i, c in enumerate(CLASS_ORDER)}

FAMILY_OF = {
    "never_searched": "search_trigger",
    "query_miss": "query_or_ranking",
    "cut_by_k": "retrieval_k",
    "dropped_by_harness": "harness_drop",
    "retrieved_unused": "execution_after_retrieval",
    "no_naming_doc": "unknown",
    "established": None,
}


# ---------------------------------------------------------------------------
# BM25 replay (same corpus, order, tokenization, scorer as production)
# ---------------------------------------------------------------------------

def build_replay_index():
    """Build BM25Okapi exactly like tau2's create_bm25_retrieval_pipeline."""
    from rank_bm25 import BM25Okapi
    from tau2.domains.banking_knowledge.environment import get_knowledge_base
    from tau2.domains.banking_knowledge.retrieval import get_or_create_docs

    kb = get_knowledge_base()
    docs = get_or_create_docs(kb)  # {"id","text","title"} in documents order
    corpus = [d["text"].lower().split() for d in docs]
    doc_ids = [d["id"] for d in docs]
    bm25 = BM25Okapi(corpus)
    content_by_id = {d["id"]: d["text"] for d in docs}

    def rank(query: str, depth: int = _RANK_DEPTH) -> list[str]:
        # mirrors BM25Retriever.retrieve (bm25_retriever.py:39-47)
        scores = bm25.get_scores(query.lower().split())
        idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [doc_ids[i] for i in idx[: min(depth, len(doc_ids))]]

    return rank, content_by_id


# ---------------------------------------------------------------------------
# transcript -> session events (agent-visible view + call/result pairing)
# ---------------------------------------------------------------------------

def walk_session(messages: list[dict]) -> dict:
    """One pass over a transcript producing everything docgap needs.

    events      ordered agent-visible turns mirroring the adapter's
                state.messages (KB results summarized, user-side calls skipped)
    kb_searches every KB_search call: msg_index, query, raw result, doc ids in
                result order, and the exact summarized text the agent received
    calls       every tool call (both sides): role, name, args, status, index
    """
    events: list[dict] = []
    kb_searches: list[dict] = []
    calls: list[dict] = []
    unpaired = 0
    i, n = 0, len(messages)
    call_seq = 0
    while i < n:
        m = messages[i]
        tcs = m.get("tool_calls") or []
        role = m["role"]
        if tcs:
            results = []
            j = i + 1
            while j < n and messages[j].get("role") == "tool" and len(results) < len(tcs):
                results.append(messages[j].get("content") or "")
                j += 1
            unpaired += len(tcs) - len(results)
            if role == "assistant":
                events.append({
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {
                            "id": f"call_{call_seq + k}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc.get("arguments") or {}),
                            },
                        }
                        for k, tc in enumerate(tcs)
                    ],
                    "msg_index": i,
                })
            for k, tc in enumerate(tcs):
                call_seq += 1
                res = results[k] if k < len(results) else None
                is_err = bool(res is not None
                              and res.lstrip().lower().startswith("error"))
                calls.append({
                    "role": role, "name": tc["name"],
                    "args": tc.get("arguments") or {}, "msg_index": i,
                    "status": ("no_result" if res is None
                               else ("error" if is_err else "ok")),
                })
                if (tc["name"].startswith("KB_search")
                        and res is not None and not is_err):
                    kb_searches.append({
                        "msg_index": i,
                        "seq": len(kb_searches),
                        "query": str((tc.get("arguments") or {}).get("query", "")),
                        "k_requested": (tc.get("arguments") or {}).get("k"),
                        "raw": res,
                        "doc_ids": census.DOC_ID_RE.findall(res),
                        "shown": SUMMARIZE_KB(res),
                    })
            if role == "assistant":
                for k, res in enumerate(results):
                    if res is None:
                        continue
                    tool_name = tcs[k]["name"] if k < len(tcs) else ""
                    is_kb = tool_name.startswith("KB_search")
                    content = (SUMMARIZE_KB(res) if is_kb
                               else summarize_tool_content(tool_name, res))
                    events.append({
                        "role": "tool",
                        "tool_call_id": f"call_{call_seq - len(tcs) + k}",
                        "content": content,
                        "is_kb": is_kb,
                        "msg_index": i + 1 + k,
                    })
            i = j
            continue
        if role in ("assistant", "user"):
            events.append({"role": role, "content": m.get("content") or "",
                           "msg_index": i})
        i += 1
    return {"events": events, "kb_searches": kb_searches, "calls": calls,
            "unpaired": unpaired}


def agent_targets(calls: list[dict]) -> list[dict]:
    """Agent-side calls that name a discoverable tool target, in order."""
    out = []
    for c in calls:
        if c["role"] != "assistant" or c["name"] not in WRAPPERS:
            continue
        for key in TARGET_ARG_KEYS:
            v = c["args"].get(key)
            if v:
                out.append({**c, "target": str(v).strip()})
                break
    return out


def established_tools(calls: list[dict]) -> set[str]:
    """Discoverable tools successfully established anywhere in the session:
    an ok agent unlock/give, or an ok call of the tool from either side."""
    ok: set[str] = set()
    for c in calls:
        if c["status"] != "ok":
            continue
        if c["name"] in ("unlock_discoverable_agent_tool",
                         "give_discoverable_user_tool"):
            for key in TARGET_ARG_KEYS:
                v = c["args"].get(key)
                if v:
                    ok.add(str(v).strip())
        elif c["name"] in ("call_discoverable_agent_tool",
                           "call_discoverable_user_tool"):
            for key in TARGET_ARG_KEYS:
                v = c["args"].get(key)
                if v:
                    ok.add(str(v).strip())
    return ok


def view_at(events: list[dict], msg_index: int, strict: bool = False) -> str:
    """The agent's working view (post-trim) as text, at a transcript index.

    strict=True excludes the event AT *msg_index* itself (what the agent saw
    when DECIDING the action taken at that index, before emitting it).
    """
    limit = msg_index - 1 if strict else msg_index
    upto = [{"role": e["role"], "content": e.get("content"),
             "tool_calls": e.get("tool_calls"),
             "tool_call_id": e.get("tool_call_id")}
            for e in events if e["msg_index"] <= limit]
    view = TRIM_VIEW(upto)
    parts = []
    for m in view:
        if isinstance(m.get("content"), str):
            parts.append(m["content"])
        for tc in m.get("tool_calls") or []:
            parts.append(str(tc.get("function", {}).get("arguments", "")))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# per-task analysis
# ---------------------------------------------------------------------------

def analyze_task(transcript: dict, tdef, rank_fn, naming_docs_of) -> dict:
    messages = transcript.get("messages") or []
    sess = walk_session(messages)
    attempts = agent_targets(sess["calls"])  # agent-side attempts (transcript)
    established = established_tools(sess["calls"])
    kbs = sess["kb_searches"]
    n_msgs = len(messages)

    # BM25 replay fidelity: top-10 of each search vs the actual raw result
    fidelity_checks = [rank_fn(k["query"])[:_HARNESS_K] == k["doc_ids"]
                       for k in kbs]

    # per-query full ranking (one replay per query, shared across tools)
    ranked = {k["seq"]: rank_fn(k["query"]) for k in kbs}

    # golden action ids per target tool (agent-side golden actions ONLY;
    # user-side golden calls are not the agent's retrieval responsibility)
    actions = [json.loads(a.model_dump_json())
               for a in (tdef.evaluation_criteria.actions or [])]
    golden_by_tool: dict[str, list[str]] = {}
    for aj in actions:
        if (aj.get("requestor") or "assistant") == "user":
            continue
        for key in TARGET_ARG_KEYS:
            v = (aj.get("arguments") or {}).get(key)
            if v:
                golden_by_tool.setdefault(str(v).strip(), []).append(
                    aj["action_id"])
    required_docs = set(getattr(tdef, "required_documents", None) or [])

    # agent attempts aimed at tools no golden action requires (hallucinated or
    # extra unlock/give/call targets) - diagnostic, not a doc gap
    extra_attempt_tools = sorted({
        t["target"] for t in attempts if t["target"] not in golden_by_tool
    })

    non_kb_text = "\n".join(
        (e.get("content") or "") for e in sess["events"]
        if e["role"] == "user" or (e["role"] == "tool" and not e.get("is_kb"))
    )

    rank_all: dict[str, tuple[int, str]] = {}
    for k in kbs:
        for pos, did in enumerate(ranked[k["seq"]], 1):
            if did not in rank_all or pos < rank_all[did][0]:
                rank_all[did] = (pos, k["query"])

    needed = []
    for tool in sorted(golden_by_tool):
        need = point_of_need(attempts, tool, n_msgs)
        need_idx = need["msg_index"]
        queries_before = [k for k in kbs if k["msg_index"] < need_idx]

        rank_before: dict[str, tuple[int, str]] = {}
        for k in queries_before:
            for pos, did in enumerate(ranked[k["seq"]], 1):
                if did not in rank_before or pos < rank_before[did][0]:
                    rank_before[did] = (pos, k["query"])

        # what the agent saw when deciding the action at the point of need:
        # strictly before the attempt message, so the attempt's own arguments
        # can never masquerade as "the doc was seen"
        vtext = view_at(sess["events"], need_idx,
                        strict=(need["kind"] == "first_attempt")) if kbs else ""

        docs_out = []
        for did in naming_docs_of.get(tool, []):
            in_raw_before = any(did in k["doc_ids"] and k["msg_index"] < need_idx
                                for k in kbs)
            first_kb = next((k for k in kbs if did in k["doc_ids"]), None)
            shown = bool(first_kb is not None and tool in first_kb["shown"])
            rb = rank_before.get(did)
            ra = rank_all.get(did)
            d = {
                "doc_id": did,
                "in_required_documents": did in required_docs,
                "in_raw_before_need": in_raw_before,
                "in_raw_any": any(did in k["doc_ids"] for k in kbs),
                "tool_name_in_shown_at_receipt": shown,
                "tool_name_in_view_at_need": (tool in vtext
                                              if in_raw_before else None),
                "best_rank_before_need": rb[0] if rb else None,
                "best_rank_query_before_need": rb[1] if rb else None,
                "best_rank_any": ra[0] if ra else None,
            }
            if tool in established:
                d["docgap_class"] = "established"
            elif d["in_raw_before_need"] and shown \
                    and d["tool_name_in_view_at_need"]:
                d["docgap_class"] = "retrieved_unused"
            elif d["in_raw_before_need"] and shown:
                d["docgap_class"] = "dropped_by_harness"
                d["harness_mechanism"] = "context_evicted"
            elif d["in_raw_before_need"]:
                d["docgap_class"] = "dropped_by_harness"
                d["harness_mechanism"] = "summarization_cut"
            elif (d["best_rank_before_need"] or 10**9) <= _RANK_DEPTH:
                d["docgap_class"] = "cut_by_k"
            elif queries_before:
                d["docgap_class"] = "query_miss"
            else:
                d["docgap_class"] = "never_searched"
            docs_out.append(d)

        if tool in established:
            tool_class = "established"
        elif not docs_out:
            tool_class = "no_naming_doc"
        else:
            tool_class = min((x["docgap_class"] for x in docs_out),
                             key=lambda c: CLASS_RANK[c])

        channels = []
        if any(tool in k["shown"] for k in kbs):
            channels.append("kb_result")
        if tool in non_kb_text:
            channels.append("user_or_other_tool_text")

        needed.append({
            "tool": tool,
            "action_ids": sorted(golden_by_tool[tool]),
            "established": tool in established,
            "agent_attempts": [
                {"name": x["name"], "msg_index": x["msg_index"],
                 "status": x["status"]}
                for x in attempts if x["target"] == tool
            ],
            "point_of_need": need,
            "naming_docs": [x["doc_id"] for x in docs_out],
            "doc_classes": dict(Counter(x["docgap_class"] for x in docs_out)),
            "tool_docgap_class": tool_class,
            "tool_name_channels": channels,
            "n_queries_before_need": len(queries_before),
            "n_queries_total": len(kbs),
            "docs": docs_out,
        })

    non_established = [x for x in needed if not x["established"]]
    all_ret = None
    all_ret_strict = None
    if needed:
        all_ret = all(any(x["in_raw_any"] for x in n["docs"]) for n in needed)
        all_ret_strict = (all(any(x["in_raw_before_need"] for x in n["docs"])
                              for n in non_established)
                          if non_established else None)

    return {
        "n_msgs": n_msgs,
        "n_kb_searches": len(kbs),
        "kb_queries": [
            {"seq": k["seq"], "query": k["query"], "k": k["k_requested"],
             "k_effective": _HARNESS_K, "msg_index": k["msg_index"]}
            for k in kbs
        ],
        "unpaired_tool_results": sess["unpaired"],
        "replay_fidelity": {
            "searches_checked": len(fidelity_checks),
            "top10_match": sum(fidelity_checks),
        },
        "extra_attempted_tools": extra_attempt_tools,
        "needed_tools": needed,
        "task_docgap_classes": sorted(
            {x["tool_docgap_class"] for x in needed
             if x["tool_docgap_class"] != "established"}
        ),
        "all_needed_docs_retrieved": all_ret,
        "all_needed_docs_retrieved_strict": all_ret_strict,
    }


def point_of_need(attempts: list[dict], tool: str, n_msgs: int) -> dict:
    """Message index where the tool became needed: the first agent-side
    transcript call naming it, else the end of the session."""
    for t in attempts:
        if t["target"] == tool:
            return {"kind": "first_attempt", "msg_index": t["msg_index"]}
    return {"kind": "session_end", "msg_index": n_msgs - 1}


# ---------------------------------------------------------------------------
# census helpers (pure-B definition matches CENSUS.md section 3)
# ---------------------------------------------------------------------------

def is_pure_b(crow: dict) -> bool:
    """B present, no C_args, no D_db_only, no attempt_error subtypes."""
    if not crow:
        return False
    causes = crow.get("causes") or {}
    ev_b = (crow.get("evidence") or {}).get("B") or []
    return bool(
        causes.get("B_tool_never")
        and "C_args" not in causes
        and "D_db_only" not in causes
        and not any(str(b.get("subtype", "")).startswith("attempt_error")
                    for b in ev_b)
    )


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def fmt_ids(tasks) -> str:
    return " ".join(sorted({t.replace("task_", "") for t in tasks}))


def summary(rows: list[dict], census_by_task: dict) -> str:
    lines = []
    fails = [r for r in rows if not r["passed"]]
    n_pass = len(rows) - len(fails)
    n_total = len(rows)
    lines.append(f"=== docgap: {len(fails)} failed / {n_total} total "
                 f"(passes {n_pass}) ===")

    with_target = [r for r in rows if r["needed_tools"]]
    no_target = [r["task"] for r in rows if not r["needed_tools"]]
    lines.append(
        f"tasks with agent-side discoverable golden targets: "
        f"{len(with_target)}; without: {len(no_target)} ({fmt_ids(no_target)})"
    )
    pairs = [(r, nt) for r in rows for nt in r["needed_tools"]]
    lines.append(
        f"needed (task,tool) pairs: {len(pairs)}; established: "
        f"{sum(1 for _, nt in pairs if nt['established'])}"
    )

    lines.append("")
    lines.append("--- tool-level gap class, failing tasks, non-established "
                 "tools (first funnel stage that failed) ---")
    fail_pairs = [(r, nt) for r in fails for nt in r["needed_tools"]
                  if not nt["established"]]
    by_class: dict[str, list[str]] = {}
    for r, nt in fail_pairs:
        by_class.setdefault(nt["tool_docgap_class"], []).append(r["task"])
    for cls in CLASS_ORDER + sorted(set(by_class) - set(CLASS_ORDER)):
        tasks = sorted(set(by_class.get(cls, [])))
        if not tasks:
            continue
        pb = [t for t in tasks if is_pure_b(census_by_task.get(t, {}))]
        lines.append(f"{cls}: {len(tasks)} failing tasks "
                     f"(pure-B among them: {len(pb)})")
        lines.append("  " + fmt_ids(tasks))

    doc_classes = Counter(
        d["docgap_class"]
        for _, nt in fail_pairs for d in nt["docs"]
        if d["docgap_class"] != "established"
    )
    lines.append("")
    lines.append("doc-level classes over failing non-established pairs: "
                 f"{dict(doc_classes)}")

    lines.append("")
    lines.append("--- pass rate by all-needed-docs-retrieved (raw, any time) "
                 "---")
    for name, grp in (
        ("all needed docs retrieved",
         [r for r in rows if r["all_needed_docs_retrieved"] is True]),
        ("some needed doc missing",
         [r for r in rows if r["all_needed_docs_retrieved"] is False]),
        ("no agent-side discoverable target",
         [r for r in rows if r["all_needed_docs_retrieved"] is None]),
    ):
        p = sum(1 for r in grp if r["passed"])
        rate = p / len(grp) if grp else 0.0
        lines.append(f"{name}: {len(grp)} tasks, passes {p} ({rate:.3f})")

    lines.append("")
    extra_tasks = [(r["task"], r["extra_attempted_tools"]) for r in rows
                   if r.get("extra_attempted_tools")]
    n_extra_calls = sum(len(v) for _, v in extra_tasks)
    lines.append(f"agent attempts aimed at non-golden discoverable tools: "
                 f"{n_extra_calls} calls in {len(extra_tasks)} tasks "
                 f"(hallucinated/extra targets, no naming-doc gap applies)")
    touched = sorted({r["task"] for r in fails if r["task_docgap_classes"]})
    lines.append(f"failing tasks with >=1 non-established needed tool: "
                 f"{len(touched)}")
    lines.append("  " + fmt_ids(touched))

    lines.append("")
    lines.append("--- fix-family upper bounds (failing tasks) ---")
    lines.append("loose = task has >=1 needed tool with a class of this family")
    lines.append("tight = EVERY needed tool of the task is non-established and "
                 "of this one family")
    lines.append("tight_clean = tight AND census causes have no C_args / "
                 "D_db_only / E_truncated / F_user_flag (the doc gap is the "
                 "only census-visible blocker)")
    lines.append(f"score = ({n_pass} + tight)/{n_total}, assumes a full fix of "
                 "the family alone flips the whole task (DB hash equality)")
    loose: dict[str, set[str]] = {}
    tight: dict[str, set[str]] = {}
    tight_clean: dict[str, set[str]] = {}
    for r in fails:
        crow = census_by_task.get(r["task"], {})
        causes = set((crow.get("causes") or {}).keys())
        only_structural = causes <= {"A_missing_doc", "B_tool_never"}
        for cls in r["task_docgap_classes"]:
            loose.setdefault(FAMILY_OF.get(cls, "unknown"), set()).add(r["task"])
        non_est = [nt for nt in r["needed_tools"] if not nt["established"]]
        if non_est:
            fams = {FAMILY_OF.get(nt["tool_docgap_class"], "unknown")
                    for nt in non_est}
            if len(fams) == 1:
                fam = fams.pop()
                tight.setdefault(fam, set()).add(r["task"])
                if only_structural:
                    tight_clean.setdefault(fam, set()).add(r["task"])
    for fam in ("search_trigger", "query_or_ranking", "retrieval_k",
                "harness_drop", "execution_after_retrieval", "unknown"):
        lo = loose.get(fam, set())
        ti = tight.get(fam, set())
        tc = tight_clean.get(fam, set())
        pb = [t for t in ti if is_pure_b(census_by_task.get(t, {}))]
        up = (n_pass + len(ti)) / n_total
        up_clean = (n_pass + len(tc)) / n_total
        lines.append(f"{fam}: loose {len(lo)} | tight {len(ti)} "
                     f"(pure-B {len(pb)}) | tight_clean {len(tc)} "
                     f"| upper bound {up:.3f} (clean {up_clean:.3f})")
        if ti:
            lines.append("  tight: " + fmt_ids(ti))
        if tc:
            lines.append("  tight_clean: " + fmt_ids(tc))

    lines.append("")
    checked = sum(r["replay_fidelity"]["searches_checked"] for r in rows)
    matched = sum(r["replay_fidelity"]["top10_match"] for r in rows)
    lines.append(f"BM25 replay fidelity: top-10 of {matched}/{checked} "
                 f"KB_search results reproduced exactly (same corpus order, "
                 f"Okapi scorer, stable sort)")
    evict = sum(1 for _, nt in fail_pairs for d in nt["docs"]
                if d.get("harness_mechanism") == "context_evicted")
    cut = sum(1 for _, nt in fail_pairs for d in nt["docs"]
              if d.get("harness_mechanism") == "summarization_cut")
    lines.append(f"dropped_by_harness mechanisms (doc-level): "
                 f"context_evicted={evict} summarization_cut={cut}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="dump one task's detail")
    args = ap.parse_args()

    from tau2.run import get_tasks

    tdefs = {t.id: t for t in get_tasks("banking_knowledge")}
    rank_fn, content_by_id = build_replay_index()

    # tool -> naming documents: scan the KB corpus offline for every agent-side
    # golden discoverable target across all 97 tasks
    golden_targets: set[str] = set()
    for t in tdefs.values():
        for a in getattr(t.evaluation_criteria, "actions", None) or []:
            aj = json.loads(a.model_dump_json())
            if (aj.get("requestor") or "assistant") == "user":
                continue
            for key in TARGET_ARG_KEYS:
                v = (aj.get("arguments") or {}).get(key)
                if v:
                    golden_targets.add(str(v).strip())
    naming_docs_of = {
        tool: [did for did, content in sorted(content_by_id.items())
               if tool in content]
        for tool in sorted(golden_targets)
    }

    census_by_task: dict[str, dict] = {}
    census_path = HERE / "census-v100.jsonl"
    if census_path.exists():
        for line in census_path.read_text().splitlines():
            r = json.loads(line)
            census_by_task[r["task"]] = r

    rows = []
    for lane, tdir in census.TRANSCRIPTS.items():
        for f in sorted(tdir.glob("task_*.json")):
            d = json.loads(f.read_text())
            tid = d["task"]
            row = analyze_task(d, tdefs[tid], rank_fn, naming_docs_of)
            crow = census_by_task.get(tid, {})
            row_out = {
                "task": tid,
                "lane": lane,
                "reward": d.get("reward"),
                "passed": d.get("reward", 0) >= 1.0,
                "census_label": crow.get("label"),
                "census_causes": crow.get("causes"),
                "pure_b": is_pure_b(crow) if crow else None,
                **row,
            }
            if args.task and args.task != tid:
                continue
            rows.append(row_out)

    out_path = HERE / "docgap.jsonl"
    if not args.task:
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out_path} ({len(rows)} rows)")
    print(json.dumps(rows, ensure_ascii=False, indent=1) if args.task
          else summary(rows, census_by_task))


if __name__ == "__main__":
    main()
