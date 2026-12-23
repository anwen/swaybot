#!/usr/bin/env python3
"""Offline replay: which dropped-by-harness document pairs would each
kb_preserve sub-switch have restored?

Fourth stage of the banking_knowledge failure trilogy, fully offline (zero
model calls, read-only on transcripts/docgap.jsonl):

  census.py        -> WHAT failed per task
  guard_replay.py  -> what a deterministic call guard would intercept
  docgap.py        -> WHERE the needed document was lost (funnel)
  kbpreserve_replay.py -> for every summarization_cut / context_evicted
     (task, tool, doc) pair in docgap.jsonl: would sub-switch X (evaluated
     in isolation) have made the needed tool name visible at the point of
     need?  Same point-of-need and visibility definitions as docgap.py
     (strict view before the first attempt; docgap.view_at replay of
     _trim_messages_for_context over the session events).

Switch semantics replayed (benchmarks/tau3bench/kb_preserve.py, production
code, not a reimplementation):
  summ      each document's summarized entry gains a
            "Tools named in this document: ..." line built from the RAW
            document text -> the name survives the numbered-line cut, but
            NOT a later context eviction (view replayed).
  procedure split procedure documents are kept whole (cap 4000) -> the name
            survives the cut when it sits within the cap, subject to the
            same eviction replay.
  persist   tools seen in RAW KB results are tracked in SwayBotState and
            re-injected in guidance every turn -> immune to eviction by
            construction; bound: sorted first 40 tools seen before need
            (kb_preserve._MAX_PERSIST_TOOLS).
  hints     _collect_protocol_hints scans the RAW text; a protocol-language
            match naming the needed tool queue a persistent directive
            (visible at need unless the 6-turn injection cap intervenes;
            turn count is an estimate - see threats in KB-PRESERVE.md).

Also measured:
  - size impact per KB result (avg / median / max added chars) for summ and
    procedure over ALL KB results of the official run;
  - additional evictions under procedure: document pairs whose tool name was
    visible at the point of need in the official view but not in the
    procedure-flavored view, and KB-result messages lost at the same view
    points (procedure grows results -> the 60k window starts later).

Output: kbpreserve-replay.jsonl next to this script (one line per evaluated
pair, sorted, byte-identical on re-run) + stdout summary.

Usage:
  SWAYBOT_TAU3_DIR=/path/to/main-checkout/experiments/tau3-improve-20261024 \
    python kbpreserve_replay.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # import census.py / docgap.py next to this script

os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    ),
)
sys.path.insert(0, str(HERE.parents[1]))  # repo root (worktree)

import census  # noqa: E402  (transcript paths)
import docgap  # noqa: E402  (walk_session / view_at reuse; NOT modified)

from benchmarks.tau3bench import adapter as adapter_mod  # noqa: E402
from benchmarks.tau3bench import kb_preserve  # noqa: E402

OFFICIAL_SUMM = docgap.SUMMARIZE_KB  # the adapter's official summarizer
USER_SIDE_TOOL_RE = adapter_mod._USER_SIDE_TOOL_RE
AGENT_SIDE_TOOL_RE = adapter_mod._AGENT_SIDE_TOOL_RE

GOLDEN = kb_preserve.golden_tool_names()

SWITCH_KEYS = ("summ", "procedure", "persist", "hints")

_PROCEDURE_PRESERVE_CAP = kb_preserve.PROCEDURE_PRESERVE_CAP
_HINT_TURN_CAP = 6  # protocol_hints injection cap (adapter)
_PERSIST_BOUND = kb_preserve._MAX_PERSIST_TOOLS  # the module's block bound


def flavored_summ(summ: bool, procedure: bool):
    """A summarizer binding for docgap.walk_session with the switches on."""
    def _summ(raw: str) -> str:
        text, _counts = kb_preserve.summarize_kb_search(
            raw, summ=summ, procedure=procedure, names=GOLDEN
        )
        return text
    return _summ


def walk_with_summarizer(messages: list[dict], summarizer) -> dict:
    """docgap.walk_session with a swapped summarizer (restored afterwards)."""
    original = docgap.SUMMARIZE_KB
    docgap.SUMMARIZE_KB = summarizer
    try:
        return docgap.walk_session(messages)
    finally:
        docgap.SUMMARIZE_KB = original


# ---------------------------------------------------------------------------
# per-switch pair restoration
# ---------------------------------------------------------------------------

def persist_restored(pair_tool: str, need_idx: int, kbs: list[dict]) -> tuple[bool, dict]:
    """persist tracks raw-result tool names in guidance, immune to eviction.

    Restored iff a KB result naming the tool arrived strictly before the
    point of need AND the tool survives the sorted bound of the guidance
    line (kb_preserve._MAX_PERSIST_TOOLS).
    """
    seen: dict[str, str] = {}
    for k in sorted(kbs, key=lambda x: x["msg_index"]):
        if k["msg_index"] >= need_idx:
            break
        kb_preserve.accumulate_tools(seen, k["raw"], names=GOLDEN)
    restored = pair_tool in seen
    bounded = pair_tool in sorted(seen)[:_PERSIST_BOUND]
    block_chars = len(kb_preserve.render_tools_block(seen))
    return restored and bounded, {
        "tools_seen_before_need": len(seen),
        "within_bound": bounded,
        "block_chars": block_chars,
    }


def hints_restored(kbs_before: list[dict], pair_tool: str, need_idx: int,
                   events: list[dict]) -> tuple[bool, dict]:
    """hints queues a directive from the RAW text; estimate the turn cap.

    The adapter collects hints from every raw result at its receipt; the
    directive is injected while pending and unsatisfied, capped at 6 turns.
    Turn estimate: 1 (the receipt turn itself) + the number of assistant
    events strictly between the queueing receipt and the attempt.
    """
    prompted: set[str] = set()
    queued_at: dict[str, int] = {}
    for k in sorted(kbs_before, key=lambda x: x["msg_index"]):
        for regex in (USER_SIDE_TOOL_RE, AGENT_SIDE_TOOL_RE):
            m = regex.search(k["raw"])
            if m:
                name = next((g for g in m.groups() if g), "")
                if name and name not in prompted:
                    prompted.add(name)
                    queued_at.setdefault(name, k["msg_index"])
    if pair_tool not in prompted:
        return False, {"reason": "no protocol language naming the tool"}
    receipt = queued_at[pair_tool]
    turns = 1 + sum(
        1 for e in events
        if e["role"] == "assistant" and receipt < e["msg_index"] < need_idx
    )
    return turns <= _HINT_TURN_CAP, {"estimated_turns": turns}


def tool_in_view(tool: str, events: list[dict], need_idx: int, strict: bool) -> bool:
    """docgap's visibility definition: the tool name occurs in the strict
    pre-attempt view (guidance is not part of the replayed message view for
    summ/procedure; persist/hints carry it in guidance instead)."""
    text = docgap.view_at(events, need_idx, strict=strict)
    return tool in text


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def analyze(rows_by_task: dict[str, dict]) -> tuple[list[dict], dict]:
    out_rows: list[dict] = []
    stats = {
        "results_checked": 0,
        "bytes": Counter(),
        "equivalence_mismatches": 0,
        "sizes": {"summ": [], "procedure": []},
        "evict_doc_losses": {"summ": [], "procedure": []},
        "evict_msg_losses": {"summ": [], "procedure": []},
        "view_points": 0,
    }

    for task in sorted(rows_by_task):
        row = rows_by_task[task]
        messages = json.loads(
            (census.TRANSCRIPTS[row["lane"]] / f"{task}.json").read_text()
        )["messages"]

        sess_official = docgap.walk_session(messages)
        kbs = sess_official["kb_searches"]
        events_official = sess_official["events"]

        # per-KB-result size impact + port equivalence: ALL results of the
        # official run (passing tasks included)
        for k in kbs:
            stats["results_checked"] += 1
            official = OFFICIAL_SUMM(k["raw"])
            if kb_preserve.summarize_kb_search(
                k["raw"], summ=False, procedure=False, names=GOLDEN
            )[0] != official:
                stats["equivalence_mismatches"] += 1
            for flavor, flag in (("summ", (True, False)),
                                 ("procedure", (False, True))):
                text, _ = kb_preserve.summarize_kb_search(
                    k["raw"], summ=flag[0], procedure=flag[1], names=GOLDEN
                )
                delta = len(text) - len(official)
                stats["sizes"][flavor].append(delta)
                stats["bytes"][flavor] += max(delta, 0)

        # switch-flavored sessions for the view replay (all tasks: the
        # eviction interaction also concerns passing tasks)
        sess_summ = walk_with_summarizer(messages, flavored_summ(True, False))
        sess_proc = walk_with_summarizer(messages, flavored_summ(False, True))

        # eviction interaction: for every point-of-need view in this task
        # (one per needed tool), count KB content visible officially but
        # lost under the flavored summaries.
        for nt in row["needed_tools"]:
            need = nt["point_of_need"]
            need_idx = need["msg_index"]
            strict = need["kind"] == "first_attempt"
            stats["view_points"] += 1
            base_view = docgap.view_at(events_official, need_idx, strict=strict)
            base_kb_chunks = _kb_chunks_in_view(sess_official, base_view)
            for flavor, sess in (("summ", sess_summ), ("procedure", sess_proc)):
                flavor_view = docgap.view_at(sess["events"], need_idx, strict=strict)
                flavor_chunks = _kb_chunks_in_view(sess, flavor_view)
                lost = len(base_kb_chunks - flavor_chunks)
                if lost:
                    stats["evict_msg_losses"][flavor].append((task, need_idx, lost))
                # doc-level: tool names visible officially but not under the
                # flavor (bigger summaries pushed the result out of the window)
                for d in nt["docs"]:
                    if d.get("tool_name_in_view_at_need") and nt["tool"] in base_view \
                            and nt["tool"] not in flavor_view:
                        stats["evict_doc_losses"][flavor].append(
                            (task, nt["tool"], d["doc_id"])
                        )

        if row["passed"]:
            continue

        # per dropped-pair restoration
        for nt in row["needed_tools"]:
            tool = nt["tool"]
            need = nt["point_of_need"]
            need_idx = need["msg_index"]
            strict = need["kind"] == "first_attempt"
            for d in nt["docs"]:
                if d["docgap_class"] != "dropped_by_harness":
                    continue
                mechanism = d["harness_mechanism"]
                # is the tool name visible in the OFFICIAL strict view? (via
                # another naming doc or a non-KB channel)
                official_visible = tool in docgap.view_at(
                    events_official, need_idx, strict=strict
                )

                # locate the pair document's own slice inside the raw result
                # (doc ids are stripped from summaries, so match on the slice)
                pair_raw = _raw_of(kbs, d["doc_id"])
                summ_in_entry = False
                proc_in_entry = False
                if pair_raw:
                    for doc in kb_preserve.parse_documents(pair_raw):
                        if d["doc_id"] not in doc["raw"]:
                            continue
                        entry_summ, _ = kb_preserve.summarize_kb_search(
                            doc["raw"], summ=True, procedure=False, names=GOLDEN
                        )
                        entry_proc, _ = kb_preserve.summarize_kb_search(
                            doc["raw"], summ=False, procedure=True, names=GOLDEN
                        )
                        summ_in_entry = tool in entry_summ
                        # procedure only changes the entry when the document
                        # was actually preserved (split + procedure-like)
                        proc_in_entry = (
                            tool in entry_proc
                            and doc["pieces"] > 1
                            and kb_preserve.PROCEDURE_HINT_RE.search(doc["body"])
                        )
                        break
                summ_view = tool in docgap.view_at(sess_summ["events"], need_idx, strict=strict)
                proc_view = tool in docgap.view_at(sess_proc["events"], need_idx, strict=strict)
                summ_ok = summ_in_entry and summ_view
                proc_ok = bool(proc_in_entry) and proc_view
                persist_ok, persist_detail = persist_restored(
                    tool, need_idx, kbs
                )
                stats.setdefault("persist_block_chars", []).append(
                    persist_detail["block_chars"]
                )
                hints_ok, hints_detail = hints_restored(
                    [k for k in kbs if k["msg_index"] < need_idx],
                    tool, need_idx, events_official,
                )
                restored = {
                    # a pair whose tool name was ALREADY visible at need via
                    # another document/channel has nothing to restore
                    "summ": bool(summ_ok) and not official_visible,
                    "procedure": bool(proc_ok) and not official_visible,
                    "persist": bool(persist_ok) and not official_visible,
                    "hints": bool(hints_ok) and not official_visible,
                }
                out_rows.append({
                    "task": task,
                    "tool": tool,
                    "doc_id": d["doc_id"],
                    "mechanism": mechanism,
                    "established": nt["established"],
                    "officially_visible_at_need": official_visible,
                    "restored_by": sorted(k for k, v in restored.items() if v),
                    "detail": {
                        "summ": {"name_in_entry": summ_in_entry, "in_view": summ_view},
                        "procedure": {"name_in_entry": bool(proc_in_entry), "in_view": proc_view},
                        "persist": persist_detail,
                        "hints": hints_detail,
                    },
                })

    return out_rows, stats


def _kb_chunks_in_view(sess: dict, view_text: str) -> set[str]:
    """KB-result summaries (first 120 chars) present in a view text."""
    out = set()
    for k in sess["kb_searches"]:
        if k["shown"][:120] in view_text:
            out.add(k["shown"][:120])
    return out


def _raw_of(kbs: list[dict], doc_id: str) -> str:
    """The raw KB result containing *doc_id* (first occurrence)."""
    for k in kbs:
        if doc_id in k["doc_ids"]:
            return k["raw"]
    return ""


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def fmt_ids(tasks) -> str:
    return " ".join(sorted({t.replace("task_", "") for t in tasks}))


def summarize(out_rows: list[dict], rows_by_task: dict[str, dict], stats: dict) -> str:
    lines = []
    fails = {t: r for t, r in rows_by_task.items() if not r["passed"]}
    n_pass = len(rows_by_task) - len(fails)
    n_total = len(rows_by_task)
    lines.append(f"=== kbpreserve replay: {len(out_rows)} dropped pairs, "
                 f"{len({r['task'] for r in out_rows})} failing tasks "
                 f"({n_pass} passes / {n_total} total) ===")

    already_visible = [r for r in out_rows if r["officially_visible_at_need"]]
    lines.append(f"pairs already visible at need via another channel "
                 f"(excluded from restoration): {len(already_visible)} "
                 + " ".join(f"{r['task']}/{r['tool']}" for r in already_visible))
    lines.append(f"summarizer port equivalence over all KB results: "
                 f"{stats['results_checked'] - stats['equivalence_mismatches']}/"
                 f"{stats['results_checked']} byte-identical (off vs official)")

    by_switch = {k: [r for r in out_rows if k in r["restored_by"]] for k in SWITCH_KEYS}
    union = [r for r in out_rows if r["restored_by"]]
    lines.append("")
    lines.append("--- pairs restored per sub-switch (evaluated in isolation) ---")
    for k in SWITCH_KEYS:
        rows = by_switch[k]
        tasks = sorted({r["task"] for r in rows})
        by_mech = Counter(r["mechanism"] for r in rows)
        lines.append(f"{k}: {len(rows)}/{len(out_rows)} pairs, "
                     f"{len(tasks)} tasks, by mechanism {dict(by_mech)}")
        lines.append("  tasks: " + fmt_ids(tasks))
    lines.append(f"union: {len(union)}/{len(out_rows)} pairs, "
                 f"{len({r['task'] for r in union})} tasks")
    lines.append("  tasks: " + fmt_ids({r["task"] for r in union}))

    lines.append("")
    lines.append("--- upper bounds (docgap tight/tight_clean methodology) ---")
    lines.append("tight = every needed tool of the task is non-established, of "
                 "family harness_drop, and ALL its dropped pairs are restored")
    lines.append("assumptions: all-or-nothing DB hashing; a fully restored "
                 "family flips the whole task; upper bound, NOT an expectation")
    for name, keys in [("summ", {"summ"}), ("procedure", {"procedure"}),
                       ("persist", {"persist"}), ("hints", {"hints"}),
                       ("union(all)", set(SWITCH_KEYS)),
                       ("sum+proc+persist", {"summ", "procedure", "persist"})]:
        tight: set[str] = set()
        tight_clean: set[str] = set()
        for task, row in fails.items():
            non_est = [nt for nt in row["needed_tools"] if not nt["established"]]
            if not non_est:
                continue
            fams = {nt["tool_docgap_class"] for nt in non_est}
            if fams != {"dropped_by_harness"}:
                continue
            pair_rows = [r for r in out_rows if r["task"] == task
                         and r["tool"] in {nt["tool"] for nt in non_est}]
            tools = {nt["tool"] for nt in non_est}
            ok = all(
                any(r["tool"] == t and set(keys) & set(r["restored_by"])
                    for r in pair_rows)
                for t in tools
            )
            if ok:
                tight.add(task)
                causes = set((row.get("census_causes") or {}).keys())
                if causes <= {"A_missing_doc", "B_tool_never"}:
                    tight_clean.add(task)
        up = (n_pass + len(tight)) / n_total
        up_clean = (n_pass + len(tight_clean)) / n_total
        lines.append(f"{name}: tight {len(tight)} | tight_clean {len(tight_clean)} "
                     f"| upper bound {up:.3f} (+{(len(tight)) / n_total:.3f}) "
                     f"(clean {up_clean:.3f})")
        if tight:
            lines.append("  tight: " + fmt_ids(tight))

    lines.append("")
    lines.append("--- size impact per KB result (all "
                 f"{stats['results_checked']} results) ---")
    for flavor in ("summ", "procedure"):
        deltas = stats["sizes"][flavor]
        pos = [d for d in deltas if d > 0]
        avg = sum(deltas) / len(deltas) if deltas else 0
        med = sorted(deltas)[len(deltas) // 2] if deltas else 0
        lines.append(f"{flavor}: avg {avg:+.1f} chars, median {med:+d}, "
                     f"max {max(deltas):+d}, results grown {len(pos)}/{len(deltas)}, "
                     f"total added {stats['bytes'][flavor]} chars")
    lines.append("(procedure cap = "
                 f"{_PROCEDURE_PRESERVE_CAP} chars per preserved document)")
    blocks = stats.get("persist_block_chars") or []
    if blocks:
        blocks = sorted(blocks)
        lines.append(f"persist guidance line at need: avg {sum(blocks)//len(blocks)} "
                     f"chars, max {blocks[-1]} chars (over {len(blocks)} pair views)")

    lines.append("")
    lines.append("--- additional evictions under bigger summaries ---")
    lines.append(f"view points replayed (one per needed tool): {stats['view_points']}")
    for flavor in ("summ", "procedure"):
        msg_losses = stats["evict_msg_losses"][flavor]
        doc_losses = stats["evict_doc_losses"][flavor]
        lost_msgs = sum(n for _, _, n in msg_losses)
        lines.append(f"{flavor}: KB-result chunks evicted at need that the "
                     f"official view still had: {lost_msgs} "
                     f"(in {len(msg_losses)} view points); "
                     f"doc pairs visible before, invisible after: {len(doc_losses)}")
        for t, tool, did in sorted(doc_losses)[:10]:
            lines.append(f"  loss: {t} {tool} {did}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="restrict to one task (debug)")
    args = ap.parse_args()

    rows_by_task: dict[str, dict] = {}
    for line in (HERE / "docgap.jsonl").read_text().splitlines():
        row = json.loads(line)
        if args.task and row["task"] != args.task:
            continue
        rows_by_task[row["task"]] = row
    missing = [t for t, r in rows_by_task.items()
               if not (census.TRANSCRIPTS[r["lane"]] / f"{t}.json").exists()]
    if missing:
        sys.exit(f"transcripts missing for {missing}; set SWAYBOT_TAU3_DIR")

    out_rows, stats = analyze(rows_by_task)
    out_path = HERE / "kbpreserve-replay.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in sorted(out_rows, key=lambda r: (r["task"], r["tool"], r["doc_id"])):
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {out_path} ({len(out_rows)} pairs)")
    print(summarize(out_rows, rows_by_task, stats))


if __name__ == "__main__":
    main()
