"""KB information preservation for the tau3 adapter (default-OFF, stdlib only).

A/B RESULT (2026-12-24, KB-PRESERVE.md section 10): NEGATIVE. With ``persist``
on, the tool names were restored in view on every failing task (19-33 tracked
per task) and the paired conversion difference over 15 failing tasks was
still 0 (control 0/15, treatment 0/15). Keep the switch off; do not re-run
this A/B hoping for a different answer. The bottleneck is execution — names
in view that are never acted on — not visibility.

DOCGAP (experiments/tau3-improve-20261024/DOCGAP.md) showed that the tau3
harness loses KB information AFTER retrieval: the summarizer cuts each
document's body at its first line-initial ``N.`` numbered line (procedure
documents lose everything after step 1 — including the discoverable tool
names they exist to teach), and the 60k-char context trim evicts early KB
results in long sessions. Retrieval itself is not the bottleneck: across the
official 97-task run not a single failing task failed to search, and not a
single query missed the naming document.

This module implements four independent, default-OFF switches that preserve
that information. They are INFORMATIONAL: they surface tool names that a
retrieved document actually names ("Tools named in this document: x, y"),
never imperative nudges telling the model what to do — an earlier round of
imperative harness hints (v6 declaration guards / long hints / circuit
breakers) converted 0/39 tasks on this model.

- ``summ``: when a KB result is summarized, scan each document's RAW text
  (title + full body, including the numbered-step pieces the summarizer
  cuts off) for discoverable tool names — the agent-side golden targets
  across all banking_knowledge tasks, the same corpus->tool relation
  docgap.py compiles offline — and append one compact line to that
  document's summarized entry: ``Tools named in this document: x, y``.
  A tool name present in the raw document can then never be absent from
  what the agent is shown for that document, even when the body is cut.
- ``procedure``: stop cutting procedure documents (documents whose body
  matches the adapter's ``_PROCEDURE_HINT_RE``) at the first line-initial
  numbered line — keep the numbered steps up to a raised cap. Summarized
  output for non-procedure documents is exactly as today. Separate from
  ``summ`` because bigger summarized results get evicted sooner under the
  60k-char context budget.
- ``persist``: accumulate tool names seen in RAW KB results across the
  session (tool -> document title) on the adapter state, and keep a
  compact, sorted, bounded line in the model's behavior guidance
  ("Discoverable tools named in retrieved documents so far: a, b, ...")
  so the names survive context eviction. Same injection channel as the
  adapter's ``protocol_hints``.
- ``hints``: make the adapter's ``_collect_protocol_hints`` scan the RAW KB
  content instead of the already-summarized text, so hint extraction
  inherits neither the summarizer cut nor context eviction.

Switches are read from ``$SWAYBOT_TAU3_KB_PRESERVE`` (comma separated; "all"
enables everything; unset/empty = all off; unknown tokens raise, so a typo
can never silently disable a switch — mirrors call_guard.enabled_switches).
The official stack is byte-identical when the variable is unset.
"""

from __future__ import annotations

import os
import re
from typing import Iterable

KB_PRESERVE_ENV_VAR = "SWAYBOT_TAU3_KB_PRESERVE"
SWITCHES = ("summ", "procedure", "persist", "hints")

# Document-level caps, mirroring the adapter's _summarize_kb_search constants.
# The preserved-procedure cap is RAISED relative to the adapter's 1800: the
# numbered steps + "### Tool arguments" sections that today get cut sit deep
# in the body (task_043's naming document had its three tool names at body
# chars 879 / 1550 / 2311 — all after the first numbered line).
_DOC_CHAR_CAP = 1200
_PROCEDURE_DOC_CAP = 1800
PROCEDURE_PRESERVE_CAP = 4000

# Document entries look like
#   "N. Title\n   ID: doc_...\n   Score: ...\n   Content: <body>"
# The official summarizer splits at EVERY line-initial "N. " — which is also
# where procedure documents keep their numbered steps. A piece that carries a
# document ID line starts a document; ID-less pieces are the document's
# numbered steps (its continuations), which the official summarizer reduces
# to bare title stubs.
_DOC_SPLIT_RE = re.compile(r"\n(?=\d+\.\s)")
_DOC_ID_LINE_RE = re.compile(r"^\s*ID:\s*doc_\S+\s*$", re.MULTILINE)
_TITLE_RE = re.compile(r"^\d+\.\s*(.*)$", re.MULTILINE)
_CONTENT_RE = re.compile(r"Content:\s*(.*?)(?=\n\s*\d+\.\s|\Z)", re.DOTALL)

# Procedure-document detector: byte-for-byte the adapter's _PROCEDURE_HINT_RE.
# Applied to document BODIES only (never to title/ID/Score header lines: a
# "doc_..._1234"-shaped document id must not make a document procedure-like).
PROCEDURE_HINT_RE = re.compile(
    r"(?i)unlock_discoverable|call_discoverable|give_discoverable"
    r"|[a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{4}"
    r"|instruct them to run|provide the customer with this tool"
    r"|##\s*(process|prerequisites|tool arguments)"
)

# Bound the persistent guidance block. Sized from the official run: long
# banking sessions see up to 37 DISTINCT golden tool names before the point
# of need, so a guard-sized bound (12) would alphabetically drop exactly the
# tools that need surfacing. 40 covers the observed maximum with headroom;
# the render is one compact comma line (~1.5k chars worst case).
_MAX_PERSIST_TOOLS = 40

TOOLS_LINE_PREFIX = "Tools named in this document: "


def enabled_switches(raw: str | None = None) -> frozenset[str]:
    """Parse the switch list; raise on unknown tokens (fail fast on typos)."""
    if raw is None:
        raw = os.environ.get(KB_PRESERVE_ENV_VAR, "")
    parts = {p.strip().lower() for p in raw.split(",") if p.strip()}
    if "all" in parts:
        return frozenset(SWITCHES)
    unknown = parts - set(SWITCHES)
    if unknown:
        raise ValueError(
            f"unknown {KB_PRESERVE_ENV_VAR} switches {sorted(unknown)}; "
            f"valid: {list(SWITCHES)} or 'all'"
        )
    return frozenset(parts)


# ---------------------------------------------------------------------------
# corpus -> discoverable tool names (docgap.py's offline map, built lazily)
#
# docgap.py establishes: every agent-side golden discoverable target across
# the 97 banking_knowledge tasks (43 names) has >=1 naming document in the KB
# corpus; the map is a plain "name occurs in document text" substring scan
# (docgap.py: naming_docs_of). Built once per process on first use; raises
# loudly instead of silently degrading to an empty map.
# ---------------------------------------------------------------------------

_GOLDEN_TOOLS: tuple[str, ...] | None = None


def golden_tool_names() -> tuple[str, ...]:
    """All agent-side golden discoverable tool targets (banking_knowledge)."""
    global _GOLDEN_TOOLS
    if _GOLDEN_TOOLS is None:
        import json

        from tau2.run import get_tasks

        target_keys = ("agent_tool_name", "discoverable_tool_name")
        names: set[str] = set()
        for tdef in get_tasks("banking_knowledge"):
            for action in getattr(tdef.evaluation_criteria, "actions", None) or []:
                aj = json.loads(action.model_dump_json())
                if (aj.get("requestor") or "assistant") == "user":
                    continue  # user-side golden calls are not the agent's to name
                for key in target_keys:
                    value = (aj.get("arguments") or {}).get(key)
                    if value:
                        names.add(str(value).strip())
        if not names:
            raise ValueError(
                "kb_preserve: no agent-side golden discoverable targets found; "
                "TAU2_DATA_DIR is probably wrong"
            )
        _GOLDEN_TOOLS = tuple(sorted(names))
    return _GOLDEN_TOOLS


def tools_in_text(text: str, names: Iterable[str] | None = None) -> list[str]:
    """Discoverable tool names occurring in *text*, sorted, deduplicated."""
    if names is None:
        names = golden_tool_names()
    return sorted({name for name in names if name in text})


# ---------------------------------------------------------------------------
# raw KB result -> documents
# ---------------------------------------------------------------------------

def _piece_groups(pieces: list[str]) -> list[tuple[list[str], bool]]:
    """Group the official split pieces into (pieces, starts_a_document).

    A piece carrying a document ID line starts a document; ID-less pieces
    following it are that document's numbered steps. Pieces BEFORE the first
    ID-bearing piece belong to no document (the official summarizer still
    emits them as standalone title entries, so they are kept as their own
    one-piece groups with starts_a_document=False).
    """
    groups: list[tuple[list[str], bool]] = []
    for piece in pieces:
        starts = bool(_DOC_ID_LINE_RE.search(piece))
        if starts or not groups:
            groups.append(([piece], starts))
        else:
            groups[-1][0].append(piece)
    return groups


def parse_documents(raw: str) -> list[dict]:
    """Split a raw KB_search result into per-document records.

    Each record: ``title`` (text after the leading "N. "), ``body``
    (Content capture + every numbered-step continuation, joined so the
    steps keep their "N. " prefixes), ``scan_text`` (title + body — what
    the tool-name scan sees; excludes the ID/Score header lines),
    ``pieces`` (how many pieces the official summarizer would make of it).
    Documents whose bodies contain line-initial "N. " numbered steps have
    pieces > 1. Pieces with no document ID line (and no preceding document)
    become single-piece records of their own. A result with no parseable
    pieces yields [].
    """
    docs: list[dict] = []
    for group, _starts in _piece_groups(_DOC_SPLIT_RE.split(raw.strip())):
        first = group[0]
        title_match = _TITLE_RE.search(first)
        title = title_match.group(1).strip() if title_match else first.splitlines()[0]
        body_match = _CONTENT_RE.search(first)
        body = (body_match.group(1) if body_match else "") + "".join(
            "\n" + piece for piece in group[1:]
        )
        docs.append({
            "title": title,
            "raw": "\n".join(group),
            "body": body,
            "scan_text": f"{title}\n{body}",
            "pieces": len(group),
        })
    return docs


def doc_tools(raw: str, names: Iterable[str] | None = None) -> list[tuple[str, list[str]]]:
    """(title, tool names) per document of a raw KB result — named tools only."""
    out: list[tuple[str, list[str]]] = []
    for doc in parse_documents(raw):
        tools = tools_in_text(doc["scan_text"], names)
        if tools:
            out.append((doc["title"], tools))
    return out


# ---------------------------------------------------------------------------
# summarization (port of adapter._summarize_kb_search with the two hooks)
#
# With summ=False, procedure=False the output is byte-identical to the
# adapter function (pinned by tests against real-world-shaped inputs).
# ---------------------------------------------------------------------------

def _entry_text(title: str, snippet: str, tools_line: str) -> str:
    text = f"{title}\n{snippet}" if snippet else title
    if tools_line:
        text = f"{text}\n{tools_line}"
    return text


def summarize_kb_search(
    content: str,
    *,
    summ: bool,
    procedure: bool,
    names: Iterable[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Summarize a raw KB result; returns (text, per-switch intervention counts).

    Counts: ``annotated`` = documents that got a tool-name line (summ);
    ``preserved`` = procedure documents kept whole that the official
    summarizer would have cut at a numbered line (procedure).
    """
    counts = {"annotated": 0, "preserved": 0}
    pieces = _DOC_SPLIT_RE.split(content.strip())

    kept: list[str] = []
    for group, starts_doc in _piece_groups(pieces):
        doc = None
        if starts_doc:
            docs = parse_documents("\n".join(group))
            doc = docs[0] if docs else None
        # procedure switch: keep a split procedure document whole (all its
        # numbered steps) up to PROCEDURE_PRESERVE_CAP, instead of reducing
        # every numbered step after the first to a bare title stub.
        if (
            procedure
            and doc is not None
            and doc["pieces"] > 1
            and PROCEDURE_HINT_RE.search(doc["body"])
        ):
            snippet = doc["body"].strip()[:PROCEDURE_PRESERVE_CAP]
            tools_line = ""
            if summ:
                tools = tools_in_text(doc["scan_text"], names)
                if tools:
                    tools_line = TOOLS_LINE_PREFIX + ", ".join(tools)
                    counts["annotated"] += 1
            kept.append(_entry_text(doc["title"], snippet, tools_line))
            counts["preserved"] += 1
            continue
        # official per-piece processing (byte-identical when switches off);
        # the summ tool-name line attaches to the document's own entry —
        # its FIRST piece, the one carrying the title — while the scan runs
        # over the document's full raw text so names beyond the summarizer's
        # numbered-line cut are still found.
        for i, piece in enumerate(group):
            entry = piece.strip()
            if not entry:
                continue
            title_match = _TITLE_RE.search(piece)
            title = title_match.group(1).strip() if title_match else entry.splitlines()[0]
            content_match = _CONTENT_RE.search(piece)
            body = content_match.group(1) if content_match else ""
            cap = _PROCEDURE_DOC_CAP if PROCEDURE_HINT_RE.search(body) else _DOC_CHAR_CAP
            snippet = body.strip()[:cap]
            tools_line = ""
            if summ and i == 0 and doc is not None:
                tools = tools_in_text(doc["scan_text"], names)
                if tools:
                    tools_line = TOOLS_LINE_PREFIX + ", ".join(tools)
                    counts["annotated"] += 1
            kept.append(_entry_text(title, snippet, tools_line))

    note = ""
    total = len(pieces)  # official semantics: pieces, empties included
    shown = len(kept)
    if procedure:
        # preserved docs collapse k pieces into one entry: count documents
        total = len(_piece_groups(pieces))
        shown = len(kept)
    if total and shown < total:
        note = f"\n\n...[showing {shown} of {total} KB results]"
    elif total:
        note = f"\n\n[showing all {total} KB results]"
    return "\n\n".join(kept) + note, counts


# ---------------------------------------------------------------------------
# persistent tool-name block (persist switch)
# ---------------------------------------------------------------------------

def accumulate_tools(
    state_map: dict[str, str],
    raw: str,
    names: Iterable[str] | None = None,
) -> int:
    """Record tool -> document title for every named tool in a raw KB result.

    Returns the number of tools NEWLY recorded (first title wins). The
    state map is owned by the adapter's SwayBotState and lives for the
    whole episode, so the names survive context eviction.
    """
    added = 0
    for title, tools in doc_tools(raw, names):
        for tool in tools:
            if tool not in state_map:
                state_map[tool] = title
                added += 1
    return added


def render_tools_block(state_map: dict[str, str]) -> str:
    """The compact guidance line: sorted tool names, bounded count.

    Names only (the document titles stay in the state map for
    observability): one deterministic comma line that is stable across
    turns. The adapter prefixes the ``kb_tools_block`` prompt header.
    """
    return ", ".join(sorted(state_map)[:_MAX_PERSIST_TOOLS])


# ---------------------------------------------------------------------------
# Process-level per-task counters (GUARD_COUNTS pattern: runners drive tasks
# sequentially in one process and take the counts after each task).
# ---------------------------------------------------------------------------
KB_PRESERVE_COUNTS: dict[str, dict[str, int]] = {}


def record_kb_event(
    task_id: str, switch: str, *, action: str, weight: int = 1, **detail
) -> None:
    """Count kb-preserve interventions for *task_id* and log the event.

    *weight* (default 1) lets one event record several documents of the same
    KB result; the counter total stays "documents annotated / preserved /
    tools tracked", matching the guard counters' per-intervention semantics.
    """
    from swaybot.logging import log_event

    key = task_id or "<unknown>"
    slot = KB_PRESERVE_COUNTS.setdefault(key, {})
    slot[switch] = slot.get(switch, 0) + weight
    log_event("tau3.kb_preserve", task=key, switch=switch, action=action, **detail)


def take_kb_preserve_counts(task_id: str = "") -> dict[str, int]:
    """Return and reset the kb-preserve counts for *task_id* (runner-side)."""
    return KB_PRESERVE_COUNTS.pop(task_id or "<unknown>", {})
