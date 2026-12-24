"""SwayBot adapter for tau2-bench's HalfDuplexAgent interface.

This module provides ``SwayBotHalfDuplexAgent`` which wraps SwayBot's
``Brain`` + ``ToolRegistry`` into the interface tau2-bench expects:

- ``get_init_state()`` → initial ``SwayBotState``
- ``generate_next_message(message, state)`` → one turn of agent logic

Key design decisions
-------------------
- **Tool execution is delegated to tau2's environment.** The agent only
  returns ``AssistantMessage`` objects with optional ``tool_calls``; the
  tau2 orchestrator executes the tools and feeds the results back as
  ``ToolMessage`` / ``MultiToolMessage``.
- The SwayBot brain sees the full OpenAI-style conversation (system +
  user + assistant + tool messages) so that multi-turn context is
  preserved.  Previous turns are passed via ``perception["messages"]``.
- Domain tools are mapped into a fresh ``ToolRegistry`` at construction
  time so the brain can reason about them via SwayBot's normal
  ``perception["tool_descriptions"]`` mechanism.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from swaybot.brain import Brain, EchoBrain
from swaybot.llm_brain import DONE_SCHEMA, FINAL_ANSWER_SCHEMA, LLMBrain
from swaybot.logging import log_event
from swaybot.parsing import PROSE_TOOL_TAG_RE
from swaybot.tools import Tool, ToolRegistry

from ._helpers import (
    augment_tool_error,
    extract_message_content,
    normalize_tool_args,
    summarize_tool_content,
    tool_schema_from_tau2,
)
from .call_guard import (
    SessionGuard,
    enabled_switches,
    record_guard_event,
)
from . import kb_preserve
from . import product_calc

try:
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.data_model.message import (
        AssistantMessage,
        MultiToolMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "tau2-bench is required for this adapter. "
        "Install it with: pip install 'tau2[knowledge] @ git+https://github.com/sierra-research/tau2-bench'"
    ) from exc


# ---------------------------------------------------------------------------
# Prompt files
#
# Every behavior-guidance text this adapter feeds the model lives in
# ``benchmarks/tau3bench/prompts/`` as a plain text file (transparency:
# prompts are reviewable template files, not string literals buried in
# Python). Files are read verbatim — byte-exact; a file without a trailing
# newline is intentional. ``{placeholder}`` tokens are substituted with
# plain str.replace (never str.format / jinja2), so literal braces inside
# substituted values (KB documents, JSON) cannot break rendering and no
# extra dependency is introduced.
# ---------------------------------------------------------------------------

_PROMPTS_DIR = Path(__file__).parent / "prompts"


def _prompt_text(name: str) -> str:
    """Load a prompt template verbatim from the prompts directory."""
    return (_PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def _substitute(template: str, **values: str) -> str:
    """Replace ``{key}`` placeholders; inserted values are never re-scanned."""
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


_BEHAVIOR_GUIDANCE = _prompt_text("behavior_guidance")

# Long conversations (especially banking_knowledge with large KB_search results)
# can exhaust the model's context window and leave no tokens for the response.
# We keep the message history under a rough character budget so the model has
# room to generate complete tool calls / answers. glm-5.3-flash has a 128k-token
# window; 60k chars (~18k tokens) leaves ample headroom while still bounding
# runaway conversations. The previous 8k budget was so small that two or three
# summarized KB results filled it, silently discarding the user's request and
# all earlier findings (observed: a 16-message history trimmed to 2 messages,
# followed by API error 1214 "messages 参数非法" from orphaned tool messages).
_MAX_CONTEXT_CHARS: int = 60_000
_MAX_CONTEXT_MESSAGES: int = 60

# Cap open-ended KB_search loops. Multi-document banking tasks (e.g. compare
# 4 credit cards) legitimately need several KB_search calls, so the cap must be
# high enough not to truncate a valid comparison while still preventing runaway
# search. Force-final only kicks in at the cap, NOT after every KB result.
# Official tau-Knowledge paper (arXiv:2603.04370): best models average 9-20
# KB searches per task and tasks require 18.6 documents on average, so the
# previous cap of 8 forced premature submission.
_MAX_KB_SEARCH_CALLS: int = 14
# Cap shell-sandbox browsing in banking_knowledge (the "alltools" variant).
_MAX_SHELL_CALLS: int = 5

# tau2's banking_knowledge "alltools" retrieval variant exposes the knowledge
# tools under variant-specific names: ``KB_search_bm25`` / ``KB_search_dense``
# (and a ``shell`` sandbox). The adapter's force-final / exhaustion logic and
# result summarization key on the *family* "KB_search", so we treat any tool
# whose name starts with that prefix as a knowledge-base search. ``shell`` is
# a retrieval-sandbox tool (browse KB docs via filesystem commands), not a
# general shell — it must NOT be counted as a knowledge search, but it is a
# retrieval tool whose abuse we cap separately.
_KB_SEARCH_PREFIX = "KB_search"
_RETRIEVAL_SANDBOX_TOOLS = frozenset({"shell"})

# Under force_final the only tools the model may call are final_answer/done.
# When it still tries to search, it emits the blocked tool name as *prose
# without angle brackets* — e.g. "KB_search_bm25 k 20 query personal credit
# card annual fee" — which PROSE_TOOL_TAG_RE (which needs ``<...>``) does not
# match, so think()'s tag-stripper leaves the residue verbatim in the
# final_answer text. Detect that residue: a final_answer that *starts with* a
# retrieval tool name is the model attempting a blocked call, not an answer.
_TOOL_RESIDUE_RE = re.compile(r"^\s*(?:KB_search_\w+|shell)\b", re.IGNORECASE)

# Procedure documents hand tools to one side or the other using consistent
# language ("Tool to provide to the user: `name(...)`", "Unlock the internal
# `name` tool"). Weak models read the doc yet fail to map that language onto
# give_discoverable_user_tool / unlock_discoverable_agent_tool. When a KB
# result carries this protocol language, the adapter extracts the tool name
# and injects a one-time directive naming the exact call. This compiles the
# KB's own protocol wording — the same text the agent already sees — into an
# explicit instruction; it knows nothing about any specific task.
_USER_SIDE_TOOL_RE = re.compile(
    r"(?:tool to provide to the user|provide the customer with this tool"
    r"|instruct (?:them|the customer) to run|have the (?:user|customer) (?:call|run))"
    r"[^`]{0,120}?`?([a-z][a-z0-9]*(?:_[a-z0-9]+)*)\s*\(",
    re.IGNORECASE,
)
_AGENT_SIDE_TOOL_RE = re.compile(
    r"unlock (?:the )?(?:internal |agent )?`?([a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4})`?\s+tool"
    r"|unlock_discoverable_agent_tool[^`]{0,60}?`?([a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4})"
    r"|unlock (?:the )?(?:internal |agent )?tool[^`]{0,40}?`?([a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4})"
    r"|unlock[^`\n]{0,20}?`([a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4})`"
    r"|\buse (?:the )?([a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4})(?:\s+tool)?\s*(?:with|to\b)"
    r"|\btool:?\s*`?([a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4})\b",
    re.IGNORECASE,
)


def _is_kb_search(tool_name: str) -> bool:
    """True for any KB_search-family tool (KB_search, KB_search_bm25, ...)."""
    return bool(tool_name) and tool_name.startswith(_KB_SEARCH_PREFIX)


_CREDIT_CARD_TASK_KEYWORDS = (
    "credit card",
    "creditcard",
    "best card",
    "cash back",
    "recommend a card",
    "which card",
)


# ---------------------------------------------------------------------------
# Model-call failure registry
#
# When the model backend dies (retries exhausted, ``OpenAIModel.generate``
# returns None), ``LLMBrain.think`` flags it via ``metadata["model_failed"]``
# and returns a fallback action. That fallback gets scored as if it were a
# real agent decision, quietly poisoning the results — so the failure must
# be visible to the runner. The agent instance is created by tau2's agent
# registry and never handed back, so the count lives in this process-level
# table instead of on the agent:
#
#   runner:  adapter.set_current_task(tid)   # before run_single_task
#            ... task runs; each failed think() call bumps the counter ...
#            adapter.take_model_failures(tid) # after the task: count + reset
#
# Safe here because runners drive tasks sequentially in one process
# (run_full's two lanes are separate subprocesses).
# ---------------------------------------------------------------------------
MODEL_FAILURES: dict[str, int] = {}
_CURRENT_TASK_ID: str = ""


def set_current_task(task_id: str) -> None:
    """Declare which task the adapter is about to serve (called by runners)."""
    global _CURRENT_TASK_ID
    _CURRENT_TASK_ID = task_id or ""


def current_task_id() -> str:
    """The runner-declared task id ("" when none declared)."""
    return _CURRENT_TASK_ID


def record_model_failure(step: int, error: str = "") -> None:
    """Count one failed model call for the current task and log the event."""
    key = _CURRENT_TASK_ID or "<unknown>"
    MODEL_FAILURES[key] = MODEL_FAILURES.get(key, 0) + 1
    log_event("tau3.model_call_failed", task=key, step=step, error=error)


def take_model_failures(task_id: str = "") -> int:
    """Return and reset the failed-model-call count for *task_id*.

    An empty *task_id* reads the ``<unknown>`` bucket (failures recorded
    while no current task was declared).
    """
    return MODEL_FAILURES.pop(task_id or "<unknown>", 0)


@dataclass
class SwayBotState:
    """Simple mutable state for the tau2 runner.

    The runner passes the state back into ``generate_next_message`` each
    turn.  ``messages`` stores the conversation in OpenAI message format
    so the LLM brain can see the full multi-turn context.
    """

    messages: list[dict] = field(default_factory=list)
    step: int = 0
    force_final: bool = False
    kb_search_count: int = 0
    kb_exhausted: bool = False
    last_kb_content: str = ""
    # Pending discoverable-tool directives: {"tool", "text", "turns"} dicts.
    # They are re-injected into behavior_guidance every turn until the mapped
    # call (give_/unlock_ with that tool name) actually appears in the
    # conversation, or the injection cap is hit. One-shot directives were
    # ignored by the model on a single turn (observed: the user attempted
    # get_referral_link 3 times while the agent only SAID it had sent it).
    protocol_hints: list[dict] = field(default_factory=list)
    prompted_tools: set[str] = field(default_factory=set)
    # Optional deterministic call guard (call_guard.SessionGuard), created in
    # get_init_state only when SWAYBOT_TAU3_CALL_GUARD enables a switch.
    # Default: None — the official stack runs with zero guard intervention.
    guard: SessionGuard | None = None
    # kb_preserve 'persist' switch: discoverable tool names seen in RAW KB
    # results across the episode (tool -> first document title). Empty unless
    # SWAYBOT_TAU3_KB_PRESERVE enables 'persist'; rendered into behavior
    # guidance so the names survive context eviction.
    kb_tools_seen: dict[str, str] = field(default_factory=dict)
    # Local product-calc helper (SWAYBOT_TAU3_PRODUCT_CALC, default off):
    # total local helper calls this episode, and the same counts per tool
    # name. The adapter intercepts helper calls, executes them in-process and
    # re-prompts the brain; the counts surface in the runner's result row.
    product_calc_calls: int = 0
    product_calc_by_tool: dict[str, int] = field(default_factory=dict)


class SwayBotHalfDuplexAgent(HalfDuplexAgent):
    """Adapt a SwayBot Brain to tau2's HalfDuplexAgent interface."""

    def __init__(
        self,
        tools: list[Any],
        domain_policy: str,
        *,
        llm: str | None = None,
        llm_args: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(tools, domain_policy)

        self._instructions = domain_policy or ""
        self._max_steps = 100
        self._task = ""
        self._tau2_tools: dict[str, Any] = {}
        self._registry = self._build_registry(tools)
        self._behavior_guidance = self._build_behavior_guidance()
        self._order_payment_methods: dict[str, str] = {}
        self._tool_call_names: dict[str, str] = {}

        llm_args = llm_args or {}
        if llm:
            self._brain: Brain = LLMBrain(
                model=llm,
                temperature=llm_args.get("temperature", 0.0),
                max_tokens=llm_args.get("max_tokens", 16384),
            )
        else:
            self._brain = EchoBrain()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_behavior_guidance(self) -> str:
        """Combine the domain policy with identifier-handling guidance.

        SWAYBOT_EXTRA_GUIDANCE_FILE (if set) appends learned-knowledge lines
        to the guidance — the injection point for the knowledge-transfer
        experiment (memory-derived rules vs baseline).
        """
        parts = []
        if self._instructions:
            parts.append(self._instructions)
        parts.append(_BEHAVIOR_GUIDANCE)
        import os

        extra = os.environ.get("SWAYBOT_EXTRA_GUIDANCE_FILE", "").strip()
        if extra:
            from pathlib import Path as _P

            try:
                learned = _P(extra).read_text(encoding="utf-8").strip()
            except OSError:
                learned = ""
            if learned:
                parts.append(
                    _substitute(_prompt_text("extra_guidance"), learned=learned)
                )
        return "\n\n".join(parts)

    def _schema_for_tool(self, tool_name: str) -> dict[str, Any]:
        """Return the JSON schema for a tau2 tool (or registry fallback)."""
        tool = self._tau2_tools.get(tool_name)
        if tool is not None:
            return tool_schema_from_tau2(tool)
        for schema in self._registry.schemas():
            if schema.get("name") == tool_name:
                return schema
        return {}

    def _tool_name_for_call_id(
        self,
        call_id: str,
        conversation_messages: list[dict],
    ) -> str:
        """Map a tool_call_id to the tool name from the matching assistant call."""
        if not call_id:
            return ""
        if call_id in self._tool_call_names:
            return self._tool_call_names[call_id]
        for msg in reversed(conversation_messages):
            if msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                if tc.get("id") == call_id:
                    return tc.get("function", {}).get("name", "")
        return ""

    def _register_tool_call_names(self, assistant_message: dict) -> None:
        """Remember the mapping from tool_call_id to tool name."""
        for tc in assistant_message.get("tool_calls") or []:
            name = tc.get("function", {}).get("name", "")
            call_id = tc.get("id", "")
            if name and call_id:
                self._tool_call_names[call_id] = name

    def _build_registry(self, tools: list[Any]) -> ToolRegistry:
        registry = ToolRegistry()
        for t in tools:
            name = getattr(t, "name", "unknown")
            self._tau2_tools[name] = t
            swaybot_tool = Tool(
                name=name,
                description=getattr(t, "short_desc", "") or getattr(t, "long_desc", "") or "",
                inputs=tool_schema_from_tau2(t),
                output_type="string",
                fn=lambda **_: "[executed by tau2 environment]",
            )
            registry.register(name, swaybot_tool)

        # Register meta-tools so the brain can explicitly finish in text mode
        # (in native FC mode LLMBrain also injects them, but duplication is
        # harmless because LLMBrain checks existing names).
        if "final_answer" not in registry.names():
            registry.register(
                "final_answer",
                Tool(
                    name=FINAL_ANSWER_SCHEMA["name"],
                    description=FINAL_ANSWER_SCHEMA["description"],
                    inputs=FINAL_ANSWER_SCHEMA["parameters"],
                    output_type="string",
                    fn=lambda **_: "",
                ),
            )
        if "done" not in registry.names():
            registry.register(
                "done",
                Tool(
                    name=DONE_SCHEMA["name"],
                    description=DONE_SCHEMA["description"],
                    inputs=DONE_SCHEMA["parameters"],
                    output_type="string",
                    fn=lambda **_: "",
                ),
            )
        return registry

    def _openai_messages_from_tau2(
        self,
        message: UserMessage | ToolMessage | MultiToolMessage | AssistantMessage,
        conversation_messages: list[dict] | None = None,
    ) -> list[dict]:
        """Convert a tau2 message into one or more OpenAI-format messages."""
        conversation_messages = conversation_messages or []
        if isinstance(message, MultiToolMessage):
            return [
                msg
                for tm in message.tool_messages
                for msg in self._openai_messages_from_tau2(tm, conversation_messages)
            ]

        if isinstance(message, ToolMessage):
            call_id = getattr(message, "id", "") or ""
            tool_name = self._tool_name_for_call_id(call_id, conversation_messages)
            content = extract_message_content(message)
            if _is_kb_search(tool_name) and isinstance(content, str):
                content = self._summarize_kb_search_switched(content)
            else:
                content = summarize_tool_content(tool_name, content)
            # tau2 marks failed tool calls with ``error=True``, but that flag is
            # otherwise invisible — the failure sits in a role:tool message
            # indistinguishable from a success result.  Append a directive
            # remediation hint so the model sees *what* to fix and acts on it
            # instead of repeating the same failing call.
            is_error = bool(getattr(message, "error", False))
            if is_error and isinstance(content, str) and tool_name:
                augmented = augment_tool_error(
                    tool_name, content, self._param_names_for_tool(tool_name)
                )
                if augmented != content:
                    log_event("tau3.tool_error_augmented", tool=tool_name)
                content = augmented
            return [
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                }
            ]

        if isinstance(message, AssistantMessage):
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                return [
                    {
                        "role": "assistant",
                        "content": getattr(message, "content", None) or None,
                        "tool_calls": [
                            {
                                "id": getattr(tc, "id", "") or "",
                                "type": "function",
                                "function": {
                                    "name": getattr(tc, "name", "") or "",
                                    "arguments": json.dumps(
                                        getattr(tc, "arguments", {}) or {}
                                    ),
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                ]
            return [
                {
                    "role": "assistant",
                    "content": extract_message_content(message) or None,
                }
            ]

        # UserMessage (or anything content-based)
        return [{"role": "user", "content": extract_message_content(message)}]

    def _param_names_for_tool(self, tool_name: str) -> list[str]:
        """Return the canonical parameter names for a tau2 tool."""
        tool = self._tau2_tools.get(tool_name)
        if tool is None:
            return []
        params = getattr(tool, "params", None)
        if params is not None:
            return list(getattr(params, "model_fields", {}).keys())
        return []

    def _update_order_payment_methods(
        self,
        message: ToolMessage,
        tool_name: str,
    ) -> None:
        """Remember the original payment method for each order we look up."""
        if tool_name != "get_order_details":
            return
        content = extract_message_content(message)
        if not isinstance(content, str):
            return
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return
        order_id = data.get("order_id")
        payment_history = data.get("payment_history") or []
        if not order_id or not isinstance(payment_history, list):
            return
        for payment in payment_history:
            if isinstance(payment, dict) and payment.get("payment_method_id"):
                self._order_payment_methods[order_id] = payment["payment_method_id"]
                break

    def _record_order_payment_methods(
        self,
        message: UserMessage | ToolMessage | MultiToolMessage,
        state: SwayBotState,
    ) -> None:
        """Update payment-method cache from any ToolMessages in *message*."""
        if isinstance(message, MultiToolMessage):
            for tm in message.tool_messages:
                call_id = getattr(tm, "id", "") or ""
                tool_name = self._tool_name_for_call_id(call_id, state.messages)
                self._update_order_payment_methods(tm, tool_name)
        elif isinstance(message, ToolMessage):
            call_id = getattr(message, "id", "") or ""
            tool_name = self._tool_name_for_call_id(call_id, state.messages)
            self._update_order_payment_methods(message, tool_name)

    def _normalize_tool_args(
        self,
        tool_name: str,
        args: Any,
        order_id: str | None = None,
    ) -> dict[str, Any]:
        """Map LLM argument names/types onto the tau2 tool's canonical schema."""
        if not isinstance(args, dict):
            return {}
        param_names = self._param_names_for_tool(tool_name)
        schema = self._schema_for_tool(tool_name)
        normalized = normalize_tool_args(tool_name, args, param_names, schema)

        # Fill in a missing / placeholder payment method for order changes.
        if tool_name in {
            "exchange_delivered_order_items",
            "modify_pending_order_items",
            "return_delivered_order_items",
        }:
            payment = normalized.get("payment_method_id")
            if not payment or payment == "original":
                lookup_order_id = order_id or str(normalized.get("order_id") or "")
                inferred = self._order_payment_methods.get(lookup_order_id)
                if inferred:
                    normalized["payment_method_id"] = inferred

        # Force KB_search family tools to retrieve enough documents. The model
        # often calls KB_search_bm25 with a small k (5 or 10) despite guidance
        # to use k=20, and for multi-document compare tasks the best-fit
        # document (e.g. the personal Gold Rewards Card) routinely ranks 14th+
        # — a small k silently drops it, leaving the agent unable to find the
        # card it must recommend. Clamp k up to 20 for any KB_search call.
        if _is_kb_search(tool_name):
            # Only clamp when THIS variant's schema accepts k; the bm25
            # variant's KB_search() rejects it (the agent diagnosed this
            # through repeated signature errors and said so — correctly).
            schema = self._schema_for_tool(tool_name) or {}
            accepts_k = "k" in (schema.get("parameters", {}) or {}).get(
                "properties", {}
            )
            if accepts_k:
                try:
                    k_val = int(normalized.get("k", 0) or 0)
                except (TypeError, ValueError):
                    k_val = 0
                if k_val < 20:
                    normalized["k"] = 20
            else:
                normalized.pop("k", None)
        return normalized

    def _collect_kb_content(self, messages: list[dict]) -> str:
        """Gather ALL accumulated KB_search results from the conversation.

        For multi-document comparison tasks (e.g. "which credit card has the
        highest cash back") the best-fit document is often in an *earlier*
        KB_search result, not the most recent one. Using only the last result
        (``state.last_kb_content``) can drop exactly the card the agent needs
        to recommend. We therefore walk the full message history, find every
        ``tool`` message whose matching assistant tool_call was a KB_search,
        and concatenate their (already-summarized) contents, de-duplicated by
        text so the same doc returned across searches is not repeated.
        """
        seen: set[str] = set()
        chunks: list[str] = []
        for msg in messages:
            if msg.get("role") != "tool" or not isinstance(msg.get("content"), str):
                continue
            call_id = msg.get("tool_call_id", "")
            tool_name = self._tool_name_for_call_id(call_id, messages)
            if not _is_kb_search(tool_name):
                continue
            text = msg["content"].strip()
            if not text:
                continue
            key = text[:200]
            if key in seen:
                continue
            seen.add(key)
            chunks.append(text)
        return "\n\n".join(chunks)

    def _synthesize_kb_answer(
        self,
        task: str,
        question: str,
        kb_content: str,
    ) -> str:
        """Turn summarized KB results into a concise answer for the user."""
        model = getattr(self._brain, "_model", None)
        if model is None:
            return kb_content[:2000] if kb_content else "I'm not sure; please contact support."
        is_cc_task = any(kw in (task or "").lower() for kw in _CREDIT_CARD_TASK_KEYWORDS)
        system_prompt = _prompt_text("kb_synthesis_system")
        user_prompt = _substitute(
            _prompt_text("kb_synthesis_user"),
            task=task,
            question=question,
            kb_content=kb_content,
            closing="",
        )
        if is_cc_task:
            system_prompt = _prompt_text("kb_synthesis_system_credit_card")
            user_prompt += _prompt_text("kb_synthesis_closing_credit_card")
        else:
            user_prompt += _prompt_text("kb_synthesis_closing_default")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        from swaybot.models import normalize_response

        try:
            response = normalize_response(model.generate(messages, tools=None))
        except Exception:
            response = None
        raw = response.text if response is not None else None
        return (
            (raw or "").strip()
            or kb_content[:2000]
            or "I'm not sure; please contact support."
        )

    def _collect_protocol_hints(self, kb_content: str, state: SwayBotState) -> None:
        """Compile the KB's own protocol language into explicit directives.

        Procedure docs consistently phrase tool handoffs ("Tool to provide to
        the user: `name(...)`", "unlock the internal `name` tool"), but weak
        models read the doc and still never issue the mapped call. Extract
        the tool name and queue a persistent directive naming the exact call.
        """
        for regex, template_name in (
            (_USER_SIDE_TOOL_RE, "protocol_hint_user_tool"),
            (_AGENT_SIDE_TOOL_RE, "protocol_hint_agent_tool"),
        ):
            m = regex.search(kb_content)
            if m:
                name = next(g for g in m.groups() if g)
                if name not in state.prompted_tools:
                    state.prompted_tools.add(name)
                    state.protocol_hints.append(
                        {
                            "tool": name,
                            "text": _substitute(
                                _prompt_text(template_name), name=name
                            ),
                            "turns": 0,
                        }
                    )

    _NOT_GIVEN_ERROR_RE = re.compile(
        r"Tool '([a-z][a-z0-9_]*(?:_[a-z0-9]+)*)' has not been given", re.IGNORECASE
    )
    _NOT_UNLOCKED_ERROR_RE = re.compile(
        r"Tool '([a-z][a-z0-9_]*(?:_[a-z0-9]+)*)' has not been unlocked", re.IGNORECASE
    )

    def _queue_error_directives(self, message, state: SwayBotState) -> None:
        """Turn explicit environment errors into immediate directives.

        When the USER tried to run a discoverable tool and got "has not been
        given", the agent must call give_discoverable_user_tool for that
        exact tool now (not narrate that it sent it). Same for the agent-side
        "has not been unlocked" error.
        """
        contents: list[str] = []
        if isinstance(message, MultiToolMessage):
            contents = [extract_message_content(tm) or "" for tm in message.tool_messages]
        elif isinstance(message, ToolMessage):
            contents = [extract_message_content(message) or ""]
        for text in contents:
            if not isinstance(text, str):
                continue
            m = self._NOT_GIVEN_ERROR_RE.search(text)
            if m:
                name = m.group(1)
                if name not in state.prompted_tools:
                    state.prompted_tools.add(name)
                    state.protocol_hints.append({
                        "tool": name,
                        "text": _substitute(
                            _prompt_text("error_directive_not_given"), name=name
                        ),
                        "turns": 0,
                    })
            m = self._NOT_UNLOCKED_ERROR_RE.search(text)
            if m:
                name = m.group(1)
                if name not in state.prompted_tools:
                    state.prompted_tools.add(name)
                    state.protocol_hints.append({
                        "tool": name,
                        "text": _substitute(
                            _prompt_text("error_directive_not_unlocked"), name=name
                        ),
                        "turns": 0,
                    })

    @staticmethod
    def _hint_satisfied(hint_tool: str, messages: list[dict]) -> bool:
        """True once a give_/unlock_ call naming the tool is in the history."""
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                name = tc.get("function", {}).get("name", "")
                args = tc.get("function", {}).get("arguments", "") or ""
                if (name == "give_discoverable_user_tool" or
                        name == "unlock_discoverable_agent_tool") and hint_tool in args:
                    return True
        return False

    @staticmethod
    def _summarize_kb_search(content: str) -> str:
        """Compress KB_search results to compact per-document summaries.

        Full KB_search returns up to 20 documents, each potentially thousands
        of characters — far too much for the model's context window. We keep a
        compact summary of every returned document (title + the first few
        substantive content lines) rather than only the top 3, because for
        multi-document compare tasks (e.g. "which credit card has the highest
        cash back") the relevant document is often NOT among bm25's top 3 — it
        may rank 4th-8th and would be silently dropped, leaving the agent unable
        to find the card it needs to recommend.

        We keep every entry but cap each entry's snippet so total size stays
        bounded; a trailing note records how many results were returned.

        In addition to the first few lines, we ALWAYS keep lines that carry the
        comparison-critical banking terms (cash back, annual fee, rewards rate,
        foreign transaction fee, Rho-Bank+ requirement, APY). These terms often
        appear a few lines into a document (after eligibility/credit-score
        boilerplate), so a naive first-N truncation drops exactly the figures
        the agent needs to compare cards — which caused the agent to see the
        Gold Rewards Card as "cash back not specified" and recommend the wrong
        card.
        """
        entries = re.split(r"\n(?=\d+\.\s)", content.strip())
        kept: list[str] = []
        # Full-document retention, per the official tau-Knowledge setup
        # (arXiv:2603.04370): retrieval returns whole documents — they average
        # only 278.7 tokens, so 10 results ≈ 2.8k tokens and the 128k window
        # is not the constraint. The previous 3-line snippet truncation
        # discarded content the benchmark expects agents to read (avg 18.6
        # documents needed per task). Context overflow is handled by
        # _trim_messages_for_context, which evicts the oldest messages —
        # roughly the paper's "evict oldest retrieval outputs" policy.
        _DOC_CHAR_CAP = 1200
        # Procedure documents get a higher cap: they describe internal/
        # discoverable tools the agent must unlock/call (or hand to the user)
        # step by step, and their numbered steps + argument lists sit deep in
        # the body.
        _PROCEDURE_HINT_RE = re.compile(
            r"(?i)unlock_discoverable|call_discoverable|give_discoverable"
            r"|[a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{4}"
            r"|instruct them to run|provide the customer with this tool"
            r"|##\s*(process|prerequisites|tool arguments)"
        )
        _PROCEDURE_DOC_CAP = 1800
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            title_match = re.search(r"^\d+\.\s*(.*)$", entry, re.MULTILINE)
            title = title_match.group(1).strip() if title_match else entry.splitlines()[0]
            content_match = re.search(
                r"Content:\s*(.*?)(?=\n\s*\d+\.\s|\Z)", entry, re.DOTALL
            )
            body = content_match.group(1) if content_match else ""
            cap = _PROCEDURE_DOC_CAP if _PROCEDURE_HINT_RE.search(body) else _DOC_CHAR_CAP
            snippet = body.strip()[:cap]
            kept.append(f"{title}\n{snippet}" if snippet else title)
        note = ""
        total = len(entries)
        shown = len(kept)
        if total and shown < total:
            note = f"\n\n...[showing {shown} of {total} KB results]"
        elif total:
            note = f"\n\n[showing all {total} KB results]"
        return "\n\n".join(kept) + note

    def _summarize_kb_search_switched(self, content: str) -> str:
        """Summarize a KB result, honoring kb_preserve's summ/procedure switches.

        Default (SWAYBOT_TAU3_KB_PRESERVE unset/empty): the official
        _summarize_kb_search, byte-identical. With 'summ'/'procedure' on,
        kb_preserve.summarize_kb_search re-derives the summary from the raw
        text — appending per-document tool-name lines and/or keeping
        procedure documents whole — and the interventions are counted.
        """
        switches = kb_preserve.enabled_switches()
        if not ({"summ", "procedure"} & switches):
            return self._summarize_kb_search(content)
        text, counts = kb_preserve.summarize_kb_search(
            content,
            summ="summ" in switches,
            procedure="procedure" in switches,
        )
        if counts.get("annotated"):
            kb_preserve.record_kb_event(
                _CURRENT_TASK_ID, "summ", action="annotate",
                weight=counts["annotated"], chars=len(content),
            )
        if counts.get("preserved"):
            kb_preserve.record_kb_event(
                _CURRENT_TASK_ID, "procedure", action="preserve",
                weight=counts["preserved"], chars=len(content),
            )
        return text

    @staticmethod
    def _trim_messages_for_context(messages: list[dict]) -> list[dict]:
        """Drop old messages so the prompt stays within a rough token budget.

        Keeps the leading anchors (the agent greeting and the first user
        message, which carries the task) plus as many recent messages as fit
        under _MAX_CONTEXT_CHARS.

        Boundary safety: the OpenAI-compatible API rejects a ``tool`` message
        whose matching assistant ``tool_calls`` entry is absent (bigmodel
        returns error 1214 "messages 参数非法"). Because the recent window is
        taken from the end, a tool result can land at the boundary without its
        assistant call — such leading orphan tool messages are dropped.
        """
        if len(messages) <= _MAX_CONTEXT_MESSAGES:
            return messages

        def _message_chars(msg: dict) -> int:
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            extra = ""
            for tc in tool_calls:
                extra += tc.get("function", {}).get("arguments", "") or ""
            return len(str(content)) + len(extra)

        anchors: list[dict] = []
        anchor_idx: set[int] = set()
        for idx, msg in enumerate(messages[:3]):
            if msg.get("role") == "user" or (
                msg.get("role") == "assistant" and not msg.get("tool_calls")
            ):
                anchors.append(msg)
                anchor_idx.add(idx)
            if len(anchors) >= 2:
                break
        budget = _MAX_CONTEXT_CHARS - sum(_message_chars(m) for m in anchors)
        recent: list[dict] = []
        for idx in range(len(messages) - 1, -1, -1):
            if idx in anchor_idx:
                continue
            msg = messages[idx]
            cost = _message_chars(msg)
            if cost > budget and recent:
                break
            recent.append(msg)
            budget -= cost
        recent.reverse()
        # Drop leading orphan tool messages (results whose assistant call fell
        # outside the kept window) — they make the API reject the request.
        while recent and recent[0].get("role") == "tool":
            recent.pop(0)
        trimmed = list(anchors)
        trimmed.extend(recent)
        # Some OpenAI-compatible providers (bigmodel among them) reject two
        # consecutive assistant messages ("messages 参数非法"). If trimming
        # removed the interleaving user turn, drop the earlier plain-text
        # assistant (the greeting is expendable; tool-call messages are not,
        # because dropping one would orphan its tool results).
        out: list[dict] = []
        for msg in trimmed:
            if (
                msg.get("role") == "assistant"
                and out
                and out[-1].get("role") == "assistant"
                and not out[-1].get("tool_calls")
            ):
                out.pop()
            out.append(msg)
        return out

    def _remember_task(
        self,
        message: UserMessage | ToolMessage | MultiToolMessage,
        state: SwayBotState,
    ) -> None:
        """Store the first user message as the task description."""
        if isinstance(message, UserMessage):
            text = extract_message_content(message)
            if text and not self._task:
                self._task = text

    def _observe_for_guard(
        self,
        message: UserMessage | ToolMessage | MultiToolMessage,
        state: SwayBotState,
    ) -> None:
        """Feed the call guard everything the agent legitimately sees.

        Tool results (via their ``error`` flag) and user messages only — the
        same messages the conversion above already walked. User-side tool
        calls never pass through this adapter (the tau2 orchestrator routes
        them user->env->user), so they are never observed, matching production.
        """
        guard = state.guard
        if guard is None:
            return
        if isinstance(message, MultiToolMessage):
            for tm in message.tool_messages:
                guard.observe(
                    extract_message_content(tm),
                    is_error=bool(getattr(tm, "error", False)),
                )
        elif isinstance(message, ToolMessage):
            guard.observe(
                extract_message_content(message),
                is_error=bool(getattr(message, "error", False)),
            )
        else:
            guard.observe(extract_message_content(message))

    def _kb_raw_results(
        self,
        message: UserMessage | ToolMessage | MultiToolMessage,
        state: SwayBotState,
    ) -> list[str]:
        """Raw (un-summarized) contents of the KB tool results in *message*.

        Error results are skipped: their text is not a retrieval result.
        Used by kb_preserve's 'persist' / 'hints' switches, which must scan
        the raw text so they inherit neither the summarizer's numbered-line
        cut nor context eviction.
        """
        contents: list[str] = []
        if isinstance(message, MultiToolMessage):
            pairs = [(tm, getattr(tm, "error", False)) for tm in message.tool_messages]
        elif isinstance(message, ToolMessage):
            pairs = [(message, getattr(message, "error", False))]
        else:
            return contents
        for tm, is_error in pairs:
            if is_error:
                continue
            tool_name = self._tool_name_for_call_id(
                getattr(tm, "id", "") or "", state.messages
            )
            if not _is_kb_search(tool_name):
                continue
            content = extract_message_content(tm)
            if isinstance(content, str) and content:
                contents.append(content)
        return contents

    # ------------------------------------------------------------------
    # Local product-calc helper (SWAYBOT_TAU3_PRODUCT_CALC, default off)
    # ------------------------------------------------------------------

    def _run_local_helper_loop(
        self,
        action: dict,
        state: SwayBotState,
        perception: dict[str, Any],
        call_info: dict,
    ) -> dict:
        """Intercept helper calls, execute them locally, re-prompt the brain.

        Helper tools live only in the brain's perception — never in the
        tau2-facing registry — so a helper call can not reach the environment
        as a ToolCall. Each executed call appends an assistant-with-tool_calls
        message plus the JSON tool result to the conversation and re-invokes
        the brain within the same turn. Caps (per turn / per episode) leave an
        un-executed helper call in *action*: the flow below then treats it
        like any unknown tool name and returns it as plain assistant text, so
        the episode continues normally instead of crashing.
        """
        per_turn = 0
        while product_calc.is_helper_tool(str(action.get("name", ""))):
            if (
                per_turn >= product_calc.MAX_CALLS_PER_TURN
                or state.product_calc_calls >= product_calc.MAX_CALLS_PER_EPISODE
            ):
                break  # model gave up on the helper (budget exhausted)
            per_turn += 1
            state.product_calc_calls += 1
            tool_name = str(action.get("name", ""))
            tool_args = action.get("args")
            if not isinstance(tool_args, dict):
                tool_args = {}
            state.product_calc_by_tool[tool_name] = (
                state.product_calc_by_tool.get(tool_name, 0) + 1
            )
            result_text = product_calc.dispatch(tool_name, tool_args)
            product_calc.record_calc_event(_CURRENT_TASK_ID, tool_name,
                                           step=state.step, args=tool_args,
                                           result=result_text)
            call_id = f"call_{state.step}_local_{per_turn}"
            state.messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(tool_args),
                    },
                }],
            })
            state.messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result_text,
            })
            self._register_tool_call_names(state.messages[-2])
            perception["messages"] = self._trim_messages_for_context(state.messages)
            action = self._brain.think(
                perception, perception["available_tools"], metadata=call_info
            )
            if call_info.get("model_failed"):
                # The re-prompt died: count it like any failed model call and
                # stop the loop. The fallback action is never a helper call,
                # so the episode continues on the normal path.
                record_model_failure(
                    step=state.step, error=str(call_info.get("error", ""))
                )
                break
        return action

    # ------------------------------------------------------------------
    # HalfDuplexAgent interface
    # ------------------------------------------------------------------

    def get_init_state(
        self,
        message_history: list[Any] | None = None,
    ) -> SwayBotState:
        """Return the initial state for a new simulation."""
        messages: list[dict] = []
        for msg in message_history or []:
            messages.extend(self._openai_messages_from_tau2(msg))
        switches = enabled_switches()
        guard = SessionGuard(switches) if switches else None
        return SwayBotState(messages=messages, guard=guard)

    def generate_next_message(
        self,
        message: UserMessage | ToolMessage | MultiToolMessage,
        state: SwayBotState,
    ) -> tuple[AssistantMessage, SwayBotState]:
        """One turn: decide which tool to call (or text to return)."""
        state.step += 1

        # ------------------------------------------------------------------
        # Convert the incoming tau2 message into OpenAI conversation format.
        # ------------------------------------------------------------------
        self._remember_task(message, state)
        state.messages.extend(self._openai_messages_from_tau2(message, state.messages))
        self._record_order_payment_methods(message, state)
        self._queue_error_directives(message, state)
        self._observe_for_guard(message, state)

        # If the environment just returned a KB_search result, force the
        # next turn to synthesize an answer instead of calling another tool.
        incoming_tool_name = ""
        if isinstance(message, ToolMessage):
            incoming_tool_name = self._tool_name_for_call_id(
                getattr(message, "id", "") or "", state.messages
            )
        elif isinstance(message, MultiToolMessage) and message.tool_messages:
            incoming_tool_names = {
                self._tool_name_for_call_id(
                    getattr(tm, "id", "") or "", state.messages
                )
                for tm in message.tool_messages
            }
            if any(_is_kb_search(n) for n in incoming_tool_names):
                incoming_tool_name = _KB_SEARCH_PREFIX
        if _is_kb_search(incoming_tool_name):
            state.kb_search_count += 1
            # Remember the (already summarized) KB content for final-answer synthesis.
            last_tool_content = ""
            for msg in reversed(state.messages):
                if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
                    last_tool_content = msg["content"]
                    break
            if last_tool_content:
                state.last_kb_content = last_tool_content
                # kb_preserve 'hints': collect the protocol hints from the RAW
                # KB text so the summarizer cut and context eviction cannot
                # hide the tool handoff language. Default (switch off): scan
                # the summarized text exactly as the official stack does.
                kb_switches = kb_preserve.enabled_switches()
                raw_results = (
                    self._kb_raw_results(message, state)
                    if "hints" in kb_switches or "persist" in kb_switches
                    else []
                )
                if "hints" in kb_switches and raw_results:
                    before = len(state.protocol_hints)
                    for raw in raw_results:
                        self._collect_protocol_hints(raw, state)
                    added = len(state.protocol_hints) - before
                    if added:
                        kb_preserve.record_kb_event(
                            _CURRENT_TASK_ID, "hints", action="queue", weight=added
                        )
                else:
                    self._collect_protocol_hints(last_tool_content, state)
                # kb_preserve 'persist': track discoverable tool names seen in
                # raw results so they can be re-surfaced in guidance after the
                # result messages themselves are evicted.
                if "persist" in kb_switches:
                    for raw in raw_results:
                        added = kb_preserve.accumulate_tools(state.kb_tools_seen, raw)
                        if added:
                            kb_preserve.record_kb_event(
                                _CURRENT_TASK_ID, "persist", action="track",
                                weight=added,
                            )
            if state.kb_search_count >= _MAX_KB_SEARCH_CALLS:
                state.kb_exhausted = True

        # Once the knowledge-base budget is exhausted, keep forcing a final answer
        # on subsequent turns so the agent does not search indefinitely.
        if state.kb_exhausted:
            state.force_final = True

        # ------------------------------------------------------------------
        # Keep the context window small enough for the model to emit a full
        # response.  Long banking_knowledge / retail runs otherwise truncate
        # tool calls and answers.
        # ------------------------------------------------------------------
        messages_for_brain = self._trim_messages_for_context(state.messages)

        kb_calls = sum(
            1
            for msg in state.messages
            if msg.get("role") == "assistant"
            and any(
                _is_kb_search(tc.get("function", {}).get("name", ""))
                for tc in (msg.get("tool_calls") or [])
            )
        )
        shell_calls = sum(
            1
            for msg in state.messages
            if msg.get("role") == "assistant"
            and any(
                tc.get("function", {}).get("name", "") in _RETRIEVAL_SANDBOX_TOOLS
                for tc in (msg.get("tool_calls") or [])
            )
        )
        behavior_guidance = self._behavior_guidance
        if state.protocol_hints:
            # Persistent until the mapped call actually happens (or cap).
            still_pending: list[dict] = []
            texts: list[str] = []
            for hint in state.protocol_hints:
                if self._hint_satisfied(hint["tool"], state.messages):
                    continue
                if hint["turns"] >= 6:
                    continue
                hint["turns"] += 1
                texts.append(hint["text"])
                still_pending.append(hint)
            state.protocol_hints = still_pending
            if texts:
                behavior_guidance = behavior_guidance + "\n\n" + "\n".join(texts)
        # kb_preserve 'persist': stable, sorted, bounded block of discoverable
        # tool names seen in raw KB results — informational only. Unlike the
        # protocol hints it has no satisfaction/cap lifecycle: its whole point
        # is to stay visible after early KB results are evicted.
        if state.kb_tools_seen and "persist" in kb_preserve.enabled_switches():
            block = (
                _prompt_text("kb_tools_block")
                + "\n"
                + kb_preserve.render_tools_block(state.kb_tools_seen)
            )
            behavior_guidance = behavior_guidance + "\n\n" + block
        if state.force_final:
            behavior_guidance = (
                behavior_guidance
                + "\n\n"
                + _prompt_text("force_final_guidance")
            )
        elif kb_calls >= _MAX_KB_SEARCH_CALLS:
            # Hit the KB_search cap: stop searching and synthesize from what we have.
            state.force_final = True
            behavior_guidance = (
                behavior_guidance
                + "\n\n"
                + _prompt_text("kb_cap_guidance")
            )
        elif shell_calls >= _MAX_SHELL_CALLS:
            # The banking_knowledge "alltools" variant includes a `shell` sandbox
            # for browsing KB documents. A weak model can waste dozens of steps
            # `ls`/`cat`/`grep`-ing the document directory. Hard-stop further
            # shell calls by nudging toward the proper transactional tools and
            # KB_search instead of forcing a premature final_answer (banking tasks
            # often need log_verification / submit_referral, not just a KB answer).
            behavior_guidance = (
                behavior_guidance
                + "\n\n"
                + _prompt_text("shell_cap_guidance")
            )
        elif shell_calls >= 2 and kb_calls == 0:
            # Early shell-browsing without any KB_search yet: nudge toward the
            # proper retrieval tool instead of letting the model grep raw docs.
            behavior_guidance = (
                behavior_guidance
                + "\n\n"
                + _prompt_text("shell_nudge_guidance")
            )

        # ------------------------------------------------------------------
        # Ask the SwayBot brain what to do next.
        # ------------------------------------------------------------------
        available_tools_for_brain = self._registry.names()
        tool_descriptions_for_brain = self._registry.schemas()
        if state.force_final:
            available_tools_for_brain = ["final_answer", "done"]
            tool_descriptions_for_brain = [FINAL_ANSWER_SCHEMA, DONE_SCHEMA]
        elif product_calc.enabled():
            # Local helper tools (SWAYBOT_TAU3_PRODUCT_CALC, default off):
            # offered to the BRAIN only. They are deliberately absent from
            # self._registry (the tau2-facing surface), so a helper call that
            # is not intercepted (budget exhausted) falls through to the
            # unknown-tool branch below instead of reaching the environment.
            available_tools_for_brain = (
                available_tools_for_brain + list(product_calc.HELPER_TOOLS)
            )
            tool_descriptions_for_brain = (
                tool_descriptions_for_brain + product_calc.tool_schemas()
            )
            behavior_guidance = (
                behavior_guidance + "\n\n" + _prompt_text("product_calc_tools")
            )

        perception: dict[str, Any] = {
            "task": self._task,
            "step": state.step,
            "max_steps": self._max_steps,
            "messages": messages_for_brain,
            "tool_descriptions": tool_descriptions_for_brain,
            "available_tools": available_tools_for_brain,
        }
        if behavior_guidance:
            perception["behavior_guidance"] = behavior_guidance

        call_info: dict = {}
        action = self._brain.think(
            perception, available_tools_for_brain, metadata=call_info
        )
        if call_info.get("model_failed"):
            # The brain returned a fallback action in place of a model
            # decision; count the failure so the runner can discard this
            # episode instead of scoring infrastructure noise as an agent
            # failure. (metadata["error"] is NOT the signal: it is written
            # on the first failed attempt and not cleared when a retry
            # succeeds — only metadata["model_failed"] means the call died.)
            record_model_failure(
                step=state.step, error=str(call_info.get("error", ""))
            )

        # Local product-calc helper (SWAYBOT_TAU3_PRODUCT_CALC, default off):
        # serve helper calls in-process and re-prompt within this turn, so a
        # helper call never becomes a tau2 ToolCall. With the switch off this
        # is a no-op and the official stack is untouched.
        if product_calc.enabled():
            action = self._run_local_helper_loop(
                action, state, perception, call_info
            )

        # ------------------------------------------------------------------
        # Enforce finalization after KB_search results.
        #
        # Even when tools are restricted to final_answer/done, some models
        # ignore the constraint and emit another KB_search (either as a native
        # tool call or as JSON text).  Rather than loop until max_steps,
        # override the action and answer from the KB result we already have.
        # ------------------------------------------------------------------
        tool_name = action.get("name", "")
        # When the KB budget is exhausted, the model often keeps emitting
        # retrieval intent — either as a native tool call the model shouldn't
        # be making anymore, or as prose carrying tool-call syntax. Two prose
        # shapes occur:
        #   (a) angle-bracket tags like "<KB_search_bm25 query=...>" that
        #       think() rewrote into a final_answer — caught by
        #       PROSE_TOOL_TAG_RE;
        #   (b) bracket-less residue like "KB_search_bm25 k 20 query ..."
        #       produced when think()'s tag-stripper removed the brackets but
        #       left the inner attribute words — caught by _TOOL_RESIDUE_RE
        #       (a final_answer whose text *starts with* a retrieval tool
        #       name is an attempted blocked call, not an answer).
        # In all cases the model's own text is NOT a real answer, so override
        # it and synthesize a proper answer from the KB results we already
        # have.
        if state.force_final:
            answer_text = action.get("args", {}).get("answer", "") if isinstance(action.get("args"), dict) else ""
            wants_tool = tool_name not in ("final_answer", "done") or bool(
                PROSE_TOOL_TAG_RE.search(answer_text)
                or _TOOL_RESIDUE_RE.search(answer_text)
            )
            if wants_tool:
                question = ""
                for msg in reversed(state.messages):
                    if msg.get("role") == "user":
                        question = msg.get("content", "")
                        break
                kb_content = self._collect_kb_content(state.messages)
                answer = self._synthesize_kb_answer(self._task, question, kb_content)
                action = {"name": "final_answer", "args": {"answer": answer}}
                tool_name = "final_answer"

        # ------------------------------------------------------------------
        # Convert SwayBot action back into a tau2 AssistantMessage.
        # ------------------------------------------------------------------
        tool_args = action.get("args", {})

        # Guard against hallucinated tool names in text mode.
        if (
            tool_name
            and tool_name not in ("done", "final_answer", "echo")
            and tool_name not in self._registry.names()
        ):
            text = _substitute(
                _prompt_text("unknown_tool_error"),
                tool_name=tool_name,
                available_tools=", ".join(self._registry.names()),
            )
            assistant_msg = AssistantMessage(role="assistant", content=text)
            state.messages.append({"role": "assistant", "content": text})
            state.force_final = False
            return assistant_msg, state

        if tool_name and tool_name not in ("done", "final_answer", "echo"):
            tool_args = self._normalize_tool_args(
                tool_name, tool_args, order_id=tool_args.get("order_id")
            )
            # Deterministic call guard (SWAYBOT_TAU3_CALL_GUARD, default off):
            # block ungrounded ids / hallucinated discoverable-tool names with
            # an actionable error, and optionally strip give's prefilled
            # arguments. Runs AFTER normalization, BEFORE the environment sees
            # anything, so a blocked call never mutates state.
            if state.guard is not None:
                block = state.guard.check_call(tool_name, tool_args)
                if block is not None:
                    record_guard_event(
                        _CURRENT_TASK_ID,
                        block.switch,
                        tool=tool_name,
                        key=block.key,
                        value=block.value,
                    )
                    if block.switch == "names":
                        text = _substitute(
                            _prompt_text("guard_names_error"),
                            value=block.value,
                            candidates=", ".join(block.candidates) or "(none yet)",
                        )
                    else:
                        text = _substitute(
                            _prompt_text("guard_ids_error"),
                            key=block.key,
                            value=block.value,
                            candidates=", ".join(block.candidates) or "(none yet)",
                        )
                    assistant_msg = AssistantMessage(role="assistant", content=text)
                    state.messages.append({"role": "assistant", "content": text})
                    state.force_final = False
                    return assistant_msg, state
                tool_args, stripped = state.guard.strip_give_arguments(
                    tool_name, tool_args
                )
                if stripped:
                    record_guard_event(
                        _CURRENT_TASK_ID, "give", action="strip", tool=tool_name
                    )
            tool_call_id = f"call_{state.step}"
            assistant_msg = AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=tool_call_id,
                        name=tool_name,
                        arguments=tool_args if isinstance(tool_args, dict) else {},
                        requestor="assistant",
                    )
                ],
            )
            state.messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(
                                    tool_args if isinstance(tool_args, dict) else {}
                                ),
                            },
                        }
                    ],
                }
            )
            self._register_tool_call_names(state.messages[-1])
        else:
            text = ""
            if tool_name == "final_answer":
                text = tool_args.get("answer", "") if isinstance(tool_args, dict) else ""
            elif tool_name == "echo":
                text = tool_args.get("message", "") if isinstance(tool_args, dict) else ""
            else:
                text = action.get("text", "")
            text = text or "Done."
            assistant_msg = AssistantMessage(role="assistant", content=text)
            state.messages.append({"role": "assistant", "content": text})

        state.force_final = False
        return assistant_msg, state
