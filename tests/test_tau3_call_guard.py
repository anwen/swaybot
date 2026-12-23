"""Unit + golden tests for the deterministic tau3 call guard.

The guard (benchmarks/tau3bench/call_guard.py) is default-OFF: the official
stack must be byte-identical. These tests pin down, per switch: what gets
blocked, what never gets blocked, that error results cannot whitelist a
failed value, case/whitespace tolerance, and the exact error texts the model
sees (golden snapshots under tests/golden/, same fixture-as-spec methodology
as tests/test_tau3_prompt_snapshots.py).

Regenerate goldens with:

    UPDATE_GOLDEN=1 python -m pytest tests/test_tau3_call_guard.py

No network, no real LLM, no transcripts: a scripted recording brain stands
in for the model.
"""

import os
from pathlib import Path

import pytest
from tau2.data_model.message import ToolMessage, UserMessage

from benchmarks.tau3bench.adapter import SwayBotHalfDuplexAgent
from benchmarks.tau3bench.call_guard import (
    GUARD_ENV_VAR,
    GuardBlock,
    SessionGuard,
    enabled_switches,
    record_guard_event,
    take_guard_counts,
)

GOLDEN_DIR = Path(__file__).parent / "golden"


def _snapshot(name: str, content: str) -> None:
    """Compare *content* to the golden file, regenerating under UPDATE_GOLDEN."""
    golden = GOLDEN_DIR / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        golden.write_text(content, encoding="utf-8")
    assert golden.exists(), (
        f"missing golden {golden.name}; run UPDATE_GOLDEN=1 pytest "
        "tests/test_tau3_call_guard.py to create it, then review the diff"
    )
    assert content == golden.read_text(encoding="utf-8"), (
        f"tau3 guard text '{name}' drifted from golden {golden.name}; if the "
        "change is intentional, regenerate goldens and record the rationale "
        "in the commit message"
    )


class _RecordingBrain:
    """Scripted brain: records every perception, returns queued actions."""

    def __init__(self, actions=None):
        self.actions = list(actions or [])
        self.perceptions = []

    def think(self, perception, available_tools, metadata=None, **_):
        self.perceptions.append(perception)
        if self.actions:
            return self.actions.pop(0)
        return {"name": "final_answer", "args": {"answer": "ok"}}


class _FakeTau2Tool:
    """Minimal duck-typed tau2 tool: enough for the adapter registry."""

    def __init__(self, name, properties=None):
        self.name = name
        self.short_desc = name
        self.long_desc = name
        self.openai_schema = {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": properties or {},
                },
            },
        }


_TOOLS = [
    _FakeTau2Tool("close_debit_card", {"card_id": {"type": "string"}}),
    _FakeTau2Tool(
        "unlock_discoverable_agent_tool", {"agent_tool_name": {"type": "string"}}
    ),
    _FakeTau2Tool(
        "give_discoverable_user_tool",
        {"discoverable_tool_name": {"type": "string"}, "arguments": {"type": "string"}},
    ),
]


def _make_agent(brain=None):
    agent = SwayBotHalfDuplexAgent(tools=_TOOLS, domain_policy="")
    if brain is not None:
        agent._brain = brain
    return agent


# ---------------------------------------------------------------------------
# enabled_switches: env parsing
# ---------------------------------------------------------------------------


def test_switches_default_off(monkeypatch):
    monkeypatch.delenv(GUARD_ENV_VAR, raising=False)
    assert enabled_switches() == frozenset()


def test_switches_parse_list_and_all(monkeypatch):
    monkeypatch.setenv(GUARD_ENV_VAR, "ids, names")
    assert enabled_switches() == frozenset({"ids", "names"})
    monkeypatch.setenv(GUARD_ENV_VAR, " ALL ")
    assert enabled_switches() == frozenset({"ids", "names", "give"})


def test_switches_unknown_token_raises(monkeypatch):
    monkeypatch.setenv(GUARD_ENV_VAR, "ids, id")
    with pytest.raises(ValueError, match="unknown"):
        enabled_switches()


def test_switches_explicit_raw_argument():
    assert enabled_switches("give") == frozenset({"give"})
    assert enabled_switches("") == frozenset()


# ---------------------------------------------------------------------------
# SessionGuard.ids
# ---------------------------------------------------------------------------

_CARD_RESULT = (
    '[{"card_id": "dbc_abc123_lb", "account_id": "chk_abc123_1", '
    '"status": "ACTIVE"}]'
)


def test_ids_blocks_value_never_seen():
    guard = SessionGuard({"ids"})
    block = guard.check_call(
        "close_debit_card_4721", {"card_id": "dbc_nowhere_zz"}
    )
    assert isinstance(block, GuardBlock)
    assert block.switch == "ids"
    assert block.value == "dbc_nowhere_zz"
    assert block.key == "card_id"


def test_ids_passes_value_seen_in_tool_result():
    guard = SessionGuard({"ids"})
    guard.observe(_CARD_RESULT)
    assert guard.check_call("close_debit_card_4721", {"card_id": "dbc_abc123_lb"}) is None


def test_ids_passes_value_seen_in_user_message():
    guard = SessionGuard({"ids"})
    guard.observe("My card dbc_abc123_lb was stolen.")
    assert guard.check_call("freeze_debit_card_3892", {"card_id": "dbc_abc123_lb"}) is None


def test_ids_passes_value_in_free_text_result():
    guard = SessionGuard({"ids"})
    guard.observe("Found 1 record(s):\n\n1. Record ID: mc78a5b9d2\n   user_id: mc78a5b9d2")
    assert guard.check_call("get_user_information_by_id", {"user_id": "mc78a5b9d2"}) is None


def test_ids_checks_inside_wrapper_arguments_json():
    guard = SessionGuard({"ids"})
    guard.observe(_CARD_RESULT)
    ok = {
        "agent_tool_name": "close_debit_card_4721",
        "arguments": '{"card_id": "dbc_abc123_lb", "reason": "lost"}',
    }
    assert guard.check_call("call_discoverable_agent_tool", ok) is None
    bad = {
        "agent_tool_name": "close_debit_card_4721",
        "arguments": '{"card_id": "dbc_phantom_lb", "reason": "lost"}',
    }
    block = guard.check_call("call_discoverable_agent_tool", bad)
    assert block is not None and block.value == "dbc_phantom_lb"


def test_ids_skips_give_calls():
    guard = SessionGuard({"ids"})
    args = {
        "discoverable_tool_name": "deposit_check_3847",
        "arguments": '{"account_id": "never_seen_123"}',
    }
    assert guard.check_call("give_discoverable_user_tool", args) is None


def test_ids_case_and_whitespace_tolerant():
    guard = SessionGuard({"ids"})
    guard.observe(_CARD_RESULT)
    assert guard.check_call("t", {"card_id": " DBC_ABC123_LB "}) is None


def test_ids_empty_and_non_id_keys_ignored():
    guard = SessionGuard({"ids"})
    assert guard.check_call("log_verification", {"name": "Chen", "card_id": ""}) is None


def test_ids_candidates_same_key_first_and_capped():
    guard = SessionGuard({"ids"})
    guard.observe(_CARD_RESULT)
    other = ['{"transaction_id": "txn_00%d"' % i for i in range(20)]
    guard.observe("[" + ", ".join(t + "}" for t in other) + "]")
    block = guard.check_call("close_debit_card_4721", {"card_id": "dbc_phantom"})
    assert block.candidates[:1] == ("dbc_abc123_lb",)
    assert len(block.candidates) <= 12


def test_error_result_does_not_whitelist_value():
    guard = SessionGuard({"ids"})
    guard.observe(
        "Error: card_id 'dbc_phantom_lb' not found", is_error=True
    )
    assert guard.check_call("close_debit_card_4721", {"card_id": "dbc_phantom_lb"}) is not None


def test_disabled_guard_blocks_nothing():
    guard = SessionGuard(frozenset())
    assert guard.check_call("close_debit_card_4721", {"card_id": "dbc_x"}) is None
    assert guard.check_call("unlock_discoverable_agent_tool", {"agent_tool_name": "nope_1234"}) is None
    _, stripped = guard.strip_give_arguments(
        "give_discoverable_user_tool", {"arguments": "{}"}
    )
    assert stripped is False


# ---------------------------------------------------------------------------
# SessionGuard.names
# ---------------------------------------------------------------------------

_KB_DOC = (
    "1. Dispute Procedure (Internal)\n ID: doc_dispute\n Score: 9.0\n"
    " Content: Unlock the internal `file_cash_back_dispute_2934` tool, "
    "or have the user run `get_referral_link(user_id=...)`."
)


def test_names_blocks_hallucinated_target():
    guard = SessionGuard({"names"})
    block = guard.check_call(
        "unlock_discoverable_agent_tool", {"agent_tool_name": "get_disputes_9999"}
    )
    assert isinstance(block, GuardBlock)
    assert block.switch == "names"
    assert block.value == "get_disputes_9999"


def test_names_passes_target_from_retrieved_doc():
    guard = SessionGuard({"names"})
    guard.observe(_KB_DOC)
    assert guard.check_call(
        "unlock_discoverable_agent_tool", {"agent_tool_name": "file_cash_back_dispute_2934"}
    ) is None
    assert guard.check_call(
        "give_discoverable_user_tool", {"discoverable_tool_name": "get_referral_link"}
    ) is None


def test_names_case_and_whitespace_tolerant():
    guard = SessionGuard({"names"})
    guard.observe(_KB_DOC)
    assert guard.check_call(
        "unlock_discoverable_agent_tool", {"agent_tool_name": " File_Cash_Back_Dispute_2934 "}
    ) is None


def test_names_ignores_non_wrapper_tools():
    guard = SessionGuard({"names"})
    assert guard.check_call("KB_search", {"query": "dispute"}) is None


def test_names_error_result_does_not_whitelist_name():
    guard = SessionGuard({"names"})
    guard.observe("Error: Unknown agent tool 'get_disputes_9999'.", is_error=True)
    assert guard.check_call(
        "unlock_discoverable_agent_tool", {"agent_tool_name": "get_disputes_9999"}
    ) is not None


# ---------------------------------------------------------------------------
# SessionGuard.give
# ---------------------------------------------------------------------------


def test_give_strip_removes_arguments_only():
    guard = SessionGuard({"give"})
    args = {"discoverable_tool_name": "deposit_check_3847", "arguments": '{"a": 1}'}
    stripped, changed = guard.strip_give_arguments("give_discoverable_user_tool", args)
    assert changed is True
    assert stripped == {"discoverable_tool_name": "deposit_check_3847"}
    assert guard.give_strips == 1


def test_give_strip_keeps_bare_give_untouched():
    guard = SessionGuard({"give"})
    args = {"discoverable_tool_name": "deposit_check_3847"}
    stripped, changed = guard.strip_give_arguments("give_discoverable_user_tool", args)
    assert changed is False and stripped is args
    assert guard.give_strips == 0


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------


def test_guard_counts_record_and_take():
    record_guard_event("task_x", "ids", tool="t", value="v")
    record_guard_event("task_x", "ids", tool="t2", value="v2")
    record_guard_event("task_x", "give", action="strip", tool="give_discoverable_user_tool")
    assert take_guard_counts("task_x") == {"ids": 2, "give": 1}
    assert take_guard_counts("task_x") == {}


# ---------------------------------------------------------------------------
# Adapter integration (env-driven)
# ---------------------------------------------------------------------------


def test_adapter_guard_off_by_default(monkeypatch):
    """With the env unset the exact same call produces a ToolCall (no guard)."""
    monkeypatch.delenv(GUARD_ENV_VAR, raising=False)
    brain = _RecordingBrain([{"name": "close_debit_card", "args": {"card_id": "dbc_zz"}}])
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    assert state.guard is None
    msg, _ = agent.generate_next_message(
        UserMessage(role="user", content="close my card"), state
    )
    assert msg.tool_calls and msg.tool_calls[0].name == "close_debit_card"


def test_adapter_ids_block_returns_error_text(monkeypatch):
    monkeypatch.setenv(GUARD_ENV_VAR, "ids")
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "Let me check your cards."}},
            {"name": "close_debit_card", "args": {"card_id": "dbc_phantom_lb"}},
        ]
    )
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    assert state.guard is not None and state.guard.switches == {"ids"}
    agent.generate_next_message(
        UserMessage(role="user", content="close my card"), state
    )
    result, _ = agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=_CARD_RESULT), state
    )
    # The card lookup result is observed, then the brain's close call carries
    # an ID that never appeared: the guard blocks it and returns plain text
    # (no tool call reached the environment).
    assert result.tool_calls is None
    assert "dbc_phantom_lb" in result.content
    assert "dbc_abc123_lb" in result.content
    _snapshot("tau3-guard-ids-error", result.content)
    # observability: the block landed in the conversation and counters
    assert any(
        "dbc_phantom_lb" in (m.get("content") or "") for m in state.messages
    )


def test_adapter_names_block_lists_known_tools(monkeypatch):
    monkeypatch.setenv(GUARD_ENV_VAR, "names")
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "Let me look that up."}},
            {
                "name": "unlock_discoverable_agent_tool",
                "args": {"agent_tool_name": "get_disputes_9999"},
            },
        ]
    )
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    agent.generate_next_message(
        ToolMessage(id="call_0", role="tool", content=_KB_DOC), state
    )
    result, _ = agent.generate_next_message(
        UserMessage(role="user", content="go on"), state
    )
    assert result.tool_calls is None
    assert "get_disputes_9999" in result.content
    assert "file_cash_back_dispute_2934" in result.content
    _snapshot("tau3-guard-names-error", result.content)


def test_adapter_give_strip(monkeypatch):
    monkeypatch.setenv(GUARD_ENV_VAR, "give")
    brain = _RecordingBrain(
        [
            {
                "name": "give_discoverable_user_tool",
                "args": {
                    "discoverable_tool_name": "deposit_check_3847",
                    "arguments": '{"account_id": "chk_1"}',
                },
            }
        ]
    )
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    result, _ = agent.generate_next_message(
        UserMessage(role="user", content="deposit a check"), state
    )
    assert result.tool_calls, "give still executes, minus arguments"
    call = result.tool_calls[0]
    assert call.name == "give_discoverable_user_tool"
    assert "arguments" not in call.arguments
    assert call.arguments["discoverable_tool_name"] == "deposit_check_3847"


def test_adapter_block_resets_force_final(monkeypatch):
    """A blocked attempt is visible in history and in the per-task counters."""
    monkeypatch.setenv(GUARD_ENV_VAR, "ids")
    take_guard_counts("<unknown>")  # isolate from other integration tests
    brain = _RecordingBrain([{"name": "close_debit_card", "args": {"card_id": "nope"}}])
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    result, new_state = agent.generate_next_message(
        UserMessage(role="user", content="go"), state
    )
    assert result.tool_calls is None
    assert new_state.force_final is False
    assert take_guard_counts("<unknown>") == {"ids": 1}
