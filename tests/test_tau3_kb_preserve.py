"""Unit + golden tests for the tau3 KB information-preservation switches.

kb_preserve (benchmarks/tau3bench/kb_preserve.py) is default-OFF: the
official stack must be byte-identical. DOCGAP
(experiments/tau3-improve-20261024/DOCGAP.md) showed the harness loses KB
information after retrieval (numbered-line summarizer cut + 60k-char
eviction); these tests pin down, per switch (summ / procedure / persist /
hints): what gets restored, what never changes, eviction survival, the
intervention counters, the exact on-state texts the model sees (golden
snapshots under tests/golden/, same fixture-as-spec methodology as
tests/test_tau3_prompt_snapshots.py), and — via a fixture recorded from the
PRE-change tree — that with the switches off the exact messages handed to
the brain are byte-identical to the official stack.

Regenerate goldens with:

    UPDATE_GOLDEN=1 python -m pytest tests/test_tau3_kb_preserve.py

The off-state fixture (tau3-kbpreserve-off-messages.json) was recorded by
running ``run_off_stream`` against a pre-change checkout
(``git archive eb5ab38 | tar -x -C /tmp/kbpreserve-base`` then a driver that
puts /tmp/kbpreserve-base first on sys.path and calls run_off_stream from
this module — deliberately no kb_preserve import at module level, so this
module imports cleanly inside a pre-change tree).

No network, no real LLM, no transcripts: a scripted recording brain stands
in for the model. The tau2 task data is NOT needed: tests inject the
golden tool-name list instead of building the real corpus map (one test
covers the real builder).
"""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from tau2.data_model.message import ToolMessage, UserMessage

from benchmarks.tau3bench.adapter import SwayBotHalfDuplexAgent

GOLDEN_DIR = Path(__file__).parent / "golden"
REPO_ROOT = Path(__file__).parent.parent

# Injected golden tool names (the real map is built from tau2 task data in
# golden_tool_names(); most tests run against this small injected set).
_FAKE_TOOLS = (
    "file_credit_card_transaction_dispute_4829",
    "file_debit_card_transaction_dispute_6281",
    "get_card_last_4_digits",
    "get_referral_link",
)


@pytest.fixture
def fake_tools(monkeypatch):
    """Inject the golden tool-name list without touching tau2 task data."""
    import benchmarks.tau3bench.kb_preserve as kb_preserve

    monkeypatch.setattr(kb_preserve, "_GOLDEN_TOOLS", _FAKE_TOOLS)
    return kb_preserve


@pytest.fixture(autouse=True)
def _clear_kb_counters():
    import benchmarks.tau3bench.kb_preserve as kb_preserve

    kb_preserve.KB_PRESERVE_COUNTS.clear()
    yield
    kb_preserve.KB_PRESERVE_COUNTS.clear()


def _kbp():
    import benchmarks.tau3bench.kb_preserve as kb_preserve

    return kb_preserve


# ---------------------------------------------------------------------------
# Fixtures-as-spec helper (same as the other tau3 test modules)
# ---------------------------------------------------------------------------


def _snapshot(name: str, content: str) -> None:
    golden = GOLDEN_DIR / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        golden.write_text(content, encoding="utf-8")
    assert golden.exists(), (
        f"missing golden {golden.name}; run UPDATE_GOLDEN=1 pytest "
        "tests/test_tau3_kb_preserve.py to create it, then review the diff"
    )
    assert content == golden.read_text(encoding="utf-8"), (
        f"tau3 kb-preserve text '{name}' drifted from golden {golden.name}; "
        "if the change is intentional, regenerate goldens and record the "
        "rationale in the commit message"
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


# A realistic procedure document: numbered steps with multi-line bodies and a
# "### Tool Arguments" tail — exactly the region the official summarizer
# reduces to bare title stubs (the tool names below sit AFTER the last
# numbered line, as in task_043's real naming document).
_DOC_DISPUTE = """1. Internal: Filing a Credit Card Transaction Dispute
   ID: doc_dispute_proc
   Score: 18.0
   Content: ## Dispute Process

1. Verify the transaction appears in the customer's transaction history.
2. Unlock the internal dispute tool before calling it.
   The tool must be unlocked with unlock_discoverable_agent_tool before use.
3. File the dispute with the transaction id and a reason code.

### Tool Arguments

- transaction_id (string): the disputed transaction
- reason (string): why the customer disputes the charge

Use file_credit_card_transaction_dispute_4829 for credit card transactions.
For debit card transactions use file_debit_card_transaction_dispute_6281
instead. To read back the last four digits, provide the customer with this tool: `get_card_last_4_digits(...)`."""

_DOC_PLAIN = """2. Platinum Card Benefits
   ID: doc_platinum
   Score: 9.5
   Content: The Platinum Card includes travel insurance and purchase
protection. Annual fee is $0.00 the first year. Cash back on all purchases:
1.0%. This document has no numbered steps."""

RAW_RESULT = "\n\n".join([_DOC_DISPUTE, _DOC_PLAIN])

_DISPUTE_TOOL = "file_credit_card_transaction_dispute_4829"
_DEBIT_TOOL = "file_debit_card_transaction_dispute_6281"

_DOMAIN_POLICY = (
    "You are a customer service agent for a fictional bank. "
    "Follow the domain policy exactly."
)


def _stub_tool(name):
    return SimpleNamespace(name=name, short_desc=f"stub {name}", params=None)


def _make_agent(brain=None, tools=()):
    agent = SwayBotHalfDuplexAgent(tools=list(tools), domain_policy=_DOMAIN_POLICY)
    if brain is not None:
        agent._brain = brain
    return agent


# ---------------------------------------------------------------------------
# Switch parsing
# ---------------------------------------------------------------------------


def test_switches_default_off(monkeypatch):
    kb_preserve = _kbp()
    monkeypatch.delenv(kb_preserve.KB_PRESERVE_ENV_VAR, raising=False)
    assert kb_preserve.enabled_switches() == frozenset()


def test_switches_parse_and_all(monkeypatch):
    kb_preserve = _kbp()
    monkeypatch.setenv(kb_preserve.KB_PRESERVE_ENV_VAR, "summ, procedure")
    assert kb_preserve.enabled_switches() == frozenset({"summ", "procedure"})
    monkeypatch.setenv(kb_preserve.KB_PRESERVE_ENV_VAR, " ALL ")
    assert kb_preserve.enabled_switches() == frozenset(kb_preserve.SWITCHES)
    assert kb_preserve.enabled_switches("hints") == frozenset({"hints"})
    assert kb_preserve.enabled_switches("") == frozenset()


def test_switches_unknown_token_raises(monkeypatch):
    kb_preserve = _kbp()
    monkeypatch.setenv(kb_preserve.KB_PRESERVE_ENV_VAR, "summ, sum")
    with pytest.raises(ValueError, match="unknown SWAYBOT_TAU3_KB_PRESERVE"):
        kb_preserve.enabled_switches()


# ---------------------------------------------------------------------------
# Summarizer port byte-identity (switch off) vs the adapter function
# ---------------------------------------------------------------------------

_IDENTITY_INPUTS = [
    RAW_RESULT,
    "",
    "no docs here",
    "1. Alpha Document\n ID: doc_a\n Content: alpha body text\n\n"
    "2. \n\n3. Gamma Document\n ID: doc_g\n Content: gamma body text",
    "1. Only Doc\n   ID: doc_only\n   Score: 1.0\n   Content: single body",
    "lead-in without any id line\n1. Later Doc\n ID: doc_l\n Content: body",
    "1. Steps\n ID: doc_s\n Content: intro\n\n1. step one\n2. step two\n"
    "3. Use close_bank_account_7392 now",
    # the three official-shape fixtures from the prompt snapshot tests
    "1. Gold Rewards Card: Apply for a Premium Credit Card\n"
    " ID: doc_gold\n Score: 13.3\n"
    " Content: ## Eligibility and Key Terms\n"
    "- Annual fee: $0.00\n- Cash back on all purchases: 2.5%\n\n"
    "2. Silver Rewards Card\n"
    " ID: doc_silver\n Score: 9.0\n"
    " Content: - Annual fee: $10.00\n- Cash back on all purchases: 1.0%",
]


@pytest.mark.parametrize("content", _IDENTITY_INPUTS)
def test_summarize_port_byte_identity_when_off(content, fake_tools):
    off, _counts = fake_tools.summarize_kb_search(content, summ=False, procedure=False)
    assert off == SwayBotHalfDuplexAgent._summarize_kb_search(content)


# ---------------------------------------------------------------------------
# summ: per-document tool-name lines
# ---------------------------------------------------------------------------


def test_summ_restores_names_cut_by_numbered_line(fake_tools):
    official = SwayBotHalfDuplexAgent._summarize_kb_search(RAW_RESULT)
    # the official summary loses both dispute tool names (they sit after the
    # numbered steps, in the "### Tool Arguments" tail)
    assert _DISPUTE_TOOL not in official
    assert _DEBIT_TOOL not in official
    text, counts = fake_tools.summarize_kb_search(
        RAW_RESULT, summ=True, procedure=False
    )
    # ...and summ restores them, in the exact compact line format
    assert f"Tools named in this document: {_DISPUTE_TOOL}, {_DEBIT_TOOL}, get_card_last_4_digits" in text
    assert counts == {"annotated": 1, "preserved": 0}  # only the procedure doc names tools


def test_summ_no_line_for_unnamed_documents(fake_tools):
    raw = (
        "1. Plain Card\n ID: doc_p\n Score: 3.0\n Content: plain body, no tools.\n\n"
        "2. Other\n ID: doc_o\n Content: also nothing."
    )
    text, counts = fake_tools.summarize_kb_search(raw, summ=True, procedure=False)
    assert "Tools named in this document:" not in text
    assert counts == {"annotated": 0, "preserved": 0}
    # summ only ADDS lines when a name hits: output equals the official summary
    assert text == SwayBotHalfDuplexAgent._summarize_kb_search(raw)


def test_summ_names_never_absent_per_document(fake_tools):
    """Every tool name found in a document's raw text appears in its entry."""
    text, _ = fake_tools.summarize_kb_search(RAW_RESULT, summ=True, procedure=False)
    entry = text.split("\n\n")[0]
    assert _DISPUTE_TOOL in entry
    assert _DEBIT_TOOL in entry
    assert "get_card_last_4_digits" in entry


def test_summ_dedup_and_order(fake_tools):
    raw = (
        "1. Doc\n ID: doc_d\n Score: 1.0\n Content: mentions "
        f"{_DEBIT_TOOL} then {_DISPUTE_TOOL} then {_DEBIT_TOOL} again."
    )
    text, counts = fake_tools.summarize_kb_search(raw, summ=True, procedure=False)
    assert text.count(_DEBIT_TOOL) == 3  # twice in body, once in the tools line
    line = [ln for ln in text.splitlines() if ln.startswith("Tools named")][0]
    assert line == (
        f"Tools named in this document: {_DISPUTE_TOOL}, {_DEBIT_TOOL}"
    )
    assert counts["annotated"] == 1


def test_summ_snapshot_on_state(fake_tools):
    text, _ = fake_tools.summarize_kb_search(RAW_RESULT, summ=True, procedure=False)
    _snapshot("tau3-kb-summary-summ-on", text)


def test_procedure_snapshot_on_state(fake_tools):
    text, _ = fake_tools.summarize_kb_search(RAW_RESULT, summ=False, procedure=True)
    _snapshot("tau3-kb-summary-procedure-on", text)


def test_both_snapshot_on_state(fake_tools):
    text, _ = fake_tools.summarize_kb_search(RAW_RESULT, summ=True, procedure=True)
    _snapshot("tau3-kb-summary-both-on", text)


# ---------------------------------------------------------------------------
# procedure: keep numbered steps of procedure documents
# ---------------------------------------------------------------------------


def test_procedure_keeps_numbered_steps(fake_tools):
    text, counts = fake_tools.summarize_kb_search(
        RAW_RESULT, summ=False, procedure=True
    )
    assert "1. Verify the transaction appears" in text
    assert "3. File the dispute with the transaction id" in text
    assert "### Tool Arguments" in text
    assert _DISPUTE_TOOL in text  # restored by keeping the body, no summ needed
    assert counts == {"annotated": 0, "preserved": 1}


def test_procedure_leaves_non_procedure_documents_untouched(fake_tools):
    text, _ = fake_tools.summarize_kb_search(RAW_RESULT, summ=False, procedure=True)
    official = SwayBotHalfDuplexAgent._summarize_kb_search(RAW_RESULT)
    platinum_entry = official.split("\n\n")[1]
    assert platinum_entry in text  # plain document byte-identical


def test_procedure_cap_bounds_preserved_body(fake_tools):
    long_tail = "\n\n".join(["step prose padding sentence. " * 30] * 10)
    raw = (
        "1. Internal: Long Procedure\n ID: doc_long\n Score: 5.0\n"
        " Content: ## Process\n\n1. step one\n2. step two\n\n" + long_tail
    )
    text, counts = fake_tools.summarize_kb_search(raw, summ=False, procedure=True)
    kb_preserve = _kbp()
    assert counts["preserved"] == 1
    # the kept body (title line + snippet, trailing note removed) respects the cap
    body_part = text.split("\n\n[")[0].split("\n", 1)[1]
    assert len(body_part) <= kb_preserve.PROCEDURE_PRESERVE_CAP
    assert "2. step two" in text  # steps kept even when the tail is capped


def test_procedure_off_output_unchanged(fake_tools):
    off, _ = fake_tools.summarize_kb_search(RAW_RESULT, summ=False, procedure=False)
    assert off == SwayBotHalfDuplexAgent._summarize_kb_search(RAW_RESULT)


# ---------------------------------------------------------------------------
# persist: accumulate + render + eviction survival
# ---------------------------------------------------------------------------


def test_accumulate_tools_maps_tool_to_title(fake_tools):
    seen: dict[str, str] = {}
    added = fake_tools.accumulate_tools(seen, RAW_RESULT)
    assert added == 3
    assert seen[_DISPUTE_TOOL] == "Internal: Filing a Credit Card Transaction Dispute"
    # second pass is idempotent
    assert fake_tools.accumulate_tools(seen, RAW_RESULT) == 0


def test_render_tools_block_sorted_and_bounded(fake_tools):
    seen = {f"zzz_tool_{i:04d}": f"Doc {i}" for i in range(50)}
    line = fake_tools.render_tools_block(seen)
    names = line.split(", ")
    assert len(names) == fake_tools._MAX_PERSIST_TOOLS  # bounded
    assert names == sorted(names)  # deterministic order
    assert line == ", ".join(sorted(seen)[: fake_tools._MAX_PERSIST_TOOLS])
    # the official run's worst case (37 distinct tools) fits the bound
    assert fake_tools._MAX_PERSIST_TOOLS >= 37


def test_persist_block_survives_eviction(monkeypatch, fake_tools):
    """The KB result message is evicted from the brain's view; the block is not."""
    monkeypatch.setenv(fake_tools.KB_PRESERVE_ENV_VAR, "persist")
    brain = _RecordingBrain(
        [
            {"name": "KB_search_bm25", "args": {"query": "dispute"}},
            {"name": "final_answer", "args": {"answer": "will unlock"}},
        ]
    )
    agent = _make_agent(
        brain=brain,
        tools=(_stub_tool("KB_search_bm25"), _stub_tool("unlock_discoverable_agent_tool")),
    )
    state = agent.get_init_state()
    agent.generate_next_message(
        UserMessage(role="user", content="I want to dispute a charge."), state
    )
    agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
    )
    assert state.kb_tools_seen  # accumulated from the raw result
    # pad the history past the 60k-char budget: ~1.1k chars x 70 messages
    # (the trim keeps the most recent window that fits the budget, so the
    # early KB result falls out)
    for i in range(70):
        state.messages.append({"role": "user", "content": f"filler {i} " * 100})
    agent.generate_next_message(
        UserMessage(role="user", content="So what can I do?"), state
    )
    perception = brain.perceptions[-1]
    view_text = "\n".join(
        m.get("content") or "" for m in perception["messages"]
    )
    assert "Filing a Credit Card Transaction Dispute" not in view_text  # evicted
    guidance = perception["behavior_guidance"]
    assert "Discoverable tools named in retrieved documents so far:" in guidance
    assert _DISPUTE_TOOL in guidance  # survives eviction
    # one accumulate call recorded all three newly tracked tools (no task
    # declared -> the <unknown> bucket)
    assert fake_tools.take_kb_preserve_counts("") == {"persist": 3}


def test_persist_block_snapshot(monkeypatch, fake_tools):
    monkeypatch.setenv(fake_tools.KB_PRESERVE_ENV_VAR, "persist")
    brain = _RecordingBrain(
        [
            {"name": "KB_search_bm25", "args": {"query": "dispute"}},
            {"name": "final_answer", "args": {"answer": "will unlock"}},
        ]
    )
    agent = _make_agent(
        brain=brain,
        tools=(_stub_tool("KB_search_bm25"), _stub_tool("unlock_discoverable_agent_tool")),
    )
    state = agent.get_init_state()
    agent.generate_next_message(
        UserMessage(role="user", content="I want to dispute a charge."), state
    )
    agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
    )
    _snapshot("tau3-turn-persist-guidance", brain.perceptions[-1]["behavior_guidance"])


def test_persist_off_no_block(monkeypatch, fake_tools):
    monkeypatch.delenv(fake_tools.KB_PRESERVE_ENV_VAR, raising=False)
    brain = _RecordingBrain(
        [
            {"name": "KB_search_bm25", "args": {"query": "dispute"}},
            {"name": "final_answer", "args": {"answer": "done"}},
        ]
    )
    agent = _make_agent(brain=brain, tools=(_stub_tool("KB_search_bm25"),))
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage(role="user", content="Hi."), state)
    agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
    )
    assert state.kb_tools_seen == {}
    assert "Discoverable tools named" not in brain.perceptions[-1]["behavior_guidance"]


# ---------------------------------------------------------------------------
# hints: scan raw KB content instead of the summarized text
# ---------------------------------------------------------------------------


def test_hints_off_misses_cut_language(fake_tools):
    """Official behavior: the user-side phrase sits in the cut tail -> no hint."""
    agent = _make_agent()
    state = agent.get_init_state()
    official = SwayBotHalfDuplexAgent._summarize_kb_search(RAW_RESULT)
    agent._collect_protocol_hints(official, state)
    assert state.protocol_hints == []
    # the phrase IS in the raw text
    assert "provide the customer with this tool" in RAW_RESULT


def test_hints_on_queues_from_raw(fake_tools):
    agent = _make_agent()
    state = agent.get_init_state()
    agent._collect_protocol_hints(RAW_RESULT, state)
    assert [h["tool"] for h in state.protocol_hints] == ["get_card_last_4_digits"]


def test_hints_switch_through_generate(monkeypatch, fake_tools):
    monkeypatch.setenv(fake_tools.KB_PRESERVE_ENV_VAR, "hints")
    brain = _RecordingBrain(
        [
            {"name": "KB_search_bm25", "args": {"query": "dispute"}},
            {"name": "final_answer", "args": {"answer": "done"}},
        ]
    )
    agent = _make_agent(brain=brain, tools=(_stub_tool("KB_search_bm25"),))
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage(role="user", content="Hi."), state)
    agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
    )
    assert [h["tool"] for h in state.protocol_hints] == ["get_card_last_4_digits"]
    assert fake_tools.take_kb_preserve_counts("")["hints"] == 1


def test_hints_off_through_generate(monkeypatch, fake_tools):
    monkeypatch.delenv(fake_tools.KB_PRESERVE_ENV_VAR, raising=False)
    brain = _RecordingBrain(
        [
            {"name": "KB_search_bm25", "args": {"query": "dispute"}},
            {"name": "final_answer", "args": {"answer": "done"}},
        ]
    )
    agent = _make_agent(brain=brain, tools=(_stub_tool("KB_search_bm25"),))
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage(role="user", content="Hi."), state)
    agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
    )
    assert state.protocol_hints == []
    assert fake_tools.take_kb_preserve_counts("") == {}


# ---------------------------------------------------------------------------
# counters (GUARD_COUNTS pattern)
# ---------------------------------------------------------------------------


def test_counters_record_and_take(fake_tools):
    kb_preserve = fake_tools
    kb_preserve.record_kb_event("task_1", "summ", action="annotate", weight=3)
    kb_preserve.record_kb_event("task_1", "summ", action="annotate")
    kb_preserve.record_kb_event("task_1", "persist", action="track", weight=2)
    kb_preserve.record_kb_event("task_2", "procedure", action="preserve")
    assert kb_preserve.take_kb_preserve_counts("task_1") == {
        "summ": 4,
        "persist": 2,
    }
    assert kb_preserve.take_kb_preserve_counts("task_1") == {}  # reset on take
    assert kb_preserve.take_kb_preserve_counts("task_2") == {"procedure": 1}
    assert kb_preserve.take_kb_preserve_counts("nope") == {}


def test_result_row_kb_counts_only_when_nonzero():
    spec = importlib.util.spec_from_file_location(
        "run_dev_module",
        REPO_ROOT / "experiments/tau3-improve-20261024/run_dev.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    row = mod.result_row(
        task="t", reward=1.0, seconds=1.0, kb_preserve_counts={"summ": 2}
    )
    assert row["kb_preserve_counts"] == {"summ": 2}
    row_off = mod.result_row(task="t", reward=1.0, seconds=1.0)
    assert "kb_preserve_counts" not in row_off


# ---------------------------------------------------------------------------
# golden tool-name builder (real corpus map, needs the tau2 data snapshot)
# ---------------------------------------------------------------------------


def test_golden_tool_names_real_map():
    kb_preserve = _kbp()
    names = kb_preserve.golden_tool_names()
    assert len(names) == 43
    assert "update_transaction_rewards_3847" in names
    assert names == tuple(sorted(names))


# ---------------------------------------------------------------------------
# switch-off byte-identity: exact messages handed to the brain, compared
# against a fixture recorded from the PRE-change tree (eb5ab38)
# ---------------------------------------------------------------------------

_OFF_ACTIONS = [
    {"name": "KB_search_bm25", "args": {"query": "dispute a credit card transaction"}},
    {
        "name": "unlock_discoverable_agent_tool",
        "args": {"agent_tool_name": _DISPUTE_TOOL},
    },
    {"name": "final_answer", "args": {"answer": "Please confirm the transaction id."}},
]


def run_off_stream():
    """The representative stream used for the byte-identity fixture.

    Must only use names available in the PRE-change tree (no kb_preserve):
    the fixture is recorded by running THIS function inside a checkout of
    the official stack.
    """
    brain = _RecordingBrain(actions=[dict(a) for a in _OFF_ACTIONS])
    agent = _make_agent(
        brain=brain,
        tools=(_stub_tool("KB_search_bm25"), _stub_tool("unlock_discoverable_agent_tool")),
    )
    state = agent.get_init_state()
    agent.generate_next_message(
        UserMessage(role="user", content="I want to dispute a credit card charge."), state
    )
    agent.generate_next_message(
        ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
    )
    agent.generate_next_message(
        ToolMessage(
            id="call_2",
            role="tool",
            content=(
                "Error: Tool 'file_credit_card_transaction_dispute_4829' has "
                "not been unlocked. Unlock the internal tool before calling it."
            ),
        ),
        state
    )
    return [
        {
            key: perception.get(key)
            for key in (
                "task", "step", "max_steps", "messages",
                "tool_descriptions", "available_tools", "behavior_guidance",
            )
        }
        for perception in brain.perceptions
    ]


def test_off_stream_matches_prechange_fixture(monkeypatch):
    """Switch off: the exact brain-bound messages equal the pre-change run."""
    kb_preserve = _kbp()
    monkeypatch.delenv(kb_preserve.KB_PRESERVE_ENV_VAR, raising=False)
    fixture = GOLDEN_DIR / "tau3-kbpreserve-off-messages.json"
    current = run_off_stream()
    if os.environ.get("UPDATE_GOLDEN"):
        fixture.write_text(
            json.dumps(current, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    assert fixture.exists(), "fixture missing; run UPDATE_GOLDEN=1 once"
    recorded = json.loads(fixture.read_text(encoding="utf-8"))
    assert current == recorded


def test_unknown_switch_token_raises_at_use(monkeypatch):
    """A typo in the env var must fail loudly at the first KB result."""
    kb_preserve = _kbp()
    monkeypatch.setenv(kb_preserve.KB_PRESERVE_ENV_VAR, "summ;procedure")
    brain = _RecordingBrain(
        [
            {"name": "KB_search_bm25", "args": {"query": "q"}},
        ]
    )
    agent = _make_agent(brain=brain, tools=(_stub_tool("KB_search_bm25"),))
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage(role="user", content="Hi."), state)
    with pytest.raises(ValueError):
        agent.generate_next_message(
            ToolMessage(id="call_1", role="tool", content=RAW_RESULT), state
        )
