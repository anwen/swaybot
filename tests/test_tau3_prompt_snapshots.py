"""Golden snapshot tests for the tau3 adapter's behavior-guidance texts.

Fixture-as-spec methodology (same as tests/test_prompt_snapshots.py): every
guidance string the tau3 adapter can produce — the composed behavior guidance,
protocol hints compiled from KB documents, error-triggered directives, the
force-final / search-cap / shell nudges, the unknown-tool error message, the
KB-result summaries, and the KB-answer synthesis prompts — is locked at byte
level. The adapter texts are the main lever behind the banking_knowledge
score (0.062 -> 0.165); any wording change must show up as an intentional
golden diff, never slip in silently.

Regenerate with:

    UPDATE_GOLDEN=1 python -m pytest tests/test_tau3_prompt_snapshots.py

These tests exercise the adapter's own code paths only (no network, no real
LLM): a scripted recording brain stands in for the model.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage

from benchmarks.tau3bench.adapter import SwayBotHalfDuplexAgent

GOLDEN_DIR = Path(__file__).parent / "golden"

# A domain policy resembling tau2's system instruction, used to prove the
# guidance is the policy + behavior-guidance concatenation.
_DOMAIN_POLICY = (
    "You are a customer service agent for a fictional store. "
    "Follow the domain policy exactly."
)

# Knowledge-base content carrying the two protocol languages the adapter
# compiles into directives (user-side handoff + agent-side unlock).
_KB_USER_SIDE_DOC = """1. Referral Link Procedure (Internal)
 ID: doc_referral
 Score: 12.0
 Content: To give the customer their link, use tool to provide to the user: `get_referral_link(user_id=...)` — then have the user call it."""

_KB_AGENT_SIDE_DOC = """1. Rewards Correction Procedure (Internal)
 ID: doc_rewards
 Score: 11.0
 Content: Unlock the internal `update_transaction_rewards_3847` tool, then apply the correction to each affected transaction."""

_KB_BOTH_DOCS = "\n\n".join([_KB_USER_SIDE_DOC, _KB_AGENT_SIDE_DOC])

_NOT_GIVEN_CONTENT = (
    "Error: Tool 'get_referral_link' has not been given to the user in this "
    "conversation."
)
_NOT_UNLOCKED_CONTENT = (
    "Error: Tool 'update_transaction_rewards_3847' has not been unlocked. "
    "Unlock the internal tool before calling it."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _snapshot(name: str, content: str) -> None:
    """Compare *content* to the golden file, regenerating under UPDATE_GOLDEN."""
    golden = GOLDEN_DIR / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        golden.write_text(content, encoding="utf-8")
    assert golden.exists(), (
        f"missing golden {golden.name}; run UPDATE_GOLDEN=1 pytest "
        "tests/test_tau3_prompt_snapshots.py to create it, then review the diff"
    )
    assert content == golden.read_text(encoding="utf-8"), (
        f"tau3 guidance '{name}' drifted from golden {golden.name}; if the "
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
        # Safe default: a plain final answer (also yields an empty plan).
        return {"name": "final_answer", "args": {"answer": "ok"}}


class _RecordingModel:
    """Stands in for the LLM behind _synthesize_kb_answer; records prompts."""

    def __init__(self):
        self.calls = []

    def generate(self, messages, tools=None, **_):
        self.calls.append(messages)
        return "synthesized answer"


def _make_agent(domain_policy="", brain=None):
    agent = SwayBotHalfDuplexAgent(tools=[], domain_policy=domain_policy)
    if brain is not None:
        agent._brain = brain
    return agent


def _assistant_tool_call(call_id, name, arguments="{}"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def _kb_call_messages(tool_name, count):
    """[user message] + *count* assistant messages calling *tool_name*."""
    messages = [{"role": "user", "content": "Please help me with my account."}]
    for i in range(1, count + 1):
        messages.append(_assistant_tool_call(f"call_{i}", tool_name))
    return messages


def _main_guidance(brain):
    """The behavior_guidance the brain saw on the (non-planning) turn."""
    return brain.perceptions[-1]["behavior_guidance"]


# ---------------------------------------------------------------------------
# Composed behavior guidance (_build_behavior_guidance)
# ---------------------------------------------------------------------------


def test_guidance_default(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    agent = _make_agent(domain_policy="")
    _snapshot("tau3-guidance-default", agent._build_behavior_guidance())


def test_guidance_with_domain_policy(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    agent = _make_agent(domain_policy=_DOMAIN_POLICY)
    _snapshot("tau3-guidance-with-policy", agent._build_behavior_guidance())


def test_guidance_with_extra_file(monkeypatch, tmp_path):
    extra = tmp_path / "learned.txt"
    extra.write_text(
        "Use KB_search_bm25 with k=20 for card comparisons.\n"
        "\n"
        "Never call shell more than twice.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SWAYBOT_EXTRA_GUIDANCE_FILE", str(extra))
    agent = _make_agent(domain_policy="")
    _snapshot("tau3-guidance-with-extra", agent._build_behavior_guidance())


def test_guidance_extra_file_missing_equals_default(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "SWAYBOT_EXTRA_GUIDANCE_FILE", str(tmp_path / "does-not-exist.txt")
    )
    agent = _make_agent(domain_policy="")
    default = (GOLDEN_DIR / "tau3-guidance-default.txt").read_text(encoding="utf-8")
    assert agent._build_behavior_guidance() == default


def test_credit_card_plan():
    from benchmarks.tau3bench.adapter import _CREDIT_CARD_PLAN

    _snapshot("tau3-credit-card-plan", "\n".join(_CREDIT_CARD_PLAN))


# ---------------------------------------------------------------------------
# Protocol hints compiled from KB documents (_collect_protocol_hints)
# ---------------------------------------------------------------------------


def test_protocol_hint_user_side_tool():
    agent = _make_agent()
    from benchmarks.tau3bench.adapter import SwayBotState

    state = SwayBotState()
    agent._collect_protocol_hints(_KB_USER_SIDE_DOC, state)
    assert [h["tool"] for h in state.protocol_hints] == ["get_referral_link"]
    _snapshot("tau3-hint-user-tool", state.protocol_hints[0]["text"])


def test_protocol_hint_agent_side_tool():
    agent = _make_agent()
    from benchmarks.tau3bench.adapter import SwayBotState

    state = SwayBotState()
    agent._collect_protocol_hints(_KB_AGENT_SIDE_DOC, state)
    assert [h["tool"] for h in state.protocol_hints] == [
        "update_transaction_rewards_3847"
    ]
    _snapshot("tau3-hint-agent-tool", state.protocol_hints[0]["text"])


# ---------------------------------------------------------------------------
# Error-triggered directives (_queue_error_directives)
# ---------------------------------------------------------------------------


def _directive_state():
    from benchmarks.tau3bench.adapter import SwayBotState

    return SwayBotState()


def test_error_directive_not_given():
    agent = _make_agent()
    state = _directive_state()
    message = ToolMessage(id="call_1", role="tool", content=_NOT_GIVEN_CONTENT)
    agent._queue_error_directives(message, state)
    assert [h["tool"] for h in state.protocol_hints] == ["get_referral_link"]
    _snapshot("tau3-directive-not-given", state.protocol_hints[0]["text"])


def test_error_directive_not_unlocked():
    agent = _make_agent()
    state = _directive_state()
    message = ToolMessage(id="call_1", role="tool", content=_NOT_UNLOCKED_CONTENT)
    agent._queue_error_directives(message, state)
    assert [h["tool"] for h in state.protocol_hints] == [
        "update_transaction_rewards_3847"
    ]
    _snapshot("tau3-directive-not-unlocked", state.protocol_hints[0]["text"])


def test_error_directive_multi_tool_message():
    """A MultiToolMessage carrying both error kinds queues both directives."""
    agent = _make_agent()
    state = _directive_state()
    message = MultiToolMessage(
        role="tool",
        tool_messages=[
            ToolMessage(id="call_1", role="tool", content=_NOT_GIVEN_CONTENT),
            ToolMessage(id="call_2", role="tool", content=_NOT_UNLOCKED_CONTENT),
        ]
    )
    agent._queue_error_directives(message, state)
    assert [h["tool"] for h in state.protocol_hints] == [
        "get_referral_link",
        "update_transaction_rewards_3847",
    ]
    _snapshot(
        "tau3-directive-multi",
        "\n".join(h["text"] for h in state.protocol_hints),
    )


# ---------------------------------------------------------------------------
# KB-result summaries (_summarize_kb_search)
# ---------------------------------------------------------------------------

# A long filler body (deterministic) that exceeds the 1200-char doc cap.
_LONG_BODY = "Cash back terms line. " + "filler text for truncation. " * 60

_KB_BM25_CONTENT = "\n\n".join(
    [
        "1. Gold Rewards Card: Apply for a Premium Credit Card\n"
        " ID: doc_gold\n Score: 13.3\n"
        " Content: ## Eligibility and Key Terms\n"
        "- Annual fee: $0.00\n- Cash back on all purchases: 2.5%",
        "2. Silver Rewards Card\n"
        " ID: doc_silver\n Score: 9.0\n"
        " Content: - Annual fee: $10.00\n- Cash back on all purchases: 1.0%",
        "3. " + _LONG_BODY,
    ]
)

_KB_PROCEDURE_CONTENT = "\n\n".join(
    [
        "1. Rewards Correction (Internal)\n"
        " ID: doc_proc\n Score: 14.0\n"
        " Content: Unlock the internal `update_transaction_rewards_3847` tool.\n"
        "## Process\n1. Identify the wrong transactions.\n"
        + "step detail sentence. " * 20,
        "2. Card Activation (Internal)\n"
        " ID: doc_proc2\n Score: 8.0\n"
        " Content: call give_discoverable_user_tool and instruct them to run "
        + "procedure prose padding. " * 160,
    ]
)

_KB_PARTIAL_CONTENT = (
    "1. Alpha Document\n ID: doc_a\n Content: alpha body text\n\n"
    "2. \n\n"
    "3. Gamma Document\n ID: doc_g\n Content: gamma body text"
)


def test_kb_summary_bm25_style():
    _snapshot(
        "tau3-kb-summary-bm25",
        SwayBotHalfDuplexAgent._summarize_kb_search(_KB_BM25_CONTENT),
    )


def test_kb_summary_procedure_style():
    _snapshot(
        "tau3-kb-summary-procedure",
        SwayBotHalfDuplexAgent._summarize_kb_search(_KB_PROCEDURE_CONTENT),
    )


def test_kb_summary_partial_note():
    _snapshot(
        "tau3-kb-summary-partial",
        SwayBotHalfDuplexAgent._summarize_kb_search(_KB_PARTIAL_CONTENT),
    )


# ---------------------------------------------------------------------------
# Guidance as seen by the brain on generate_next_message paths
# ---------------------------------------------------------------------------


def test_turn_plain_guidance(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain()
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    agent.generate_next_message(
        UserMessage(role="user", content="What cards do you offer?"), state
    )
    assert len(brain.perceptions) == 2  # planning turn + main turn
    _snapshot("tau3-turn-plain-guidance", _main_guidance(brain))


def test_turn_force_final_guidance(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "ignored plan"}},
            {"name": "final_answer", "args": {"answer": "All set."}},
        ]
    )
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    state.force_final = True
    agent.generate_next_message(
        UserMessage(role="user", content="Please wrap up now."), state
    )
    _snapshot("tau3-turn-force-final-guidance", _main_guidance(brain))


def test_turn_kb_cap_guidance(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "ignored plan"}},
            {"name": "final_answer", "args": {"answer": "Here is the answer."}},
        ]
    )
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    state.messages.extend(_kb_call_messages("KB_search_bm25", 14))
    agent.generate_next_message(
        UserMessage(role="user", content="OK please answer now."), state
    )
    _snapshot("tau3-turn-kb-cap-guidance", _main_guidance(brain))


def test_turn_kb_cap_other_variant_dense(monkeypatch):
    """The cap counts every KB_search-family variant (here: KB_search_dense)."""
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain()
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    state.messages.extend(_kb_call_messages("KB_search_dense", 14))
    agent.generate_next_message(
        UserMessage(role="user", content="OK please answer now."), state
    )
    # Same forced-synthesis guidance fires for the dense variant.
    default = (GOLDEN_DIR / "tau3-turn-kb-cap-guidance.txt").read_text(
        encoding="utf-8"
    )
    assert _main_guidance(brain) == default


def test_turn_shell_cap_guidance(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "ignored plan"}},
            {"name": "final_answer", "args": {"answer": "Done browsing."}},
        ]
    )
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    state.messages.extend(_kb_call_messages("shell", 5))
    agent.generate_next_message(
        UserMessage(role="user", content="Keep looking."), state
    )
    _snapshot("tau3-turn-shell-cap-guidance", _main_guidance(brain))


def test_turn_shell_nudge_guidance(monkeypatch):
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "ignored plan"}},
            {"name": "final_answer", "args": {"answer": "Will use KB_search."}},
        ]
    )
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    state.messages.extend(_kb_call_messages("shell", 2))
    agent.generate_next_message(
        UserMessage(role="user", content="Keep looking."), state
    )
    _snapshot("tau3-turn-shell-nudge-guidance", _main_guidance(brain))


def test_turn_protocol_hints_guidance(monkeypatch):
    """KB results carrying protocol language inject persistent directives."""
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "ignored plan"}},
            {"name": "final_answer", "args": {"answer": "Will do."}},
        ]
    )
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    state.messages.extend(
        [_assistant_tool_call("call_1", "KB_search_bm25")]
    )
    kb_result = ToolMessage(id="call_1", role="tool", content=_KB_BOTH_DOCS)
    agent.generate_next_message(kb_result, state)
    tools = [h["tool"] for h in state.protocol_hints]
    assert tools == ["get_referral_link", "update_transaction_rewards_3847"]
    _snapshot("tau3-turn-hints-guidance", _main_guidance(brain))


def test_unknown_tool_message(monkeypatch):
    """A hallucinated tool name gets the available-tools error text."""
    monkeypatch.delenv("SWAYBOT_EXTRA_GUIDANCE_FILE", raising=False)
    brain = _RecordingBrain(
        [
            {"name": "final_answer", "args": {"answer": "ignored plan"}},
            {"name": "warp_drive_engage", "args": {}},
        ]
    )
    agent = _make_agent(domain_policy=_DOMAIN_POLICY, brain=brain)
    state = agent.get_init_state()
    assistant_msg, _state = agent.generate_next_message(
        UserMessage(role="user", content="Engage the warp drive."), state
    )
    _snapshot("tau3-unknown-tool-message", assistant_msg.content)


# ---------------------------------------------------------------------------
# KB-answer synthesis prompts (_synthesize_kb_answer)
# ---------------------------------------------------------------------------


def _synthesis_messages(task):
    model = _RecordingModel()
    agent = _make_agent()
    agent._brain = SimpleNamespace(_model=model)
    answer = agent._synthesize_kb_answer(
        task=task,
        question="Which card should I get?",
        kb_content="Gold Rewards Card: 2.5% cash back, $0 annual fee.",
    )
    assert answer == "synthesized answer"
    assert len(model.calls) == 1
    return model.calls[0]


def test_kb_synthesis_default_prompt():
    messages = _synthesis_messages("Answer a knowledge question about cards.")
    _snapshot(
        "tau3-kb-synthesis-default", json.dumps(messages, ensure_ascii=False, indent=2)
    )


def test_kb_synthesis_credit_card_prompt():
    messages = _synthesis_messages(
        "The user wants a credit card recommendation with high cash back."
    )
    _snapshot(
        "tau3-kb-synthesis-credit-card",
        json.dumps(messages, ensure_ascii=False, indent=2),
    )
