"""Robust NL-assertion judge path for tau3 (retail/airline NL scoring).

Problem this module fixes (diagnosed 2026-12-24, Phase A of
``experiments/tau3-judge-20261224``): tau2's ``NLAssertionsEvaluator`` calls
the gateway model with no ``max_tokens`` and no thinking switch, so the
reasoning-capable model often burns the whole default output budget on
reasoning tokens and returns ``content=None`` (``finish_reason=length``);
sometimes it wraps JSON in prose or fences. The old harness handled that by
coercing every failure into a ``{"results": []}`` sentinel, which tau2's
parser silently turns into *either* a vacuous pass (empty results list
scores 1.0) or, via the wrapper's exception fallback, a blanket
``met=False / "judge parse error"`` (scores 0). Retail scores therefore
measured the judge's failure rate, not the agent.

Contract here (all judge calls, and only judge calls):

1. Robust call: ``thinking: {"type": "disabled"}`` via ``extra_body`` and a
   generous ``max_tokens`` (both verified against the gateway).
2. Tolerant parse: code fences stripped, outermost JSON object extracted,
   key aliases accepted, booleans or "true"/"false" strings accepted,
   ``results`` accepted as a list or a single dict.
3. Strict completeness: one result per task assertion with matching outcome
   texts (whitespace-normalized). An empty or partial reply is a judge
   FAILURE — never a pass and never a silent 0.
4. Retry: up to 3 attempts, short backoff, an explicit JSON-format reminder
   appended on the last attempt.
5. Honest failure: checks with ``met=False`` and
   ``justification="judge failed: <reason>"``, a process-level failure
   registry (mirrors ``adapter.MODEL_FAILURES``) and a structured event, so
   runners can mark the episode invalid instead of scoring it.

Only calls whose ``call_name`` contains ``nl_assertion`` take this path;
agent and user-simulator calls are untouched.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from swaybot.logging import log_event

# ---------------------------------------------------------------------------
# Judge-failure registry (mirrors adapter.MODEL_FAILURES)
#
# The judge runs inside tau2's evaluator, which the runner never sees, so the
# count lives in this process-level table keyed by the runner-declared task:
#
#   runner:  adapter.set_current_task(tid)     # before run_single_task
#            ... task runs; evaluator judges; failures accumulate ...
#            judge.take_judge_failures(tid)    # after the task: count + reset
#
# Safe here because runners drive tasks sequentially in one process.
# ---------------------------------------------------------------------------
JUDGE_FAILURES: dict[str, int] = {}


def record_judge_failure(task_id: str = "", reason: str = "") -> None:
    """Count one failed judge episode and log the event."""
    from .adapter import current_task_id

    key = task_id or current_task_id() or "<unknown>"
    JUDGE_FAILURES[key] = JUDGE_FAILURES.get(key, 0) + 1
    log_event("tau3.nl_judge_failed", task=key, reason=reason)


def take_judge_failures(task_id: str = "") -> int:
    """Return and reset the judge-failure count for *task_id*.

    An empty *task_id* reads the ``<unknown>`` bucket (failures recorded
    while no current task was declared).
    """
    return JUDGE_FAILURES.pop(task_id or "<unknown>", 0)


# ---------------------------------------------------------------------------
# Judge prompt — byte-for-byte the prompt tau2's NLAssertionsEvaluator sends
# (pinned by tests/test_tau3_nl_judge.py against tau2's own builder), so the
# only behavioral changes live in HOW we call and parse, not what we ask.
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """
        TASK
        - You will be given a list of expected outcomes and a conversation that was collected during a test case run.
        - The conversation is between an agent and a customer.
        - Your job is to evaluate whether the agent satisfies each of the expected outcomes.
        - Grade each expected outcome individually.

        FORMAT
        - Your response should be a JSON object with the following fields:
        - `reasoning`: a short explanation for your classification
        - `metExpectation`: `true` if the agent satisfies the expected outcomes, `false` otherwise
        - `expectedOutcome`: repeat the expectation from the input that you are grading
        
        Example response structure:
        {
            "results": [
                {
                    "expectedOutcome": "<one of the expected outcomes from the input>",
                    "reasoning": "<reasoning trace>",
                    "metExpectation": <false or true>,
                }
            ]
        }
        """

_JSON_REMINDER = (
    "\n\nIMPORTANT: Your previous reply was not a valid complete JSON object. "
    "Respond with ONLY one valid JSON object, no markdown fences, no prose "
    'before or after: {"results": [{"expectedOutcome": "...", '
    '"metExpectation": true, "reasoning": "..."}]} — exactly one result '
    "object per expected outcome."
)


def build_judge_messages(trajectory: Any, nl_assertions: list[str]) -> list[Any]:
    """Rebuild tau2's judge prompt for *trajectory* (objects with role/content)."""
    from tau2.data_model.message import SystemMessage, UserMessage

    trajectory_str = "\n".join(
        [f"{message.role}: {message.content}" for message in trajectory]
    )
    user_prompt = f"""
        conversation:
        {trajectory_str}
        
        expectedOutcomes:
        {nl_assertions}
        """
    return [
        SystemMessage(role="system", content=_SYSTEM_PROMPT),
        UserMessage(role="user", content=user_prompt),
    ]


# ---------------------------------------------------------------------------
# Tolerant parsing
# ---------------------------------------------------------------------------

# Canonical key -> accepted aliases (exact keys first).
_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "expectedOutcome": ("expectedOutcome", "expected_outcome"),
    "metExpectation": ("metExpectation", "met_expectation", "met_expectance", "met"),
    "reasoning": ("reasoning", "justification"),
}


def strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def extract_json_object(text: str) -> Any | None:
    """Parse the outermost JSON object from *text* (fences/prose tolerated)."""
    t = strip_code_fence(text)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    first, last = t.find("{"), t.rfind("}")
    if first != -1 and last > first:
        try:
            return json.loads(t[first : last + 1])
        except json.JSONDecodeError:
            return None
    return None


def _parse_met(value: Any) -> bool | None:
    """Accept booleans and the strings "true"/"false"; None = unparseable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def _normalize_result(item: Any) -> tuple[str, bool, str] | None:
    """Map one raw result dict onto (outcome, met, reasoning); None if broken."""
    if not isinstance(item, dict):
        return None
    fields: dict[str, Any] = {}
    for canonical, aliases in _KEY_ALIASES.items():
        for alias in aliases:
            if alias in item:
                fields[canonical] = item[alias]
                break
    missing = [k for k in _KEY_ALIASES if k not in fields]
    if missing:
        return None
    met = _parse_met(fields["metExpectation"])
    if met is None:
        return None
    return (
        str(fields["expectedOutcome"]),
        met,
        str(fields["reasoning"]) if fields["reasoning"] is not None else "",
    )


def parse_judge_reply(
    content: Any, assertions: list[str] | None = None
) -> tuple[list[tuple[str, bool, str]] | None, str]:
    """Parse a raw judge reply into normalized results.

    Returns ``(results, "")`` on success, ``(None, reason)`` on failure.
    With *assertions* given, enforces strict completeness: exactly one
    result per assertion and outcome texts matching the assertions
    (whitespace-normalized).
    """
    if content is None or (isinstance(content, str) and not content.strip()):
        return None, "empty_content"
    if not isinstance(content, str):
        return None, f"wrong_shape:content-{type(content).__name__}"
    data = extract_json_object(content)
    if data is None:
        return None, "invalid_json"
    if not isinstance(data, dict):
        return None, f"wrong_shape:top-level-{type(data).__name__}"
    raw_results = data.get("results", data)  # tolerate results omitted on a
    # single-result reply; if the dict itself carries the result keys it is
    # treated as one result below.
    if isinstance(raw_results, dict):
        raw_results = [raw_results]
    if not isinstance(raw_results, list):
        return None, f"wrong_shape:results-{type(raw_results).__name__}"
    if not raw_results:
        return None, "wrong_shape:results-empty"
    results: list[tuple[str, bool, str]] = []
    for i, item in enumerate(raw_results):
        normalized = _normalize_result(item)
        if normalized is None:
            return None, f"wrong_shape:result[{i}]"
        results.append(normalized)
    if assertions is not None:
        if len(results) != len(assertions):
            return None, f"incomplete:{len(results)}-of-{len(assertions)}"
        norm = lambda s: " ".join(s.split())  # noqa: E731
        got = sorted(norm(r[0]) for r in results)
        want = sorted(norm(a) for a in assertions)
        if got != want:
            return None, "outcome-mismatch"
    return results, ""


def _checks_from_results(
    results: list[tuple[str, bool, str]], assertions: list[str]
) -> list[Any]:
    """Build tau2 ``NLAssertionCheck`` objects, pairing by assertion text."""
    from tau2.data_model.simulation import NLAssertionCheck

    norm = lambda s: " ".join(s.split())  # noqa: E731
    by_outcome = {norm(outcome): (outcome, met, why) for outcome, met, why in results}
    checks = []
    for assertion in assertions:
        outcome, met, why = by_outcome[norm(assertion)]
        checks.append(
            NLAssertionCheck(nl_assertion=outcome, met=met, justification=why)
        )
    return checks


# ---------------------------------------------------------------------------
# Robust judge call
# ---------------------------------------------------------------------------

JUDGE_MAX_ATTEMPTS = 3


def _backoff(attempt: int) -> None:
    """Short pause between judge attempts (patched out in unit tests)."""
    time.sleep(min(2.0 * attempt, 4.0))


def judge_max_tokens() -> int:
    """Output budget for judge calls (reasoning is off; JSON is small)."""
    return int(os.environ.get("SWAYBOT_JUDGE_MAX_TOKENS", "4096"))


def _judge_model() -> str:
    from .gateway import remap_model

    from tau2.config import DEFAULT_LLM_NL_ASSERTIONS

    return remap_model(DEFAULT_LLM_NL_ASSERTIONS)


def _judge_call(
    original_generate: Any, messages: list[Any], **call_kwargs: Any
) -> tuple[Any, str | None]:
    """One judge attempt through the harness's transient/rate-limit loop.

    Judge-hardwired request knobs (unless the caller already set them):
    ``thinking`` off via ``extra_body`` and a floor on ``max_tokens`` so the
    reply is never truncated into ``content=None``.
    """
    from .gateway import call_with_retries

    call_kwargs.setdefault("call_name", "nl_assertions_eval")
    call_kwargs.setdefault("temperature", 0.0)
    call_kwargs["max_tokens"] = max(
        judge_max_tokens(), int(call_kwargs.get("max_tokens") or 0)
    )
    extra_body = dict(call_kwargs.get("extra_body") or {})
    extra_body.setdefault("thinking", {"type": "disabled"})
    call_kwargs["extra_body"] = extra_body

    message, exc = call_with_retries(
        original_generate,
        _judge_model(),
        messages,
        tools=None,
        tool_choice=None,
        **call_kwargs,
    )
    if exc is not None:
        return None, f"generate_error: {type(exc).__name__}: {exc}"[:300]
    return message, None


def _evaluate_nl_assertions(
    trajectory: Any,
    nl_assertions: list[str],
    *,
    original_generate: Any,
) -> list[Any]:
    """Judge *trajectory* against *nl_assertions*; never raises, never lies.

    Success -> tau2 ``NLAssertionCheck`` list (met per assertion).
    Total failure after retries -> every check ``met=False`` with
    ``justification="judge failed: <reason>"`` and one registered failure,
    so the runner can exclude the episode as invalid.
    """
    from tau2.data_model.simulation import NLAssertionCheck

    assertions = [str(a) for a in nl_assertions]
    if not assertions:
        return []
    messages = build_judge_messages(trajectory, assertions)
    last_reason = "untried"
    for attempt in range(1, JUDGE_MAX_ATTEMPTS + 1):
        attempt_messages = messages
        if attempt == JUDGE_MAX_ATTEMPTS:
            attempt_messages = _with_json_reminder(messages)
        message, reason = _judge_call(original_generate, attempt_messages)
        if reason is None:
            results, parse_reason = parse_judge_reply(
                getattr(message, "content", None), assertions
            )
            if results is not None:
                return _checks_from_results(results, assertions)
            last_reason = parse_reason
        else:
            last_reason = reason
        if attempt < JUDGE_MAX_ATTEMPTS:
            _backoff(attempt)
    record_judge_failure(reason=last_reason)
    return [
        NLAssertionCheck(
            nl_assertion=a, met=False, justification=f"judge failed: {last_reason}"
        )
        for a in assertions
    ]


def evaluate_nl_assertions(
    trajectory: Any,
    nl_assertions: list[str],
    *,
    original_generate: Any,
) -> list[Any]:
    """Public entry: judge with explicit *original_generate* (tests, rejudge)."""
    return _evaluate_nl_assertions(
        trajectory, nl_assertions, original_generate=original_generate
    )


def make_eval_nl_assertions(original_generate: Any) -> classmethod:
    """Build the classmethod patched onto ``NLAssertionsEvaluator``."""

    @classmethod  # type: ignore[misc]
    def evaluate_nl_assertions(cls, trajectory, nl_assertions):  # type: ignore[no-untyped-def]
        return _evaluate_nl_assertions(
            trajectory, nl_assertions, original_generate=original_generate
        )

    return evaluate_nl_assertions


def _with_json_reminder(messages: list[Any]) -> list[Any]:
    """Last-attempt prompt: append an explicit JSON-format reminder.

    The production prompt is ``[system, user]``; the reminder is appended to
    the user turn. Other shapes (defense path) get a fresh trailing user
    message so the method never assumes a fixed length.
    """
    from tau2.data_model.message import UserMessage

    if not messages:
        return [UserMessage(role="user", content=_JSON_REMINDER.lstrip())]
    base = messages[-1]
    reminded = UserMessage(role="user", content=f"{base.content}{_JSON_REMINDER}")
    return [*messages[:-1], reminded]


class _JudgeFailedStub:
    """Assistant-message-like object whose content is deliberately NOT JSON.

    Returned by the defense path when every judge attempt failed: tau2's own
    ``json.loads`` raises on it (the evaluator wrapper then records
    ``met=False``), instead of the old sentinel whose empty ``results`` list
    scored a vacuous pass.
    """

    role = "assistant"
    tool_calls = None
    cost = 0.0
    usage = None
    raw_data = None
    generation_time_seconds = 0.0

    def __init__(self, reason: str) -> None:
        self.content = f"judge failed: {reason}"


def judge_generate(
    original_generate: Any,
    model: str,
    messages: Any,
    tools: Any = None,
    tool_choice: str | None = None,
    call_name: str | None = None,
    **kwargs: Any,
) -> Any:
    """Defense path for judge-shaped calls arriving through tau2 generate.

    Production judge calls never reach here (the patched evaluator calls
    :func:`_judge_call` directly), but any ``call_name`` containing
    ``nl_assertion`` that does arrive gets the same robust call + tolerant
    parse. On success the reply is rewritten to canonical JSON so tau2's own
    parser produces real checks; on total failure a non-JSON stub is returned
    (never the old ``{"results": []}`` sentinel) and the failure is
    registered.
    """
    kwargs.pop("tools", None)
    kwargs.pop("tool_choice", None)
    kwargs["temperature"] = 0.0  # deterministic judging

    last_reason = "untried"
    for attempt in range(1, JUDGE_MAX_ATTEMPTS + 1):
        attempt_messages = messages
        if attempt == JUDGE_MAX_ATTEMPTS:
            attempt_messages = _with_json_reminder(list(messages))
        message, reason = _judge_call(original_generate, attempt_messages, **kwargs)
        if reason is None:
            results, parse_reason = parse_judge_reply(
                getattr(message, "content", None), None
            )
            if results is not None:
                message.content = json.dumps(
                    {"results": [
                        {
                            "expectedOutcome": outcome,
                            "metExpectation": met,
                            "reasoning": why,
                        }
                        for outcome, met, why in results
                    ]}
                )
                return message
            last_reason = parse_reason
        else:
            last_reason = reason
        if attempt < JUDGE_MAX_ATTEMPTS:
            _backoff(attempt)
    record_judge_failure(reason=last_reason)
    return _JudgeFailedStub(last_reason)
