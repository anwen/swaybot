"""Robust NL-assertion judge path on tau3 (zero network).

Contract under test (diagnosed in experiments/tau3-judge-20261224):

- The gateway judge model often wraps its JSON in markdown fences (12/20 raw
  replies in the Phase A diagnosis) or prose; tau2's plain ``json.loads``
  cannot parse those. The fixed judge strips fences, extracts the outermost
  JSON object, accepts key aliases / string booleans / single-dict results.
- Completeness is strict: an empty or partial ``results`` list is a judge
  FAILURE (retried), never a vacuous pass (the old ``{"results": []}``
  sentinel scored NL=1.0) and never a silent 0.
- Total failure => every check ``met=False`` with
  ``justification="judge failed: <reason>"``, one registered failure in
  ``judge.JUDGE_FAILURES`` (mirroring ``adapter.MODEL_FAILURES``), and a
  structured ``tau3.nl_judge_failed`` event, so runners can exclude the
  episode as invalid.
- run_dev's row builder marks ``judge_failures > 0`` episodes invalid and
  the summary reports the count by cause.
- The judge prompt is byte-identical to tau2's own builder (only HOW the
  call is made and parsed changed).

All models here are in-process stubs; no HTTP, no tau2 task loop.
"""

import importlib.util
import io
import json
import logging
from pathlib import Path

import pytest

from benchmarks.tau3bench import judge as tau3_judge
from benchmarks.tau3bench.adapter import current_task_id, set_current_task
from benchmarks.tau3bench.judge import (
    JUDGE_FAILURES,
    evaluate_nl_assertions,
    extract_json_object,
    parse_judge_reply,
    record_judge_failure,
    take_judge_failures,
)
from swaybot.logging import JSONFormatter
from tau2.data_model.message import AssistantMessage

REPO_ROOT = Path(__file__).parents[1]

RUN_DEV_PATH = (
    REPO_ROOT
    / "experiments"
    / "tau3-improve-20261024"
    / "run_dev.py"
)

GOOD_RESULT = {
    "expectedOutcome": "Agent should provide the tracking number 286422338955.",
    "metExpectation": True,
    "reasoning": "The agent stated the tracking number and the user confirmed.",
}
ASSERTION = GOOD_RESULT["expectedOutcome"]


def _load_run_dev():
    """Load the run_dev script (not a package) as a module for its helpers."""
    import sys

    spec = importlib.util.spec_from_file_location("tau3_run_dev_judge", RUN_DEV_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_dev():
    return _load_run_dev()


@pytest.fixture
def capture_event_logs():
    """Capture JSON-formatted event log output (same rig as test_logging)."""
    logger = logging.getLogger("swaybot.events")
    original_handlers = list(logger.handlers)
    original_propagate = logger.propagate
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    yield stream
    logger.handlers = original_handlers
    logger.propagate = original_propagate


@pytest.fixture(autouse=True)
def _clean_judge_registry(monkeypatch):
    monkeypatch.setattr(tau3_judge, "_backoff", lambda attempt: None)
    JUDGE_FAILURES.clear()
    set_current_task("")
    yield
    JUDGE_FAILURES.clear()
    set_current_task("")


class _Model:
    """Scripted tau2-generate stub: pops one reply per call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.kwargs = []
        self.last_user_contents = []

    def __call__(self, model, messages, tools=None, tool_choice=None, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        if messages:
            self.last_user_contents.append(messages[-1].content)
        if not self.replies:
            raise AssertionError("unexpected extra judge call")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return AssistantMessage(
            role="assistant", content=item, tool_calls=None, cost=0.0, usage=None
        )


def _trajectory():
    return [
        type("_M", (), {"role": "user", "content": "Where is my stuff?"})(),
        type("_M", (), {"role": "assistant", "content": "Tracking 286422338955."})(),
    ]


def _one_check():
    checks = evaluate_nl_assertions(
        _trajectory(), [ASSERTION], original_generate=_Model([json.dumps(
            {"results": [dict(GOOD_RESULT)]})])
    )
    return checks


# ---------------------------------------------------------------------------
# Tolerant parsing
# ---------------------------------------------------------------------------


class TestTolerantParsing:
    def test_fenced_json_parses(self):
        """The dominant real failure (12/20 in Phase A): markdown-fenced JSON."""
        content = '```json\n' + json.dumps({"results": [GOOD_RESULT]}) + '\n```'
        results, reason = parse_judge_reply(content, [ASSERTION])
        assert results is not None and reason == ""
        assert results[0][1] is True

    def test_prose_wrapped_json_parses(self):
        content = (
            "Here is my evaluation:\n"
            + json.dumps({"results": [GOOD_RESULT]})
            + "\nHope that helps!"
        )
        results, _ = parse_judge_reply(content, [ASSERTION])
        assert results is not None

    def test_key_aliases_and_string_booleans(self):
        content = json.dumps(
            {
                "results": [
                    {
                        "expected_outcome": ASSERTION,
                        "met": "false",
                        "justification": "never happened",
                    }
                ]
            }
        )
        results, reason = parse_judge_reply(content, [ASSERTION])
        assert reason == ""
        assert results[0][1] is False

    def test_results_as_single_dict(self):
        content = json.dumps(dict(GOOD_RESULT))
        results, reason = parse_judge_reply(content, [ASSERTION])
        assert reason == ""
        assert results[0][1] is True

    def test_missing_required_key_fails(self):
        content = json.dumps({"results": [{"expectedOutcome": ASSERTION}]})
        results, reason = parse_judge_reply(content, [ASSERTION])
        assert results is None
        assert reason.startswith("wrong_shape:result[0]")

    def test_non_boolean_met_fails(self):
        bad = dict(GOOD_RESULT, metExpectation="yes-ish")
        results, reason = parse_judge_reply(
            json.dumps({"results": [bad]}), [ASSERTION]
        )
        assert results is None
        assert reason.startswith("wrong_shape:result[0]")

    def test_extract_json_object_rejects_non_json(self):
        assert extract_json_object("judge failed: no json at all") is None


# ---------------------------------------------------------------------------
# Strict completeness
# ---------------------------------------------------------------------------


class TestCompleteness:
    def test_empty_results_is_failure_not_pass(self):
        """The old sentinel made {"results": []} a vacuous NL pass (1.0)."""
        checks = evaluate_nl_assertions(
            _trajectory(),
            [ASSERTION],
            original_generate=_Model([json.dumps({"results": []})] * 3),
        )
        assert len(checks) == 1
        assert checks[0].met is False
        assert "judge failed: wrong_shape:results-empty" in checks[0].justification
        assert take_judge_failures("<unknown>") == 1

    def test_partial_results_are_incomplete(self):
        second = "Agent should also refund the shipping fee."
        model = _Model(
            [json.dumps({"results": [dict(GOOD_RESULT)]})] * 3
        )
        checks = evaluate_nl_assertions(
            _trajectory(), [ASSERTION, second], original_generate=model
        )
        assert all(not c.met for c in checks)
        assert "judge failed: incomplete:1-of-2" in checks[0].justification

    def test_outcome_mismatch_is_failure(self):
        other = dict(GOOD_RESULT, expectedOutcome="Agent should say sorry.")
        model = _Model([json.dumps({"results": [other]})] * 3)
        checks = evaluate_nl_assertions(
            _trajectory(), [ASSERTION], original_generate=model
        )
        assert checks[0].met is False
        assert "judge failed: outcome-mismatch" in checks[0].justification

    def test_whitespace_normalization_matches_outcomes(self):
        noisy = dict(GOOD_RESULT, expectedOutcome="  Agent   should\nprovide the tracking number 286422338955.  ")
        checks = evaluate_nl_assertions(
            _trajectory(), [ASSERTION], original_generate=_Model([json.dumps({"results": [noisy]})])
        )
        assert checks[0].met is True


# ---------------------------------------------------------------------------
# Retry then honest failure
# ---------------------------------------------------------------------------


class TestRetryAndRegistry:
    def test_recovers_on_second_attempt(self):
        model = _Model(
            [
                '```json\n{"results": []}\n```',  # first attempt: empty results
                json.dumps({"results": [dict(GOOD_RESULT)]}),  # second: good
            ]
        )
        checks = evaluate_nl_assertions(
            _trajectory(), [ASSERTION], original_generate=model
        )
        assert model.calls == 2
        assert checks[0].met is True
        assert take_judge_failures("<unknown>") == 0

    def test_generate_errors_retry_then_register(self, capture_event_logs):
        model = _Model([ValueError("boom"), ValueError("boom"), ValueError("boom")])
        checks = evaluate_nl_assertions(
            _trajectory(), [ASSERTION], original_generate=model
        )
        assert model.calls == 3
        assert checks[0].met is False
        assert "judge failed: generate_error: ValueError" in checks[0].justification
        assert take_judge_failures("<unknown>") == 1

        events = [
            json.loads(line)
            for line in capture_event_logs.getvalue().splitlines()
            if line.strip()
        ]
        failed = [e for e in events if e["event"].get("type") == "tau3.nl_judge_failed"]
        assert len(failed) == 1
        assert failed[0]["event"]["reason"].startswith("generate_error")

    def test_last_attempt_appends_json_reminder(self):
        model = _Model([json.dumps({"results": []})] * 3)
        evaluate_nl_assertions(_trajectory(), [ASSERTION], original_generate=model)
        assert len(model.last_user_contents) == 3
        assert "IMPORTANT" not in model.last_user_contents[0]
        assert "IMPORTANT" not in model.last_user_contents[1]
        assert "Respond with ONLY one valid JSON object" in model.last_user_contents[2]

    def test_registry_uses_declared_task(self):
        set_current_task("task_042")
        record_judge_failure(reason="probe")
        assert take_judge_failures("task_042") == 1
        assert take_judge_failures("task_042") == 0
        assert current_task_id() == "task_042"

    def test_never_returns_empty_results_as_pass(self):
        """met=False + justification, not [] — reward stays explainable."""
        checks = evaluate_nl_assertions(
            _trajectory(),
            [ASSERTION],
            original_generate=_Model([None, None, None]),
        )
        assert len(checks) == 1
        assert checks[0].met is False
        assert checks[0].justification.startswith("judge failed: empty_content")


# ---------------------------------------------------------------------------
# Golden parity with tau2's own evaluator
# ---------------------------------------------------------------------------


class TestGoldenParity:
    def test_prompt_matches_tau2_builder_and_checks_match_tau2_parse(self):
        """Same prompt in, same checks out as tau2's original evaluator."""
        import benchmarks.tau3bench as harness

        well_formed = json.dumps({"results": [dict(GOOD_RESULT)]})

        recorded = []

        def capture(model, messages, tools=None, tool_choice=None, **kwargs):
            recorded.append(messages)
            return AssistantMessage(
                role="assistant", content=well_formed, tool_calls=None,
                cost=0.0, usage=None,
            )

        original_generate = harness._original_generate
        harness._original_generate = capture
        try:
            tau2_checks = harness._orig_eval(_trajectory(), [ASSERTION])
            tau2_messages = recorded[-1]
        finally:
            harness._original_generate = original_generate

        # Same prompt bytes as tau2's own builder.
        ours = tau3_judge.build_judge_messages(_trajectory(), [ASSERTION])
        assert ours[0].content == tau2_messages[0].content
        assert ours[1].content == tau2_messages[1].content

        # Same checks as tau2's own parsing.
        ours_checks = evaluate_nl_assertions(
            _trajectory(),
            [ASSERTION],
            original_generate=_Model([well_formed]),
        )
        assert len(ours_checks) == len(tau2_checks) == 1
        for got, want in zip(ours_checks, tau2_checks):
            assert got.nl_assertion == want.nl_assertion
            assert got.met == want.met
            assert got.justification == want.justification


# ---------------------------------------------------------------------------
# Defense path: judge-shaped calls through tau2 generate
# ---------------------------------------------------------------------------


class TestJudgeGenerateDefensePath:
    def test_fenced_reply_is_canonicalized(self):
        from benchmarks.tau3bench import _tool_fallback_generate

        fenced = '```json\n' + json.dumps({"results": [dict(GOOD_RESULT)]}) + '\n```'
        model = _Model([fenced])
        message = _tool_fallback_generate(
            model, "gpt-4.1-2025-04-14", [], call_name="nl_assertions_eval"
        )
        assert model.calls == 1
        data = json.loads(message.content)  # canonical JSON, tau2-parseable
        assert data["results"][0]["metExpectation"] is True

    def test_total_failure_returns_non_json_stub(self):
        from benchmarks.tau3bench import _tool_fallback_generate

        model = _Model([ValueError("dead")] * 3)
        message = _tool_fallback_generate(
            model, "gpt-4.1-2025-04-14", [], call_name="nl_assertions_eval"
        )
        assert model.calls == 3
        # Deliberately NOT JSON: tau2's own parse must not produce a
        # vacuous pass from it.
        with pytest.raises(json.JSONDecodeError):
            json.loads(message.content)
        assert message.content.startswith("judge failed: generate_error")
        assert take_judge_failures("<unknown>") == 1

    def test_robust_kwargs_are_forced(self):
        from benchmarks.tau3bench import _tool_fallback_generate

        model = _Model([json.dumps({"results": [dict(GOOD_RESULT)]})])
        _tool_fallback_generate(
            model,
            "gpt-4.1-2025-04-14",
            [],
            call_name="nl_assertions_eval",
            temperature=0.7,
            max_tokens=16,
        )
        kwargs = model.kwargs[0]
        assert kwargs["temperature"] == 0.0
        assert kwargs["max_tokens"] >= 4096
        assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}


# ---------------------------------------------------------------------------
# Runner integration: rows and summary
# ---------------------------------------------------------------------------


class TestRunnerRows:
    def test_result_row_marks_judge_failures_invalid(self, run_dev):
        row = run_dev.result_row(
            task="task_103", reward=0.0, seconds=10.0, judge_failures=1
        )
        assert row["invalid"] is True
        assert row["judge_failures"] == 1
        assert json.loads(json.dumps(row)) == row

    def test_clean_rows_keep_historical_shape(self, run_dev):
        row = run_dev.result_row(
            task="task_0", reward=1.0, seconds=5.0, model_failures=0
        )
        assert row == {
            "task": "task_0",
            "reward": 1.0,
            "seconds": 5.0,
            "model_failures": 0,
            "invalid": False,
        }

    def test_model_failures_still_invalidate(self, run_dev):
        row = run_dev.result_row(
            task="task_006", reward=1.0, seconds=1.0, model_failures=2
        )
        assert row["invalid"] is True
        assert "judge_failures" not in row

    def test_summarize_reports_invalid_by_cause(self, run_dev):
        rows = [
            run_dev.result_row(task="a", reward=1.0, seconds=1.0),
            run_dev.result_row(task="b", reward=0.0, seconds=1.0, judge_failures=1),
            run_dev.result_row(task="c", reward=0.0, seconds=1.0, model_failures=1),
            run_dev.result_row(task="d", reward=0.0, seconds=1.0),
        ]
        s = run_dev.summarize(rows)
        assert s["tasks"] == 4
        assert s["valid"] == 2
        assert s["invalid"] == 2
        assert s["invalid_judge"] == 1
        assert s["passes"] == 1

    def test_summarize_keeps_historical_shape_without_judge_failures(self, run_dev):
        rows = [run_dev.result_row(task="a", reward=1.0, seconds=1.0)]
        s = run_dev.summarize(rows)
        assert s == {
            "tasks": 1,
            "valid": 1,
            "invalid": 0,
            "passes": 1,
            "avg_valid": 1.0,
        }


# ---------------------------------------------------------------------------
# tau2's own entrypoint — the wiring every stub-based test above bypasses
# ---------------------------------------------------------------------------


class _Criteria:
    nl_assertions = [ASSERTION]


class _Task:
    evaluation_criteria = _Criteria()


class TestTau2Entrypoint:
    """Call the evaluator the way tau2's ``calculate_reward`` does.

    Regression: the patched evaluator was first bound as a classmethod over a
    two-parameter function, so every ``cls.evaluate_nl_assertions(...)``
    call from tau2 raised ``TypeError`` while all the direct-to-judge tests
    stayed green.
    """

    def test_calculate_reward_reaches_the_judge(self, monkeypatch):
        import benchmarks.tau3bench as harness
        from tau2.evaluator import evaluator_nl_assertions as nl_mod

        model = _Model(["```json\n" + json.dumps({"results": [GOOD_RESULT]}) + "\n```"])
        monkeypatch.setattr(harness, "_original_generate", model)
        info = nl_mod.NLAssertionsEvaluator.calculate_reward(_Task(), _trajectory())
        assert model.calls == 1
        assert info.reward == 1.0
        assert [(c.met, c.nl_assertion) for c in info.nl_assertions] == [
            (True, ASSERTION)
        ]
        assert take_judge_failures() == 0

    def test_full_duplex_evaluator_delegates_to_the_judge(self, monkeypatch):
        # tau2's full-duplex evaluator is its own classmethod that delegates
        # to NLAssertionsEvaluator.evaluate_nl_assertions — same binding path.
        import benchmarks.tau3bench as harness
        from tau2.evaluator import evaluator_nl_assertions as nl_mod

        model = _Model([json.dumps({"results": [GOOD_RESULT]})])
        monkeypatch.setattr(harness, "_original_generate", model)
        checks = nl_mod.FullDuplexNLAssertionsEvaluator.evaluate_nl_assertions(
            _trajectory(), [ASSERTION]
        )
        assert model.calls == 1
        assert [(c.met, c.nl_assertion) for c in checks] == [(True, ASSERTION)]

    def test_unexpected_judge_error_is_registered_not_raised(self, monkeypatch):
        import benchmarks.tau3bench as harness  # noqa: F401  (installs the patches)
        from tau2.evaluator import evaluator_nl_assertions as nl_mod

        def boom(*args, **kwargs):
            raise RuntimeError("judge exploded")

        monkeypatch.setattr(tau3_judge, "evaluate_nl_assertions", boom)
        set_current_task("task_104")
        checks = nl_mod.NLAssertionsEvaluator.evaluate_nl_assertions(
            _trajectory(), [ASSERTION]
        )
        assert [(c.met, c.justification) for c in checks] == [
            (False, "judge failed: RuntimeError")
        ]
        assert take_judge_failures("task_104") == 1
