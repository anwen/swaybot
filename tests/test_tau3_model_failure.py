"""Model-call failure visibility on the tau3 path (zero network).

Contract under test:

- ``LLMBrain.think`` flags a dead model call via ``metadata["model_failed"]``
  (already locked by tests/test_llm_brain.py — ``metadata["error"]`` is not
  the signal: it survives successful retries).
- The tau3 adapter passes a metadata dict into ``think()``, counts every
  ``model_failed`` into a process-level registry keyed by the runner-declared
  task id, and emits a structured ``tau3.model_call_failed`` event.
- run_dev's row builder marks ``model_failures > 0`` episodes invalid, and
  the summary excludes invalid episodes from the denominator (new
  convention: invalid tasks do not enter the average at all).

All brains/models here are in-process stubs; no HTTP, no tau2 task loop.
"""

import importlib.util
import io
import json
import logging
from pathlib import Path

import pytest

from benchmarks.tau3bench import adapter as tau3_adapter
from benchmarks.tau3bench.adapter import (
    SwayBotHalfDuplexAgent,
    record_model_failure,
    set_current_task,
    take_model_failures,
)
from swaybot.llm_brain import LLMBrain
from swaybot.logging import JSONFormatter
from swaybot.models import ScriptedModel
from tau2.data_model.message import UserMessage

RUN_DEV_PATH = (
    Path(__file__).parents[1]
    / "experiments"
    / "tau3-improve-20261024"
    / "run_dev.py"
)


def _load_run_dev():
    """Load the run_dev script (not a package) as a module for its helpers."""
    spec = importlib.util.spec_from_file_location("tau3_run_dev", RUN_DEV_PATH)
    module = importlib.util.module_from_spec(spec)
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
def _clean_failure_registry():
    tau3_adapter.MODEL_FAILURES.clear()
    set_current_task("")
    yield
    tau3_adapter.MODEL_FAILURES.clear()
    set_current_task("")


class _DeadModel:
    """Model whose generate() returns None: retries exhausted, call dead."""

    supports_tools = True

    def __init__(self):
        self.calls = 0

    def generate(self, messages, metadata=None, tools=None, **_):
        self.calls += 1
        if metadata is not None:
            metadata["error"] = "simulated: model returned None"
        return None


def _agent_with(model):
    agent = SwayBotHalfDuplexAgent(tools=[], domain_policy="")
    agent._brain = LLMBrain(backend=model)
    return agent


def _events(stream: io.StringIO) -> list[dict]:
    return [
        json.loads(line)
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]


def test_failed_model_call_is_counted_and_logged(capture_event_logs):
    model = _DeadModel()
    agent = _agent_with(model)
    set_current_task("task_x")
    state = agent.get_init_state()
    agent.generate_next_message(
        UserMessage(role="user", content="Please help me with my account."), state
    )
    assert model.calls == 1  # exactly one brain->model call this turn
    assert take_model_failures("task_x") == 1
    # Reading resets the counter: a rerun of the same task starts clean.
    assert take_model_failures("task_x") == 0

    events = [
        e["event"]
        for e in _events(capture_event_logs)
        if e.get("event", {}).get("type") == "tau3.model_call_failed"
    ]
    assert len(events) == 1
    assert events[0]["task"] == "task_x"
    assert events[0]["step"] == 1
    assert "simulated" in events[0]["error"]


def test_each_failed_call_adds_one():
    agent = _agent_with(_DeadModel())
    set_current_task("task_y")
    state = agent.get_init_state()
    agent.generate_next_message(
        UserMessage(role="user", content="Hi."), state
    )
    agent.generate_next_message(
        UserMessage(role="user", content="Still there?"), state
    )
    assert take_model_failures("task_y") == 2


def test_successful_model_call_is_not_counted():
    # A healthy scripted call (structural final_answer) must not be flagged:
    # flagging valid episodes would discard them as invalid.
    model = ScriptedModel(
        steps=[{"action": {"name": "final_answer", "args": {"answer": "ok"}}}]
    )
    agent = _agent_with(model)
    set_current_task("task_ok")
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage(role="user", content="Hi."), state)
    assert take_model_failures("task_ok") == 0


def test_failures_without_declared_task_land_in_unknown_bucket():
    record_model_failure(step=3, error="boom")
    assert take_model_failures() == 1
    assert take_model_failures("") == 0


def test_result_row_marks_failed_episodes_invalid(run_dev):
    row = run_dev.result_row(
        task="task_006", reward=1.0, seconds=10.0, model_failures=2
    )
    assert row == {
        "task": "task_006",
        "reward": 1.0,
        "seconds": 10.0,
        "model_failures": 2,
        "invalid": True,
    }
    # JSON-serializable: exactly what lands in results-<label>.jsonl.
    assert json.loads(json.dumps(row)) == row

    clean = run_dev.result_row(task="task_010", reward=0.0, seconds=5.0)
    assert clean["invalid"] is False
    assert clean["model_failures"] == 0

    errored = run_dev.result_row(
        task="task_034",
        reward=0.0,
        seconds=5.0,
        model_failures=1,
        error="RuntimeError: boom",
    )
    assert errored["invalid"] is True
    assert errored["error"] == "RuntimeError: boom"


def test_summarize_excludes_invalid_from_denominator(run_dev):
    rows = [
        run_dev.result_row(task="a", reward=1.0, seconds=1.0),
        run_dev.result_row(task="b", reward=0.0, seconds=1.0, model_failures=3),
        run_dev.result_row(task="c", reward=1.0, seconds=1.0),
        run_dev.result_row(task="d", reward=0.0, seconds=1.0),
    ]
    s = run_dev.summarize(rows)
    assert s == {
        "tasks": 4,
        "valid": 3,
        "invalid": 1,
        "passes": 2,
        "avg_valid": round(2 / 3, 4),
    }
