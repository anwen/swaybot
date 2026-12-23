from swaybot.models import (
    FallbackModel,
    Model,
    RecordingModel,
    ScriptedModelError,
    ScriptedModel,
)


class FakeModel:
    def __init__(self, output: str | None = None, fail: bool = False):
        self.output = output
        self.fail = fail
        self.calls = 0

    def generate(
        self,
        _messages: list[dict],
        metadata: dict | None = None,
        tools: list[dict] | None = None,
        stream_callback=None,
        reasoning_callback=None,
    ) -> str | None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("failed")
        return self.output


def test_fake_model_satisfies_protocol():
    assert isinstance(FakeModel(), Model)


def test_fallback_model_tries_primary_first():
    primary = FakeModel(output="primary")
    fallback = FakeModel(output="fallback")
    model = FallbackModel([primary, fallback])
    assert model.generate([{"role": "user", "content": "hi"}]) == "primary"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_fallback_model_uses_backup_when_primary_fails():
    primary = FakeModel(fail=True)
    fallback = FakeModel(output="fallback")
    model = FallbackModel([primary, fallback])
    assert model.generate([{"role": "user", "content": "hi"}]) == "fallback"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_fallback_model_returns_none_when_all_fail():
    model = FallbackModel([FakeModel(fail=True), FakeModel(fail=True)])
    assert model.generate([{"role": "user", "content": "hi"}]) is None


def test_scripted_model_satisfies_protocol():
    assert isinstance(ScriptedModel([{"text": "hi"}]), Model)


def test_scripted_model_replays_text_and_action_steps():
    model = ScriptedModel(
        [
            {"text": "thinking..."},
            {"action": {"name": "echo", "args": {"message": "hi"}}},
        ]
    )
    text_step = model.generate([{"role": "user", "content": "q"}])
    assert text_step.text == "thinking..."
    assert text_step.tool_call is None
    action_step = model.generate([{"role": "user", "content": "q"}])
    assert action_step.tool_call is not None
    assert action_step.tool_call.name == "echo"
    assert action_step.tool_call.args == {"message": "hi"}
    assert model.remaining == 0
    assert len(model.calls) == 2


def test_scripted_model_exhaustion_raises_instead_of_none():
    model = ScriptedModel([{"text": "only one"}])
    model.generate([{"role": "user", "content": "q"}])
    try:
        model.generate([{"role": "user", "content": "q"}])
    except ScriptedModelError as exc:
        assert "exhausted" in str(exc)
    else:
        raise AssertionError("expected ScriptedModelError on exhaustion")


def test_scripted_model_raise_step_drives_fallback():
    model = ScriptedModel([{"raise": RuntimeError("boom")}])
    chain = FallbackModel([model, FakeModel(output="recovered")])
    # The scripted model raises; the chain falls through to the next model.
    assert chain.generate([{"role": "user", "content": "q"}]) == "recovered"
    assert model.remaining == 0


def test_scripted_model_streams_text_in_chunks():
    chunks: list[str] = []
    model = ScriptedModel([{"text": "0123456789abcdef"}])
    out = model.generate(
        [{"role": "user", "content": "q"}], stream_callback=chunks.append
    )
    assert out.text == "0123456789abcdef"
    assert "".join(chunks) == out.text
    assert len(chunks) > 1  # chunked, exercising streaming consumers


def test_scripted_model_records_metadata():
    metadata: dict = {}
    ScriptedModel([{"text": "hi"}]).generate(
        [{"role": "user", "content": "q"}], metadata=metadata
    )
    assert metadata["raw_output"] == "hi"
    assert "duration_ms" in metadata
    assert metadata["model_input_messages"][0]["content"] == "q"


def test_scripted_model_rejects_malformed_step():
    try:
        ScriptedModel([{"text": "a", "action": {"name": "x"}}])
    except ScriptedModelError:
        pass
    else:
        raise AssertionError("expected ScriptedModelError for ambiguous step")


def test_recording_model_writes_one_line_per_call(tmp_path):
    import json

    model = RecordingModel(
        ScriptedModel(
            [
                {"text": "hello"},
                {"action": {"name": "done", "args": {}}},
            ]
        ),
        tmp_path,
    )
    assert model.generate([{"role": "user", "content": "q"}]).text == "hello"
    model.generate([{"role": "user", "content": "q"}], tools=[{"name": "done"}])
    files = list(tmp_path.glob("model-io-*.jsonl"))
    assert len(files) == 1
    lines = [json.loads(l) for l in files[0].read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["text"] == "hello"
    assert lines[0]["tool_call"] is None
    assert lines[0]["message_count"] == 1
    assert lines[0]["tools"] == []
    assert lines[1]["tools"][0]["name"] == "done"
    assert lines[1]["tool_call"]["name"] == "done"
    assert lines[1]["error"] is None


def test_recording_model_records_failure_without_swallowing(tmp_path):
    import json
    import pytest as _pytest

    model = RecordingModel(ScriptedModel([{"raise": RuntimeError("boom")}]), tmp_path)
    with _pytest.raises(RuntimeError):
        model.generate([{"role": "user", "content": "q"}])
    lines = [json.loads(l) for l in tmp_path.glob("model-io-*.jsonl").__next__().read_text().splitlines()]
    assert "RuntimeError: boom" in lines[0]["error"]


def test_recording_model_redacts_base_url_to_host(tmp_path):
    import json

    class _UrlModel(ScriptedModel):
        base_url = "https://gw.example.com/v1?apikey=secret"

    model = RecordingModel(_UrlModel([{"text": "hi"}]), tmp_path)
    model.generate([{"role": "user", "content": "q"}])
    line = json.loads(tmp_path.glob("model-io-*.jsonl").__next__().read_text().splitlines()[0])
    assert line["base_url_host"] == "https://gw.example.com"
    assert "secret" not in json.dumps(line)


def test_llm_brain_auto_wraps_with_rollout_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SWAYBOT_ROLLOUT_DIR", str(tmp_path))
    from swaybot.llm_brain import LLMBrain

    brain = LLMBrain(backend=ScriptedModel([{"text": "hi"}]))
    assert isinstance(brain._model, RecordingModel)
    brain.think(
        {"task": "t", "step": 0, "max_steps": 3, "history": [], "tool_descriptions": []},
        ["final_answer"],
    )
    assert list(tmp_path.glob("model-io-*.jsonl"))


def test_tool_rejection_surfaces_as_error_never_prose_fallback():
    """端点拒绝 tools 参数必须显式报错（descriptive error -> model_failed），
    绝不静默降级为文本模式重试。文本模式已于 2026-12-24 删除
    （PRINCIPLES.md：整个网关时代 model.text_mode_fallback 零触发）。"""
    import io
    import json
    import logging
    from unittest.mock import MagicMock, patch

    import swaybot.models as models_mod
    from swaybot.llm_brain import LLMBrain
    from swaybot.logging import JSONFormatter

    logger = logging.getLogger("swaybot.events")
    original_handlers, original_propagate = list(logger.handlers), logger.propagate
    logger.handlers, logger.propagate = [], False
    logger.setLevel(logging.INFO)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    try:
        with patch.object(models_mod, "OpenAI"):
            model = models_mod.OpenAIModel(
                api_key="k", base_url="http://x/v1", model="m",
                max_retries=1, backoff=0.01,
            )
            model._client.chat.completions.create = MagicMock(
                side_effect=RuntimeError(
                    "tool choice requires enable-auto-tool-choice"
                )
            )
            metadata: dict = {}
            response = model.generate(
                [{"role": "user", "content": "q"}],
                metadata=metadata,
                tools=[{"name": "done"}],
            )
            assert response is None, "降级路径已删除：拒绝必须以失败收场"
            assert "enable-auto-tool-choice" in metadata["error"]
        lines = [ln for ln in stream.getvalue().splitlines() if ln.strip()]
        assert not any(
            "text_mode_fallback" in ln for ln in lines
        ), "text-mode 降级事件已删除，不得再触发"

        # Brain 层：同一个拒绝必须标记 model_failed，错误信息可辨，
        # 且不得把错误文本当作 final_answer 的正文（无 prose 解析回退）。
        class _RejectingModel:
            supports_tools = True

            def generate(self, messages, metadata=None, tools=None, **_):
                if metadata is not None:
                    metadata["error"] = (
                        "tool choice requires enable-auto-tool-choice"
                    )
                return None

        brain = LLMBrain(backend=_RejectingModel())
        call_info: dict = {}
        action = brain.think(
            {"task": "t", "step": 0, "max_steps": 3, "history": []},
            ["done"],
            metadata=call_info,
        )
        assert call_info.get("model_failed") is True
        assert action["name"] == "echo"
        assert "enable-auto-tool-choice" in action["args"]["message"]
        assert "final_answer" not in json.dumps(action)
    finally:
        logger.handlers, logger.propagate = original_handlers, original_propagate


def test_recording_model_ids_and_usage(tmp_path):
    import json

    model = RecordingModel(
        ScriptedModel(
            [
                {"text": "one"},
                {"action": {"name": "done", "args": {}}},
            ]
        ),
        tmp_path,
    )
    session = model._session_id
    model.generate([{"role": "user", "content": "q"}])
    model.generate([{"role": "user", "content": "q"}])
    lines = [json.loads(l) for l in tmp_path.glob("model-io-*.jsonl").__next__().read_text().splitlines()]
    assert lines[0]["session_id"] == lines[1]["session_id"] == session
    assert [l["call_index"] for l in lines] == [1, 2]
    assert all("started_at" in l and "ts" in l for l in lines)
    # usage 来自 metadata.token_usage（OpenAIModel 约定），结构化提升到顶层
    assert "metadata" not in lines[0]
    assert "tool_names" not in lines[0]


def test_recording_model_captures_reasoning(tmp_path):
    import json

    class ReasoningModel(ScriptedModel):
        def generate(self, messages, metadata=None, tools=None, stream_callback=None, reasoning_callback=None):
            if reasoning_callback:
                reasoning_callback("I should compute 1+1 carefully.")
            return super().generate(messages, metadata=metadata, tools=tools)

    model = RecordingModel(ReasoningModel([{"text": "2"}]), tmp_path)
    assert model.generate([{"role": "user", "content": "q"}]).text == "2"
    line = json.loads(tmp_path.glob("model-io-*.jsonl").__next__().read_text().splitlines()[0])
    assert line["reasoning"] == "I should compute 1+1 carefully."


# --- Rate-limit retry budget (429 / bigmodel 1302) ------------------------
# Contract (measured 2026-12-23, experiments/ratelimit-probe-20261223/):
# bigmodel's account-level throttle answers HTTP 429 (openai SDK raises
# RateLimitError, status_code=429, body={"code": "1302", ...}). Rate limits
# get their own, longer retry budget + typed events; 5xx keeps the old one.

def _api_error(exc_cls, status_code, body):
    """Build an openai SDK status error the way the real client raises it:
    exc.body carries the provider error dict (bigmodel: {"code": "1302"})."""
    import httpx

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(status_code, request=request, json={"error": body})
    return exc_cls(f"Error code: {status_code}", response=response, body=body)


def _ok_response(text="done"):
    from unittest.mock import MagicMock

    ok = MagicMock()
    ok.choices = [MagicMock()]
    ok.choices[0].message.content = text
    ok.choices[0].finish_reason = "stop"
    ok.usage = None
    return ok


def _make_model(monkeypatch, side_effect, env=None, **kwargs):
    """OpenAIModel with a mocked SDK client; no network. side_effect follows
    MagicMock semantics (exception instances raise; values are returned).
    ``env`` sets SWAYBOT_* vars before construction (the rate-limit knobs are
    read from the environment in __init__)."""
    from unittest.mock import MagicMock, patch

    import swaybot.models as models_mod

    for var in (
        "SWAYBOT_RATE_LIMIT_RETRIES",
        "SWAYBOT_RATE_LIMIT_BACKOFF",
        "SWAYBOT_RATE_LIMIT_MAX_WAIT",
    ):
        monkeypatch.delenv(var, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    with patch.object(models_mod, "OpenAI"):
        model = models_mod.OpenAIModel(
            api_key="k", base_url="http://x/v1", model="m", **kwargs
        )
    model._client.chat.completions.create = MagicMock(side_effect=side_effect)
    return model


def _capture_sleeps(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("swaybot.models.time.sleep", sleeps.append)
    return sleeps


def _rate_error(body=None):
    from openai import RateLimitError

    return _api_error(RateLimitError, 429, body)


def test_rate_limit_transient_then_succeeds_with_events(monkeypatch):
    """Two 429s then success: retried on the rate-limit backoff, events per
    retry, no exhausted event, result is a real response (never None)."""
    import io
    import json
    import logging

    from swaybot.logging import JSONFormatter

    sleeps = _capture_sleeps(monkeypatch)
    model = _make_model(monkeypatch, [_rate_error(), _rate_error(), _ok_response()])

    logger = logging.getLogger("swaybot.events")
    original_handlers, original_propagate = list(logger.handlers), logger.propagate
    logger.handlers, logger.propagate = [], False
    logger.setLevel(logging.INFO)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    try:
        response = model.generate([{"role": "user", "content": "q"}])
    finally:
        logger.handlers, logger.propagate = original_handlers, original_propagate

    assert response is not None and response.text == "done"
    assert sleeps == [2.0, 4.0]  # backoff*2**k, uncapped at these values
    events = [
        json.loads(line)["event"]
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    assert [e["type"] for e in events] == ["model.rate_limited", "model.rate_limited"]
    assert events[0]["attempt"] == 1 and events[0]["wait_seconds"] == 2.0
    assert events[1]["attempt"] == 2 and events[1]["wait_seconds"] == 4.0
    assert all(e["status_code"] == 429 for e in events)
    assert not any(e["type"] == "model.rate_limit_exhausted" for e in events)


def test_rate_limit_exhausted_returns_none_and_emits_event(monkeypatch):
    """Sustained 429: exactly 1 + rate_limit_retries attempts, backoff grows
    to the cap, exhausted event fires, then None (existing contract kept)."""
    import io
    import json
    import logging

    from openai import RateLimitError
    from swaybot.logging import JSONFormatter

    sleeps = _capture_sleeps(monkeypatch)
    create_calls = {"n": 0}

    def _always_rate_limited(*_args, **_kwargs):
        create_calls["n"] += 1
        raise _api_error(
            RateLimitError, 429, {"code": "1302", "message": "rate limited"}
        )

    model = _make_model(monkeypatch, _always_rate_limited)
    model.rate_limit_retries = 3
    metadata: dict = {}

    logger = logging.getLogger("swaybot.events")
    original_handlers, original_propagate = list(logger.handlers), logger.propagate
    logger.handlers, logger.propagate = [], False
    logger.setLevel(logging.INFO)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    try:
        response = model.generate([{"role": "user", "content": "q"}], metadata=metadata)
    finally:
        logger.handlers, logger.propagate = original_handlers, original_propagate

    assert response is None
    assert create_calls["n"] == 4  # 1 initial + 3 rate-limit retries
    assert sleeps == [2.0, 4.0, 8.0]
    assert "429" in metadata["error"]
    events = [
        json.loads(line)["event"]
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    assert [e["type"] for e in events] == ["model.rate_limited"] * 3 + [
        "model.rate_limit_exhausted"
    ]
    assert [e["attempt"] for e in events[:3]] == [1, 2, 3]
    exhausted = events[-1]
    assert exhausted["attempts"] == 3
    assert exhausted["status_code"] == 429
    assert exhausted["error_code"] == "1302"


def test_bigmodel_1302_body_code_is_rate_limited_even_off_429(monkeypatch):
    """The body-code detection is belt-and-braces: a 1302 riding on a status
    the generic policy would never retry (400) still gets the rate budget."""
    from openai import APIStatusError

    sleeps = _capture_sleeps(monkeypatch)
    model = _make_model(
        monkeypatch,
        [
            _api_error(APIStatusError, 400, {"code": "1302", "message": "rate"}),
            _ok_response(),
        ],
    )
    response = model.generate([{"role": "user", "content": "q"}])
    assert response is not None and response.text == "done"
    assert sleeps == [2.0]  # retried on the rate-limit backoff, not given up


def test_server_error_retry_budget_unchanged(monkeypatch):
    """Regression: 5xx keeps the pre-change budget exactly (max_retries=3 →
    4 attempts, sleeps 1/2/4s) and emits no rate-limit events."""
    import io
    import logging

    from openai import InternalServerError
    from swaybot.logging import JSONFormatter

    sleeps = _capture_sleeps(monkeypatch)
    create_calls = {"n": 0}

    def _always_500(*_args, **_kwargs):
        create_calls["n"] += 1
        raise _api_error(InternalServerError, 500, {"message": "boom"})

    model = _make_model(monkeypatch, _always_500, max_retries=3, backoff=1.0)

    logger = logging.getLogger("swaybot.events")
    original_handlers, original_propagate = list(logger.handlers), logger.propagate
    logger.handlers, logger.propagate = [], False
    logger.setLevel(logging.INFO)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    try:
        response = model.generate([{"role": "user", "content": "q"}])
    finally:
        logger.handlers, logger.propagate = original_handlers, original_propagate

    assert response is None
    assert create_calls["n"] == 4
    assert sleeps == [1.0, 2.0, 4.0]
    assert stream.getvalue().strip() == ""  # 5xx path stays silent, as before


def test_rate_limit_budgets_are_independent(monkeypatch):
    """A 429 between 5xx attempts must not advance the 5xx budget (and vice
    versa): each error class sleeps on its own backoff sequence."""
    from openai import InternalServerError

    sleeps = _capture_sleeps(monkeypatch)
    model = _make_model(
        monkeypatch,
        [_rate_error(), _api_error(InternalServerError, 500, None), _ok_response()],
    )
    response = model.generate([{"role": "user", "content": "q"}])
    assert response is not None
    assert sleeps == [2.0, 1.0]  # rate backoff, then general backoff from 0


def test_rate_limit_config_via_env(monkeypatch):
    """SWAYBOT_RATE_LIMIT_* tune retries/backoff/cap without code changes."""
    sleeps = _capture_sleeps(monkeypatch)
    model = _make_model(
        monkeypatch,
        iter([_rate_error(), _rate_error(), _rate_error()]),
        env={
            "SWAYBOT_RATE_LIMIT_RETRIES": "2",
            "SWAYBOT_RATE_LIMIT_BACKOFF": "20",
            "SWAYBOT_RATE_LIMIT_MAX_WAIT": "25",
        },
    )
    assert model.rate_limit_retries == 2
    response = model.generate([{"role": "user", "content": "q"}])
    assert response is None
    assert sleeps == [20.0, 25.0]  # second wait clamped by MAX_WAIT


def test_rate_limit_retry_streaming_path(monkeypatch):
    """Streaming requests hit the same retry branch: a 429 before the stream
    starts is retried, then tokens flow through the stream callback."""
    from unittest.mock import MagicMock

    sleeps = _capture_sleeps(monkeypatch)

    class _FakeStream:
        def __init__(self, tokens):
            self._tokens = tokens

        def __iter__(self):
            for token in self._tokens:
                chunk = MagicMock()
                chunk.choices = [MagicMock()]
                chunk.choices[0].delta.content = token
                yield chunk

    model = _make_model(monkeypatch, [_rate_error(), _FakeStream(["OK"])])
    chunks: list[str] = []
    response = model.generate(
        [{"role": "user", "content": "q"}], stream_callback=chunks.append
    )
    assert response is not None and response.text == "OK"
    assert "".join(chunks) == "OK"
    assert sleeps == [2.0]


def test_body_error_code_shapes():
    """_body_error_code handles the SDK-unwrapped body, the raw envelope, and
    numeric codes; non-dict bodies yield None."""
    import swaybot.models as models_mod
    from openai import APIStatusError
    import httpx

    def _err(body):
        request = httpx.Request("POST", "http://x/v1")
        response = httpx.Response(429, request=request, json={"error": body})
        return APIStatusError("err", response=response, body=body)

    assert models_mod._body_error_code(_err({"code": "1302"})) == "1302"
    assert models_mod._body_error_code(_err({"error": {"code": "1302"}})) == "1302"
    assert models_mod._body_error_code(_err({"code": 1302})) == "1302"
    assert models_mod._body_error_code(_err(None)) is None
    assert models_mod._body_error_code(_err({"message": "no code"})) is None
