"""Model abstraction for text generation backends."""

import json
import os
import time
from dataclasses import dataclass, field
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol, cast, runtime_checkable

from .secrets import redact_record


try:
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        OpenAI,
    )
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[misc, assignment]
    APIStatusError = None  # type: ignore[misc, assignment]
    APITimeoutError = None  # type: ignore[misc, assignment]
    APIConnectionError = None  # type: ignore[misc, assignment]


StreamCallback = Callable[[str], None]
ReasoningCallback = Callable[[str], None]


@dataclass(frozen=True)
class ToolCall:
    """A structured tool invocation requested by the model."""

    name: str
    args: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    """What a model said and/or did, in one turn.

    ``tool_call`` is the model's ACTION and never travels through the text
    channel; ``text`` is what it said. ``finish_reason`` lets callers apply
    structural guards (e.g. drop truncated tool calls on "length").
    Implementations may return a plain ``str`` as shorthand for a
    text-only response; ``normalize_response`` folds that in.
    """

    text: str = ""
    tool_call: ToolCall | None = None
    finish_reason: str | None = None
    usage: dict | None = None


def normalize_response(result: "ModelResponse | str | None") -> ModelResponse | None:
    """Accept str as a text-only ModelResponse (legacy/sugar), pass the rest."""
    if result is None or isinstance(result, ModelResponse):
        return result
    return ModelResponse(text=str(result))


@runtime_checkable
class Model(Protocol):
    """A text generation backend that turns messages into text or tool calls."""

    def generate(
        self,
        messages: list[dict],
        metadata: dict | None = None,
        tools: list[dict] | None = None,
        stream_callback: StreamCallback | None = None,
        reasoning_callback: ReasoningCallback | None = None,
    ) -> ModelResponse | str | None:
        """Return what the model said/did, or None on failure.

        Canonical return is :class:`ModelResponse` (``tool_call`` carries
        actions structurally); a plain ``str`` is accepted as shorthand for
        a text-only response.
        """
        ...


class FallbackModel:
    """Try a chain of models until one succeeds."""

    def __init__(self, models: list[Model]) -> None:
        self.models = models

    def generate(
        self,
        messages: list[dict],
        metadata: dict | None = None,
        tools: list[dict] | None = None,
        stream_callback: StreamCallback | None = None,
        reasoning_callback: ReasoningCallback | None = None,
    ) -> str | None:
        last_error = ""
        for model in self.models:
            try:
                result = model.generate(
                    messages,
                    metadata=metadata,
                    tools=tools,
                    stream_callback=stream_callback,
                    reasoning_callback=reasoning_callback,
                )
                if result is not None:
                    return result
            except Exception as exc:  # pragma: no cover - defensive
                last_error = str(exc)
        if metadata is not None and last_error:
            metadata["error"] = f"all fallback models failed: {last_error}"
        return None


class ScriptedModelError(Exception):
    """Scripted model exhausted or a scripted step is malformed."""


class ScriptedModel:
    """Deterministic replay model for tests and offline demos.

    Each ``generate()`` call consumes the next scripted step:

    * ``{"text": "hello"}`` — plain prose output
    * ``{"action": {"name": "echo", "args": {...}}}`` — a native tool call,
      serialized to the ``{"name": ..., "args": ...}`` JSON the brain expects
    * ``{"raise": ValueError("boom")}`` — raise, to drive fallback/retry paths

    Text steps are delivered through ``stream_callback`` in small chunks so
    streaming consumers are exercised. Action steps return a ModelResponse
    with a structural tool_call; text steps a text-only ModelResponse.
    Exhausting the script raises instead of returning None: a loop that asks
    for more steps than were scripted is a test bug, and a silent None would
    turn it into a confusing assertion against the fallback path.
    """

    supports_tools = True

    _CHUNK_CHARS = 8

    def __init__(self, steps: list[dict]):
        for step in steps:
            if sum(key in step for key in ("text", "action", "raise")) != 1:
                raise ScriptedModelError(
                    f"each scripted step needs exactly one of text/action/raise: {step!r}"
                )
        self.steps = [dict(step) for step in steps]
        self._cursor = 0
        self.calls: list[list[dict]] = []

    @property
    def remaining(self) -> int:
        return len(self.steps) - self._cursor

    def generate(
        self,
        messages: list[dict],
        metadata: dict | None = None,
        tools: list[dict] | None = None,
        stream_callback: StreamCallback | None = None,
        reasoning_callback: ReasoningCallback | None = None,
    ) -> ModelResponse:
        if self._cursor >= len(self.steps):
            raise ScriptedModelError(
                f"script exhausted after {len(self.steps)} steps; "
                "the loop ran further than the test scripted"
            )
        step = self.steps[self._cursor]
        self._cursor += 1
        self.calls.append(list(messages))
        if "raise" in step:
            raise step["raise"]
        start = time.perf_counter()
        if "action" in step:
            action = step["action"]
            response = ModelResponse(
                tool_call=ToolCall(name=action["name"], args=dict(action.get("args", {}))),
                finish_reason="tool_calls",
            )
            content = json.dumps({"name": action["name"], "args": action.get("args", {})})
        else:
            content = step.get("text", "")
            response = ModelResponse(text=content, finish_reason="stop")
        if metadata is not None:
            metadata["raw_output"] = content
            metadata["duration_ms"] = (time.perf_counter() - start) * 1000
            metadata["model_input_messages"] = list(messages)
            metadata["finish_reason"] = response.finish_reason
        if stream_callback and response.tool_call is None:
            for start_idx in range(0, len(content), self._CHUNK_CHARS):
                stream_callback(content[start_idx : start_idx + self._CHUNK_CHARS])
        return response


class RecordingModel:
    """Wrap any Model, appending one JSONL line per generate() call.

    Semantic model-I/O record for debugging, replay, and analysis: the
    exact messages and FULL tool schemas sent, the structured tool call
    or text that came back, finish reason, token usage, duration, and
    errors — plus correlation ids (session/call/request) so lines can be
    tied back to a brain session and, when one is active, an API request.
    Enable by setting SWAYBOT_ROLLOUT_DIR (LLMBrain wraps its outermost
    backend) or by wrapping explicitly. Loop and provider code are
    untouched; retries inside the inner model are not visible here (one
    line per generate(), not per HTTP attempt).

    No credentials are recorded: request bodies contain only messages and
    tool schemas, and base_url is reduced to scheme://host.
    """

    def __init__(self, inner: Model, directory: Path | str) -> None:
        self._inner = inner
        self._dir = Path(directory).expanduser()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._session_id = f"sess_{uuid4().hex[:12]}"
        self._call_index = 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self._path = self._dir / f"model-io-{stamp}-{id(self):x}.jsonl"

    @property
    def supports_tools(self) -> bool:  # passthrough for brain capability checks
        return bool(getattr(self._inner, "supports_tools", False))

    def generate(
        self,
        messages: list[dict],
        metadata: dict | None = None,
        tools: list[dict] | None = None,
        stream_callback: StreamCallback | None = None,
        reasoning_callback: ReasoningCallback | None = None,
    ) -> str | None:
        call_metadata: dict = {}
        start = time.perf_counter()
        error = ""
        result = None
        reasoning_parts: list[str] = []

        def _capture_reasoning(text: str) -> None:
            reasoning_parts.append(text)
            if reasoning_callback is not None:
                reasoning_callback(text)

        try:
            result = self._inner.generate(
                messages,
                metadata=call_metadata,
                tools=tools,
                stream_callback=stream_callback,
                reasoning_callback=_capture_reasoning,
            )
            if result is None:
                error = str(call_metadata.get("error", "model returned None"))
            return result  # ModelResponse 或 str 简写原样透传
        except Exception as exc:  # noqa: BLE001 —— 记录后原样上抛，不吞错
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._record(
                messages,
                tools,
                normalize_response(result),
                call_metadata,
                error,
                start,
                reasoning="".join(reasoning_parts) or None,
            )

    def _record(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        response: ModelResponse | None,
        call_metadata: dict,
        error: str,
        start: float,
        reasoning: str | None = None,
    ) -> None:
        self._call_index += 1
        try:
            from .request_context import current_context

            request_id = current_context().request_id or None
        except Exception:
            request_id = None
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "started_at": datetime.fromtimestamp(
                time.time() - (time.perf_counter() - start), timezone.utc
            ).isoformat(timespec="milliseconds"),
            "session_id": self._session_id,
            "call_index": self._call_index,
            "request_id": request_id,
            "model": getattr(self._inner, "model", None),
            "base_url_host": _host_of(getattr(self._inner, "base_url", None)),
            "duration_ms": (time.perf_counter() - start) * 1000,
            "message_count": len(messages),
            "messages": messages,
            "tools": [dict(t) for t in (tools or []) if isinstance(t, dict)],
            "text": response.text if response else None,
            "tool_call": (
                {"name": response.tool_call.name, "args": response.tool_call.args}
                if response and response.tool_call
                else None
            ),
            "finish_reason": response.finish_reason if response else None,
            "usage": (response.usage if response and response.usage else None)
            or call_metadata.get("token_usage"),
            "reasoning": reasoning,
            "error": error or None,
        }
        record = redact_record(record)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _host_of(base_url: str | None) -> str | None:
    """Reduce a base URL to scheme://host — query strings can carry keys."""
    if not base_url:
        return None
    parts = base_url.split("://", 1)
    if len(parts) != 2:
        return None
    host = parts[1].split("/", 1)[0]
    return f"{parts[0]}://{host}"


def _is_retryable(exc: Exception) -> bool:
    """Return True if the exception is worth retrying."""
    if APIStatusError is not None and isinstance(exc, APIStatusError):
        # Retry server errors and rate limits; not client errors.
        return exc.status_code >= 500 or exc.status_code == 429
    if APITimeoutError is not None and isinstance(exc, APITimeoutError):
        return True
    if APIConnectionError is not None and isinstance(exc, APIConnectionError):
        return True
    # Unknown/non-OpenAI exceptions (e.g. mock RuntimeError) are retried by default.
    return True


# Provider throttle body codes. bigmodel's account-level rate limit (measured
# 2026-12-23, experiments/ratelimit-probe-20261223/) answers HTTP 429 with body
# {"error": {"code": "1302", ...}} (the SDK unwraps the envelope onto exc.body);
# the body-code check survives gateways that surface the code on another status.
_THROTTLE_BODY_CODES = frozenset({"1302"})


def _body_error_code(exc: Exception) -> str | None:
    """Best-effort provider error code from a failed response body."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    for candidate in (body, body.get("error")):
        if isinstance(candidate, dict) and candidate.get("code") is not None:
            return str(candidate["code"])
    return None


def _is_rate_limited(exc: Exception) -> bool:
    """True for provider rate limits (HTTP 429 or a known throttle body code).
    Separate from _is_retryable so rate limits carry their own (longer)
    budget; 5xx/timeout/connection keep the historical one."""
    if APIStatusError is None or not isinstance(exc, APIStatusError):
        return False
    return getattr(exc, "status_code", None) == 429 or (
        _body_error_code(exc) in _THROTTLE_BODY_CODES
    )


class OpenAIModel:
    """OpenAI-compatible text generation backend."""

    supports_tools = True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        max_retries: int = 3,
        backoff: float = 1.0,
        timeout: float = 60.0,
        thinking: bool | None = None,
    ):
        if OpenAI is None:
            raise ImportError(
                "OpenAI model requires the 'openai' package. "
                "Install it with: pip install 'swaybot[llm]'"
            )

        self.api_key = api_key or os.environ.get("SWAYBOT_API_KEY")
        self.base_url = base_url or os.environ.get("SWAYBOT_API_BASE")
        self.model = model or os.environ.get("SWAYBOT_MODEL")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.backoff = backoff
        self.timeout = timeout
        # Rate-limit budget, independent of max_retries/backoff (those keep the
        # historical 5xx/timeout behavior): account throttles persist minutes and
        # the old ~7s budget nearly always exhausted into a silent None. Defaults
        # wait 2/4/8/16/30s = 60s total, each capped at 30s.
        self.rate_limit_retries = int(os.environ.get("SWAYBOT_RATE_LIMIT_RETRIES", "5"))
        self.rate_limit_backoff = float(os.environ.get("SWAYBOT_RATE_LIMIT_BACKOFF", "2"))
        self.rate_limit_max_wait = float(os.environ.get("SWAYBOT_RATE_LIMIT_MAX_WAIT", "30"))
        # Explicit reasoning-budget switch for providers that gate thinking
        # behind a request parameter (bigmodel GLM: `thinking.type`). None =
        # provider default; True/False force it. Without it GLM endpoints run
        # at near-zero reasoning tokens (~17), which silently benchmarks the
        # no-thought tier of the model.
        if thinking is None:
            env = os.environ.get("SWAYBOT_THINKING", "").strip().lower()
            thinking = env in ("1", "true", "yes", "enabled")
        self.thinking = bool(thinking)

        # Some OpenAI-compatible deployments do not support native function
        # calling.  Let users (or benchmark configs) force text-mode generation.
        if os.environ.get("SWAYBOT_FORCE_TEXT_MODE", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            self.supports_tools = False

        if not self.api_key:
            raise ValueError(
                "OpenAI model requires an API key. "
                "Set SWAYBOT_API_KEY or pass api_key."
            )
        if not self.base_url:
            raise ValueError(
                "OpenAI model requires a base URL. "
                "Set SWAYBOT_API_BASE or pass base_url."
            )
        if not self.model:
            raise ValueError(
                "OpenAI model requires a model name. "
                "Set SWAYBOT_MODEL or pass model."
            )

        self._client = OpenAI(
            api_key=cast(str, self.api_key),
            base_url=cast(str, self.base_url),
            timeout=self.timeout,
            http_client=self._build_http_client(),
        )

    def _build_http_client(self):
        """Build an httpx.Client tuned for OpenAI-compatible endpoints.

        Two adjustments matter for self-hosted OpenAI-compatible gateways:

        * ``trust_env=False`` — httpx otherwise honors ``HTTP_PROXY`` /
          ``HTTPS_PROXY`` / ``ALL_PROXY`` / ``NO_PROXY`` and any system proxy
          configuration.  Even when those vars are unset in the shell, macOS
          system proxy / PAC settings can leak in and cause intermittent
          ``SSL: UNEXPECTED_EOF_WHILE_READING`` errors against the gateway.
        * ``http2=False`` — some gateways negotiate HTTP/2 badly under the
          default h2 transport; pinning HTTP/1.1 avoids that failure mode.

        Retries are handled at the ``generate`` level, not the transport.
        """
        import httpx

        transport = httpx.HTTPTransport(retries=0, http2=False)
        return httpx.Client(http2=False, transport=transport, trust_env=False)

    def generate(
        self,
        messages: list[dict],
        metadata: dict | None = None,
        tools: list[dict] | None = None,
        stream_callback: StreamCallback | None = None,
        reasoning_callback: ReasoningCallback | None = None,
    ) -> ModelResponse | str | None:
        last_error = ""
        openai_tools = self._build_openai_tools(tools)
        # Independent retry budgets: rate limits get the long one; all other
        # errors keep the historical max_retries/backoff behavior exactly.
        rate_retries = 0
        general_retries = 0
        while True:
            start = time.perf_counter()
            try:
                kwargs = self._prepare_kwargs(messages, openai_tools, stream_callback)
                if stream_callback:
                    return self._stream_generate(
                        messages,
                        kwargs,
                        metadata,
                        start,
                        stream_callback,
                        reasoning_callback,
                    )
                response = self._client.chat.completions.create(**kwargs)
                return self._handle_completion_response(
                    messages, response, metadata, start, reasoning_callback
                )
            except Exception as exc:
                last_error = str(exc)
                if metadata is not None:
                    metadata["error"] = last_error
                from .logging import log_event

                # Some providers accept chat completions but reject native tool-calling.
                # Drop the tools parameter and retry immediately; the system prompt
                # still describes available tools as JSON schema.
                # REMOVAL CRITERION (PRINCIPLES.md): this fallback exists for
                # endpoints that reject the tools parameter (self-hosted vLLM
                # without --enable-auto-tool-choice, degraded quantized serving).
                # Models without native tool calls are effectively extinct in
                # 2026 — if this event stays unfired across an entire gateway
                # era, delete text mode with it.
                lowered = last_error.lower()
                if openai_tools and (
                    ("tool" in lowered and "not supported" in lowered)
                    or "tool choice requires" in lowered
                    or "enable-auto-tool-choice" in lowered
                    or "tool_call_parser" in lowered
                ):
                    log_event("model.text_mode_fallback", error=last_error[:200])
                    openai_tools = []
                    continue
                if _is_rate_limited(exc):
                    fields = {
                        "status_code": getattr(exc, "status_code", None),
                        "error_code": _body_error_code(exc),
                        "error": last_error[:200],
                    }
                    if rate_retries < self.rate_limit_retries:
                        wait = min(
                            self.rate_limit_backoff * (2 ** rate_retries),
                            self.rate_limit_max_wait,
                        )
                        rate_retries += 1
                        log_event(
                            "model.rate_limited",
                            attempt=rate_retries,
                            wait_seconds=wait,
                            **fields,
                        )
                        time.sleep(wait)
                        continue
                    log_event(
                        "model.rate_limit_exhausted", attempts=rate_retries, **fields
                    )
                    break
                if not _is_retryable(exc):
                    break
                if general_retries < self.max_retries:
                    time.sleep(self.backoff * (2 ** general_retries))
                    general_retries += 1
                    continue
                break
        return None

    def _prepare_kwargs(
        self,
        messages: list[dict],
        openai_tools: list[dict],
        stream_callback,
    ) -> dict:
        kwargs = {
            "model": cast(str, self.model),
            "messages": messages,  # type: ignore
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if openai_tools:
            kwargs["tools"] = openai_tools
            kwargs["tool_choice"] = "auto"
        if self.thinking:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        if stream_callback:
            kwargs["stream"] = True
        return kwargs

    def _handle_completion_response(
        self,
        messages: list[dict],
        response,
        metadata: dict | None,
        start: float,
        reasoning_callback,
    ) -> ModelResponse:
        choice = response.choices[0]
        message = choice.message
        content = message.content or ""
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning and reasoning_callback:
            reasoning_callback(reasoning)
        finish_reason = getattr(choice, "finish_reason", None)
        tool_calls = getattr(message, "tool_calls", None)
        # A length truncation may leave tool_calls with an arguments string that
        # was cut mid-JSON; executing it would run a half-formed call. When the
        # stop reason is 'length', prefer the (complete) visible content and
        # drop the tool call — structurally, not by re-parsing text.
        if (
            finish_reason == "length"
            and isinstance(tool_calls, list)
            and tool_calls
            and content.strip()
        ):
            tool_calls = None
        tool_call = None
        if isinstance(tool_calls, list) and tool_calls:
            call = self._parse_tool_call(tool_calls[0])
            if call is not None:
                tool_call = call
        self._record_completion_metadata(metadata, messages, content, start, response)
        if metadata is not None:
            metadata["finish_reason"] = finish_reason
            if tool_call is not None:
                metadata["tool_call"] = {"name": tool_call.name, "args": tool_call.args}
        return ModelResponse(
            text=content,
            tool_call=tool_call,
            finish_reason=finish_reason,
        )

    def _stream_generate(
        self,
        messages: list[dict],
        kwargs: dict,
        metadata: dict | None,
        start: float,
        stream_callback: StreamCallback | None,
        reasoning_callback: ReasoningCallback | None,
    ) -> ModelResponse:
        """Stream a completion, invoking callbacks and recording metadata."""
        content_parts: list[str] = []
        response = self._client.chat.completions.create(**kwargs)
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning and reasoning_callback:
                reasoning_callback(reasoning)
            token = getattr(delta, "content", None) or ""
            if token:
                content_parts.append(token)
                if stream_callback:
                    stream_callback(token)
        content = "".join(content_parts)
        self._record_base_metadata(metadata, messages, content, start)
        if metadata is not None:
            metadata["finish_reason"] = "stop"
        return ModelResponse(text=content, finish_reason="stop")

    def _record_completion_metadata(
        self,
        metadata: dict | None,
        messages: list[dict],
        content: str,
        start: float,
        response,
    ) -> None:
        self._record_base_metadata(metadata, messages, content, start)
        if metadata is None:
            return
        usage = response.usage
        if usage:
            metadata["token_usage"] = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }

    def _record_base_metadata(
        self,
        metadata: dict | None,
        messages: list[dict],
        content: str,
        start: float,
    ) -> None:
        if metadata is None:
            return
        metadata["model_input_messages"] = list(messages)
        metadata["raw_output"] = content
        metadata["duration_ms"] = (time.perf_counter() - start) * 1000

    @staticmethod
    def _build_openai_tools(tools: list[dict] | None) -> list[dict]:
        if not tools:
            return []
        openai_tools = []
        for tool in tools:
            parameters = tool.get("parameters", {})
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": parameters,
                    },
                }
            )
        return openai_tools

    @staticmethod
    def _parse_tool_call(tool_call) -> ToolCall | None:
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
        return ToolCall(name=tool_call.function.name, args=arguments)
