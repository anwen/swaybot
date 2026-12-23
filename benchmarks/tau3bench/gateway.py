"""Gateway-call plumbing shared by the tau3 harness.

Everything here is about talking to the single remote gateway reliably:

- ``remap_model``: tau2 hard-codes OpenAI/Anthropic model names for its
  internal calls; the gateway only serves ``SWAYBOT_MODEL``.
- ``call_with_retries``: one logical gateway call with the harness's
  transient-error / rate-limit retry loop (litellm's own retries are off;
  a hung socket is bounded by a hard per-request timeout).

Judge calls (``call_name`` containing ``nl_assertion``) have their own
robust path in :mod:`benchmarks.tau3bench.judge`; agent and user-simulator
calls go through :func:`call_with_retries` unchanged.
"""

from __future__ import annotations

import datetime as _dt
import os
import time
from typing import Any


def remap_model(model: str) -> str:
    """Rewrite any model name to the single gateway-served model.

    tau2's internal evaluators (NL assertions, env interface) and reviewers
    hard-code ``gpt-4.1-*`` / ``claude-*`` defaults.  Our gateway only serves
    ``SWAYBOT_MODEL``, so unrelated names 503.  We keep the litellm
    ``openai/`` prefix (the form the user simulator uses successfully).
    """
    target = os.environ.get("SWAYBOT_MODEL") or "glm-5.1-fp8"
    litellm_target = target if "/" in target else f"openai/{target}"
    # If the caller already asked for our model (bare or prefixed), keep it.
    if model in (target, litellm_target, target.split("/")[-1]):
        return litellm_target
    return litellm_target


def is_transient(error_text: str) -> bool:
    """Return True if the error looks like a flaky connection/timeout/5xx."""
    lowered = error_text.lower()
    markers = (
        "connection error",
        "connection reset",
        "connection aborted",
        "remote disconnected",
        "ssl: unexpected_eof",
        "unexpected_eof_while_reading",
        "upstream error",
        "do request failed",
        "503",
        "502",
        "504",
        "timeout",
        "timed out",
        "read timeout",
        "api connection error",
        "serviceunavailableerror",
        "internalservererror",
    )
    return any(m in lowered for m in markers)


def is_rate_limited(error_text: str) -> bool:
    """Return True if the error is a 429 / request-rate-cap hit."""
    lowered = error_text.lower()
    return (
        "rate limit" in lowered
        or "ratelimit" in lowered
        or "429" in lowered
        or "请求数限制" in error_text
        or "rate_limit" in lowered
    )


def sleep_for_rate_limit() -> None:
    """Sleep long enough for the gateway's per-minute request cap to reset.

    The gateway caps at 100 req/min. When we hit it mid-run the safest action
    is to wait out the rest of the current minute window before retrying.
    """
    wait = 62.0 - (_dt.datetime.now().second % 60)
    wait = max(wait, 5.0)
    time.sleep(wait)


def is_tool_call_rejection(error_text: str) -> bool:
    lowered = error_text.lower()
    markers = (
        "tool choice requires",
        "enable-auto-tool-choice",
        "tool_call_parser",
        "does not support tool",
        "tool choice",
        "tools are not supported",
    )
    return any(marker in lowered for marker in markers)


def call_with_retries(
    original_generate: Any,
    model: str,
    messages: Any,
    tools: Any = None,
    tool_choice: str | None = None,
    **kwargs: Any,
) -> tuple[Any, Exception | None]:
    """One logical gateway call with transient/rate-limit retries.

    Returns ``(message, None)`` on success. On a final failure returns
    ``(None, exception)`` — the caller decides what that means (plain calls
    re-raise; the judge path records a failure instead). The only exception
    that escapes directly is a tool-rejection fallback whose no-tools retry
    itself fails (pre-existing behavior: the original loop raised it).
    """
    # The remote gateway is slow (60-300s per request is common) and
    # occasionally drops connections mid-stream. litellm's defaults — 3
    # retries, and a long request timeout that lets a hung socket block for
    # minutes — stall whole runs, so we pin a hard per-request timeout and
    # handle retries ourselves.
    request_timeout = float(os.environ.get("SWAYBOT_LITELLM_TIMEOUT", "180"))
    max_outer_retries = int(os.environ.get("SWAYBOT_LITELLM_OUTER_RETRIES", "5"))
    # litellm reads ``timeout`` from kwargs; tau2 forwards unknown kwargs.
    kwargs.setdefault("timeout", request_timeout)
    kwargs.setdefault("num_retries", 0)  # we handle retries ourselves

    last_exc: Exception | None = None
    for attempt in range(max_outer_retries + 1):
        try:
            message = original_generate(
                model,
                messages,
                tools=tools,
                tool_choice=tool_choice,
                **kwargs,
            )
            return message, None
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            error_text = str(exc)
            if is_tool_call_rejection(error_text):
                # Retry the same call without tools instead of crashing the
                # evaluation (vLLM endpoints without a tool-call parser).
                message = original_generate(
                    model,
                    messages,
                    tools=None,
                    tool_choice=None,
                    **kwargs,
                )
                return message, None
            if is_rate_limited(error_text) and attempt < max_outer_retries:
                # Account-level per-minute cap: wait out the window so the
                # request succeeds on retry instead of being recorded as a 0.
                sleep_for_rate_limit()
                continue
            if is_transient(error_text) and attempt < max_outer_retries:
                time.sleep(3.0 * (attempt + 1))
                continue
            return None, exc
    return None, last_exc
