"""Probe bigmodel coding-plan endpoint rate-limit (error code 1302).

Answers, with a handful of minimal real calls (max_tokens=32, temperature=0,
thinking disabled), the open questions the retry redesign depends on:

1. What HTTP status code does a 1302 "您的账户已达到速率限制" body ride on?
2. What exception does the openai SDK raise for it (class name, status_code,
   .body structure)?
3. What do successful responses look like in the same window (is the limit
   intermittent)?

Usage: python probe.py [n_raw_http] [n_sdk] [--sdk-only]
Every call is recorded as one JSONL line in probe_results.jsonl next to this
script. No credentials are written anywhere: the key is read from the
worktree .env and only placed in the Authorization header.

History: run 1 (2026-12-23) passed ``thinking`` as a top-level create() kwarg,
so its five ``sdk_exc`` rows are TypeError from the probe script itself, NOT
provider behavior (see README.md). Run 2 re-measured the SDK phase with
``extra_body={"thinking": ...}`` — that is the only valid SDK evidence.
"""

import json
import sys
import time
from pathlib import Path

import httpx

WT = Path(__file__).resolve().parents[2]
OUT_PATH = Path(__file__).resolve().parent / "probe_results.jsonl"
RUN = "run2"


def load_env(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


ENV = load_env(WT / ".env")
API_KEY = ENV["SWAYBOT_API_KEY"]
API_BASE = ENV["SWAYBOT_API_BASE"].rstrip("/")
MODEL = ENV.get("SWAYBOT_MODEL", "glm-5.3-flash")

BODY = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 32,
    "temperature": 0,
    # The OpenAI SDK has no native ``thinking`` parameter: provider-specific
    # fields ride in extra_body. Passing it top-level raises TypeError.
    "extra_body": {"thinking": {"type": "disabled"}},
}


def record(kind: str, data: dict) -> None:
    rec = {"kind": kind, "run": RUN, "ts": time.strftime("%H:%M:%S"), **data}
    with OUT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False))


def probe_raw_http(n: int) -> None:
    """Phase 1: bare httpx POST — exact HTTP status code and raw body."""
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    transport = httpx.HTTPTransport(retries=0, http2=False)
    with httpx.Client(transport=transport, trust_env=False, timeout=30.0) as client:
        for i in range(n):
            t0 = time.perf_counter()
            try:
                resp = client.post(f"{API_BASE}/chat/completions", json=BODY, headers=headers)
                try:
                    parsed = resp.json()
                except Exception:
                    parsed = None
                error_code = None
                if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                    error_code = parsed["error"].get("code")
                record(
                    "raw_http",
                    {
                        "i": i,
                        "http_status": resp.status_code,
                        "error_code": error_code,
                        "body_head": resp.text[:300],
                        "latency_s": round(time.perf_counter() - t0, 2),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                record(
                    "raw_http_error",
                    {"i": i, "exc_type": type(exc).__name__, "message": str(exc)[:200]},
                )
            time.sleep(5)


def probe_sdk(n: int) -> None:
    """Phase 2: openai SDK with max_retries=0 — what exception surfaces."""
    from openai import OpenAI

    sdk = OpenAI(api_key=API_KEY, base_url=API_BASE, timeout=30.0, max_retries=0)
    for i in range(n):
        t0 = time.perf_counter()
        try:
            resp = sdk.chat.completions.create(**BODY)
            choice = resp.choices[0] if resp.choices else None
            record(
                "sdk_ok",
                {
                    "i": i,
                    "content": getattr(choice.message, "content", None) if choice else None,
                    "finish_reason": getattr(choice, "finish_reason", None) if choice else None,
                    "latency_s": round(time.perf_counter() - t0, 2),
                },
            )
        except Exception as exc:  # noqa: BLE001
            rec = {
                "i": i,
                "exc_type": type(exc).__name__,
                "exc_module": type(exc).__module__,
                "status_code": getattr(exc, "status_code", None),
                "body": getattr(exc, "body", None),
                "message": str(exc)[:300],
                "latency_s": round(time.perf_counter() - t0, 2),
            }
            response = getattr(exc, "response", None)
            if response is not None:
                rec["http_status"] = getattr(response, "status_code", None)
                rec["rate_headers"] = {
                    k: v
                    for k, v in response.headers.items()
                    if "rate" in k.lower() or "retry" in k.lower()
                }
            record("sdk_exc", rec)
        time.sleep(5)


if __name__ == "__main__":
    sdk_only = "--sdk-only" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_raw = int(args[0]) if args else 4
    n_sdk = int(args[1]) if len(args) > 1 else 4
    print(f"probe: {n_raw} raw http + {n_sdk} sdk calls, model={MODEL} ({RUN})")
    if not sdk_only:
        probe_raw_http(n_raw)
    probe_sdk(n_sdk)
    print(f"results: {OUT_PATH}")
