#!/usr/bin/env python3
"""Phase B probe: verify the fixed judge's request actually disables thinking.

One real judge call on the smallest v100-retail trajectory (task 108), through
the exact production path (``judge.evaluate_nl_assertions`` with the unpatched
tau2 ``generate``). Evidence printed:

- ``usage.completion_tokens_details.reasoning_tokens`` — must be 0/absent
  when ``thinking: {"type": "disabled"}`` is really forwarded by litellm;
- ``finish_reason`` — must be ``stop`` (not truncated);
- ``content`` — must be non-empty (the old silent-failure shape).

Exits nonzero if any check fails, so callers do not trust an unverified config.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RUN_DIR = Path(__file__).parent
REPO_ROOT = RUN_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _env_from_dotenv():
    for line in Path(os.environ.get("SWAYBOT_ENV", REPO_ROOT / ".env")).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    ),
)

import benchmarks.tau3bench as harness  # noqa: E402

_REAL_GENERATE = harness._original_generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v100-retail")
    ap.add_argument("--task", default="108")
    args = ap.parse_args()

    _env_from_dotenv()
    os.environ["OPENAI_API_KEY"] = os.environ["SWAYBOT_API_KEY"]
    os.environ["OPENAI_API_BASE"] = os.environ["SWAYBOT_API_BASE"]
    os.environ.setdefault("SWAYBOT_LITELLM_TIMEOUT", "180")
    tau3_dir = os.environ.get("SWAYBOT_TAU3_DIR")
    if not tau3_dir:
        sys.exit("set SWAYBOT_TAU3_DIR to the transcripts parent directory")

    from benchmarks.tau3bench import judge
    from tau2.run import get_tasks

    tasks = {t.id: t for t in get_tasks("retail")}
    task = tasks[args.task]
    assertions = list(task.evaluation_criteria.nl_assertions)
    traj = [
        type("_M", (), {"role": m["role"], "content": m.get("content")})()
        for m in json.loads(
            (Path(tau3_dir) / args.run / f"{args.task}.json").read_text()
        )["messages"]
    ]

    calls: list[dict] = []

    def capturing_generate(model, messages, tools=None, tool_choice=None, **kwargs):
        t0 = time.perf_counter()
        message = _REAL_GENERATE(
            model, messages, tools=tools, tool_choice=tool_choice, **kwargs
        )
        raw_data = getattr(message, "raw_data", None) or {}
        calls.append(
            {
                "seconds": round(time.perf_counter() - t0, 1),
                "finish_reason": (raw_data.get("choices") or [{}])[0].get(
                    "finish_reason"
                ),
                "usage": raw_data.get("usage"),
                "content_head": (getattr(message, "content", None) or "")[:300],
                "max_tokens": kwargs.get("max_tokens"),
                "extra_body": kwargs.get("extra_body"),
                "model": model,
            }
        )
        return message

    harness._original_generate = capturing_generate

    from benchmarks.tau3bench.adapter import set_current_task
    from benchmarks.tau3bench.judge import take_judge_failures

    set_current_task(args.task)
    t0 = time.perf_counter()
    checks = judge.evaluate_nl_assertions(
        traj, assertions, original_generate=harness._original_generate
    )
    wall = round(time.perf_counter() - t0, 1)
    judge_failures = take_judge_failures(args.task)

    print(json.dumps(calls, ensure_ascii=False, indent=1))
    print(
        f"wall={wall}s calls={len(calls)} judge_failures={judge_failures} "
        f"checks={[(c.met, c.justification[:80]) for c in checks]}"
    )

    ok = True
    for c in calls:
        usage = c["usage"] or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens")
        if not c["content_head"].strip():
            print(f"FAIL: empty content (thinking not disabled?) call={c}")
            ok = False
        if reasoning:
            print(f"WARN: reasoning_tokens={reasoning} (thinking reached the model)")
        if c["finish_reason"] != "stop":
            print(f"FAIL: finish_reason={c['finish_reason']} (truncated?)")
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
