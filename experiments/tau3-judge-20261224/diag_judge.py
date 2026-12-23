#!/usr/bin/env python3
"""Phase A diagnosis: replay the tau3 NL-assertion judge call on recorded
trajectories and capture the RAW gateway reply before the harness coerces it.

Production chain under test (harness patches active, exactly as in a run):

    tau2 NLAssertionsEvaluator.evaluate_nl_assertions   (original, via
        benchmarks.tau3bench._orig_eval)
      -> tau2.utils.llm_utils.generate                   (patched wrapper)
        -> benchmarks.tau3bench._tool_fallback_generate
          -> benchmarks.tau3bench._original_generate      <- REDIRECTED HERE
            -> real tau2 generate (litellm completion)

We swap ``benchmarks.tau3bench._original_generate`` for a capture shim that
records the raw reply (content / finish_reason / usage / raw_data) and then
transparently calls the real generate.  After each call we classify the RAW
content by replaying tau2's own parse step:

    ok | empty_content | invalid_json | invalid_json_salvageable
    | wrong_shape:<detail> | generate_error:<detail>

Usage:
  SWAYBOT_TAU3_DIR=/path/to/transcripts/parent \
      python diag_judge.py --run v100-retail --attempts 2

Reads (never writes): $SWAYBOT_TAU3_DIR/<run>/<task>.json transcripts.
Writes: diag-judge.jsonl (one line per model call) in this directory.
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


# tau2 resolves its data directory at import time - set before any tau2 import.
os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.expanduser(
        "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
    ),
)

# Harness patches first, exactly as in production runs.
import benchmarks.tau3bench as harness  # noqa: E402

_REAL_GENERATE = harness._original_generate


class _CaptureGenerate:
    """Sit where ``_original_generate`` sat; snapshot the raw reply."""

    def __init__(self):
        self.calls = 0
        self.last: dict = {}

    def __call__(self, model, messages, tools=None, tool_choice=None, **kwargs):
        self.calls += 1
        t0 = time.perf_counter()
        try:
            message = _REAL_GENERATE(
                model, messages, tools=tools, tool_choice=tool_choice, **kwargs
            )
        except Exception as exc:  # noqa: BLE001
            self.last = {
                "raised": f"{type(exc).__name__}: {exc}"[:400],
                "seconds": round(time.perf_counter() - t0, 1),
            }
            raise
        raw = getattr(message, "content", None)
        raw_data = getattr(message, "raw_data", None) or {}
        finish = None
        choices = raw_data.get("choices") if isinstance(raw_data, dict) else None
        if choices:
            finish = choices[0].get("finish_reason")
        usage = raw_data.get("usage") if isinstance(raw_data, dict) else None
        self.last = {
            "raw_content": raw,
            "finish_reason": finish,
            "usage": usage,
            "usage_flat": getattr(message, "usage", None),
            "seconds": round(time.perf_counter() - t0, 1),
            "raised": None,
        }
        # post-harness view is read later via .message_ref
        self.message_ref = message
        return message


def _classify_raw(raw: object, assertions: list[str]) -> tuple[str, str]:
    """Replay tau2's parse step (json.loads + fixed keys) on the RAW content."""
    import dataclasses

    @dataclasses.dataclass
    class _Chk:
        nl_assertion: str
        met: bool
        justification: str

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "empty_content", "content is None or whitespace"
    if not isinstance(raw, str):
        return "wrong_shape:content-not-str", type(raw).__name__
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        # Informational: would the harness's brace-salvage have helped?
        first, last = raw.find("{"), raw.rfind("}")
        salvage = ""
        if first != -1 and last > first:
            try:
                json.loads(raw[first : last + 1])
                salvage = " (brace-salvage would parse)"
            except json.JSONDecodeError:
                salvage = " (brace-salvage also fails)"
        return "invalid_json", f"{exc.msg} at pos {exc.pos}{salvage}"
    if not isinstance(data, dict):
        return "wrong_shape:top-level", f"json is {type(data).__name__}"
    results = data.get("results")
    if results is None:
        return "wrong_shape:no-results-key", "no 'results' key"
    if not isinstance(results, list):
        return "wrong_shape:results-not-list", type(results).__name__
    if not results:
        return "wrong_shape:results-empty", "results == [] (would vacuously pass)"
    need = ("expectedOutcome", "metExpectation", "reasoning")
    for i, item in enumerate(results):
        if not isinstance(item, dict):
            return f"wrong_shape:result[{i}]", type(item).__name__
        missing = [k for k in need if k not in item]
        if missing:
            return f"wrong_shape:result[{i}]", f"missing {missing}"
    # Completeness vs the actual task assertions.
    if len(results) != len(assertions):
        return (
            "wrong_shape:count",
            f"{len(results)} results for {len(assertions)} assertions",
        )
    norm = lambda s: " ".join(str(s).split())  # noqa: E731
    got = sorted(norm(r["expectedOutcome"]) for r in results)
    want = sorted(norm(a) for a in assertions)
    if got != want:
        return "wrong_shape:outcome-mismatch", "expectedOutcome texts differ"
    return "ok", f"{len(results)} well-formed result(s)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v100-retail")
    ap.add_argument("--domain", default="retail")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--max-calls", type=int, default=40)
    args = ap.parse_args()

    _env_from_dotenv()
    os.environ["OPENAI_API_KEY"] = os.environ["SWAYBOT_API_KEY"]
    os.environ["OPENAI_API_BASE"] = os.environ["SWAYBOT_API_BASE"]
    os.environ.setdefault("SWAYBOT_LITELLM_TIMEOUT", "180")

    tau3_dir = os.environ.get("SWAYBOT_TAU3_DIR")
    if not tau3_dir:
        sys.exit("set SWAYBOT_TAU3_DIR to the directory holding <run>/<task>.json transcripts")
    tdir = Path(tau3_dir) / args.run
    if not tdir.is_dir():
        sys.exit(f"missing transcript dir: {tdir}")

    from tau2.run import get_tasks

    tasks = {t.id: t for t in get_tasks(args.domain)}
    assertion_tasks = {}
    for tid, t in sorted(tasks.items(), key=lambda kv: int(kv[0])):
        nl = getattr(t.evaluation_criteria, "nl_assertions", None) or []
        if nl and (tdir / f"{tid}.json").exists():
            assertion_tasks[tid] = nl
    print(f"{args.run}: {len(assertion_tasks)} assertion-bearing transcripts found")

    capture = _CaptureGenerate()
    harness._original_generate = capture  # redirect the production wrapper

    out_path = RUN_DIR / "diag-judge.jsonl"
    rows: list[dict] = []
    budget = args.max_calls
    for tid, assertions in assertion_tasks.items():
        traj = [
            type("_M", (), {"role": m["role"], "content": m.get("content")})()
            for m in json.loads((tdir / f"{tid}.json").read_text())["messages"]
        ]
        for attempt in range(1, args.attempts + 1):
            if capture.calls >= budget:
                print(f"call budget {budget} reached, stopping")
                break
            capture.last = {}
            capture.message_ref = None
            tau2_outcome = "generate_error"
            met_flags: list = []
            t0 = time.perf_counter()
            try:
                checks = harness._orig_eval(traj, assertions)
                tau2_outcome = "ok"
                met_flags = [bool(c.met) for c in checks]
            except Exception as exc:  # noqa: BLE001
                tau2_outcome = f"raised {type(exc).__name__}"
            wall = round(time.perf_counter() - t0, 1)
            info = capture.last
            classification, detail = ("no-call", "wrapper produced no model call")
            if info.get("raised"):
                classification, detail = (
                    "generate_error",
                    info["raised"],
                )
            elif capture.calls:
                classification, detail = _classify_raw(info.get("raw_content"), assertions)
            row = {
                "task": tid,
                "attempt": attempt,
                "classification": classification,
                "detail": detail[:300],
                "tau2_parse": tau2_outcome,
                "tau2_met_flags": met_flags,
                "finish_reason": info.get("finish_reason"),
                "usage": info.get("usage"),
                "seconds": info.get("seconds"),
                "n_assertions": len(assertions),
                "raw_content": (info.get("raw_content") or "")[:4000],
                "effective_content": (
                    (getattr(capture.message_ref, "content", None) or "")[:800]
                ),
                "wall": wall,
            }
            rows.append(row)
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"  task {tid} attempt {attempt}: {classification} "
                f"[{detail[:80]}] finish={row['finish_reason']} "
                f"usage={row['usage']} tau2={tau2_outcome} met={met_flags}",
                flush=True,
            )

    # ---- summary ---------------------------------------------------------
    from collections import Counter

    per_class = Counter(r["classification"] for r in rows)
    print(f"\n== {args.run}: {capture.calls} model calls, {len(rows)} records ==")
    for cls, n in per_class.most_common():
        print(f"  {cls:28s} {n}/{len(rows)}")
    tasks_bad = sorted({r["task"] for r in rows if r["classification"] != "ok"})
    print(f"  tasks with at least one non-ok reply: {tasks_bad}")


if __name__ == "__main__":
    main()
