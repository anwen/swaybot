#!/usr/bin/env python3
"""Per-episode conversation statistics for run_dev transcripts (offline).

Transcripts are not committed, so claims that rest on them — "no episode was
cut off by the step cap", "no model call fell back after exhausting its
retries" — are written here as one small committed row per episode:

  messages            total messages in the tau2 conversation
  assistant_turns     agent messages
  last_role           role of the final message; "tool" means the episode was
                      cut off mid-turn (tau2's max_steps counts messages)
  fallback_messages   agent messages that start with the old brain's
                      "LLM call failed after retries" text (the pre-fix
                      silent degradation; the current stack marks the
                      episode invalid instead)

Usage:  python episode_stats.py --transcripts DIR --out FILE --labels L [L ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FALLBACK_PREFIX = "LLM call failed after retries"


def episode_row(path: Path, label: str) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    msgs = d.get("messages", [])
    assistant = [m for m in msgs if m.get("role") == "assistant"]
    return {
        "label": label,
        "task": d["task"],
        "reward": d.get("reward"),
        "messages": len(msgs),
        "assistant_turns": len(assistant),
        "last_role": msgs[-1].get("role") if msgs else None,
        "fallback_messages": sum(
            1 for m in assistant if (m.get("content") or "").startswith(FALLBACK_PREFIX)
        ),
        "invalid": bool(d.get("invalid")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--labels", nargs="+", required=True)
    args = ap.parse_args()
    rows = []
    for label in args.labels:
        for f in sorted((args.transcripts / label).glob("*.json")):
            rows.append(episode_row(f, label))
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    for label in args.labels:
        mine = [r for r in rows if r["label"] == label]
        passed = sum(1 for r in mine if r["reward"] == 1.0)
        cut = [r["task"] for r in mine if r["last_role"] == "tool"]
        fb = sum(r["fallback_messages"] for r in mine)
        print(f"{label}: {len(mine)} episodes, {passed} pass; cut off by the step cap "
              f"{len(cut)} {cut}; fallback messages {fb}; max messages "
              f"{max((r['messages'] for r in mine), default=0)}")


if __name__ == "__main__":
    main()
