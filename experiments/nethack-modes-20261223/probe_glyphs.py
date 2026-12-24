#!/usr/bin/env python3
"""Do the task configs target glyphs the environment actually renders? (no LLM)

WoD-Easy-Restricted targeted 'M' while the minotaur renders as 'H', and
calc lost every episode on that family without anyone noticing (see
probe_wod.py). This probe checks every entry of run_modes.TASK_CONFIGS the
same way: a stand-in brain answers 'go' on every step, the navigator
explores for up to 40 steps, and the script reports whether the configured
target was ever found and which non-terrain glyphs appeared at all.

"found" means the navigator returned found/on_target at least once, i.e.
the configured glyph is one the environment draws. "NO" is not by itself
an error: the target may simply lie out of reach for the navigator in
this seed (Corridor-R2, ClosedDoor, River, Quest-Easy) or never render in
this build (Sink).

Run:  $PY experiments/nethack-modes-20261223/probe_glyphs.py > probe_glyphs.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "nethack-20261028"))

import run_modes  # noqa: E402

SEED, MAX_STEPS = 2400, 40


class AlwaysGo:
    run_id = "probe-glyphs"

    def think(self, perception, tools, metadata=None):
        return {"name": "final_answer", "args": {"answer": "go"}}


_SEEN: dict = {}


class LoggingNavigator(run_modes.Navigator):
    def update(self, chars, x, y, symbols):
        info = super().update(chars, x, y, symbols)
        rows = ["".join(chr(c) for c in row) for row in chars]
        _SEEN["glyphs"] |= set("".join(rows))
        _SEEN["steps"] += 1
        _SEEN["found"] += info.reason in ("found", "on_target")
        return info


def main() -> None:
    run_modes.Navigator = LoggingNavigator
    print(f"{'task':<34} {'targets':<16} {'found/steps':<12} glyphs seen")
    for task, cfg in run_modes.TASK_CONFIGS.items():
        targets = cfg.get("symbols") or str(
            [p.get("symbols") for p in cfg.get("phases", [])])
        _SEEN.clear()
        _SEEN.update(glyphs=set(), steps=0, found=0)
        run_modes.run_episode(task, "calc", AlwaysGo(), max_steps=MAX_STEPS,
                              seed=SEED, llm_max_tokens=None)
        glyphs = sorted(c for c in _SEEN["glyphs"]
                        if c.isalpha() or c in "()[]_/%\"?")
        print(f"{task:<34} {targets:<16} "
              f"{str(_SEEN['found']) + '/' + str(_SEEN['steps']):<12} {glyphs}")


if __name__ == "__main__":
    main()
