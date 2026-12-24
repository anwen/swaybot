#!/usr/bin/env python3
"""Why the calc mode never fires on WoD-Easy-Restricted (no LLM).

The minotaur renders as 'H' in this environment; the task config in
run_modes.py targeted 'M'. So the navigator never found it, the harness
line said "no minotaur in sight" while 'H' sat eight tiles down the same
row, and the calc-mode rules -- which key the zap on "when you see the
minotaur in the harness line" -- kept the model answering 'go'.

Part 1 replays the LLM calc episodes offline with a stand-in brain that
answers 'go' on every step ('go' and an empty answer both fall back to the
navigator's move). MiniHack layouts and the engine RNG are pinned by the
construction seed, so the replay matches the LLM episode; it logs, per
step, whether 'H' was in the observation, the navigator's reason and the
line the model was shown.

Part 2 feeds the recorded answers of the perception episodes back through
the same environment and logs where 'H' was on the map before each answer.

Part 3 runs calc mode with the corrected glyph and prints the harness line
the model would be shown at step 0.

Run:  $PY experiments/nethack-modes-20261223/probe_wod.py > probe_wod.txt
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "nethack-20261028"))

import run_modes  # noqa: E402
from benchmarks.nethack.navigation import find_targets  # noqa: E402

TASK = "MiniHack-WoD-Easy-Restricted-v0"
# the minotaur's glyph as the environment renders it (NetHack's humanoid
# class), and the glyph TASK_CONFIGS targeted while the recorded episodes
# ran -- the bug that made calc lose every WoD episode (REPORT.md)
MONSTER = "H"
RECORDED_GLYPH = "M"
SEEDS = [2400, 2401, 2700, 2701, 2702, 2703]
# what the LLM calc episodes did on these seeds (results-modes.jsonl and
# control4096-rep/results-modes.jsonl): steps until the episode ended
LLM_CALC_STEPS = {2400: 6, 2401: 50, 2700: 6, 2701: 50, 2702: 7, 2703: 6}
STEP_FILES = [("same-seed control", HERE / "control4096" / "steps-modes.jsonl",
               [2400, 2401]),
              ("seed replication", HERE / "control4096-rep" / "steps-modes.jsonl",
               [2700, 2701, 2702, 2703])]


class AlwaysGo:
    """Answers 'go' every step and keeps the prompt it was shown."""

    run_id = "probe-wod"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def think(self, perception, tools, metadata=None):
        self.prompts.append(perception["messages"][0]["content"])
        return {"name": "final_answer", "args": {"answer": "go"}}


class Replay:
    """Feeds a recorded answer sequence back, one per step."""

    run_id = "probe-wod-replay"

    def __init__(self, raws: list[str]) -> None:
        self.raws = list(raws)
        self.i = 0
        self.prompts: list[str] = []

    def think(self, perception, tools, metadata=None):
        self.prompts.append(perception["messages"][0]["content"])
        answer = self.raws[self.i] if self.i < len(self.raws) else ""
        self.i += 1
        return {"name": "final_answer", "args": {"answer": answer}}


_LOG: list[dict] = []

PlainNavigator = run_modes.Navigator


class LoggingNavigator(PlainNavigator):
    """Navigator that records what it saw at each update()."""

    def update(self, chars, x, y, symbols):
        info = super().update(chars, x, y, symbols)
        monsters = find_targets(chars, MONSTER)
        _LOG.append({
            "reason": info.reason,
            "monsters": monsters,
            "dist": [max(abs(mx - x), abs(my - y)) for mx, my in monsters],
        })
        return info


def nav_line(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.startswith("NAVIGATION:"):
            return line[len("NAVIGATION:"):].strip()
    return "?"


def monsters_in_map(prompt: str) -> list[int]:
    """Chebyshev distances from '@' to every monster on the map the
    perception prompt shows."""
    lines = prompt.split("Current map:\n", 1)[1].split("\nLast message:", 1)[0]
    me = None
    monsters = []
    for y, line in enumerate(lines.splitlines()):
        for x, ch in enumerate(line):
            if ch == "@":
                me = (x, y)
            elif ch == MONSTER:
                monsters.append((x, y))
    if me is None:
        return []
    return [max(abs(mx - me[0]), abs(my - me[1])) for mx, my in monsters]


def recorded_answers(steps_file: Path, seed: int) -> list[str]:
    """The answers of the latest complete perception episode on `seed`."""
    rows = [json.loads(line) for line in steps_file.read_text().splitlines()
            if line.strip()]
    rows = [r for r in rows if r.get("type") == "step" and r.get("task") == TASK
            and r.get("mode") == "perception" and r.get("seed") == seed]
    if not rows:
        return []
    run_id = max(r["run_id"] for r in rows)
    return [r.get("raw") or "" for r in sorted(
        (r for r in rows if r["run_id"] == run_id), key=lambda r: r["step"])]


def run(task: str, mode: str, brain, seed: int) -> tuple[dict, list[dict]]:
    steps: list[dict] = []
    ep = run_modes.run_episode(task, mode, brain, max_steps=60, seed=seed,
                               on_step=steps.append, llm_max_tokens=None)
    return ep, steps


def replay_calc(label: str, seed: int, expect: int | None) -> None:
    _LOG.clear()
    brain = AlwaysGo()
    ep, steps = run(TASK, "calc", brain, seed)
    print(f"\n== calc replay, {label}, seed {seed}: {ep['steps']} steps, "
          f"success={ep['success']}, total_reward={ep['total_reward']}"
          + (f"; LLM calc episode on this seed: {expect} steps, lost"
             if expect is not None else ""))
    print(f"{'step':>4}  {'reason':<10} {f'{MONSTER} in view':>11} {'dist':>9}  "
          "line shown to the model")
    shown = 0
    for i, (seen, prompt) in enumerate(zip(_LOG, brain.prompts)):
        # the first 8 steps, then only where the navigator's reason changes
        if i >= 8 and i > 0 and seen["reason"] == _LOG[i - 1]["reason"]:
            continue
        if i > shown:
            print(f"      ... steps {shown}-{i - 1} all '{_LOG[i - 1]['reason']}'")
        shown = i + 1
        print(f"{i:>4}  {seen['reason']:<10} {len(seen['monsters']):>11} "
              f"{str(seen['dist'] or '-'):>9}  {nav_line(prompt)[:88]}")
    if len(_LOG) > shown:
        print(f"      ... steps {shown}-{len(_LOG) - 1} all "
              f"'{_LOG[-1]['reason']}'")
    counts: dict[str, int] = {}
    for seen in _LOG:
        counts[seen["reason"]] = counts.get(seen["reason"], 0) + 1
    print(f"  navigator reasons over the whole episode: {counts}; "
          f"steps on which '{MONSTER}' was in the observation: "
          f"{sum(1 for s in _LOG if s['monsters'])}/{len(_LOG)}")


def harness_lines() -> None:
    """The harness line at step 0 with the config as now set."""
    for seed in SEEDS:
        brain = AlwaysGo()
        ep, _ = run(TASK, "calc", brain, seed)
        print(f"seed {seed}: {nav_line(brain.prompts[0])}")


def replay_perception(label: str, steps_file: Path, seeds: list[int]) -> None:
    for seed in seeds:
        if not steps_file.exists():
            continue
        raws = recorded_answers(steps_file, seed)
        if not raws:
            continue
        brain = Replay(raws)
        ep, steps = run(TASK, "perception", brain, seed)
        print(f"\n== perception replay, {label}, seed {seed}: {ep['steps']} steps, "
              f"success={ep['success']}, total_reward={ep['total_reward']} "
              f"(recorded episode: {len(raws)} steps)")
        print(f"{'step':>4}  {'answer':<32} {f'{MONSTER} on map':>11} {'dist':>9}")
        for s, prompt in zip(steps, brain.prompts):
            dists = monsters_in_map(prompt)
            print(f"{s['step']:>4}  {s.get('action', '?'):<32} {len(dists):>11} "
                  f"{str(dists or '-'):>9}")


def set_glyph(glyph: str) -> None:
    """Point the task config at `glyph`; the goal and the rules name it."""
    cfg = run_modes.TASK_CONFIGS[TASK]
    cfg["symbols"] = glyph
    cfg["goal"] = re.sub(r"\('[MH]'\)", f"('{glyph}')", cfg["goal"])
    cfg["semantic_rules"] = [re.sub(r"\('[MH]'\)", f"('{glyph}')", rule)
                             for rule in cfg["semantic_rules"]]


def main() -> None:
    # the recorded calc episodes ran with the config targeting 'M'
    set_glyph(RECORDED_GLYPH)
    run_modes.Navigator = LoggingNavigator
    for seed in SEEDS:
        replay_calc(f"config targeting '{RECORDED_GLYPH}'", seed,
                    LLM_CALC_STEPS[seed])
    run_modes.Navigator = PlainNavigator
    for label, steps_file, seeds in STEP_FILES:
        replay_perception(label, steps_file, seeds)
    set_glyph(MONSTER)
    print(f"\n== calc mode with the config targeting '{MONSTER}' "
          "(the fix): harness line at step 0")
    harness_lines()


if __name__ == "__main__":
    main()
