#!/usr/bin/env python3
"""Offline (no LLM) probe of real MiniHack observations.

Answers two questions that navigation.py must get right:
  1. Coordinate invariant: is chars[blstats[1]][blstats[0]] == ord('@')?
  2. Which map symbols appear in the census tasks, and which of them are
     walkable (empirically: stepping onto them moves the agent to that tile)?

Walkability probes reset the env before EVERY step, so the destination
symbol always corresponds to the tile actually attempted (v2 fix: the
first draft stepped 8 times per reset and its later rows mixed up tiles).

Run:  $PY experiments/nethack-modes-20261223/probe_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from benchmarks.nethack.adapter import MOVE_NAMES, DIRECTION_WORDS, build_action_map  # noqa: E402

import gymnasium as gym  # noqa: E402

TASKS = [
    "MiniHack-Wield-Fixed-v0",
    "MiniHack-Eat-v0",
    "MiniHack-Corridor-R2-v0",
    "MiniHack-Room-5x5-v0",
    "MiniHack-Room-Trap-5x5-v0",
    "MiniHack-MazeWalk-Mapped-9x9-v0",
    "MiniHack-River-Narrow-v0",
    "MiniHack-Sink-Fixed-v0",
    "MiniHack-KeyRoom-Fixed-S5-v0",
    "MiniHack-ClosedDoor-v0",
    "MiniHack-HideNSeek-v0",
    "MiniHack-MazeWalk-9x9-v0",
]

DELTAS = {"north": (0, -1), "south": (0, 1), "east": (1, 0),
          "west": (-1, 0), "northeast": (1, -1), "southeast": (1, 1),
          "southwest": (-1, 1), "northwest": (-1, -1)}

N_RESETS_SYMBOLS = 4
N_RESETS_WALK = 6  # per direction


def part_a_symbols(task: str) -> None:
    env = gym.make(task)
    shapes, chars_seen = set(), set()
    invariant_holds = True
    for ep in range(N_RESETS_SYMBOLS):
        obs, _ = env.reset(seed=ep)
        chars, bl = obs["chars"], obs["blstats"]
        shapes.add(chars.shape)
        x, y = int(bl[0]), int(bl[1])
        if not (0 <= y < chars.shape[0] and 0 <= x < chars.shape[1]
                and chars[y][x] == ord("@")):
            invariant_holds = False
        for row in chars:
            chars_seen.update(chr(c) for c in row)
    env.close()
    inv = "OK" if invariant_holds else "VIOLATED"
    print(f"[symbols] {task}\n  shape={sorted(shapes)} chars@blstats={inv}\n"
          f"  distinct: {''.join(sorted(chars_seen))}")


def part_b_walk(task: str) -> None:
    env = gym.make(task)
    action_map = build_action_map(env)
    results: dict[str, list] = {}
    seed = 100
    for name in MOVE_NAMES:
        step_char = DIRECTION_WORDS[name]
        idx = action_map.get(step_char)
        if idx is None:
            continue
        for _rep in range(N_RESETS_WALK):
            obs, _ = env.reset(seed=seed)
            seed += 1
            chars, bl = obs["chars"], obs["blstats"]
            x, y = int(bl[0]), int(bl[1])
            dx, dy = DELTAS[name]
            tx, ty = x + dx, y + dy
            if not (0 <= ty < chars.shape[0] and 0 <= tx < chars.shape[1]):
                continue
            sym = chr(chars[ty][tx])
            if sym == "@":
                continue
            o2, reward, done, trunc, _ = env.step(idx)
            b2 = o2["blstats"]
            landed = (int(b2[0]), int(b2[1])) == (tx, ty)
            results.setdefault(sym, []).append(
                (landed, done or trunc, float(reward), name))
    env.close()
    parts = []
    for sym in sorted(results):
        trials = results[sym]
        n = len(trials)
        landed = sum(1 for m, _, _, _ in trials if m)
        ended = sum(1 for _, d, _, _ in trials if d)
        dirs = "".join(sorted({d for _, _, _, d in trials}))
        parts.append(f"'{sym}': landed {landed}/{n}, ended {ended}, dirs={dirs}")
    print(f"[walk] {task}\n  " + "\n  ".join(parts))


def main() -> None:
    for task in TASKS:
        try:
            part_a_symbols(task)
        except Exception as exc:
            print(f"[symbols] {task}: UNAVAILABLE {type(exc).__name__}: {str(exc)[:80]}")
            continue
        try:
            part_b_walk(task)
        except Exception as exc:
            print(f"[walk] {task}: ERROR {type(exc).__name__}: {str(exc)[:80]}")


if __name__ == "__main__":
    main()
