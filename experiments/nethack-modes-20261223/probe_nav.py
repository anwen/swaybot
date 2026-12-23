#!/usr/bin/env python3
"""Offline validation of navigation.py on real MiniHack layouts (no LLM).

A pure-BFS agent (no LLM at all) walks toward the task target every
step using Navigator.update(); failed moves mark the tile blocked and
it re-plans. Reports, per task x reset: reached / blocked / timeout,
steps used, and any blocked-tile events.

This is the evidence that the walkability table + BFS are correct on
real environments, independent of any model behavior.

Run:  $PY experiments/nethack-modes-20261223/probe_nav.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from benchmarks.nethack.adapter import DIRECTION_WORDS, build_action_map, make_env  # noqa: E402
from benchmarks.nethack.navigation import DELTAS, Navigator  # noqa: E402

# task -> (target symbols, max steps). Staircase exit is '>' (down); the
# '<' under the spawn tile is the ENTRY stairs and only shows once the
# agent steps off it -- targeting "<>" would walk the agent back to spawn.
TASKS = {
    "MiniHack-Wield-Fixed-v0": (")", 40),
    "MiniHack-Eat-v0": ("%", 40),
    "MiniHack-Corridor-R2-v0": (">", 60),
    "MiniHack-Room-5x5-v0": (">", 40),
    "MiniHack-Room-Trap-5x5-v0": (">", 40),
    "MiniHack-MazeWalk-Mapped-9x9-v0": (">", 60),
    "MiniHack-MazeWalk-9x9-v0": (">", 60),
    "MiniHack-River-Narrow-v0": (">", 60),
    "MiniHack-Sink-Fixed-v0": (">", 60),
    "MiniHack-KeyRoom-Fixed-S5-v0": (">", 60),
    "MiniHack-ClosedDoor-v0": (">", 60),
}

N_RESETS = 8


def run_episode(env, symbols: str, max_steps: int, seed: int) -> dict:
    obs, _ = env.reset()
    action_map = build_action_map(env)
    nav = Navigator()
    blocked_events: list[str] = []
    explore_steps = 0
    for step in range(max_steps):
        chars, bl = obs["chars"], obs["blstats"]
        x, y = int(bl[0]), int(bl[1])
        info = nav.update(chars, x, y, symbols)
        if info.reason == "on_target":
            return {"seed": seed, "reached": True, "steps": step,
                    "blocked_events": blocked_events,
                    "explore_steps": explore_steps}
        if info.next_word is None:
            return {"seed": seed, "reached": False, "steps": step,
                    "blocked_events": blocked_events,
                    "explore_steps": explore_steps,
                    "why": f"nav:{info.reason}"}
        idx = action_map[DIRECTION_WORDS[info.next_word]]
        dx, dy = DELTAS[info.next_word]
        obs, reward, done, trunc, _ = env.step(idx)
        if info.reason == "explore":
            explore_steps += 1
        b2 = obs["blstats"]
        landed = (int(b2[0]), int(b2[1])) != (x, y)
        if not landed:
            # Did not move: the aimed tile is effectively solid (e.g. an
            # invisible monster sits there) or a non-move prompt swallowed
            # the step. Mark it so the BFS routes around it next step.
            tx, ty = x + dx, y + dy
            nav.mark_blocked(tx, ty)
            blocked_events.append(f"step{step}:({tx},{ty})")
        elif (info.reason == "found" and landed
              and info.target == (int(b2[0]), int(b2[1]))):
            return {"seed": seed, "reached": True, "steps": step + 1,
                    "blocked_events": blocked_events,
                    "explore_steps": explore_steps}
        if done or trunc:
            # MiniHack win reward is +1.0; shaped rewards are small (<0.1),
            # so only >=0.9 counts as a win (stepping on the wrong '<' or
            # dying gives non-positive terminal reward)
            won = reward >= 0.9
            return {"seed": seed, "reached": won, "steps": step + 1,
                    "blocked_events": blocked_events,
                    "explore_steps": explore_steps,
                    "why": "won" if won else f"ended r={reward:.2f}"}
    return {"seed": seed, "reached": False, "steps": max_steps,
            "blocked_events": blocked_events,
            "explore_steps": explore_steps, "why": "timeout"}


def main() -> None:
    for task_id, (symbols, max_steps) in TASKS.items():
        rows = []
        for i in range(N_RESETS):
            # one env per episode, layout pinned by seed: deterministic,
            # order-independent, resume-proof
            try:
                env = make_env(task_id, seed=1000 + i)
            except Exception as exc:
                print(f"{task_id}: UNAVAILABLE {type(exc).__name__}: {str(exc)[:60]}")
                break
            try:
                rows.append(run_episode(env, symbols, max_steps, 1000 + i))
            finally:
                env.close()
        if not rows:
            continue
        reached = sum(1 for r in rows if r["reached"])
        whys: dict[str, int] = {}
        for r in rows:
            if not r["reached"]:
                key = r.get("why", "?")
                whys[key] = whys.get(key, 0) + 1
        navfail = sum(len(r["blocked_events"]) for r in rows)
        explored = sum(r["explore_steps"] for r in rows)
        steps = [r["steps"] for r in rows if r["reached"]]
        avg = f"avg_steps={sum(steps)/len(steps):.1f}" if steps else ""
        print(f"{task_id}: reached {reached}/{N_RESETS} {avg} "
              f"blocked_events={navfail} explore_steps={explored} "
              f"whys={whys or '-'}")
        for r in rows:
            if r["blocked_events"]:
                print(f"    seed={r['seed']}: {r['blocked_events']}")


if __name__ == "__main__":
    main()
