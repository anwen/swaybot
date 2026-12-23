#!/usr/bin/env python3
"""Per-trial detail probe: why do some HideNSeek '#' corridor steps not land?

Prints the full map + trial outcome for every no-land case, so the
walkability table in navigation.py gets a documented basis.

Run:  $PY experiments/nethack-modes-20261223/probe_detail.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from benchmarks.nethack.adapter import MOVE_NAMES, DIRECTION_WORDS, build_action_map  # noqa: E402

import gymnasium as gym  # noqa: E402

DELTAS = {"north": (0, -1), "south": (0, 1), "east": (1, 0),
          "west": (-1, 0), "northeast": (1, -1), "southeast": (1, 1),
          "southwest": (-1, 1), "northwest": (-1, -1)}

TASK = "MiniHack-HideNSeek-v0"


def main() -> None:
    env = gym.make(TASK)
    action_map = build_action_map(env)
    seed = 100
    for name in MOVE_NAMES:
        idx = action_map.get(DIRECTION_WORDS[name])
        for _rep in range(6):
            obs, _ = env.reset(seed=seed)
            chars, bl = obs["chars"], obs["blstats"]
            x, y = int(bl[0]), int(bl[1])
            dx, dy = DELTAS[name]
            tx, ty = x + dx, y + dy
            sym = chr(chars[ty][tx])
            trial = seed
            seed += 1
            if sym == "@" or sym != "#":
                continue
            o2, reward, done, trunc, _ = env.step(idx)
            b2 = o2["blstats"]
            landed = (int(b2[0]), int(b2[1])) == (tx, ty)
            if not landed:
                print(f"--- NO-LAND trial {trial} dir={name} target=({tx},{ty}) "
                      f"sym='{sym}' reward={reward:.2f} done={done or trunc}")
                print("message:", bytes(o2["message"]).decode("ascii", "replace")[:80])
                for row_off in range(max(0, ty - 3), min(chars.shape[0], ty + 4)):
                    row = "".join(chr(c) for c in chars[row_off])
                    mark = "<-target" if row_off == ty else ""
                    print(f"  y={row_off:2d} {row} {mark}")
                print(f"  agent was at ({x},{y}) before step")
            print(f"trial {trial} dir={name} sym='#' landed={landed} "
                  f"reward={reward:.2f} done={done or trunc}")
            print("message:", bytes(o2["message"]).decode("ascii", "replace")[:80])
            for row_off in range(max(0, ty - 3), min(chars.shape[0], ty + 4)):
                row = "".join(chr(c) for c in chars[row_off])
                mark = "<-target" if row_off == ty else ""
                print(f"  y={row_off:2d} {row} {mark}")
            print(f"  agent was at ({x},{y}) before step")
    env.close()


if __name__ == "__main__":
    main()
