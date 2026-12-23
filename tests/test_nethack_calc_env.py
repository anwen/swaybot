"""Real-environment tests for the calc-mode stack (navigation + prompt
state machine + scripted semantic policy) on MiniHack.

These need minihack/nle; they skip gracefully when it is missing.

Layouts are pinned per episode seed via adapter.make_env(seed=...), so
the episodes are deterministic and order-independent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("minihack")
pytest.importorskip("gymnasium")

REPO = Path(__file__).resolve().parents[1]
RUN_DIR = REPO / "experiments" / "nethack-modes-20261223"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_DIR))

from run_modes import (  # noqa: E402  (needs minihack via adapter import)
    SCRIPTED_POLICIES,
    ScriptedBrain,
    passive_script_rules,
    run_episode,
)


def _run_calc(task_id: str, seed: int, max_steps: int = 60) -> dict:
    policy = SCRIPTED_POLICIES.get(task_id, passive_script_rules)
    brain = ScriptedBrain(policy())
    rec = run_episode(task_id, "calc", brain, max_steps=max_steps, seed=seed)
    rec["ep"] = 0
    return rec


class TestCalcModeRealEnv:
    def test_wield_fixed_scripted_win(self):
        """The reproducible replacement for the lost hardcalc script:
        the 2026-10-31 7-step Wield win (nav, nav, pickup, w, slot)."""
        rec = _run_calc("MiniHack-Wield-Fixed-v0", seed=1000)
        assert rec["success"], rec
        assert rec["steps"] <= 10, rec
        # the semantic chain must have run: pickup -> w -> slot letter
        assert rec["parse_failures"] >= 2  # nav-fallback steps happened

    def test_eat_scripted_win(self):
        rec = _run_calc("MiniHack-Eat-v0", seed=1000)
        assert rec["success"], rec
        assert rec["steps"] <= 10, rec

    def test_corridor_and_room_stairs(self):
        for task_id in ("MiniHack-Corridor-R2-v0", "MiniHack-Room-5x5-v0"):
            rec = _run_calc(task_id, seed=1000)
            assert rec["success"], (task_id, rec)
            assert rec["win_terminal"], (task_id, rec)

    def test_layout_determinism_per_seed(self):
        """Same seed -> same episode trace (the point of seeds=[...])."""
        from benchmarks.nethack.adapter import make_env
        from benchmarks.nethack.navigation import Navigator

        views = []
        for _ in range(2):
            env = make_env("MiniHack-Wield-Fixed-v0", seed=7)
            obs, _ = env.reset()
            env.close()
            views.append((int(obs["blstats"][0]), int(obs["blstats"][1]),
                          [list(map(chr, row)) for row in obs["chars"]]))
        assert views[0] == views[1]
        # and the navigation module sees a well-formed grid
        nav = Navigator()
        info = nav.update([[ord(c) for c in row] for row in views[0][2]],
                          views[0][0], views[0][1], ")")
        assert info.reason in ("found", "on_target")
