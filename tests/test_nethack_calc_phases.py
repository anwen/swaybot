"""Unit tests for the calc-mode PhaseTracker (pure logic, no minihack)
and the invalid-episode record semantics that do not need an env."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("minihack")  # run_modes imports adapter -> minihack

REPO = Path(__file__).resolve().parents[1]
RUN_DIR = REPO / "experiments" / "nethack-modes-20261223"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN_DIR))

from run_modes import (  # noqa: E402
    NO_TARGET,
    PhaseTracker,
    phases_of,
    TASK_CONFIGS,
)


def nav(target=None, reason="found"):
    from benchmarks.nethack.navigation import NavInfo
    return NavInfo(x=0, y=0, symbol="x", target=target, path=None,
                   next_word=None, distance=None, on_target=False,
                   reason=reason)


def grid_with(glyphs: dict) -> list[list[int]]:
    g = [[ord(".") for _ in range(6)] for _ in range(6)]
    for (x, y), ch in glyphs.items():
        g[y][x] = ord(ch)
    return g


# The full 3-phase key->door->stairs design (unusable in the census --
# see the KeyRoom config comment in run_modes.py for the two verified
# minihack blockers), kept here as the PhaseTracker spec.
KEYROOM_PHASES = [
    {"symbols": "(", "label": "key",
     "advance": {"message_regex": r"\b[a-z] - "}},
    {"symbols": "+", "label": "locked door",
     "advance": {"on_glyph_absent": "+"}},
    {"symbols": "<", "label": "staircase"},
]


class TestPhasesOf:
    def test_single_phase_from_symbols(self):
        cfg = {"symbols": ">", "label": "stairs"}
        assert phases_of(cfg) == [{"symbols": ">", "label": "stairs"}]

    def test_keyroom_config_has_three_phases(self):
        ph = phases_of(TASK_CONFIGS["MiniHack-KeyRoom-Fixed-S5-v0"])
        assert [p["symbols"] for p in ph] == ["(", "+", "<"]
        assert [p["label"] for p in ph] == ["key", "locked door",
                                            "staircase"]


class TestPhaseTracker:
    def test_message_regex_advance(self):
        tr = PhaseTracker(KEYROOM_PHASES)
        assert tr.idx == 0
        assert tr.maybe_advance(nav(), grid_with({}), "b - The Master Key") == "message"
        assert tr.idx == 1 and tr.label == "locked door"

    def test_message_regex_requires_match(self):
        tr = PhaseTracker(KEYROOM_PHASES)
        assert tr.maybe_advance(nav(), grid_with({}), "You feel hungry") is None
        assert tr.idx == 0

    def test_glyph_absent_requires_seen_before(self):
        tr = PhaseTracker(KEYROOM_PHASES)
        tr.idx = 1
        g_no_door = grid_with({})  # '+' nowhere in view
        # never seen: no premature advance
        assert tr.maybe_advance(nav(), g_no_door, "") is None
        assert tr.idx == 1
        # seen once...
        g_door = grid_with({(2, 2): "+"})
        assert tr.maybe_advance(nav((2, 2)), g_door, "") is None
        # ...then gone: advance to the stairs phase
        assert tr.maybe_advance(nav(), g_no_door, "") == "glyph_absent"
        assert tr.idx == 2 and tr.label == "staircase"

    def test_glyph_absent_stays_while_present(self):
        tr = PhaseTracker(KEYROOM_PHASES)
        tr.idx = 1
        g_door = grid_with({(2, 2): "+"})
        for _ in range(5):
            assert tr.maybe_advance(nav((2, 2)), g_door, "") is None
        assert tr.idx == 1

    def test_glyph_not_advance(self):
        phases = [{"symbols": "x", "label": "a",
                   "advance": {"on_glyph_not": "x"}},
                  {"symbols": "y", "label": "b"}]
        tr = PhaseTracker(phases)
        g = grid_with({(1, 1): "z"})
        assert tr.maybe_advance(nav((1, 1)), g, "") == "glyph_changed"
        assert tr.idx == 1

    def test_last_phase_stays(self):
        tr = PhaseTracker(KEYROOM_PHASES)
        tr.idx = 2
        assert tr.maybe_advance(nav(), grid_with({}), "b - anything") is None
        assert tr.idx == 2

    def test_no_advance_rule(self):
        tr = PhaseTracker([{"symbols": ">", "label": "stairs"}])
        assert tr.maybe_advance(nav(), grid_with({}), "b - anything") is None

    def test_no_target_symbol_never_matches_grid(self):
        assert NO_TARGET == "\x00"
        g = grid_with({(0, 0): ")"})
        from benchmarks.nethack.navigation import find_targets
        assert find_targets(g, NO_TARGET) == []


class TestEpisodeRecordSemantics:
    def test_invalid_episode_fields_exist_in_runner_contract(self):
        """run_episode's contract: model_failed steps invalidate; parse
        failures do not. Verified without an env by checking the record
        keys the runner must produce."""
        import inspect
        from run_modes import run_episode
        src = inspect.getsource(run_episode)
        assert '"invalid": model_failed_steps > 0' in src
        assert "call_info.get(\"model_failed\")" in src
        # parse failures must be counted separately from infra failures
        assert "parse_failures += 1" in src
        assert "if not step_failed" in src
