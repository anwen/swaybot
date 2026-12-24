"""The observation the NetHack prompts are built from.

render_observation() reads NLE's status vector by index. The HP fields
were read from the wrong slots (score / HP instead of HP / max HP) until
2026-12-24, so every prompt showed "HP: 0/16". The indices are pinned
here against NLE's own NLE_BL_* constants.

Needs nle (skips when it is missing); no environment is created.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("minihack")
pytest.importorskip("gymnasium")

from nle import nethack  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.nethack.adapter import render_observation  # noqa: E402


def _obs(*, hp: int = 7, hpmax: int = 16, score: int = 0) -> dict:
    chars = [[ord(c) for c in row] for row in ("---", "-@-", "---")]
    blstats = [0] * 27
    blstats[nethack.NLE_BL_X] = 1
    blstats[nethack.NLE_BL_Y] = 1
    blstats[nethack.NLE_BL_SCORE] = score
    blstats[nethack.NLE_BL_HP] = hp
    blstats[nethack.NLE_BL_HPMAX] = hpmax
    blstats[nethack.NLE_BL_HUNGER] = 1
    return {"chars": chars, "message": b"hello\x00\x00", "blstats": blstats}


def test_hp_is_current_over_max_not_score_over_current() -> None:
    rendered = render_observation(_obs(hp=7, hpmax=16, score=3))
    assert rendered["hp"] == "7/16"


def test_position_message_and_hunger() -> None:
    rendered = render_observation(_obs())
    assert (rendered["x"], rendered["y"]) == (1, 1)
    assert rendered["message"] == "hello"
    assert rendered["hunger"] == 1


def test_nle_layout_is_the_one_the_adapter_reads() -> None:
    # a future NLE may reorder the vector; then the adapter must follow
    assert (nethack.NLE_BL_HP, nethack.NLE_BL_HPMAX) == (10, 11)
    assert nethack.NLE_BL_HUNGER == 21
