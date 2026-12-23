"""Unit tests for benchmarks/nethack/navigation.py (pure stdlib, no
minihack needed) -- synthetic grids and edge cases only.

Real-environment behavior is covered separately in
test_nethack_calc_env.py, which skips when minihack is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.nethack.navigation import (  # noqa: E402
    DELTAS,
    DIRECTION_WORDS,
    MAX_NODES,
    MOVE_NAMES,
    Navigator,
    NavInfo,
    bfs_path,
    classify_walkable,
    describe_found,
    find_targets,
    offset_words,
    step_word,
)


def grid(*rows: str) -> list[list[int]]:
    """Synthetic ASCII grid -> chars-style list of lists of ints."""
    width = max(len(r) for r in rows)
    return [[ord(c) for c in r.ljust(width)] for r in rows]


class TestDirectionTables:
    def test_direction_words_cover_all_moves(self):
        assert set(MOVE_NAMES) <= set(DIRECTION_WORDS)
        assert set(DIRECTION_WORDS) - set(MOVE_NAMES) == {"itself"}
        assert set(DELTAS) == set(MOVE_NAMES)

    def test_step_word_all_directions(self):
        for name, (dx, dy) in DELTAS.items():
            assert step_word((5, 5), (5 + dx, 5 + dy)) == name

    def test_step_word_non_adjacent_is_none(self):
        assert step_word((0, 0), (2, 0)) is None

    def test_move_names_match_adapter(self):
        """navigation.py must not import adapter.py (which needs
        minihack), so the tables are duplicated -- this pins them."""
        from benchmarks.nethack.adapter import (  # noqa: F401 needs minihack
            MOVE_NAMES as ADAPTER_MOVES,
            DIRECTION_WORDS as ADAPTER_WORDS,
        )
        pytest.importorskip("minihack")
        assert MOVE_NAMES == ADAPTER_MOVES
        assert DIRECTION_WORDS == ADAPTER_WORDS


class TestFindTargets:
    def test_row_major_order(self):
        g = grid(
            "...)..",
            "......",
            "..)...",
        )
        assert find_targets(g, ")") == [(3, 0), (2, 2)]

    def test_multiple_symbols(self):
        g = grid(".%", ">.")
        assert find_targets(g, "%>") == [(1, 0), (0, 1)]

    def test_none_found(self):
        assert find_targets(grid("..."), ")") == []


class TestClassifyWalkable:
    def test_basic_terrain(self):
        g = grid(
            "....",
            ".@..",
            "#.|+",
        )
        walk = classify_walkable(g)
        assert (0, 0) in walk          # floor
        assert (0, 2) in walk          # corridor
        assert (2, 2) not in walk      # '|' wall (empirical: blocking)
        assert (3, 2) not in walk      # '+' closed door

    def test_space_and_water_block(self):
        g = grid(". }")
        walk = classify_walkable(g)
        assert (0, 0) in walk
        assert (1, 0) not in walk      # ' ' unknown/solid
        assert (2, 0) not in walk      # '}' water

    def test_items_walkable_letters_block(self):
        g = grid(")%(d")
        walk = classify_walkable(g)
        assert (0, 0) in walk and (1, 0) in walk and (2, 0) in walk
        assert (3, 0) not in walk      # 'd' monster: attacks, no move

    def test_overrides(self):
        g = grid(".+")
        assert (1, 0) not in classify_walkable(g)
        assert (1, 0) in classify_walkable(g, extra_walkable="+")
        assert (0, 0) not in classify_walkable(g, extra_blocked=".")


class TestBfsPath:
    def test_straight_line(self):
        walk = {(x, 0) for x in range(5)}
        assert bfs_path(walk, (0, 0), {(4, 0)}) == [(1, 0), (2, 0), (3, 0), (4, 0)]

    def test_start_is_goal(self):
        assert bfs_path({(0, 0)}, (0, 0), {(0, 0)}) == []

    def test_around_wall(self):
        # (1,1) missing: top and bottom routes both need a diagonal
        walk = {(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 2), (2, 2)}
        path = bfs_path(walk, (0, 0), {(2, 2)})
        assert path is not None
        assert path[-1] == (2, 2)
        assert (1, 1) not in path
        # NetHack has no corner-cutting rule: the diagonal (0,1)->(1,2)
        # over the blocked corner is legal and gives the shortest path
        assert path == [(0, 1), (1, 2), (2, 2)]

    def test_unreachable_none(self):
        walk = {(0, 0)}
        assert bfs_path(walk, (0, 0), {(5, 5)}) is None

    def test_blocked_routes_around(self):
        # direct neighbor blocked -> detour
        walk = {(0, 0), (1, 0), (1, 1), (0, 1)}
        path = bfs_path(walk, (0, 0), {(1, 0)}, blocked={(1, 0)})
        assert path is None  # goal itself blocked -> unreachable

        walk2 = {(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1), (2, 2)}
        path2 = bfs_path(walk2, (0, 0), {(2, 2)}, blocked={(1, 1)})
        # diagonal over the blocked corner is legal (no corner-cut rule)
        assert path2 == [(1, 0), (2, 1), (2, 2)]

    def test_node_cap(self):
        big = {(x, y) for x in range(100) for y in range(100)}
        assert bfs_path(big, (0, 0), {(99, 99)}, max_nodes=10) is None

    def test_goal_not_in_walkable_reachable_as_terminal(self):
        # a goal tile classified blocking (e.g. a door used as goal) is
        # still enterable as the terminal step
        walk = {(0, 0), (1, 0)}
        assert bfs_path(walk, (0, 0), {(1, 0)}) == [(1, 0)]

    def test_deterministic_tiebreak(self):
        walk = {(x, y) for x in range(3) for y in range(3)}
        goals = {(2, 2), (0, 2)}  # equal distance via different branches
        p1 = bfs_path(walk, (1, 0), goals)
        p2 = bfs_path(walk, (1, 0), goals)
        assert p1 == p2
        assert p1[-1] in goals


class TestOffsetsAndDescribe:
    def test_offset_words(self):
        assert offset_words(-2, -3) == "2 west and 3 north"
        assert offset_words(1, 0) == "1 east"
        assert offset_words(0, 2) == "2 south"
        assert offset_words(0, 0) == "right under you"

    def test_describe_found_sentence(self):
        info = NavInfo(x=4, y=4, symbol=")", target=(2, 2),
                       path=((3, 3), (2, 2)), next_word="northwest",
                       distance=2, on_target=False, reason="found")
        sentence = describe_found(info, "weapon")
        assert "weapon" in sentence and ")" in sentence
        assert "2 west and 2 north" in sentence
        assert "next step: northwest" in sentence


def _wield_like_grid() -> list[list[int]]:
    """5x5 room with a dagger, like MiniHack-Wield-Fixed.

    NOTE: walls are '-'/'|' -- '#' means corridor in NetHack, not wall.
    """
    return grid(
        "-----",
        "|..)|",
        "|...|",
        "|.@.|",
        "-----",
    )


class TestNavigator:
    def test_found_routes_to_target(self):
        nav = Navigator()
        info = nav.update(_wield_like_grid(), 2, 3, ")")
        assert info.reason == "found"
        assert info.target == (3, 1)
        # BFS neighbor order makes the first step (2,3)->(2,2), then the
        # diagonal (2,2)->(3,1) onto the dagger
        assert info.next_word == "north"
        assert info.distance == 2
        assert info.path == ((2, 2), (3, 1))

    def test_on_target_after_stepping_on_glyph(self):
        """The glyph under '@' is hidden; standing on the previously
        routed target must report on_target, not lose the goal."""
        nav = Navigator()
        g = _wield_like_grid()
        first = nav.update(g, 2, 3, ")")
        assert first.reason == "found"
        # simulate: hero at (3,2), then moves onto (3,1) where the dagger
        # was -- the ')' disappears from the grid (hidden under '@')
        nav.update(g, 3, 2, ")")
        g2 = grid(
            "-----",
            "|...|",   # dagger gone (hero stands on it)
            "|...|",
            "|.@.|",
            "-----",
        )
        info = nav.update(g2, 3, 1, ")")
        assert info.reason == "on_target"
        assert info.on_target is True

    def test_explore_when_target_unseen(self):
        # right half is unobserved darkness (' '): a frontier exists
        g = grid(
            "-----",
            "|.@. ",
            "-----",
        )
        nav = Navigator()
        info = nav.update(g, 2, 1, ")")
        assert info.reason == "explore"
        assert info.next_word == "east"
        assert info.target == (3, 1)  # frontier tile next to the darkness

    def test_no_target_when_fully_explored(self):
        g = grid(
            "-----",
        )
        nav = Navigator()
        info = nav.update(g, 1, 0, ")")
        # walls all around, everything known, no ')' anywhere
        assert info.reason == "no_target"

    def test_mark_blocked_changes_route(self):
        g = grid(
            "------",
            "|....|",
            "|.@..|",
            "---..|",
            "|)...|",
            "------",
        )
        nav = Navigator()
        x, y = 2, 2
        info1 = nav.update(g, x, y, ")")
        assert info1.reason == "found"
        assert info1.target == (1, 4)
        # two diagonals: (2,2)->(3,3)->(2,4)->(1,4)
        assert info1.distance == 3
        dx, dy = DELTAS[info1.next_word]
        assert info1.next_word == "southeast"  # first tile (3,3)
        nav.mark_blocked(x + dx, y + dy)
        info2 = nav.update(g, x, y, ")")
        assert info2.reason == "found"
        assert info2.target == (1, 4)
        assert info2.distance > info1.distance  # forced detour
        assert (3, 3) not in (info2.path or ())

    def test_reset_memory_clears_all(self):
        nav = Navigator()
        nav.update(_wield_like_grid(), 2, 3, ")")
        nav.mark_blocked(0, 0)
        nav.reset_memory()
        assert not nav.blocked
        assert not nav.known
        assert nav._last_target is None

    def test_describe_covers_all_reasons(self):
        nav = Navigator()
        assert "weapon tile" in nav.describe(
            NavInfo(0, 0, ")", (0, 0), (), None, 0, True, "on_target"),
            "weapon")
        assert "exploring" in nav.describe(
            NavInfo(0, 0, None, None, None, "north", None, False, "explore"),
            "weapon")
        assert "semantic decision" in nav.describe(
            NavInfo(0, 0, ")", None, None, None, None, False, "no_target"),
            "weapon")

    def test_frontier_prefers_closed_door(self):
        """A sealed room whose only exit is a '+' must route the agent
        next to the door (semantic layer opens it), not give up."""
        g = grid(
            "------",
            "|....+....",
            "|.@..|....",
            "|....+..).",
            "------",
        )
        nav = Navigator()
        info = nav.update(g, 2, 2, ")")
        # the ')' at (8,3) is behind the sealed door: not routable, so the
        # navigator explores toward a tile adjacent to the '+' door
        assert info.reason == "explore"
        assert info.target in ((4, 1), (4, 2), (4, 3))

    def test_max_nodes_guard(self):
        # 100-wide floor with the dagger at the far end and a tiny
        # expansion budget: BFS must refuse (fully-observed grid, so the
        # refusal surfaces as no_target, not a hang)
        row = "." + "@" + "." * 96 + ")"
        g = grid(row)
        assert len(find_targets(g, ")")) == 1
        nav = Navigator(max_nodes=5)
        info = nav.update(g, 1, 0, ")")
        assert info.reason == "no_target"
        assert MAX_NODES == 20000  # default guard unchanged

    def test_repeated_updates_deterministic(self):
        nav1, nav2 = Navigator(), Navigator()
        g = _wield_like_grid()
        seq1 = [nav1.update(g, 2, 3, ")").next_word]
        seq2 = [nav2.update(g, 2, 3, ")").next_word]
        assert seq1 == seq2 == ["north"]
