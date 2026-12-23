"""Deterministic spatial navigation for MiniHack/NetHack (calc mode).

This module is the harness side of the three-mode ablation recorded in
experiments/nethack-20261028/REPORT.md (2026-10-31): spatial/symbolic
computation lives in harness code, the model only makes semantic
decisions (when to pick up, which item slot letter, y/n answers). That
division produced the 7-step Wield win that perception mode (model
counts ASCII cells in its head) never achieved.

Pure stdlib. Deliberately does NOT import benchmarks.nethack.adapter
(which pulls in minihack), so unit tests run in any environment.

Coordinate convention (matches adapter.render_observation / NLE blstats):
  blstats[0] = x (column), blstats[1] = y (row), chars[y][x], rows grow
  downward (y+1 = south), columns grow rightward (x+1 = east).

Walkability basis (probed against real MiniHack envs, see
experiments/nethack-modes-20261223/probe_env.py + probe_detail.py):
  walkable : '.' floor, '#' corridor, "'" doorway, '`' river surface,
             '>' '<' stairs (terminal), '^' trap, '{' fountain,
             '_' altar/furniture, '\\' open door,
             items lying on floor: ) ] ( * = ? / ! % $ "
  blocking : '-' '|' walls ('|' is a wall in every probed MiniHack task:
             0/23 landings), '+' closed door (needs 'open'), '}' water,
             '0' boulder, ' ' unknown/solid rock, NUL padding
  letters  : monsters -- you attack instead of moving, so blocking.
             (If some task ever renders lava as 'L', blocking is the
             desired outcome anyway.)
  '@'      : the hero's own tile, walkable so the BFS start is valid
A tile the harness actually failed to enter can be marked blocked at
runtime (Navigator.mark_blocked); the BFS re-plans around it on the
next step. Recovering from a false-walkable guess costs one wasted
step; recovering from a false-blocked guess is impossible, so unknown
furniture-class punctuation leans walkable.

Two pieces of deliberate, minimal memory (deterministic, no RNG):
  - map memory: MiniHack levels are static within an episode; observed
    walkability is memoized, and when no target is routable in sight
    the navigator walks toward the nearest reachable frontier tile
    (known-walkable adjacent to unobserved space) until the target
    comes into view.
  - last target: the glyph under the agent is hidden by '@', so standing
    on the previously-seen target reports reason="on_target".
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

# --- direction tables (keep in sync with benchmarks.nethack.adapter; a
# gated test asserts equality when minihack is installed) -----------------

MOVE_NAMES = ["north", "east", "south", "west", "northeast", "southeast",
              "southwest", "northwest"]

# direction word -> NetHack vi-key (adapter.DIRECTION_WORDS)
DIRECTION_WORDS = {
    "north": "k", "south": "j", "east": "l", "west": "h",
    "northwest": "y", "northeast": "u", "southwest": "b", "southeast": "n",
    "itself": ".",  # zap-at-self; never a movement target (no DELTAS entry)
}

# (dx, dy) per direction; x = column (east+), y = row (south+)
DELTAS = {
    "north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0),
    "northeast": (1, -1), "southeast": (1, 1), "southwest": (-1, 1),
    "northwest": (-1, -1),
}

# --- walkability ----------------------------------------------------------

BASE_WALKABLE = frozenset(
    ".#'`><^_{\\"          # terrain you can step onto
    ")](*=?/!%$\""         # items lying on the floor
    "@"                    # the hero's own tile
)
BASE_BLOCKING = frozenset("-|+}0 \x00")  # walls, closed door, water, boulder,
#                                          unknown rock, NLE padding

MAX_NODES = 20000  # BFS expansion cap (deterministic guard, never random)


def _symbol_walkable(ch: str, *, extra_walkable: str = "",
                     extra_blocked: str = "") -> bool:
    """Walkability rule for one glyph (see module docstring for basis)."""
    if ch in extra_blocked:
        return False
    if ch in extra_walkable:
        return True
    if ch in BASE_BLOCKING:
        return False
    if ch in BASE_WALKABLE:
        return True
    if ch.isalpha():
        return False  # monster: stepping attacks it, no move
    return True       # unknown punctuation: lean walkable


def classify_walkable(
    chars, *, extra_walkable: str = "", extra_blocked: str = ""
) -> set[tuple[int, int]]:
    """Set of (x, y) tiles the agent may step onto, per the module rules.

    chars: 2D array of ASCII ints (obs["chars"]). extra_walkable /
    extra_blocked are symbol strings overriding the defaults for
    task-specific terrains.
    """
    h, w = len(chars), len(chars[0])
    out: set[tuple[int, int]] = set()
    for y in range(h):
        for x in range(w):
            if _symbol_walkable(chr(int(chars[y][x])),
                                extra_walkable=extra_walkable,
                                extra_blocked=extra_blocked):
                out.add((x, y))
    return out


def find_targets(chars, symbols: str) -> list[tuple[int, int]]:
    """All (x, y) positions whose glyph is in `symbols`, row-major order."""
    out: list[tuple[int, int]] = []
    for y in range(len(chars)):
        for x in range(len(chars[0])):
            if chr(int(chars[y][x])) in symbols:
                out.append((x, y))
    return out


def bfs_path(
    walkable: set[tuple[int, int]],
    start: tuple[int, int],
    goals: set[tuple[int, int]],
    *,
    blocked: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
    max_nodes: int = MAX_NODES,
) -> list[tuple[int, int]] | None:
    """Shortest 8-connected path start(exclusive) -> nearest goal, or None.

    Deterministic: neighbor expansion follows MOVE_NAMES order; among
    equally near goals the first discovered by that BFS wins. Returns
    the list of tiles to walk (excluding start, including the goal).
    Unreachable or over-budget searches return None.
    """
    if start in goals:
        return []
    usable = (walkable | goals) - set(blocked)
    if start not in usable:
        return None
    parents: dict[tuple[int, int], tuple[int, int]] = {start: start}
    queue = deque([start])
    expansions = 0
    while queue:
        cur = queue.popleft()
        cx, cy = cur
        for name in MOVE_NAMES:
            dx, dy = DELTAS[name]
            nxt = (cx + dx, cy + dy)
            if nxt in parents or nxt not in usable:
                continue
            parents[nxt] = cur
            if nxt in goals:
                path = [nxt]
                while path[-1] != start:
                    path.append(parents[path[-1]])
                path.reverse()
                return path[1:]
            expansions += 1
            if expansions > max_nodes:
                return None
            queue.append(nxt)
    return None


def offset_words(dx: int, dy: int) -> str:
    """Relative position as short words: '2 west and 3 north'.

    Signs follow the map convention: dx<0 west, dy<0 north.
    """
    parts = []
    if dx:
        parts.append(f"{abs(dx)} {'west' if dx < 0 else 'east'}")
    if dy:
        parts.append(f"{abs(dy)} {'north' if dy < 0 else 'south'}")
    return " and ".join(parts) if parts else "right under you"


def step_word(cur: tuple[int, int], nxt: tuple[int, int]) -> str | None:
    """Direction word for moving one tile cur -> adjacent nxt."""
    dx, dy = nxt[0] - cur[0], nxt[1] - cur[1]
    for name, (ddx, ddy) in DELTAS.items():
        if (ddx, ddy) == (dx, dy):
            return name
    return None


@dataclass(frozen=True)
class NavInfo:
    """One Navigator.update() snapshot, ready for prompt rendering."""

    x: int
    y: int
    symbol: str | None        # target glyph searched for (None if unseen)
    target: tuple[int, int] | None  # (x, y) of chosen goal
    path: tuple[tuple[int, int], ...] | None  # remaining tiles
    next_word: str | None     # direction word of the next step
    distance: int | None      # steps to the goal
    on_target: bool
    reason: str               # on_target | found | explore


class Navigator:
    """Deterministic navigator: BFS to visible targets, frontier exploration
    on accumulated map memory when none is routable.

    MiniHack levels are static within an episode, so observed walkability
    can be memoized. When the target glyph is not in sight (or visible but
    unreachable), the navigator walks toward the nearest reachable
    frontier tile -- a known-walkable tile adjacent to unobserved space --
    which grows the map until the target comes into view. All decisions
    are deterministic; no RNG anywhere.

    State (all deterministic):
      known       : {(x, y): glyph} observed so far (' ' beyond adjacent
                    cells is unobserved darkness and is NOT memoized;
                    letters/monsters are transient and never memoized)
      blocked     : tiles a step demonstrably could not enter (e.g. an
                    invisible monster sat there)
      _last_target: glyph tile the agent was last routed toward; while the
                    agent stands on it the glyph is hidden under '@', so
                    update() reports on_target instead of losing the goal
    """

    def __init__(self, *, max_nodes: int = MAX_NODES,
                 extra_walkable: str = "", extra_blocked: str = ""):
        self.max_nodes = max_nodes
        self.extra_walkable = extra_walkable
        self.extra_blocked = extra_blocked
        self.blocked: set[tuple[int, int]] = set()
        self.known: dict[tuple[int, int], str] = {}
        self._last_target: tuple[int, int] | None = None

    def clear_target(self) -> None:
        """Forget the routed target (it was consumed / changed glyph).

        Without this, update() keeps reporting on_target for a tile that
        no longer holds the goal (e.g. after picking the key up).
        """
        self._last_target = None

    def mark_blocked(self, x: int, y: int) -> None:
        """Call after a move toward (x, y) demonstrably did not land."""
        self.blocked.add((x, y))

    def reset_memory(self) -> None:
        """Clear all state (new episode, or the target was consumed)."""
        self.blocked.clear()
        self.known.clear()
        self._last_target = None

    def _observe(self, chars, ax: int, ay: int) -> None:
        """Merge the current view into the map memory.

        ' ' cells (unobserved darkness / solid rock, indistinguishable
        in the tty chars) are NOT memoized unless directly adjacent to
        the agent -- adjacency is always lit, so an adjacent ' ' is
        confirmed solid. This keeps the frontier search alive.
        """
        h, w = len(chars), len(chars[0])
        for y in range(h):
            for x in range(w):
                ch = chr(int(chars[y][x]))
                if ch == " " and (abs(x - ax) > 1 or abs(y - ay) > 1):
                    continue  # unobserved darkness: stay unknown
                if ch.isalpha() and ch not in "><":
                    continue  # monsters move; never memoize them
                self.known[(x, y)] = ch

    def _walkable_known(self) -> set[tuple[int, int]]:
        return {p for p, ch in self.known.items()
                if _symbol_walkable(ch, extra_walkable=self.extra_walkable,
                                    extra_blocked=self.extra_blocked)}

    def _frontier_path(self, start: tuple[int, int]) -> list | None:
        """Path from start to the nearest reachable map frontier.

        Frontiers: known-walkable tiles adjacent to unobserved space, or
        to a closed door ('+') -- walking to a door hands the decision
        to the semantic layer (open it).
        """
        walkable_known = self._walkable_known()
        frontier = set()
        for (x, y) in walkable_known:
            for dx, dy in DELTAS.values():
                nxt = (x + dx, y + dy)
                if nxt not in self.known or self.known[nxt] == "+":
                    frontier.add((x, y))
                    break
        if not frontier:
            return None
        return bfs_path(walkable_known, start, frontier,
                        blocked=self.blocked, max_nodes=self.max_nodes)

    def update(self, chars, x: int, y: int, symbols: str) -> NavInfo:
        """Plan toward the nearest of `symbols`, exploring if needed.

        Reasons: on_target (standing on it), found (BFS route exists),
        explore (walking toward unobserved space; symbol is None when
        the target is not even visible), no_target (map fully observed,
        no routable target -- a semantic decision is needed, e.g. open
        a closed door).
        """
        self._observe(chars, x, y)
        if self._last_target == (x, y):
            # standing on the target: the glyph is hidden under '@'
            return NavInfo(x, y, symbols, (x, y), (), None, 0, True,
                           "on_target")
        targets = [t for t in find_targets(chars, symbols)
                   if t not in self.blocked]
        if targets:
            walkable = classify_walkable(
                chars, extra_walkable=self.extra_walkable,
                extra_blocked=self.extra_blocked)
            path = bfs_path(walkable, (x, y), set(targets),
                            blocked=self.blocked, max_nodes=self.max_nodes)
            if path is not None:
                if not path:  # start is a goal tile
                    self._last_target = (x, y)
                    return NavInfo(x, y, symbols, (x, y), (), None, 0, True,
                                   "on_target")
                self._last_target = path[-1]
                word = step_word((x, y), path[0])
                return NavInfo(x, y, symbols, path[-1], tuple(path), word,
                               len(path), False, "found")
            self._last_target = None
        # no routable target in the current view: frontier exploration
        path = self._frontier_path((x, y))
        if path:
            word = step_word((x, y), path[0])
            return NavInfo(x, y, symbols if targets else None, path[-1],
                           tuple(path), word, len(path), False, "explore")
        return NavInfo(x, y, symbols if targets else None, None, None,
                       None, None, False, "no_target")

    def describe(self, info: NavInfo, label: str) -> str:
        """One prompt line: what the target is, where, and the next step."""
        if info.reason == "on_target":
            return (f"you are on the {label} tile; next step is a "
                    f"semantic decision")
        if info.reason == "found":
            return describe_found(info, label)
        if info.reason == "no_target":
            return (f"no reachable {label} anywhere on the explored map; "
                    f"a semantic decision is needed (e.g. open a door)")
        if info.symbol is None:
            return (f"no {label} in sight; exploring -- next step: "
                    f"{info.next_word}")
        return (f"the {label} '{info.symbol}' is visible but cannot be "
                f"reached from here; exploring -- next step: "
                f"{info.next_word}")


def describe_found(info: NavInfo, label: str) -> str:
    """The full 'what/where/next-step' sentence for a found target."""
    sym = info.symbol or ""
    dx = (info.target[0] - info.x) if info.target else 0
    dy = (info.target[1] - info.y) if info.target else 0
    step = info.distance if info.distance is not None else 0
    return (
        f"the {label} '{sym}' is {offset_words(dx, dy)} of you "
        f"({step} step{'s' if step != 1 else ''} away); "
        f"next step: {info.next_word}"
    )
