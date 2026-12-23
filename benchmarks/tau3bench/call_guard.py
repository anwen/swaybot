"""Deterministic call guard for the tau3 adapter (offline-testable, stdlib only).

Census (experiments/tau3-improve-20261024/CENSUS.md) showed a class of failures
caused by calls the model had no grounding for: entity IDs that never appeared
in any retrieved result, discoverable-tool names hallucinated instead of read
from the KB. This module implements three independent, default-OFF switches
that intercept such calls BEFORE they reach the tau2 environment:

- ``ids``: values of ``*_id`` argument keys (including inside a wrapper's
  ``arguments`` JSON string) must have appeared in this session's observed
  text (non-error tool results, user messages). Otherwise the call is blocked
  and the error names the same-kind IDs that ARE known.
- ``names``: the target of unlock/call/give discoverable-tool wrappers must be
  a name that appeared in observed text. Otherwise blocked, listing known
  tool names.
- ``give``: strip the ``arguments`` key from give_discoverable_user_tool
  calls (golden actions compare bare gives; prefilled args break the match
  and change what the user simulator receives).

Observation feeds the guard, never the other way: error results are NOT
observed, so a hallucinated name echoed in an environment error cannot
whitelist itself. Membership is deliberately generous (substring of the
observed text counts as known) — a false block corrupts an episode, a missed
block costs nothing.

Switches are read from ``$SWAYBOT_TAU3_CALL_GUARD`` (comma separated; "all"
enables everything; unset/empty = all off; unknown tokens raise, so a typo
can never silently disable the guard). The official stack is byte-identical
when the variable is unset.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

GUARD_ENV_VAR = "SWAYBOT_TAU3_CALL_GUARD"
SWITCHES = ("ids", "names", "give")

# Wrapper calls whose target tool name the ``names`` switch validates.
WRAPPER_NAME_KEYS = {
    "unlock_discoverable_agent_tool": "agent_tool_name",
    "call_discoverable_agent_tool": "agent_tool_name",
    "give_discoverable_user_tool": "discoverable_tool_name",
    "call_discoverable_user_tool": "discoverable_tool_name",
}

# Observed text is scanned for ID-shaped tokens (>=5 chars, some digit) and
# for tool-name-shaped tokens to list in error messages. Generous by design.
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{4,}")
_NUMBERED_TOOL_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{3,4}\b")
_SIGNATURE_TOOL_RE = re.compile(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)*)\s*\(")

_MAX_CANDIDATES = 12


def enabled_switches(raw: str | None = None) -> frozenset[str]:
    """Parse the switch list; raise on unknown tokens (fail fast on typos)."""
    if raw is None:
        raw = os.environ.get(GUARD_ENV_VAR, "")
    parts = {p.strip().lower() for p in raw.split(",") if p.strip()}
    if "all" in parts:
        return frozenset(SWITCHES)
    unknown = parts - set(SWITCHES)
    if unknown:
        raise ValueError(
            f"unknown {GUARD_ENV_VAR} switches {sorted(unknown)}; "
            f"valid: {list(SWITCHES)} or 'all'"
        )
    return frozenset(parts)


def walk_id_values(obj):
    """Yield (key, value) for every ``*_id`` argument, descending into the
    ``arguments`` JSON strings that carry the inner args of wrapper calls."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_l = str(key).lower()
            if isinstance(value, str) and key_l == "arguments":
                try:
                    yield from walk_id_values(json.loads(value))
                except json.JSONDecodeError:
                    pass
            elif key_l.endswith("_id") and isinstance(value, (str, int, float)) and str(value).strip():
                yield key_l, str(value).strip()
            elif isinstance(value, (dict, list)):
                yield from walk_id_values(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk_id_values(value)


@dataclass
class GuardBlock:
    """A blocked call, with everything needed to render the error text."""

    switch: str
    tool: str
    value: str = ""
    key: str = ""
    candidates: tuple[str, ...] = field(default_factory=tuple)


class SessionGuard:
    """Per-episode observed-text state plus the three checks.

    One instance per task (kept on the adapter state). ``observe`` feeds it
    everything the agent legitimately sees; ``check_call`` returns a
    ``GuardBlock`` (or None); ``strip_give_arguments`` rewrites give calls.
    With no switches enabled it is inert: ``check_call`` always returns None.
    """

    def __init__(self, switches: frozenset[str] = frozenset()) -> None:
        self.switches = frozenset(switches)
        self._observed: list[str] = []
        self._observed_lower = ""
        self._seen_ids: dict[str, set[str]] = {}  # key -> original-case values
        self._seen_lower: set[str] = set()
        self._known_names: set[str] = set()
        self.give_strips = 0

    # -- observation ------------------------------------------------------

    def observe(self, text: str, *, is_error: bool = False) -> None:
        """Record a tool result / user message as known context.

        Error results are ignored: their text echoes the failed attempt and
        must not whitelist the very value that failed.
        """
        if is_error or not text:
            return
        self._observed.append(text)
        self._observed_lower = "\n".join(self._observed).lower()
        self._seen_lower.update(
            t.lower() for t in _TOKEN_RE.findall(text) if any(c.isdigit() for c in t)
        )
        self._known_names.update(t.lower() for t in _NUMBERED_TOOL_RE.findall(text))
        self._known_names.update(m.lower() for m in _SIGNATURE_TOOL_RE.findall(text))
        try:
            doc = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return
        if isinstance(doc, (dict, list)):
            for key, value in walk_id_values(doc):
                self._seen_ids.setdefault(key, set()).add(value)
                self._seen_lower.add(value.lower())

    # -- checks -----------------------------------------------------------

    def _id_candidates(self, key: str) -> tuple[str, ...]:
        values = self._seen_ids.get(key) or set()
        if not values:
            for pool in self._seen_ids.values():
                values = values | pool
        return tuple(sorted(values)[:_MAX_CANDIDATES])

    def known_tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._known_names)[:_MAX_CANDIDATES])

    def has_seen(self, value: str) -> bool:
        """True if *value* was ever observed (ids membership probe, used by
        the offline replay and tests)."""
        low = str(value).strip().lower()
        return low in self._seen_lower or low in self._observed_lower

    def check_call(self, tool_name: str, args: dict) -> GuardBlock | None:
        """Return a GuardBlock if the call must not reach the environment."""
        if "names" in self.switches:
            name_key = WRAPPER_NAME_KEYS.get(tool_name)
            if name_key:
                target = str((args or {}).get(name_key) or "").strip()
                if target and target.lower() not in self._observed_lower:
                    return GuardBlock(
                        "names", tool_name, value=target,
                        candidates=self.known_tool_names(),
                    )
        if "ids" in self.switches and tool_name != "give_discoverable_user_tool":
            # give's optional arguments describe the USER's future call, not a
            # claim by the agent, so give is exempt from the ids check.
            for key, value in walk_id_values(args or {}):
                low = value.lower()
                if low in self._seen_lower or low in self._observed_lower:
                    continue
                return GuardBlock(
                    "ids", tool_name, value=value, key=key,
                    candidates=self._id_candidates(key),
                )
        return None

    def strip_give_arguments(self, tool_name: str, args: dict) -> tuple[dict, bool]:
        """Drop the ``arguments`` key from give calls when the switch is on."""
        if (
            "give" in self.switches
            and tool_name == "give_discoverable_user_tool"
            and isinstance(args, dict)
            and "arguments" in args
        ):
            stripped = {k: v for k, v in args.items() if k != "arguments"}
            self.give_strips += 1
            return stripped, True
        return args, False


# ---------------------------------------------------------------------------
# Process-level per-task counters (same pattern as adapter.MODEL_FAILURES:
# runners drive tasks sequentially in one process and take the counts after
# each task).
# ---------------------------------------------------------------------------
GUARD_COUNTS: dict[str, dict[str, int]] = {}


def record_guard_event(task_id: str, switch: str, *, action: str = "block", **detail) -> None:
    """Count one guard intervention for *task_id* and log it (observability)."""
    from swaybot.logging import log_event

    key = task_id or "<unknown>"
    slot = GUARD_COUNTS.setdefault(key, {})
    slot[switch] = slot.get(switch, 0) + 1
    log_event("tau3.call_guard", task=key, switch=switch, action=action, **detail)


def take_guard_counts(task_id: str = "") -> dict[str, int]:
    """Return and reset the guard counts for *task_id* (runner-side)."""
    return GUARD_COUNTS.pop(task_id or "<unknown>", {})
