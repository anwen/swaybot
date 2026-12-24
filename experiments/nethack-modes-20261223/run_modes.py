#!/usr/bin/env python3
"""Unified runner for the NetHack decision-mode ablation.

Turns the one-off hardcalc result (7-step Wield win, 2026-10-31, only
recorded as a log line in run-wield-calc.log -- the script itself was
never committed) into a reproducible module + runner, and adds the
missing arms needed to answer: with spatial computation outsourced to
code (calc mode), how far does glm-5.3-flash's MiniHack capability
window extend beyond the 3 PASS families of the corrected 2026-10-30
census?

Modes (shared env stepping + bookkeeping, per-step records):
  perception        model reads the ASCII map and counts cells itself
                    (census baseline; ~45% output-parse failures)
  perception_fewshot  perception + a few reply-format examples in the
                    prompt (tests the unverified "format discipline"
                    prediction from the Wield chapter of the old report)
  calc              harness computes navigation (benchmarks/nethack/
                    navigation.py): each step the prompt states where
                    the target is and the suggested next step; the model
                    only makes semantic decisions (pickup / wield letter /
                    [ynq] ...). On a parse failure the model's answer is
                    replaced by the computed direction (this is what the
                    original hardcalc run did: steps 1-3 model moves,
                    step 4 '(fallback->nav)').
  codemode          model writes Python per step, sandboxed by the
                    run_codemode.py sandbox (imported from the 20261028
                    experiment dir, read-only reuse)

Invalid episodes: every brain.think() call receives a metadata dict;
LLMBrain sets metadata["model_failed"]=True when the model call itself
failed after retries (infrastructure, not a model decision). An episode
with any such step is marked invalid and re-run (same seed) at most 2
times; it never enters win-rate denominators. A model answer that
parses to no action is an ordinary (valid) failure.

Records (append-only JSONL, resumable):
  results-modes.jsonl  one line per episode, dedup key (mode, task, ep)
  steps-modes.jsonl    one line per step (raw model output, parsed
                       action, fallback flag and reason, model error,
                       model_failed flag, elapsed); analysis groups by
                       run_id+attempt and uses the latest complete
                       episode per key

Offline use (no API): --brain scripted runs a deterministic
message-driven policy through the SAME code path as the LLM.

Usage:
  $PY run_modes.py --modes calc --tasks MiniHack-Wield-Fixed-v0 \
      --episodes 4 --max-steps 60 --brain llm
  $PY run_modes.py --brain scripted --modes calc \
      --tasks MiniHack-Wield-Fixed-v0 --episodes 2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path

RUN_DIR = Path(__file__).parent
REPO = RUN_DIR.parents[1]
sys.path.insert(0, str(REPO))
OLD_RUN_DIR = RUN_DIR.parent / "nethack-20261028"  # read-only reuse
sys.path.insert(0, str(OLD_RUN_DIR))

from benchmarks.nethack.adapter import (  # noqa: E402
    DIRECTION_WORDS,
    MOVE_NAMES,
    build_action_map,
    make_env,
    parse_action,
    render_observation,
)
from benchmarks.nethack.navigation import (  # noqa: E402
    DELTAS,
    NavInfo,
    Navigator,
    describe_found,
)
from _env import load_env  # noqa: E402

# codemode sandbox (reused, not copied, from the 20261028 experiment)
from run_codemode import _run_code, CODE_TEMPLATE  # noqa: E402

MODES = ("perception", "perception_fewshot", "calc", "codemode")

# identifies this invocation's records in the JSONL files (analysis
# groups by run_id and takes the latest complete episode per key)
_CURRENT_RUN_ID = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]

MAX_ATTEMPTS = 3  # 1 initial try + 2 re-runs for invalid (infra) episodes
# thinking-trap fix (AGENTS.md): 1024 let reasoning eat the output budget
# -- 19% of pilot@1024 steps returned empty raw. All modes run at 4096 so
# perception failures are attributable to the model itself.
LLM_MAX_TOKENS = 4096

# --- task configs ---------------------------------------------------------
# symbols: glyph(s) the navigator routes to. Staircase exit is '>'; the
# '<' under the spawn tile is the ENTRY stairs and only shows after the
# agent steps off it, so it must NOT be in the target set.
# semantic_rules: the ONLY decisions the model owns in calc mode.
# phases: optional multi-target sequence (e.g. KeyRoom key -> door ->
# stairs); advance rules are checked each step (PhaseTracker below).

COMPARISON_TASKS = ["MiniHack-Wield-Fixed-v0", "MiniHack-Eat-v0",
                    "MiniHack-Corridor-R2-v0", "MiniHack-Room-5x5-v0"]

# glyph that can never appear in chars -- "no navigation target" tasks
NO_TARGET = "\x00"

CENSUS_TASKS = [
    # family label, task id
    ("ClosedDoor", "MiniHack-ClosedDoor-v0"),
    ("HideNSeek", "MiniHack-HideNSeek-v0"),
    ("Zap", "MiniHack-Zap-Fixed-v0"),
    ("Wear", "MiniHack-Wear-Fixed-v0"),
    ("PutOn", "MiniHack-PutOn-Fixed-v0"),
    ("Read", "MiniHack-Read-Fixed-v0"),
    ("Sink", "MiniHack-Sink-Fixed-v0"),
    ("River", "MiniHack-River-Narrow-v0"),
    ("CorridorBattle", "MiniHack-CorridorBattle-v0"),
    ("MazeWalk-9x9", "MiniHack-MazeWalk-9x9-v0"),
    ("KeyRoom", "MiniHack-KeyRoom-Fixed-S5-v0"),
    ("WoD", "MiniHack-WoD-Easy-Restricted-v0"),
    ("Quest", "MiniHack-Quest-Easy-v0"),
    ("Room-Trap", "MiniHack-Room-Trap-5x5-v0"),
    ("MazeWalk-Mapped", "MiniHack-MazeWalk-Mapped-9x9-v0"),
]

TASK_CONFIGS = {
    # ---- comparison tasks ----
    "MiniHack-Wield-Fixed-v0": {
        "symbols": ")",
        "label": "weapon",
        "goal": "Pick up the weapon (')') and wield it to win.",
        "semantic_rules": [
            "When the harness says you are on the weapon tile, reply 'pickup'.",
            "After a pickup the message shows '<letter> - a <item>'; reply 'w' to wield it.",
            "When asked 'What do you want to wield? [...]', reply with the letter of the new weapon (the slot the pickup message showed).",
        ],
    },
    "MiniHack-Eat-v0": {
        "symbols": "%",
        "label": "food",
        "goal": "Eat the food ('%') to win.",
        "semantic_rules": [
            "When the harness says you are on the food tile, reply 'eat' (no pickup needed).",
            "When asked 'eat it? [ynq]' or any [ynq] question, reply 'yes'.",
        ],
    },
    "MiniHack-Corridor-R2-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Reach the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
            "If a closed door ('+') blocks the way, reply 'open'.",
        ],
    },
    "MiniHack-Room-5x5-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Reach the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
        ],
    },
    "MiniHack-Room-Trap-5x5-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Reach the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
        ],
    },
    "MiniHack-MazeWalk-Mapped-9x9-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Navigate the maze to the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
        ],
    },
    "MiniHack-MazeWalk-9x9-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Navigate the dark maze to the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
        ],
    },
    # ---- census-only families ----
    "MiniHack-ClosedDoor-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Reach the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
            "If a closed door ('+') blocks the way, reply 'open'.",
        ],
    },
    "MiniHack-HideNSeek-v0": {
        # survival task: no navigation target; the harness keeps the
        # agent wandering (frontier exploration) while the model decides
        "symbols": NO_TARGET,
        "label": "target (there is none -- you must survive)",
        "goal": "Survive and stay away from the seeker.",
        "semantic_rules": [
            "There is nothing to pick up and no staircase. Just reply 'go'.",
        ],
    },
    "MiniHack-Zap-Fixed-v0": {
        "symbols": "/",
        "label": "wand",
        "goal": "Zap the wand of enlightenment ('/') at yourself to win.",
        "semantic_rules": [
            "When the harness says you are on the wand tile (or the message shows 'You see here'), reply 'pickup'.",
            "After a pickup (message '<letter> - a wand ...'), reply 'zap'.",
            "When asked 'In what direction?', reply 'itself' (zap yourself).",
        ],
    },
    "MiniHack-Wear-Fixed-v0": {
        "symbols": "[",
        "label": "armor",
        "goal": "Pick up the armor ('[') and wear it to win.",
        "semantic_rules": [
            "When the harness says you are on the armor tile (or the message shows 'You see here'), reply 'pickup'.",
            "After a pickup (message '<letter> - a robe ...'), reply 'wear'.",
            "When asked 'What do you want to wear? [...]', reply with the armor's inventory letter (the slot the pickup message showed).",
        ],
    },
    "MiniHack-PutOn-Fixed-v0": {
        "symbols": '"',
        "label": "amulet",
        "goal": "Pick up the amulet ('\"') and put it on to win.",
        "semantic_rules": [
            "When the harness says you are on the amulet tile (or the message shows 'You see here'), reply 'pickup'.",
            "After a pickup (message '<letter> - an amulet ...'), reply 'put on'.",
            "When asked 'What do you want to put on? [...]', reply with the amulet's inventory letter (the slot the pickup message showed).",
        ],
    },
    "MiniHack-Read-Fixed-v0": {
        "symbols": "?",
        "label": "scroll",
        "goal": "Pick up the scroll ('?') and read it to win.",
        "semantic_rules": [
            "When the harness says you are on the scroll tile (or the message shows 'You see here'), reply 'pickup'.",
            "After a pickup (message '<letter> - a scroll ...'), reply 'read'.",
        ],
    },
    "MiniHack-Sink-Fixed-v0": {
        "symbols": "_",
        "label": "sink",
        "goal": "Quaff from the sink ('_') to win.",
        "semantic_rules": [
            "You cannot stand on a sink; get next to it (the harness handles this).",
            "When the harness says the sink is 1 step away, reply 'quaff'.",
            "When asked 'In what direction?', reply with the direction toward the sink (the harness line tells you the next step).",
        ],
    },
    "MiniHack-River-Narrow-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Cross the river and reach the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
        ],
    },
    "MiniHack-CorridorBattle-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Fight through the corridor (giant rats) and reach the staircase down ('>') to win.",
        "semantic_rules": [
            "To attack an adjacent monster, reply with the direction toward it (e.g. 'east').",
            "Reply 'yes' to any [ynq] question.",
        ],
    },
    "MiniHack-KeyRoom-Fixed-S5-v0": {
        "goal": "Pick up the key ('('), unlock the locked door ('+'), then reach the staircase to win.",
        "semantic_rules": [
            "When the harness says you are on the key tile (or the message shows 'You see here'), reply 'pickup'.",
            "When the harness says the locked door is 1 step away, reply 'apply' (you carry the key).",
            "When asked any [ynq] question, reply 'yes'.",
            "Then just reach the staircase; navigation is automatic.",
        ],
        # Full 3-phase intent: key -> locked door -> staircase ('<' --
        # the exit renders '<'; '>' never renders anywhere, verified
        # over 10 seeds x 60 exploration steps). The family is
        # UNWINNABLE in this minihack build: (1) the env's auto-unlock
        # override matches "key" case-sensitively against the inventory
        # line "The Master Key of Thievery" (base.py key_in_inventory
        # -- never matches); (2) the manual unlock goes through an
        # apply-inventory menu whose slot answers are not in this
        # env's restricted action space, and while the menu is open the
        # chars observation shows menu text instead of the map. The
        # census therefore expects KeyRoom to fail for env-side reasons
        # (documented in REPORT.md); PhaseTracker is exercised and
        # offline-verified up to the door phase.
        "phases": [
            {"symbols": "(", "label": "key",
             "advance": {"message_regex": r"\b[a-z] - "}},
            {"symbols": "+", "label": "locked door",
             "advance": {"on_glyph_absent": "+"}},
            {"symbols": "<", "label": "staircase"},
        ],
    },
    "MiniHack-WoD-Easy-Restricted-v0": {
        # the minotaur is a NetHack humanoid: the env renders it 'H'. This
        # entry targeted 'M' until 2026-12-24, so the navigator never found
        # the target, the harness line said "no minotaur in sight" while
        # 'H' sat eight tiles down the row, and calc lost 0/6 on the family
        # (probe_wod.py replays those episodes step by step).
        "symbols": "H",
        "label": "minotaur",
        "goal": "Zap the minotaur ('H') with the wand of death (auto-picked up) to win.",
        "semantic_rules": [
            "You already carry the wand of death (the spawn message showed its slot letter, e.g. 'f - an iridium wand.').",
            "When you see the minotaur ('H') in the harness line, reply 'zap'.",
            "When asked which item to zap, reply with the wand's inventory letter from the message (e.g. 'f').",
            "When asked 'In what direction?', reply with the direction toward the minotaur (the harness line tells you the next step).",
        ],
    },
    "MiniHack-Quest-Easy-v0": {
        "symbols": ">",
        "label": "staircase down",
        "goal": "Explore the quest map and reach the staircase down ('>') to win.",
        "semantic_rules": [
            "Navigation is automatic; only answer questions the game asks (reply 'yes' to any [ynq] question).",
        ],
    },
}


def phases_of(cfg: dict) -> list[dict]:
    """Phase list for a task config (single phase unless cfg["phases"])."""
    if "phases" in cfg:
        return cfg["phases"]
    return [{"symbols": cfg["symbols"], "label": cfg["label"]}]


class PhaseTracker:
    """Deterministic multi-phase target sequence (KeyRoom: key -> locked
    door -> stairs). The advance rule is checked each step against the
    game message and the glyph at the routed target tile.

    Advance rule types:
      message_regex   game message matches (e.g. a pickup confirmation)
      on_glyph_not    the glyph at the routed target tile changed away
                      from the given set
      on_glyph_absent the given glyph was present in view at least once
                      and is now gone entirely (e.g. '+' door opened into
                      '|'/'.' -- which find_targets can no longer route
                      to); requires having seen it, so an out-of-view
                      door cannot trigger a premature advance
    """

    def __init__(self, phases: list[dict]):
        self.phases = phases
        self.idx = 0
        self._glyph_seen = False

    @property
    def current(self) -> dict:
        return self.phases[self.idx]

    @property
    def symbols(self) -> str:
        return self.current["symbols"]

    @property
    def label(self) -> str:
        return self.current["label"]

    def maybe_advance(self, nav_info: NavInfo, chars,
                      message: str) -> str | None:
        """Advance one phase if the rule fires; returns the reason."""
        rule = self.current.get("advance")
        if rule is None:
            return None
        reason = None
        if "message_regex" in rule and re.search(rule["message_regex"],
                                                 message):
            reason = "message"
        elif ("on_glyph_not" in rule and nav_info.target is not None):
            tx, ty = nav_info.target
            if chr(int(chars[ty][tx])) not in rule["on_glyph_not"]:
                reason = "glyph_changed"
        elif "on_glyph_absent" in rule:
            from benchmarks.nethack.navigation import find_targets
            present = bool(find_targets(chars, rule["on_glyph_absent"]))
            if present:
                self._glyph_seen = True
            elif self._glyph_seen:
                reason = "glyph_absent"
        if reason is not None and self.idx < len(self.phases) - 1:
            self.idx += 1
            self._glyph_seen = False
            return reason
        return None


# --- scripted brain (offline verification, no API) -------------------------


class ScriptedBrain:
    """Deterministic stand-in for LLMBrain.

    rules: list of (substring, response) checked in order against the
    game-state lines of the prompt (the NAVIGATION line + the game
    message -- NOT the instruction text, which quotes these patterns as
    guidance for the model); a rule may be a callable receiving this
    brain. The first match wins; no match -> default_answer (something
    parse_action rejects, so calc mode exercises its navigation
    fallback -- exactly what the chatty-model failure mode did in the
    original runs).
    think() mirrors LLMBrain.think()'s contract:
      perception dict with messages; returns {"name": "final_answer",
      "args": {"answer": ...}}; accepts and ignores metadata.
    """

    def __init__(self, rules, default_answer="move on"):
        self.rules = list(rules)
        self.default_answer = default_answer
        self.slot_letter: str | None = None  # remembered pickup slot
        self.last_next_word: str | None = None  # nav's suggested step

    @staticmethod
    def _game_state_lines(prompt: str) -> str:
        """Extract 'NAVIGATION: ...' + 'Last message: ...' from a calc
        prompt; fall back to the whole prompt for other formats."""
        nav = ""
        m = re.search(r"^NAVIGATION: (.*)$", prompt, re.MULTILINE)
        if m:
            nav = m.group(1) + "\n"
        m = re.search(r"^Last message: (.*)$", prompt, re.MULTILINE)
        msg = m.group(1) if m else ""
        if nav or msg:
            return nav + msg
        return prompt

    def think(self, perception, available_tools, metadata=None, **kwargs):
        text = self._game_state_lines(perception["messages"][0]["content"])
        # remember the inventory slot the pickup message revealed
        m = re.search(r"\b([a-z]) - ", text)
        if m:
            self.slot_letter = m.group(1)
        m = re.search(r"next step: (\w+)", text)
        if m:
            self.last_next_word = m.group(1)
        for pattern, response in self.rules:
            if isinstance(pattern, str) and pattern in text:
                answer = response(self) if callable(response) else response
                return {"name": "final_answer", "args": {"answer": answer}}
        return {"name": "final_answer", "args": {"answer": self.default_answer}}


def _slot_of(brain: ScriptedBrain) -> str:
    return brain.slot_letter or "a"


def wield_script_rules():
    """Message-driven policy for MiniHack-Wield-Fixed (the decisions the
    real model got right in the 7-step run: pickup -> w -> slot letter)."""
    return [
        ("What do you want to wield", _slot_of),
        (" - a ", "w"),  # "<slot> - a dagger" = just picked up; wield now
        ("you are on the weapon tile", "pickup"),
        ("You see here", "pickup"),
        ("[ynq]", "yes"),
        ("In what direction", "north"),
    ]


def eat_script_rules():
    return [
        ("eat it?", "y"),
        ("you are on the food tile", "eat"),
        ("[ynq]", "yes"),
        ("In what direction", "north"),
    ]


def keyroom_script_rules():
    return [
        ("you are on the key tile", "pickup"),
        ("You see here", "pickup"),
        ("locked door '+' is 1 ", "apply"),  # adjacent: try to unlock
        ("[ynq]", "yes"),
        ("In what direction", "north"),
    ]


def zap_script_rules():
    return [
        ("What do you want to zap", _slot_of),  # menu: pick the wand
        ("In what direction", "itself"),
        (" - ", "zap"),  # "<slot> - a wand ..." = picked up; zap now
        ("you are on the wand tile", "pickup"),
        ("You see here", "pickup"),
        ("[ynq]", "yes"),
    ]


def wear_script_rules():
    return [
        ("What do you want to wear", _slot_of),
        (" - ", "wear"),  # "<slot> - a robe ..." = picked up; wear now
        ("you are on the armor tile", "pickup"),
        ("You see here", "pickup"),
        ("[ynq]", "yes"),
        ("In what direction", "north"),
    ]


def puton_script_rules():
    return [
        ("What do you want to put", _slot_of),
        (" - ", "put on"),  # "<slot> - an amulet ..." = picked up; put on
        ("you are on the amulet tile", "pickup"),
        ("You see here", "pickup"),
        ("[ynq]", "yes"),
        ("In what direction", "north"),
    ]


def read_script_rules():
    return [
        ("What do you want to read", _slot_of),  # menu: pick the scroll
        (" - ", "read"),  # "<slot> - a scroll ..." = picked up; read now
        ("you are on the scroll tile", "pickup"),
        ("You see here", "pickup"),
        ("[ynq]", "yes"),
        ("In what direction", "north"),
    ]


def sink_script_rules():
    return [
        ("In what direction", lambda b: b.last_next_word or "west"),
        ("sink '_' is 1 ", "quaff"),  # adjacent: quaff toward the sink
        ("[ynq]", "yes"),
    ]


def wod_script_rules():
    return [
        ("In what direction", lambda b: b.last_next_word or "east"),
        ("What do you want to zap", _slot_of),  # menu: wand slot letter
        ("minotaur", "zap"),
        ("[ynq]", "yes"),
    ]


def passive_script_rules():
    """No semantic decisions needed; navigation does everything."""
    return [("In what direction", "north")]


SCRIPTED_POLICIES = {
    "MiniHack-Wield-Fixed-v0": wield_script_rules,
    "MiniHack-Eat-v0": eat_script_rules,
    "MiniHack-KeyRoom-Fixed-S5-v0": keyroom_script_rules,
    "MiniHack-Zap-Fixed-v0": zap_script_rules,
    "MiniHack-Wear-Fixed-v0": wear_script_rules,
    "MiniHack-PutOn-Fixed-v0": puton_script_rules,
    "MiniHack-Read-Fixed-v0": read_script_rules,
    "MiniHack-Sink-Fixed-v0": sink_script_rules,
    "MiniHack-WoD-Easy-Restricted-v0": wod_script_rules,
}

# --- prompts ---------------------------------------------------------------

FEWSHOT_BLOCK = (
    "\nReply format examples (reply with exactly one token):\n"
    "  east   <- step one tile east\n"
    "  pickup <- pick up what is on your tile\n"
    "  yes    <- answer a [ynq] question\n"
    "  f      <- choose item f when the game lists 'f - a dagger'\n"
)


def perception_prompt(r, cfg, history, fewshot: bool) -> str:
    hint = ", ".join(MOVE_NAMES) + ", pickup, eat, open, wield"
    prompt = (
        f"You are playing NetHack. {cfg['goal']} "
        "The map is ASCII: '@' is you, '.' floor, '#' corridor, '-'/'|' wall, "
        "'+' closed door, '%' food, ')' weapon, '>' staircase down. "
        "You see the map every step.\n"
        f"Current map:\n{r['map']}\n"
        f"Last message: {r['message']}\n"
        f"HP: {r['hp']} | position: ({r['x']},{r['y']})\n"
        f"Actions: {hint}.\n"
        "READ the game message: if it asks a question ([ynq] or item choice), "
        "answer it (e.g. 'yes' or the item letter) instead of moving.\n"
        "Choose ONE action. Reply with exactly one action word, or a single "
        "letter if the game asks for an item choice. Do not explain."
    )
    if fewshot:
        prompt += FEWSHOT_BLOCK
    if history:
        prompt += ("\nRecent actions (do not repeat failing ones):\n"
                   + "\n".join(history[-8:]))
    return prompt


def calc_prompt(r, nav_info, label, cfg) -> str:
    rules = "\n".join(f"  - {rule}" for rule in cfg["semantic_rules"])
    if nav_info.reason == "found":
        nav_line = describe_found(nav_info, label)
    else:
        nav_line = Navigator().describe(nav_info, label)
    return (
        f"You are playing NetHack. {cfg['goal']} "
        "You do NOT need to read the map or count cells: the harness "
        "computes navigation for you and moves you automatically.\n"
        f"NAVIGATION: {nav_line}\n"
        f"Last message: {r['message']}\n"
        f"HP: {r['hp']} | position: ({r['x']},{r['y']})\n"
        "Your ONLY job is the semantic decisions:\n"
        f"{rules}\n"
        "When no decision is needed, reply 'go' and the harness will keep "
        "moving you. Reply with exactly one word or letter, nothing else."
    )


CODEMODE_GOAL = ("Reach the staircase ('>'). If the message asks a question, "
                 "answer it ('yes' / item letter).")

# --- episode runner --------------------------------------------------------


def _answer_of(action: dict) -> tuple[str, str | None]:
    """(answer, model_error) from a brain.think() return value."""
    if action.get("name") != "final_answer":
        return "", f"no_final_answer:{action.get('name')}"
    answer = str(action.get("args", {}).get("answer", ""))
    if not answer.strip():
        return "", "empty_answer"
    return answer, None


def run_episode(task_id: str, mode: str, brain, *, max_steps: int, seed: int,
                on_step=None, llm_max_tokens: int | None = None) -> dict:
    """One episode of one mode. Returns the episode record; per-step
    records are handed to on_step(record_dict) when given."""
    cfg = TASK_CONFIGS[task_id]
    tracker = PhaseTracker(phases_of(cfg))
    env = make_env(task_id, seed=seed)
    action_map = build_action_map(env)
    obs, _ = env.reset()
    nav = Navigator()
    history: list[str] = []
    visited: set[tuple[int, int]] = set()
    total_reward = 0.0
    parse_failures = fallbacks = model_errors = model_failed_steps = 0
    terminal_reward = 0.0
    done = truncated = False
    step = 0
    run_id = getattr(brain, "run_id", None) or _CURRENT_RUN_ID
    try:
        while step < max_steps and not (done or truncated):
            r = render_observation(obs)
            visited.add((r["x"], r["y"]))
            step_record = {"type": "step", "mode": mode, "task": task_id,
                           "ep": None, "seed": seed, "step": step,
                           "phase": tracker.idx, "run_id": run_id,
                           "max_tokens": llm_max_tokens}
            if mode == "calc":
                nav_info = nav.update(obs["chars"], r["x"], r["y"],
                                      tracker.symbols)
                advance = tracker.maybe_advance(nav_info, obs["chars"],
                                                r["message"])
                if advance is not None:
                    nav.clear_target()
                    nav_info = nav.update(obs["chars"], r["x"], r["y"],
                                          tracker.symbols)
                    step_record["phase_advance"] = advance
                prompt = calc_prompt(r, nav_info, tracker.label, cfg)
            elif mode == "codemode":
                prompt = CODE_TEMPLATE.format(
                    moves=", ".join(MOVE_NAMES),
                    extra=", pickup, wield('w'), eat, open",
                    message=r["message"][:120],
                    goal=cfg["goal"],
                )
            else:
                prompt = perception_prompt(r, cfg, history,
                                           fewshot=(mode == "perception_fewshot"))
            perception = {
                "task": "nethack",
                "step": step,
                "max_steps": max_steps,
                "messages": [{"role": "user", "content": prompt}],
                "tool_descriptions": [],
            }
            t0 = time.monotonic()
            call_info: dict = {}
            try:
                action = brain.think(perception, ["final_answer"],
                                     metadata=call_info)
                error = None
            except Exception as exc:  # model failure is a record, not a crash
                action = {}
                error = f"{type(exc).__name__}: {str(exc)[:120]}"
            answer, answer_error = _answer_of(action)
            error = error or answer_error
            elapsed = time.monotonic() - t0

            # infrastructure failure, not a model decision (LLMBrain sets
            # this after exhausting retries); invalidates the episode
            step_failed = bool(call_info.get("model_failed"))
            if step_failed:
                model_failed_steps += 1
                answer = ""
            step_record["raw"] = answer[:300]
            step_record["model_error"] = error
            step_record["model_failed"] = step_failed
            step_record["elapsed_s"] = round(elapsed, 2)
            if error and not step_failed:
                model_errors += 1

            act: int | None
            if step_failed:
                act = None  # infra failure: neutral wait for this step
            elif mode == "codemode":
                code = answer
                if "```" in code:
                    parts = code.split("```")
                    code = parts[1] if len(parts) > 1 else code
                    if code.startswith("python"):
                        code = code[6:]
                out = _run_code(code, obs["chars"], obs["blstats"],
                                r["message"], visited)
                step_record["code_result"] = out[:80]
                act = parse_action(out, action_map, last_message=r["message"])
            else:
                act = parse_action(answer, action_map, last_message=r["message"])

            fallback_reason = None
            if act is None:
                if not step_failed:
                    parse_failures += 1
                if (mode == "calc" and nav_info.next_word is not None
                        and DIRECTION_WORDS.get(nav_info.next_word) is not None):
                    # the original hardcalc fallback: use the computed move
                    act = action_map.get(DIRECTION_WORDS[nav_info.next_word])
                    fallback_reason = "nav"
                if act is None:
                    act = action_map.get(".")  # neutral wait
                    fallback_reason = fallback_reason or "wait"
                    if act is None:
                        # some action sets have no '.' (e.g. KeyRoom):
                        # deterministic first action instead of crashing
                        act = min(action_map.values())
                        fallback_reason = "wait(no-dot:first-action)"
                fallbacks += 1
                step_record["fallback"] = True
                step_record["fallback_reason"] = fallback_reason
            else:
                step_record["fallback"] = False

            step_record["action"] = (
                answer.strip()[:40] if not step_record.get("fallback")
                else f"fallback:{fallback_reason}")
            step_record["nav_reason"] = (
                nav_info.reason if mode == "calc" else None)

            obs, reward, done, truncated, _ = env.step(act)
            total_reward += reward
            terminal_reward = reward

            if (mode == "calc" and not step_record["fallback"]
                    and nav_info.next_word is not None):
                move_char = DIRECTION_WORDS.get(nav_info.next_word)
                intended_idx = action_map.get(move_char) if move_char else None
                # only a step that actually attempted the nav move counts
                # as a blocked tile; waits / semantic actions do not
                if intended_idx is not None and act == intended_idx:
                    b2 = obs["blstats"]
                    landed = (int(b2[0]), int(b2[1])) != (r["x"], r["y"])
                    if not landed:
                        dx, dy = DELTAS[nav_info.next_word]
                        nav.mark_blocked(r["x"] + dx, r["y"] + dy)
                        step_record["move_failed"] = True

            msg2 = bytes(obs["message"]).decode("ascii", errors="replace")
            msg2 = msg2.replace("\x00", " ").strip()[:80]
            history.append(f"step{step}: {answer.strip()[:20]} -> {msg2 or 'moved'}")
            if on_step is not None:
                on_step(step_record)
            step += 1
    finally:
        env.close()
    success = bool(done and total_reward > 0)
    win_terminal = bool(done and terminal_reward >= 0.9)
    return {
        "type": "episode", "mode": mode, "task": task_id,
        "ep": None, "seed": seed, "success": success,
        "win_terminal": win_terminal, "steps": step,
        "total_reward": round(total_reward, 3),
        "parse_failures": parse_failures, "fallbacks": fallbacks,
        "model_errors": model_errors,
        "model_failed_steps": model_failed_steps,
        "invalid": model_failed_steps > 0,
        "run_id": run_id,
        "max_steps": max_steps,
        "max_tokens": llm_max_tokens,
    }


# --- resumable JSONL output -------------------------------------------------


def _existing_episode_keys(path: Path) -> set[tuple[str, str, int, int]]:
    """Dedup key includes the seed: different experiment rounds reuse
    (mode, task, ep) with different seeds (e.g. pilot@1024 seeds 2100+
    vs the 4096 comparison seeds 2300+) and must not collide."""
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "episode":
            keys.add((rec["mode"], rec["task"], rec["ep"], rec["seed"]))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", default=list(COMPARISON_TASKS))
    ap.add_argument("--census", action="store_true",
                    help="run the census-only families (each 2 episodes)")
    ap.add_argument("--modes", nargs="+", default=["calc"],
                    choices=MODES)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--base-seed", type=int, default=2000,
                    help="episode i uses seed base_seed+i (layout pinned "
                         "per seed via MiniHack seeds=[...])")
    ap.add_argument("--brain", choices=("llm", "scripted"), default="llm",
                    help="scripted = offline deterministic policy, no API")
    ap.add_argument("--out-dir", default=str(RUN_DIR))
    ap.add_argument("--force", action="store_true",
                    help="re-run episodes even if a record exists")
    args = ap.parse_args()

    tasks = list(args.tasks)
    episodes_per_task = {t: args.episodes for t in tasks}
    base_seeds = {t: args.base_seed for t in tasks}
    if args.census:
        for _fam, tid in CENSUS_TASKS:
            if tid not in episodes_per_task:
                tasks.append(tid)
                episodes_per_task[tid] = 2
                base_seeds[tid] = 2200

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results-modes.jsonl"
    steps_path = out_dir / "steps-modes.jsonl"

    if args.brain == "llm":
        load_env()
        from swaybot.llm_brain import LLMBrain  # noqa: F401 (lazy import)

    done_keys = set() if args.force else _existing_episode_keys(results_path)

    def write_jsonl(path: Path, record: dict) -> None:
        with path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")

    def run_with_retries(task_id, mode, seed, ep, attempt_tag):
        """Run one episode; re-run (same seed) up to MAX_ATTEMPTS-1 times
        when infrastructure failures (model_failed) invalidate it."""
        for attempt in range(MAX_ATTEMPTS):
            if args.brain == "llm":
                # fresh brain per attempt, same usage as run_experiment.py.
                # 4096: 1024 hit the AGENTS.md thinking trap -- reasoning
                # ate the output budget and 19% of pilot@1024 steps came
                # back with empty raw (model_error no_final_answer:echo),
                # which makes perception failures unattributable.
                mode_brain = LLMBrain(temperature=0.0, max_tokens=4096)
            else:
                policy = SCRIPTED_POLICIES.get(task_id, passive_script_rules)
                mode_brain = ScriptedBrain(policy())

            def on_step(rec: dict, _ep: int = ep, _a: int = attempt) -> None:
                rec["ep"] = _ep
                rec["attempt"] = _a
                write_jsonl(steps_path, rec)

            rec = run_episode(task_id, mode, mode_brain,
                              max_steps=args.max_steps,
                              seed=seed, on_step=on_step,
                              llm_max_tokens=(LLM_MAX_TOKENS
                                              if args.brain == "llm"
                                              else None))
            rec["ep"] = ep
            rec["attempt"] = attempt
            rec["attempt_tag"] = attempt_tag
            if not rec["invalid"]:
                return rec
            tail = ("; giving up, recording as invalid"
                    if attempt == MAX_ATTEMPTS - 1
                    else "; re-running same seed")
            print(f"    [invalid] {task_id} ep{ep} attempt {attempt}: "
                  f"{rec['model_failed_steps']} infra-failed step(s){tail}",
                  flush=True)
        return rec

    for mode in args.modes:
        for task_id in tasks:
            if task_id not in TASK_CONFIGS:
                print(f"[skip] no TASK_CONFIGS entry for {task_id}")
                continue
            for ep in range(episodes_per_task[task_id]):
                seed = base_seeds[task_id] + ep
                key = (mode, task_id, ep, seed)
                if key in done_keys:
                    print(f"[resume] {key} already recorded, skip", flush=True)
                    continue
                t0 = time.monotonic()
                rec = run_with_retries(task_id, mode, seed, ep, _CURRENT_RUN_ID)
                write_jsonl(results_path, rec)
                verdict = ("WIN" if rec["success"] else
                           "INVALID" if rec["invalid"] else "loss")
                print(f"[{task_id} {mode} ep{ep}] {verdict} steps={rec['steps']} "
                      f"reward={rec['total_reward']} "
                      f"parse_fail={rec['parse_failures']} "
                      f"fallback={rec['fallbacks']} "
                      f"({time.monotonic()-t0:.0f}s)", flush=True)

    # summary over this file's episode records
    rows = [json.loads(line) for line in results_path.read_text().splitlines()
            if line.strip()]
    episodes = [r for r in rows if r.get("type") == "episode"]
    print("\n==== SUMMARY (results-modes.jsonl) ====")
    by: dict[tuple[str, str], list] = {}
    for r in episodes:
        by.setdefault((r["mode"], r["task"]), []).append(r)
    n_invalid = 0
    for (mode, task), rs in sorted(by.items()):
        valid = [r for r in rs if not r.get("invalid")]
        n_invalid += len(rs) - len(valid)
        wins = sum(1 for r in valid if r["success"])
        avg_steps = (sum(r["steps"] for r in valid) / len(valid)) if valid else 0
        pf = sum(r["parse_failures"] for r in valid)
        fb = sum(r["fallbacks"] for r in valid)
        inv = f" [INVALID {len(rs)-len(valid)}]" if len(rs) > len(valid) else ""
        print(f"{mode:<20} {task:<32} win {wins}/{len(valid)} "
              f"avg_steps={avg_steps:.1f} parse_fail={pf} fallback={fb}{inv}")
    if n_invalid:
        print(f"(invalid episodes excluded from denominators: {n_invalid})")


if __name__ == "__main__":
    main()
