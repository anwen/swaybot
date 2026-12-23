#!/usr/bin/env python3
"""Unified runner for the NetHack decision-mode ablation.

Turns the one-off hardcalc result (7-step Wield win, 2026-10-31, only
recorded as a log line in run-wield-calc.log -- the script itself was
never committed) into a reproducible module + runner, and adds the
missing arms needed to answer: with spatial computation outsourced to
code (calc mode), how far does glm-5.3-flash's MiniHack capability
window extend beyond the 4 PASS families of the 2026-10-30 census?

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

Records (append-only JSONL, resumable):
  results-modes.jsonl  one line per episode, dedup key (mode, task, ep)
  steps-modes.jsonl    one line per step (raw model output, parsed
                       action, fallback flag and reason, model error,
                       elapsed); analysis should group by run_id and use
                       the latest complete episode per key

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
from benchmarks.nethack.navigation import DELTAS, Navigator, describe_found  # noqa: E402
from _env import load_env  # noqa: E402

# codemode sandbox (reused, not copied, from the 20261028 experiment)
from run_codemode import _run_code, CODE_TEMPLATE  # noqa: E402

MODES = ("perception", "perception_fewshot", "calc", "codemode")

# identifies this invocation's records in the JSONL files (analysis
# groups by run_id and takes the latest complete episode per key)
_CURRENT_RUN_ID = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]

# --- task configs ---------------------------------------------------------
# symbols: glyph(s) the navigator routes to. Staircase exit is '>'; the
# '<' under the spawn tile is the ENTRY stairs and only shows after the
# agent steps off it, so it must NOT be in the target set.
# semantic_rules: the ONLY decisions the model owns in calc mode.

TASK_CONFIGS = {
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
}

COMPARISON_TASKS = ["MiniHack-Wield-Fixed-v0", "MiniHack-Eat-v0",
                    "MiniHack-Corridor-R2-v0", "MiniHack-Room-5x5-v0"]

# --- scripted brain (offline verification, no API) -------------------------


class ScriptedBrain:
    """Deterministic stand-in for LLMBrain.

    rules: list of (substring, response) checked in order against the
    game-state lines of the prompt (the NAVIGATION line + the game
    message -- NOT the instruction text, which quotes these patterns as
    guidance for the model); a rule may be a callable returning the
    response. The first match wins; no match -> default_answer
    (something parse_action rejects, so calc mode exercises its
    navigation fallback -- exactly what the chatty-model failure mode
    did in the original runs).
    think() mirrors LLMBrain.think()'s contract:
      perception dict with messages; returns {"name": "final_answer",
      "args": {"answer": ...}}.
    """

    def __init__(self, rules, default_answer="move on"):
        self.rules = list(rules)
        self.default_answer = default_answer
        self.slot_letter: str | None = None  # remembered pickup slot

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
        m = re.search(r"\b([a-z]) - (?:an|a|the) ", text)
        if m:
            self.slot_letter = m.group(1)
        for pattern, response in self.rules:
            if isinstance(pattern, str) and pattern in text:
                answer = response(self) if callable(response) else response
                return {"name": "final_answer", "args": {"answer": answer}}
        return {"name": "final_answer", "args": {"answer": self.default_answer}}


def wield_script_rules():
    """Message-driven policy for MiniHack-Wield-Fixed (the decisions the
    real model got right in the 7-step run: pickup -> w -> slot letter)."""
    return [
        ("What do you want to wield",
         lambda brain: brain.slot_letter or "f"),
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


def passive_script_rules():
    """No semantic decisions needed; navigation does everything."""
    return [("In what direction", "north")]


SCRIPTED_POLICIES = {
    "MiniHack-Wield-Fixed-v0": wield_script_rules,
    "MiniHack-Eat-v0": eat_script_rules,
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


def calc_prompt(r, nav_info, cfg) -> str:
    rules = "\n".join(f"  - {rule}" for rule in cfg["semantic_rules"])
    if nav_info.reason == "found":
        nav_line = describe_found(nav_info, cfg["label"])
    else:
        nav_line = Navigator().describe(nav_info, cfg["label"])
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
                on_step=None) -> dict:
    """One episode of one mode. Returns the episode record; per-step
    records are handed to on_step(record_dict) when given."""
    cfg = TASK_CONFIGS[task_id]
    env = make_env(task_id, seed=seed)
    action_map = build_action_map(env)
    obs, _ = env.reset()
    nav = Navigator()
    history: list[str] = []
    visited: set[tuple[int, int]] = set()
    total_reward = 0.0
    parse_failures = fallbacks = model_errors = 0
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
                           "run_id": run_id}
            if mode == "calc":
                nav_info = nav.update(obs["chars"], r["x"], r["y"],
                                      cfg["symbols"])
                prompt = calc_prompt(r, nav_info, cfg)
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
            try:
                action = brain.think(perception, ["final_answer"])
                error = None
            except Exception as exc:  # model failure is a record, not a crash
                action = {}
                error = f"{type(exc).__name__}: {str(exc)[:120]}"
            answer, answer_error = _answer_of(action)
            error = error or answer_error
            elapsed = time.monotonic() - t0

            step_record["raw"] = answer[:300]
            step_record["model_error"] = error
            step_record["elapsed_s"] = round(elapsed, 2)

            if error:
                model_errors += 1

            act: int | None
            if mode == "codemode":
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
                parse_failures += 1
                if mode == "calc" and nav_info.next_word is not None:
                    # the original hardcalc fallback: use the computed move
                    act = action_map.get(DIRECTION_WORDS[nav_info.next_word])
                    fallback_reason = "nav"
                if act is None:
                    act = action_map.get(".")  # neutral wait
                    fallback_reason = fallback_reason or "wait"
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
        "model_errors": model_errors, "run_id": run_id,
        "max_steps": max_steps,
    }


# --- resumable JSONL output -------------------------------------------------


def _existing_episode_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "episode":
            keys.add((rec["mode"], rec["task"], rec["ep"]))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", default=list(COMPARISON_TASKS))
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

    for mode in args.modes:
        for task_id in args.tasks:
            if task_id not in TASK_CONFIGS:
                print(f"[skip] no TASK_CONFIGS entry for {task_id}")
                continue
            for ep in range(args.episodes):
                key = (mode, task_id, ep)
                if key in done_keys:
                    print(f"[resume] {key} already recorded, skip", flush=True)
                    continue
                seed = args.base_seed + ep
                if args.brain == "llm":
                    # fresh brain per episode, same as run_experiment.py
                    mode_brain = LLMBrain(temperature=0.0, max_tokens=1024)
                else:
                    policy = SCRIPTED_POLICIES.get(task_id, passive_script_rules)
                    mode_brain = ScriptedBrain(policy())

                def on_step(rec: dict, _ep: int = ep) -> None:
                    rec["ep"] = _ep
                    write_jsonl(steps_path, rec)

                t0 = time.monotonic()
                rec = run_episode(task_id, mode, mode_brain,
                                  max_steps=args.max_steps,
                                  seed=seed, on_step=on_step)
                rec["ep"] = ep
                write_jsonl(results_path, rec)
                verdict = "WIN" if rec["success"] else "loss"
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
    for (mode, task), rs in sorted(by.items()):
        wins = sum(1 for r in rs if r["success"])
        avg_steps = sum(r["steps"] for r in rs) / len(rs)
        pf = sum(r["parse_failures"] for r in rs)
        fb = sum(r["fallbacks"] for r in rs)
        print(f"{mode:<20} {task:<32} win {wins}/{len(rs)} "
              f"avg_steps={avg_steps:.1f} parse_fail={pf} fallback={fb}")


if __name__ == "__main__":
    main()
