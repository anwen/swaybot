#!/usr/bin/env python3
"""Code-mode NetHack: the model writes Python to decide each action.

The model gets an execution sandbox per step with the raw observation
(chars grid, blstats, message, visited set) and must print() an action
word. This is the third decision mode in the ablation:
  perception  - model counts ASCII cells in its head (unstable)
  hardcalc    - harness computes navigation (fixed per task)
  codemode    - model writes code to compute its own decision (general)
"""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path

RUN_DIR = Path(__file__).parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

from benchmarks.nethack.adapter import (
    MOVE_NAMES, build_action_map, parse_action, render_observation,
)
from _env import load_env

CODE_TEMPLATE = '''You are playing NetHack. You decide each action by WRITING PYTHON CODE.
Your code runs with these variables:
  chars     : 2D list of ints (ASCII codes) - the visible map
  blstats   : list of ints - [0]=x, [1]=y, [9]=HP, [10]=maxHP
  message   : str - the last game message
  visited   : set of (x, y) tuples you have already stood on
  RENDER(c) : helper, chr(c)

Rules for your code:
  - NO imports available. Pure Python only (no collections, no re).
  - Available builtins: abs min max len range enumerate sorted list dict set
    tuple chr ord map filter sum any all int str float divmod
  - It must end with print("<action word>") where the action word is one of:
    {moves}{extra}
  - The character '@' is you; '>' is the staircase (goal); '%' is food;
    ')' is a weapon; letters a-f in prompts are inventory slots.
  - Useful: to walk toward a target compute dx, dy and print the direction.
  - If the message asks a question ("[ynq]", "What do you want..."), print the
    answer letter (e.g. print("y") or print("f")).
  - Reply with RAW PYTHON CODE only - no markdown fences, no JSON, no prose.

Game message: {message}
Goal: {goal}

Write Python code that decides the next action. End with exactly one
print("<action word>").
'''


def _run_code(code: str, chars, blstats, message: str, visited: set) -> str:
    env_vars = {
        "chars": [[int(c) for c in row] for row in chars],
        "blstats": [int(b) for b in blstats],
        "message": message,
        "visited": set(visited),
        "RENDER": chr,
        "print": print,
    }
    safe_builtins = {"abs": abs, "min": min, "max": max, "len": len, "range": range,
                     "enumerate": enumerate, "sorted": sorted, "list": list,
                     "dict": dict, "set": set, "tuple": tuple, "chr": chr, "ord": ord,
                     "map": map, "filter": filter, "sum": sum, "any": any, "all": all,
                     "float": float, "int": int, "str": str, "divmod": divmod}
    env_vars["__builtins__"] = safe_builtins

    def _timeout(signum, frame):
        raise TimeoutError("code timeout")

    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(3)
    buf = []
    try:
        exec(code, {"__builtins__": safe_builtins}, env_vars)
    except Exception as exc:
        return f"__error__: {type(exc).__name__}: {str(exc)[:100]}"
    finally:
        signal.alarm(0)
    return "__no_print__"


def _episode(env, brain, max_steps: int, goal: str, extra_actions: str = "") -> dict:
    action_map = build_action_map(env)
    obs, _ = env.reset()
    visited: set = set()
    total_reward = 0.0
    done = truncated = False
    step = 0
    while step < max_steps and not (done or truncated):
        r = render_observation(obs)
        pos = (r["x"], r["y"])
        visited.add(pos)
        prompt = CODE_TEMPLATE.format(
            moves=", ".join(MOVE_NAMES),
            extra=extra_actions,
            message=r["message"][:120],
            goal=goal,
        )
        perception = {
            "task": "nethack-codemode", "step": step, "max_steps": max_steps,
            "messages": [{"role": "user", "content": prompt}],
            "tool_descriptions": [],
        }
        action = brain.think(perception, ["final_answer"])
        code = str(action.get("args", {}).get("answer", "")) if action.get("name") == "final_answer" else ""
        # strip markdown fences if present
        if "```" in code:
            parts = code.split("```")
            code = parts[1] if len(parts) > 1 else code
            if code.startswith("python"):
                code = code[6:]
        out = _run_code(code, obs["chars"], obs["blstats"], r["message"], visited)
        answer = out if not out.startswith("__") else f"(code {out[:40]})"
        act = parse_action(out, action_map, last_message=r["message"])
        if act is None:
            # neutral fallback: stay in place if 'wait' exists, else sample
            act = action_map.get(".")
            if act is None:
                act = env.action_space.sample()
            answer = f"wait({answer[:30]})"
        obs, reward, done, truncated, _ = env.step(act)
        total_reward += reward
        step += 1
    return {"success": bool(done and total_reward > 0), "steps": step, "reward": total_reward}


def main() -> None:
    load_env()
    import minihack, gymnasium as gym
    from swaybot.llm_brain import LLMBrain

    brain = LLMBrain(temperature=0.0, max_tokens=4096)
    tasks = [
        ("MiniHack-ExploreMaze-Easy-v0", "Reach the staircase (>). Explore until you find it.",
         ""),
        ("MiniHack-Wield-Fixed-v0",
         "Walk onto the ')' weapon, pick it up (print('pickup')), then print('w') and "
         "when asked reply with the new item's slot letter (print('f') etc).",
         ", pickup, wield('w')"),
    ]
    for task_id, goal, extra in tasks:
        for ep in range(2):
            env = gym.make(task_id)
            res = _episode(env, brain, 60, goal, extra)
            env.close()
            print(f"[{task_id} codemode ep{ep}] success={res['success']} steps={res['steps']}", flush=True)
            with (RUN_DIR / "results-codemode.jsonl").open("a") as fh:
                fh.write(json.dumps({"task": task_id, "ep": ep, **res}) + "\n")


if __name__ == "__main__":
    main()
