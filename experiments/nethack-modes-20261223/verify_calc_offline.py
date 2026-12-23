#!/usr/bin/env python3
"""Offline verification (NO LLM API): scripted-brain calc-mode episodes.

Proves that the navigation module + prompt state machine + scripted
semantic policy walk real environments to a win, through exactly the
same run_modes.run_episode code path that LLM runs use. This is the
reproducible stand-in for the lost hardcalc script: the 2026-10-31
7-step Wield win (run-wield-calc.log in the old experiment dir) showed

    step1 'k'  step2 'k'  step3 'west'  step4 (fallback->nav)
    step5 'pickup'  step6 'w'  step7 'f'  -> reward +1.00

The ScriptedBrain here plays the same semantic role the model played
(pickup / w / slot letter), while navigation comes from
benchmarks/nethack/navigation.py.

Writes verification log + JSONL into this experiment directory.

Run:  $PY experiments/nethack-modes-20261223/verify_calc_offline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUN_DIR = Path(__file__).parent
REPO = RUN_DIR.parents[1]
sys.path.insert(0, str(REPO))

from run_modes import (  # noqa: E402  (path set above)
    SCRIPTED_POLICIES,
    ScriptedBrain,
    passive_script_rules,
    run_episode,
)

EPISODES = [
    ("MiniHack-Wield-Fixed-v0", 3),   # semantic chain: pickup, wield, letter
    ("MiniHack-Eat-v0", 2),           # semantic chain: eat, confirm yes
    ("MiniHack-Corridor-R2-v0", 2),   # navigation only (explore + stairs)
    ("MiniHack-Room-5x5-v0", 2),      # navigation only
    ("MiniHack-MazeWalk-Mapped-9x9-v0", 2),  # navigation only, mapped maze
    ("MiniHack-MazeWalk-9x9-v0", 2),  # navigation only, dark maze
]

BASE_SEED = 1000


def main() -> None:
    log_path = RUN_DIR / "verify_calc_offline.log"
    results_path = RUN_DIR / "results-verify-offline.jsonl"
    log_lines: list[str] = []
    all_ok = True

    def log(line: str = "") -> None:
        log_lines.append(line)
        print(line, flush=True)

    log("offline verification: scripted brain, calc mode, no LLM API")
    log(f"run: $PY {Path(__file__).name}")
    log("")
    for task_id, n in EPISODES:
        for ep in range(n):
            seed = BASE_SEED + ep
            policy = SCRIPTED_POLICIES.get(task_id, passive_script_rules)
            brain = ScriptedBrain(policy())

            steps: list[dict] = []
            rec = run_episode(task_id, "calc", brain, max_steps=60,
                              seed=seed,
                              on_step=lambda s: steps.append(s))
            rec["ep"] = ep
            with results_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
                for s in steps:
                    fh.write(json.dumps(s) + "\n")

            verdict = "WIN " if rec["success"] else "LOSS"
            all_ok &= rec["success"]
            log(f"[{task_id} ep{ep} seed{seed}] {verdict} "
                f"steps={rec['steps']} reward={rec['total_reward']} "
                f"parse_fail={rec['parse_failures']} "
                f"fallback={rec['fallbacks']}")
            for s in steps:
                nav = f" nav={s['nav_reason']}" if s.get("nav_reason") else ""
                fb = (f" -> {s['fallback_reason']} fallback"
                      if s.get("fallback") else "")
                err = f" ERROR={s['model_error']}" if s.get("model_error") else ""
                log(f"    step{s['step']:>2}: {s['action']!r:<28}"
                    f"{nav}{fb}{err}")
            log()

    log("RESULT: " + ("ALL WINS" if all_ok else "SOME EPISODES FAILED"))
    log_path.write_text("\n".join(log_lines) + "\n")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
