#!/usr/bin/env python3
"""RSI difficulty-ladder driver: multi-generation self-improvement with
held-out control arms on a family of MiniHack tasks ordered easy -> hard.

Design (follows experiments/tau3-improve-20261024/run_rsi.py conventions,
episode loop follows experiments/nethack-20261028/run_experiment.py):

  levels = [L0, L1, L2, ..., Ln]   (easy -> hard, verified real env ids)
  for gen g in 1..G (trains level L(g-1), holdout-evaluates level L(g)):
    learn arm     : L episodes on L(g-1), WITH accumulated-memory guidance;
                    after EACH episode extract <=2 rules from the transcript
                    (LLMBrain -> MemoryStore, corroboration merge on add()),
                    then re-project live rules to the guidance file
    holdout eval  : on L(g) (never trained on directly this gen):
                    T test episodes (with guidance) INTERLEAVED with T
                    control episodes (no guidance) to cancel endpoint drift;
                    temperature=0 everywhere

Signals per gen: (test - control) success-rate delta on the holdout,
avg steps of successes, and a rule ledger (added / corroborated /
never projected into any guidance).

Invalid-episode convention (orchestrator, 2026-12-24):
  A step whose MODEL CALL failed outright is infrastructure failure, not a
  decision. Detection: metadata["model_failed"] (canonical, main 06f5b59)
  or, before that commit lands on this branch, the equivalent signal that
  generate() returned None (think() falls back to an echo/done action whose
  message carries "LLM call failed after retries"). Any such step marks the
  episode invalid=true: excluded from every arm's denominator, rerun up to
  2 times (3 attempts total), SAME seed (same layout). A PARSE failure
  (model answered but the answer holds no valid action word) is the model's
  own output discipline - a valid failure, counted normally in every arm.

Seeds (main fact, 2026-12-24): make_env(task_id, seed=k) pins the layout
via MiniHack's constructor-level seeds; gymnasium reset(seed=...) does NOT
reseed the NetHack RNG. Every slot gets a deterministic seed derived from
(phase, gen, task, ep) via sha1; holdout phase is arm-independent so test
ep i and control ep i share the seed (paired comparison). The seed is
written into each JSONL row.

Rate-limit circuit breaker: over 10-minute windows, if >=6 model calls
were made and more than half failed, the run stops (results are on disk;
resume later). Model-layer 429/1302 retries handle transient throttling.

Usage:
  python run_ladder.py --offline-test                 # fake-brain pipeline check, no network
  python run_ladder.py --smoke                        # 1 real episode (<=10 steps) + 1 extraction
  python run_ladder.py --pilot                        # headroom probe: L1..L3 x 2, no memory
      [--pilot-levels id,id,id] [--pilot-eps 2]
  python run_ladder.py --gens 3 --learn 3 --test 3    # formal run (Phase B)
      [--levels id0,id1,id2,id3] [--max-steps 60] [--memory f] [--results f]

JSONL rows are append-only and deduped by (gen, arm, task, ep): a rerun
skips episodes that already have a valid row and resumes invalid ones at
the next attempt, so interrupted runs continue safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

RUN_DIR = Path(__file__).parent
REPO_ROOT = RUN_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "nethack-20261028"))

from _env import load_env  # noqa: E402  frozen shared loader (reads repo .env, sets TAU2_DATA_DIR)

from benchmarks.nethack.adapter import (  # noqa: E402
    MOVE_NAMES,
    build_action_map,
    make_env,
    parse_action,
    render_observation,
)

from swaybot.memory import Memory, MemoryStore  # noqa: E402

TASK_LESSON = "nethack ladder lesson"
MAX_LIVE_RULES = 24          # guidance cap (same as run_rsi.py)
MAX_ATTEMPTS = 3             # 1 initial + up to 2 reruns of invalid episodes

DEFAULT_LEVELS = [
    "MiniHack-Room-5x5-v0",      # L0 bottom: known sometimes-pass band
    "MiniHack-Room-15x15-v0",    # L1 same mechanic, longer navigation
    "MiniHack-Corridor-R2-v0",   # L2 corridor, precision navigation
    "MiniHack-Corridor-R3-v0",   # L3 longer corridor
]

BREAKER_WINDOW_S = 600        # rate-limit circuit breaker window
BREAKER_MIN_CALLS = 6         # min calls in window before the ratio is judged
BREAKER_MAX_FAIL_RATIO = 0.5  # >half of calls failing in 10 min -> stop

# Design R (orchestrator, post-retest): fresh salt so no formal seed can
# collide with the pilot/retest layouts below (verified in --offline-test).
LADDER_SEED_SALT = "rsi-ladder-r2-holdout-v1"
FORBIDDEN_SEEDS = {571427055, 1844367641,      # Corridor-R2 pilot/retest
                   4099312884, 1115487382,     # Corridor-R3 pilot/retest
                   751025631, 2561598043}      # Room-15x15 pilot


def _slot_seed(phase: str, gen: int, task: str, ep: int) -> int:
    """Deterministic per-episode layout seed (replayable, resume-proof).

    phase is arm-INDEPENDENT for holdout slots ("holdout"): test ep i and
    control ep i on the same level share the seed -> paired comparison that
    cancels layout difficulty. Reruns of invalid episodes reuse the same
    seed (same layout, per orchestrator convention).
    """
    key = f"{LADDER_SEED_SALT}|{phase}|{gen}|{task}|{ep}"
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def _model_call_failed(call_info: dict, action: dict) -> bool:
    """True iff this step's model call failed as infrastructure.

    Canonical marker (main 06f5b59): metadata["model_failed"]. Branch-local
    equivalent until integration: think() got None from generate() and fell
    back to echo/done carrying the failure text. call_info["error"] alone is
    NOT usable - it is written on the first failed attempt even when a retry
    succeeds.
    """
    if call_info.get("model_failed"):
        return True
    if action.get("name") in ("echo", "done"):
        msg = str(action.get("args", {}).get("message", "")).lower()
        return "llm call failed" in msg
    return False


class FakeBrain:
    """Deterministic offline stand-in for LLMBrain. No network, no key.

    - lesson prompts (task == TASK_LESSON) get canned placeholder rules
    - otherwise cycles compass moves; prompts are recorded for injection
      assertions
    - steps in `fail_steps` simulate an infrastructure failure by setting
      metadata["model_failed"] (the main-branch convention) and returning
      the failure echo action
    """

    MOVES = ["east", "west", "north", "south"]

    def __init__(self, fail_steps: tuple[int, ...] = ()) -> None:
        self.calls = 0
        self.fail_steps = set(fail_steps)
        self.prompts: list[str] = []

    def think(self, perception, available_tools, metadata=None, **_kw):
        self.calls += 1
        prompt = (perception.get("messages") or [{}])[-1].get("content", "")
        self.prompts.append(prompt)
        if self.calls - 1 in self.fail_steps:
            if metadata is not None:
                metadata["model_failed"] = True
            return {"name": "echo",
                    "args": {"message": "LLM call failed after retries: simulated offline failure"}}
        if perception.get("task") == TASK_LESSON:
            answer = (
                "- offline placeholder rule: prefer the move that closes "
                "distance to the '>' tile\n"
                "- offline placeholder rule: stop repeating a direction that "
                "just bumped into a wall"
            )
            return {"name": "final_answer", "args": {"answer": answer}}
        return {"name": "final_answer",
                "args": {"answer": self.MOVES[self.calls % len(self.MOVES)]}}


class ResultLog:
    """Append-only JSONL with (gen, arm, task, ep) dedup + resume."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: list[dict] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    @staticmethod
    def _key(gen, arm, task, ep):
        return (int(gen), arm, str(task), int(ep))

    def valid_row(self, gen, arm, task, ep) -> dict | None:
        for r in self.rows:
            if (r.get("gen"), r.get("arm"), r.get("task"), r.get("ep")) == self._key(gen, arm, task, ep) \
                    and not r.get("invalid"):
                return r
        return None

    def invalid_count(self, gen, arm, task, ep) -> int:
        return sum(
            1 for r in self.rows
            if (r.get("gen"), r.get("arm"), r.get("task"), r.get("ep")) == self._key(gen, arm, task, ep)
            and r.get("invalid")
        )

    def append(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows.append(row)

    def summary(self) -> str:
        """Per-(gen, arm, task) stats over VALID rows only."""
        by: dict[tuple, list[dict]] = {}
        for r in self.rows:
            if r.get("invalid"):
                continue
            by.setdefault((r["gen"], r["arm"], r["task"]), []).append(r)
        out = ["==== LADDER SUMMARY (valid episodes only) ===="]
        for (gen, arm, task), rows in sorted(by.items()):
            n = len(rows)
            succ = sum(1 for r in rows if r["success"])
            steps_ok = [r["steps"] for r in rows if r["success"]]
            avg = f"{sum(steps_ok) / len(steps_ok):.1f}" if steps_ok else "-"
            pf = sum(r["parse_fail_steps"] for r in rows)
            es = sum(r.get("empty_steps", 0) for r in rows)
            out.append(
                f"gen{gen} [{arm}] {task} n={n} success={succ}/{n} "
                f"avg_steps_on_success={avg} parse_fail_steps_total={pf} "
                f"(empty={es})"
            )
        gens = {k[0] for k in by}
        arms_by_gen: dict[int, dict[str, list[dict]]] = {}
        for (gen, arm, _task), rows in by.items():
            arms_by_gen.setdefault(gen, {}).setdefault(arm, []).extend(rows)
        for gen in sorted(gens):
            t = arms_by_gen.get(gen, {}).get("test", [])
            c = arms_by_gen.get(gen, {}).get("control", [])
            if t and c:
                ts = sum(r["success"] for r in t) / len(t)
                cs = sum(r["success"] for r in c) / len(c)
                out.append(f"gen{gen}: test-control success delta = {ts - cs:+.3f} "
                           f"(test {ts:.3f} n={len(t)}, control {cs:.3f} n={len(c)})")
        return "\n".join(out)


class Ladder:
    """One configured run: file paths, memory store, brain factory."""

    def __init__(self, args, brain_factory, lesson_brain_factory,
                 results: Path, memory: Path, tag: str = "",
                 enable_breaker: bool = True) -> None:
        self.args = args
        self.brain_factory = brain_factory
        self.lesson_brain_factory = lesson_brain_factory
        self.levels = args.levels
        self.log = ResultLog(results)
        self.store = MemoryStore(path=memory)
        self.guidance_path = memory.with_name(memory.stem + "-guidance.md")
        self.tag = tag
        # gen -> list of rule contents projected into that generation's guidance
        self.projected: dict[int, set[str]] = {}
        # raw result (with transcript) of the most recent attempt per slot key,
        # used as extraction input for the learn arm
        self._last_results: dict[tuple, dict] = {}
        # rate-limit circuit breaker: (timestamp, failed) per model call
        self.enable_breaker = enable_breaker
        self._call_window: deque[tuple[float, bool]] = deque()
        # episode budget for this invocation (invalid reruns count too)
        self.budget = getattr(args, "budget", None)
        self.budget_used = 0

    def _note_call(self, failed: bool) -> None:
        if not self.enable_breaker:
            return
        now = time.time()
        self._call_window.append((now, failed))
        while self._call_window and now - self._call_window[0][0] > BREAKER_WINDOW_S:
            self._call_window.popleft()
        n = len(self._call_window)
        if n >= BREAKER_MIN_CALLS:
            fails = sum(1 for _, f in self._call_window if f)
            if fails / n > BREAKER_MAX_FAIL_RATIO:
                raise RuntimeError(
                    f"rate-limit circuit breaker: {fails}/{n} model calls failed "
                    f"in the last {BREAKER_WINDOW_S // 60} min - stopping per "
                    "protocol (results so far are on disk; resume later)")

    # ---- memory -> guidance projection (same shape as run_rsi.py) ----

    def guidance_text(self) -> str:
        theories = self.store.query(kind="theory", scope="long_term", limit=999)
        theories = sorted(theories, key=lambda m: m.credibility, reverse=True)
        return "\n".join(f"- {m.content}" for m in theories[:MAX_LIVE_RULES])

    def project_guidance(self, gen: int) -> None:
        rules = [ln[2:] for ln in self.guidance_text().splitlines()]
        self.projected[gen] = set(rules)
        self.guidance_path.write_text(self.guidance_text() + "\n", encoding="utf-8")

    def snapshot_guidance(self, gen: int) -> None:
        """Freeze per-gen guidance for the ledger (learn/eval of this gen)."""
        self.projected.setdefault(gen, set())
        self.projected[gen] |= {
            ln[2:] for ln in self.guidance_text().splitlines() if ln.startswith("- ")
        }

    # ---- rule extraction (<=2 rules, run_experiment.py convention) ----

    def extract_rules(self, result: dict) -> list[str]:
        from swaybot.parsing import strip_markdown_fences

        verdict = "WIN" if result["success"] else "DEATH/TIMEOUT"
        brain = self.lesson_brain_factory()
        content = (
            f"You just played a NetHack episode ({result['task']}, {verdict}, "
            f"{result['steps']} steps). Learn from it.\n"
            f"Transcript tail:\n{result['transcript']}\n\n"
            "State up to 2 DURABLE lessons for future NetHack episodes "
            "(movement strategy, map reading, common death causes). One "
            "lesson per line starting with '- '. Only lessons with direct "
            "evidence in the transcript."
        )
        perception = {
            "task": TASK_LESSON,
            "step": 0,
            "max_steps": 2,
            "messages": [{"role": "user", "content": content}],
            "tool_descriptions": [],
        }
        call_info: dict = {}
        action = brain.think(perception, ["final_answer"], metadata=call_info)
        self._note_call(_model_call_failed(call_info, action))
        answer = ""
        if action.get("name") == "final_answer":
            answer = strip_markdown_fences(str(action.get("args", {}).get("answer", "")))
        rules = [
            line[2:].strip()
            for line in answer.splitlines()
            if line.strip().startswith("- ") and len(line.strip()) > 12
        ][:2]
        if _model_call_failed(call_info, action):
            result.setdefault("events", []).append("lesson_extraction:model_failed")
        return rules

    def add_rules(self, rules: list[str], gen: int) -> int:
        for rule in rules:
            self.store.add(Memory(
                content=rule, kind="theory", scope="long_term",
                credibility=0.6, tags=["nethack-ladder"],
                source=f"{self.tag}ladder-gen{gen}",
            ))
        return len(rules)

    # ---- one episode (nethack run_experiment.py loop + step accounting) ----

    def run_episode(self, env_id: str, guidance: str, max_steps: int,
                    seed: int) -> dict:
        env = make_env(env_id, seed=seed)
        action_map = build_action_map(env)
        obs, _ = env.reset()
        transcript: list[str] = []
        events: list[str] = []
        total_reward = 0.0
        done = truncated = False
        step = 0
        model_fail_steps = parse_fail_steps = empty_steps = 0
        brain = self.brain_factory()
        wait_idx = action_map.get(".")
        answer = ""
        while step < max_steps and not (done or truncated):
            r = render_observation(obs)
            prompt = _build_prompt(env_id, r, guidance)
            perception = {
                "task": "nethack",
                "step": step,
                "max_steps": max_steps,
                "messages": [{"role": "user", "content": prompt}],
                "tool_descriptions": [],
            }
            call_info: dict = {}
            try:
                action = brain.think(perception, ["final_answer"], metadata=call_info)
            except Exception as exc:  # noqa: BLE001 - infra failure, not a decision
                action = {"name": "echo",
                          "args": {"message": f"LLM call failed after retries: {exc}"}
                          }
                call_info = {}
            failed = _model_call_failed(call_info, action)
            self._note_call(failed)
            if failed:
                model_fail_steps += 1
                events.append(f"step{step}:model_failed")
                act = wait_idx if wait_idx is not None else env.action_space.sample()
            else:
                answer = ""
                if action.get("name") == "final_answer":
                    answer = str(action.get("args", {}).get("answer", ""))
                elif action.get("name") != "final_answer" and action.get("name") not in ("echo", "done"):
                    events.append(f"step{step}:non_answer({action.get('name')})")
                act = parse_action(answer, action_map, last_message=r["message"])
                if act is None:
                    parse_fail_steps += 1
                    if not answer.strip():
                        # visible output empty: reasoning ate the budget at the
                        # given max_tokens (the AGENTS.md thinking trap); counted
                        # as a valid failure but attributed separately in REPORT
                        empty_steps += 1
                        events.append(f"step{step}:empty_output")
                    else:
                        events.append(f"step{step}:parse_fail(raw={answer.strip()[:30]!r})")
                    act = wait_idx if wait_idx is not None else env.action_space.sample()
            obs, reward, done, truncated, _ = env.step(act)
            total_reward += float(reward or 0.0)
            r2 = render_observation(obs)
            acted = answer.strip() or (f"<{act}>" if isinstance(act, int) else str(act))
            transcript.append(
                f"step {step}: action={acted} -> "
                f"reward={float(reward or 0.0):.2f}, msg={r2['message'][:80]}"
            )
            step += 1
        env.close()
        return {
            "task": env_id,
            "seed": seed,
            "success": bool(done and total_reward > 0),
            "steps": step,
            "total_reward": round(total_reward, 2),
            "transcript": "\n".join(transcript[-60:]),
            "parse_fail_steps": parse_fail_steps,
            "empty_steps": empty_steps,
            "model_fail_steps": model_fail_steps,
            "invalid": model_fail_steps > 0,
            "events": events,
        }

    # ---- one episode slot: dedup/resume + invalid rerun policy ----

    def run_slot(self, gen: int, arm: str, env_id: str, ep: int,
                 guidance: str, max_steps: int, seed: int) -> dict:
        if (row := self.log.valid_row(gen, arm, env_id, ep)) is not None:
            row["_cached"] = True  # done by a previous process; no raw result
            return row
        start_attempt = self.log.invalid_count(gen, arm, env_id, ep)
        row: dict = {}
        for attempt in range(start_attempt, MAX_ATTEMPTS):
            if self.budget is not None and self.budget_used >= self.budget:
                raise SystemExit(
                    f"episode budget exhausted ({self.budget_used}/{self.budget} "
                    f"attempts used) at gen{gen} {arm} {env_id} ep{ep} attempt{attempt} "
                    "- stopping honestly; completed rows are on disk")
            self.budget_used += 1
            res = self.run_episode(env_id, guidance, max_steps, seed)
            self._last_results[self.log._key(gen, arm, env_id, ep)] = res
            row = {
                "gen": gen, "arm": arm, "task": env_id, "ep": ep,
                "attempt": attempt, "seed": seed,
                "max_tokens": getattr(self.args, "max_tokens", None),
                "success": res["success"], "steps": res["steps"],
                "total_reward": res["total_reward"],
                "parse_fail_steps": res["parse_fail_steps"],
                "empty_steps": res["empty_steps"],
                "model_fail_steps": res["model_fail_steps"],
                "invalid": res["invalid"],
                "guidance_chars": len(guidance),
                "events": res["events"],
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.log.append(row)
            print(f"[gen{gen} {arm} {env_id} ep{ep} attempt{attempt}] "
                  f"success={row['success']} steps={row['steps']} "
                  f"pf={row['parse_fail_steps']}(empty={row['empty_steps']}) "
                  f"mf={row['model_fail_steps']}"
                  f"{' INVALID' if row['invalid'] else ''}", flush=True)
            if not row["invalid"]:
                break
        return row

    # ---- the ladder itself ----

    def run(self) -> None:
        gens = self.args.gens
        # Design R mode (orchestrator): explicit per-gen learn levels +
        # one holdout level for every generation ("same level, new layouts"
        # holdout). Falls back to the original linear --levels ladder.
        learn_levels = getattr(self.args, "learn_levels", None) or []
        holdout_level = getattr(self.args, "holdout_level", None)
        design_r = bool(learn_levels) and bool(holdout_level)
        if design_r:
            if len(learn_levels) < gens:
                raise SystemExit(f"design R needs >= gens learn levels ({gens}); "
                                 f"got {len(learn_levels)}")
        elif len(self.levels) < gens + 1:
            raise SystemExit(f"need >= gens+1 levels ({gens + 1}); got {len(self.levels)}")
        for gen in range(1, gens + 1):
            if design_r:
                train_level = learn_levels[gen - 1]
                holdout = holdout_level
            else:
                train_level = self.levels[gen - 1]
                holdout = self.levels[gen]
            learn_n, test_n = self.args.learn, self.args.test
            if gen == gens:  # optional shrink of the LAST generation
                learn_n = getattr(self.args, "gen3_learn", None) or learn_n
                test_n = getattr(self.args, "gen3_test", None) or test_n

            # LEARN arm on the training level, with accumulated memory
            for ep in range(learn_n):
                guidance = self.guidance_text()
                seed = _slot_seed("learn", gen, train_level, ep)
                res = self.run_slot(gen, "learn", train_level, ep, guidance,
                                    self.args.max_steps, seed)
                if res.get("invalid") or res.get("_cached"):
                    continue  # infra failure has nothing to learn; cached was
                    # already extracted (and its rules memorized) when first run
                episode = self._episode_record(gen, "learn", train_level, ep)
                rules = self.extract_rules(episode)
                if rules:
                    added = self.add_rules(rules, gen)
                    print(f"[gen{gen} learn] +{added} rules: {rules}", flush=True)
                self.project_guidance(gen)
            self.snapshot_guidance(gen)

            # HOLDOUT eval on the next level: test/control interleaved, with
            # PAIRED seeds (both arms see the same layouts, per ep index)
            order: list[tuple[str, int]] = []
            for i in range(test_n):
                order.append(("test", i))
                order.append(("control", i))
            for arm, ep in order:
                guidance = self.guidance_text() if arm == "test" else ""
                seed = _slot_seed("holdout", gen, holdout, ep)
                self.run_slot(gen, arm, holdout, ep, guidance,
                              self.args.max_steps, seed)
            self.snapshot_guidance(gen)
        self.write_ledger()
        print(self.log.summary())

    def _episode_record(self, gen: int, arm: str, task: str, ep: int) -> dict:
        """Transcript-bearing record of the last attempt (extraction input)."""
        return self._last_results[self.log._key(gen, arm, task, ep)]

    def write_ledger(self) -> None:
        """Rule ledger: added / corroborated / never projected."""
        path = self.guidance_path.with_name(self.guidance_path.stem + "-ledger.jsonl")
        with path.open("w", encoding="utf-8") as fh:
            for m in self.store.query(kind="theory", scope="long_term", limit=999):
                fh.write(json.dumps({
                    "content": m.content,
                    "credibility": m.credibility,
                    "corroborated": "corroborated" in m.tags,
                    "source": m.source,
                    "projected_gens": sorted(
                        g for g, rules in self.projected.items() if m.content in rules
                    ),
                    "ever_projected": any(m.content in rules
                                          for rules in self.projected.values()),
                }, ensure_ascii=False) + "\n")


def _build_prompt(env_id: str, r: dict, guidance: str) -> str:
    if "Eat" in env_id:
        goal = ("Walk onto the food (%), pick it up (action 'pickup'), then eat it "
                "(action 'eat') to win. If the game asks for confirmation (e.g. "
                "'eat it? [ynq]'), answer 'yes'. ")
        actions_hint = ", ".join(MOVE_NAMES) + ", eat, pickup"
    else:
        goal = "Reach the staircase (>) to descend and win. "
        actions_hint = ", ".join(MOVE_NAMES)
    prompt = (
        f"You are playing NetHack. {goal}"
        "The map is ASCII: '@' is you, '.' floor, '#' wall, '+' door, "
        "'>' staircase down. You see the map every step.\n"
        f"Current map:\n{r['map']}\n"
        f"Last message: {r['message']}\nHP: {r['hp']} | position: ({r['x']},{r['y']})\n"
        f"Actions: {actions_hint}.\n"
        "Choose ONE action. Reply with exactly one action word "
        "(e.g. 'east'), or a single letter if the game is asking you to "
        "choose (e.g. 'y'). Do not explain."
    )
    if guidance:
        prompt += ("\n\nLessons from previous episodes (apply when relevant):\n"
                   + guidance)
    return prompt


# ---------------------------------------------------------------------------
# entry modes
# ---------------------------------------------------------------------------


def run_offline_test(args) -> None:
    """End-to-end pipeline with FakeBrain: no network, no key, assertions."""
    out = RUN_DIR / "offline"
    out.mkdir(exist_ok=True)
    for p in out.glob("*"):
        p.unlink()

    # -- 1. happy path: learn 2 eps on L0 (extraction -> memory -> guidance),
    #        holdout on L1: test(with memory) interleaved control(no memory)
    brains: list[FakeBrain] = []

    def factory():
        b = FakeBrain()
        brains.append(b)
        return b

    def lesson_factory():
        b = FakeBrain()
        brains.append(b)
        return b

    args2 = argparse.Namespace(gens=1, learn=2, test=1, max_steps=6,
                               levels=list(DEFAULT_LEVELS))
    ladder = Ladder(args2, factory, lesson_factory,
                    results=out / "results-offline.jsonl",
                    memory=out / "memory-offline.json", tag="offline-",
                    enable_breaker=False)
    ladder.run()

    rows = ladder.log.rows
    assert len(rows) == 4, f"expected 4 rows, got {len(rows)}"
    assert all(not r["invalid"] for r in rows)
    mem = ladder.store.query(kind="theory", scope="long_term", limit=999)
    assert mem, "memory must hold extracted placeholder rules"
    assert all("offline placeholder rule" in m.content for m in mem)
    guidance = ladder.guidance_path.read_text(encoding="utf-8")
    assert "offline placeholder rule" in guidance
    test_rows = [r for r in rows if r["arm"] == "test"]
    ctrl_rows = [r for r in rows if r["arm"] == "control"]
    assert test_rows and all(r["guidance_chars"] > 0 for r in test_rows)
    assert ctrl_rows and all(r["guidance_chars"] == 0 for r in ctrl_rows)
    # interleaving: test ep0 appears before control ep0 in append order
    order = [r["arm"] for r in rows if r["arm"] in ("test", "control")]
    assert order == ["test", "control"], f"interleave broken: {order}"
    # injection actually reached the right prompts. Brain creation order is
    # deterministic: [learn-ep0, lesson-ep0, learn-ep1, lesson-ep1, test, ctrl]
    assert len(brains) == 6, f"expected 6 brains, got {len(brains)}"
    assert not any("offline placeholder rule" in p for p in brains[0].prompts), \
        "learn ep0 runs BEFORE any rule exists - no guidance allowed"
    assert any("offline placeholder rule" in p for p in brains[2].prompts), \
        "learn ep1 must carry guidance from ep0's extraction"
    assert any("offline placeholder rule" in p for p in brains[4].prompts), \
        "holdout test arm must carry guidance"
    assert not any("offline placeholder rule" in p for p in brains[5].prompts), \
        "holdout control arm must stay guidance-free"
    assert any("Transcript tail" in p for p in brains[1].prompts), \
        "lesson brain must receive the transcript"
    ledger = (out / "memory-offline-guidance-ledger.jsonl").read_text(encoding="utf-8")
    assert '"ever_projected": true' in ledger
    print("offline happy path: PASS "
          f"({len(rows)} rows, {len(mem)} rules, guidance {len(guidance)} chars)")

    # -- 2. invalid-episode path: first learn attempt has a failing model call
    #        -> row invalid=true -> rerun (attempt 1) succeeds
    brains2: list[FakeBrain] = []
    calls_before = {"n": 0}

    def factory2():
        fails = (0,) if calls_before["n"] == 0 else ()
        calls_before["n"] += 1
        b = FakeBrain(fail_steps=fails)
        brains2.append(b)
        return b

    args3 = argparse.Namespace(gens=1, learn=1, test=0, max_steps=6,
                               levels=list(DEFAULT_LEVELS))
    ladder2 = Ladder(args3, factory2, lesson_factory,
                     results=out / "results-offline-invalid.jsonl",
                     memory=out / "memory-offline-invalid.json", tag="offline2-",
                     enable_breaker=False)
    ladder2.run()
    rows2 = ladder2.log.rows
    assert len(rows2) == 2, f"expected attempt0(invalid)+attempt1(valid), got {len(rows2)}"
    assert rows2[0]["invalid"] and rows2[0]["attempt"] == 0
    assert rows2[0]["model_fail_steps"] > 0
    assert not rows2[1]["invalid"] and rows2[1]["attempt"] == 1
    print("offline invalid-episode rerun: PASS (attempt0 invalid, attempt1 valid)")

    # -- 3. resume: replaying the same run adds zero new rows
    ladder3 = Ladder(args2, factory, lesson_factory,
                     results=out / "results-offline.jsonl",
                     memory=out / "memory-offline.json", tag="offline-",
                     enable_breaker=False)
    ladder3.run()
    assert len(ladder3.log.rows) == 4, "resume must not duplicate rows"
    print("offline resume (dedup): PASS (no duplicate rows on rerun)")

    # -- 4. DESIGN R self-check (orchestrator, post-retest): 3 gens, per-gen
    #        learn levels, single R2 holdout; exactly 27 episodes, arm order
    #        learn*3 then interleaved test/control, paired holdout seeds,
    #        no seed reuse within the run or against pilot/retest layouts.
    learn_lvs = ["MiniHack-Room-15x15-v0", "MiniHack-Corridor-R2-v0",
                 "MiniHack-Corridor-R2-v0"]
    args_r = argparse.Namespace(gens=3, learn=3, test=3, max_steps=6,
                                levels=list(DEFAULT_LEVELS),
                                learn_levels=list(learn_lvs),
                                holdout_level="MiniHack-Corridor-R2-v0",
                                gen3_learn=None, gen3_test=None, budget=None,
                                max_tokens=4096)
    ladder_r = Ladder(args_r, factory, lesson_factory,
                      results=out / "results-offline-r.jsonl",
                      memory=out / "memory-offline-r.json", tag="offlineR-",
                      enable_breaker=False)
    ladder_r.run()
    rows_r = ladder_r.log.rows
    assert len(rows_r) == 27, f"design R must be exactly 27 episodes, got {len(rows_r)}"
    for gen in (1, 2, 3):
        grows = [r for r in rows_r if r["gen"] == gen]
        assert len(grows) == 9, f"gen{gen} must have 9 episodes"
        arms = [r["arm"] for r in grows]
        assert arms == ["learn"] * 3 + ["test", "control"] * 3, \
            f"gen{gen} arm order broken: {arms}"
    g1_learn = [r for r in rows_r if r["gen"] == 1 and r["arm"] == "learn"]
    assert all(r["task"] == "MiniHack-Room-15x15-v0" for r in g1_learn), \
        "gen1 learn level must be Room-15x15"
    for gen in (2, 3):
        gl = [r for r in rows_r if r["gen"] == gen and r["arm"] == "learn"]
        assert all(r["task"] == "MiniHack-Corridor-R2-v0" for r in gl), \
            f"gen{gen} learn level must be Corridor-R2"
    holdouts = [r for r in rows_r if r["arm"] in ("test", "control")]
    assert all(r["task"] == "MiniHack-Corridor-R2-v0" for r in holdouts)
    # paired seeds: test ep i and control ep i share the layout per gen
    for gen in (1, 2, 3):
        for i in range(3):
            t = [r["seed"] for r in rows_r
                 if r["gen"] == gen and r["arm"] == "test" and r["ep"] == i]
            c = [r["seed"] for r in rows_r
                 if r["gen"] == gen and r["arm"] == "control" and r["ep"] == i]
            assert t and c and t[0] == c[0], f"gen{gen} ep{i} holdout seeds not paired"
    seeds_r = [r["seed"] for r in rows_r]
    # 27 rows but 18 distinct layouts: each test/control PAIR deliberately
    # shares one seed (9 learn + 9 holdout layouts). Anything else is a bug.
    assert len(set(seeds_r)) == 18, \
        f"unexpected layout count: {len(set(seeds_r))} distinct seeds (want 18)"
    assert not (set(seeds_r) & FORBIDDEN_SEEDS), \
        "design R seed collides with a pilot/retest layout"
    learn_seeds = {r["seed"] for r in rows_r if r["arm"] == "learn"}
    assert not (learn_seeds & {r["seed"] for r in holdouts}), \
        "learn seed overlaps a holdout layout (must be disjoint)"
    # resume of design R: zero new rows
    ladder_r2 = Ladder(args_r, factory, lesson_factory,
                       results=out / "results-offline-r.jsonl",
                       memory=out / "memory-offline-r.json", tag="offlineR-",
                       enable_breaker=False)
    ladder_r2.run()
    assert len(ladder_r2.log.rows) == 27, "design R resume must not duplicate rows"
    print("offline design R: PASS (27 episodes, arm order, paired+unique seeds, "
          "no pilot/retest reuse, resume dedup)")

    # -- 5. budget gate: attempts capped mid-run, resume finishes the rest
    args_b = argparse.Namespace(gens=1, learn=3, test=0, max_steps=6,
                                levels=list(DEFAULT_LEVELS), learn_levels=None,
                                holdout_level=None, gen3_learn=None,
                                gen3_test=None, budget=2, max_tokens=4096)
    ladder_b = Ladder(args_b, factory, lesson_factory,
                      results=out / "results-offline-budget.jsonl",
                      memory=out / "memory-offline-budget.json", tag="offlineB-",
                      enable_breaker=False)
    try:
        ladder_b.run()
        raise AssertionError("budget gate did not trip")
    except SystemExit as exc:
        assert "budget exhausted" in str(exc), f"wrong budget message: {exc}"
    ladder_b2 = Ladder(args_b, factory, lesson_factory,
                       results=out / "results-offline-budget.jsonl",
                       memory=out / "memory-offline-budget.json", tag="offlineB-",
                       enable_breaker=False)
    ladder_b2.args = argparse.Namespace(**{**vars(args_b), "budget": None})
    ladder_b2.run()
    assert len(ladder_b2.log.rows) == 3, "resume after budget halt must finish 3 slots"
    print("offline budget gate: PASS (halt at cap, resume completes)")
    print("OFFLINE PIPELINE: ALL PASS")


def run_pilot(args) -> None:
    """Baseline headroom probe: each pilot level, 2 no-memory episodes."""
    load_env()
    from swaybot.llm_brain import LLMBrain

    def factory():
        return LLMBrain(temperature=0.0, max_tokens=args.max_tokens)

    ladder = Ladder(args, factory, factory,
                    results=Path(args.results),
                    memory=RUN_DIR / "ladder-memory-pilot.json", tag="pilot-")
    for task in args.pilot_levels:
        for ep in range(args.pilot_eps):
            seed = _slot_seed("pilot", 0, task, ep)
            ladder.run_slot(0, "pilot", task, ep, "", args.max_steps, seed)
    print(ladder.log.summary())


def run_smoke(args) -> None:
    """Tiny online check: 1 real episode (<=10 steps) + 1 real extraction."""
    load_env()
    from swaybot.llm_brain import LLMBrain

    def factory():
        return LLMBrain(temperature=0.0, max_tokens=args.max_tokens)

    ladder = Ladder(args, factory, factory,
                    results=RUN_DIR / "results-smoke.jsonl",
                    memory=RUN_DIR / "ladder-memory-smoke.json", tag="smoke-")
    seed = _slot_seed("smoke", 0, args.levels[0], 0)
    res = ladder.run_episode(args.levels[0], guidance="", max_steps=10, seed=seed)
    row = {
        "gen": 0, "arm": "smoke", "task": res["task"], "ep": 0, "attempt": 0,
        "seed": seed, "max_tokens": getattr(args, "max_tokens", None),
        "success": res["success"], "steps": res["steps"],
        "total_reward": res["total_reward"],
        "parse_fail_steps": res["parse_fail_steps"],
        "empty_steps": res["empty_steps"],
        "model_fail_steps": res["model_fail_steps"],
        "invalid": res["invalid"], "guidance_chars": 0,
        "events": res["events"], "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    ladder.log.append(row)
    print(f"[smoke] episode: success={res['success']} steps={res['steps']} "
          f"pf={res['parse_fail_steps']} mf={res['model_fail_steps']} "
          f"invalid={res['invalid']}")
    if res["invalid"]:
        print("SMOKE: episode invalid (model infra failure). "
              "Per protocol: wait and retry at most 2 times, then stop.")
        raise SystemExit(2)
    rules = ladder.extract_rules(res)
    print(f"[smoke] extracted {len(rules)} rules: {rules}")
    if not rules:
        print("SMOKE: extraction returned 0 rules - inspect output above.")
        raise SystemExit(3)
    ladder.add_rules(rules, 0)
    ladder.project_guidance(0)
    print(f"[smoke] guidance file: {ladder.guidance_path}")
    print(ladder.guidance_path.read_text(encoding="utf-8"))
    print("SMOKE: PASS (episode + extraction + memory + projection end-to-end)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gens", type=int, default=3, help="generations")
    ap.add_argument("--learn", type=int, default=3, help="learn episodes per gen")
    ap.add_argument("--test", type=int, default=3, help="test AND control episodes per gen")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="LLMBrain output budget (1024 pilot rows predate this field)")
    ap.add_argument("--budget", type=int, default=None,
                    help="max episode attempts for this invocation (incl. invalid reruns)")
    ap.add_argument("--levels", default=",".join(DEFAULT_LEVELS),
                    help="comma-separated env ids, easy -> hard; need gens+1 "
                         "(linear ladder mode; ignored by design R args below)")
    ap.add_argument("--learn-levels", default=None,
                    help="design R: comma-separated learn level, one per gen")
    ap.add_argument("--holdout-level", default=None,
                    help="design R: single holdout level for every gen")
    ap.add_argument("--gen3-learn", type=int, default=None,
                    help="shrink: learn episodes for the LAST generation only")
    ap.add_argument("--gen3-test", type=int, default=None,
                    help="shrink: test AND control episodes for the LAST gen only")
    ap.add_argument("--memory", default=str(RUN_DIR / "ladder-memory.json"))
    ap.add_argument("--results", default=str(RUN_DIR / "results.jsonl"))
    ap.add_argument("--pilot", action="store_true",
                    help="baseline headroom probe: no memory, no extraction")
    ap.add_argument("--pilot-levels",
                    default=",".join(DEFAULT_LEVELS[1:4]),
                    help="comma-separated env ids for --pilot (default L1..L3)")
    ap.add_argument("--pilot-eps", type=int, default=2,
                    help="episodes per pilot level")
    ap.add_argument("--offline-test", action="store_true",
                    help="fake-brain end-to-end check, no network")
    ap.add_argument("--smoke", action="store_true",
                    help="1 real episode (<=10 steps) + 1 extraction")
    args = ap.parse_args()
    args.levels = [s.strip() for s in args.levels.split(",") if s.strip()]
    args.pilot_levels = [s.strip() for s in args.pilot_levels.split(",") if s.strip()]
    args.learn_levels = ([s.strip() for s in args.learn_levels.split(",") if s.strip()]
                         if args.learn_levels else None)
    if args.offline_test:
        run_offline_test(args)
    elif args.pilot:
        run_pilot(args)
    elif args.smoke:
        run_smoke(args)
    else:
        load_env()
        from swaybot.llm_brain import LLMBrain

        def factory():
            return LLMBrain(temperature=0.0, max_tokens=args.max_tokens)

        ladder = Ladder(args, factory, factory,
                        results=Path(args.results), memory=Path(args.memory))
        ladder.run()


if __name__ == "__main__":
    main()
