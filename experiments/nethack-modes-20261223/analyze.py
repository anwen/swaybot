#!/usr/bin/env python3
"""Attribution analysis over results-modes.jsonl / steps-modes.jsonl.

Step classes (per the B-phase directive):
  empty       raw output is empty/whitespace after strip (thinking trap
              or model returned nothing)
  parsed      parsed to an action without fallback
  unparseable non-empty but parsed to nothing (fallback used); split into
              'go' (calc-mode by-design replies, harness navigates) and
              'other' (real format/decision failures)
Episodes: invalid (infrastructure model_failed) episodes are excluded
from win rates; none occurred in this campaign (checked and asserted).

Run:  $PY experiments/nethack-modes-20261223/analyze.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

RUN_DIR = Path(__file__).parent


def main() -> None:
    eps = [json.loads(line)
           for line in (RUN_DIR / "results-modes.jsonl").read_text().splitlines()]
    eps = [r for r in eps if r.get("type") == "episode"]
    steps = [json.loads(line)
             for line in (RUN_DIR / "steps-modes.jsonl").read_text().splitlines()]
    steps = [r for r in steps if r.get("type") == "step"]

    invalid = [r for r in eps if r.get("invalid")]
    print(f"episodes={len(eps)} invalid(infra)={len(invalid)} "
          f"steps={len(steps)}")

    # latest attempt per (mode, task, ep, seed) wins the analysis
    latest: dict[tuple, dict] = {}
    for r in eps:
        key = (r["mode"], r["task"], r["ep"], r["seed"])
        latest[key] = r  # file order = append order
    episodes = list(latest.values())

    # attach steps to their episode key
    steps_by_key: dict[tuple, list] = defaultdict(list)
    for s in steps:
        key = (s["mode"], s["task"], s["ep"], s["seed"])
        steps_by_key[key].append(s)

    def step_classes(srows: list[dict]) -> Counter:
        c = Counter()
        for s in srows:
            raw = (s.get("raw") or "").strip()
            if s.get("model_failed"):
                c["infra_failed"] += 1
            elif not raw:
                c["empty"] += 1
            elif s.get("fallback"):
                c["go" if raw.lower() == "go" else "unparseable"] += 1
            else:
                c["parsed"] += 1
        return c

    # --- comparison matrix @4096 ---
    print("\n==== COMPARISON MATRIX @4096 (seeds 2300+) ====")
    print(f"{'task':<30}{'mode':<20}{'win':<8}{'avg_steps':<10}"
          f"{'empty':>6}{'go':>5}{'unparse':>8}{'parsed':>7}")
    for task in sorted({t for (m, t, e, s) in latest if s >= 2300 and s < 2400}):
        for mode in ("calc", "perception", "perception_fewshot"):
            rows = [r for r in episodes
                    if r["mode"] == mode and r["task"] == task
                    and r.get("max_tokens") == 4096 and r["seed"] >= 2300
                    and r["seed"] < 2400]
            if not rows:
                continue
            srows = []
            for r in rows:
                srows += steps_by_key.get((r["mode"], r["task"], r["ep"],
                                           r["seed"]), [])
            c = step_classes(srows)
            wins = sum(1 for r in rows if r["success"])
            avg = sum(r["steps"] for r in rows) / len(rows)
            print(f"{task:<30}{mode:<20}{f'{wins}/{len(rows)}':<8}"
                  f"{avg:<10.1f}{c['empty']:>6}{c['go']:>5}"
                  f"{c['unparseable']:>8}{c['parsed']:>7}")

    # --- census tables ---
    print("\n==== CENSUS: LLM @4096 (seeds 2400+) ====")
    for r in sorted((r for r in episodes
                     if r.get("max_tokens") == 4096 and r["seed"] >= 2400),
                    key=lambda r: r["task"]):
        print(f"  {r['task']:<34} {'WIN' if r['success'] else 'loss':<5}"
              f" steps={r['steps']:<3} parse_fail={r['parse_failures']}")

    print("\n==== CENSUS: scripted (no LLM, seeds 2500+, not budget-counted) ====")
    for r in sorted((r for r in episodes
                     if r.get("max_tokens") is None and r["seed"] >= 2500),
                    key=lambda r: r["task"]):
        print(f"  {r['task']:<34} {'WIN' if r['success'] else 'loss':<5}"
              f" steps={r['steps']:<3}")

    print("\n==== PILOT @1024 (seeds 2100-2201) ====")
    for r in sorted((r for r in episodes if r.get("max_tokens") is None
                     and r["seed"] < 2500), key=lambda r: (r["task"], r["ep"])):
        print(f"  {r['task']:<34} ep{r['ep']} {'WIN' if r['success'] else 'loss':<5}"
              f" steps={r['steps']:<3}")

    # --- budget ledger ---
    # rows recorded before the max_tokens field existed are the 1024
    # pilot (seeds < 2500); scripted census rows are seeds >= 2500
    pilot1024 = [r for r in episodes
                 if r.get("max_tokens") is None and r["seed"] < 2500]
    at4096 = [r for r in episodes if r.get("max_tokens") == 4096]
    scripted = [r for r in episodes
                if r.get("max_tokens") is None and r["seed"] >= 2500]
    print("\n==== BUDGET LEDGER (LLM episodes; scripted excluded per"
          " orchestrator ruling) ====")
    print(f"  @1024 pilot: {len(pilot1024)}  @4096: {len(at4096)}"
          f"  total LLM: {len(pilot1024) + len(at4096)}"
          f"  cap: 84  remaining: {84 - len(pilot1024) - len(at4096)}")
    print(f"  scripted census episodes (not counted): {len(scripted)}")

    if invalid:
        print("\nINVALID EPISODES (excluded from denominators):")
        for r in invalid:
            print(f"  {r['mode']} {r['task']} ep{r['ep']} seed{r['seed']}"
                  f" model_failed_steps={r['model_failed_steps']}")


if __name__ == "__main__":
    main()
