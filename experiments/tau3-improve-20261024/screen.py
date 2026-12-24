#!/usr/bin/env python3
"""Design a fixed fast-screening task set for banking_knowledge (offline).

A future A/B on banking_knowledge can run on a fraction of the 97 tasks only
if we know what the fraction cannot see. This script reads the committed
full-run result files (one JSON row per episode), the switch-on product-calc
run, and the gitignored per-episode transcripts (for per-check reward
detail), and computes:

  - a per-task table: passes per run + total over the comparable switch-off
    runs (v7f, v7s, v100, cur; the early weaker stacks v2/v4/v5 are shown
    but not used to define anything);
  - candidate screens:
      (a) tasks that passed at least once in the switch-off runs;
      (b) (a) plus the 12 strict product-calc tasks;
      (c) (a) plus "near-miss" tasks (definition below);
  - a leave-one-run-out evaluation: for each comparable run (the four
    switch-off runs and the switch-on run), the screen is defined from the
    OTHER switch-off runs only, and the held-out run's passes are split into
    inside/outside. Passes outside are "new passers" -- exactly what a
    successful treatment creates and what a screen of historical passers
    cannot see;
  - noise: mean and sample standard deviation (ddof=1) of the full-run
    totals and of each screen's on-screen pass counts across the four
    switch-off runs, and the fraction of episodes each screen saves.

Near-miss definition (screen c): a task that fails in every defining run
but has at least one failing episode with per-check reward detail in the
defining runs where some recorded component is at least half satisfied --
the DB state matched golden (db_check.db_match), or at least half of the
golden actions were attempted (action_checks[].action_match, which compares
action names only, not argument values), or at least half of the NL
assertions were met (nl_assertions[].met). The reward detail is present for
all 97 episodes in cur/v100/pc transcripts, only 38/97 in v7f/v7s (older
episodes store reward_info without detail), and never for tasks 077/079/080;
episodes without detail contribute no signal, and the output says which
runs a screen's near-miss part was computed from.

Transcripts live under ``transcripts/`` next to this file (gitignored, may
be missing); pass ``--transcripts-dir`` to point elsewhere. Without them
screen (c) degrades to screen (a) with a printed warning. The result JSON
records per-run transcript coverage instead of paths.

Zero model calls, reads only.
Usage:  python screen.py [--transcripts-dir DIR] [--out results-screen-set.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent

# label -> (result files, transcript subdirectories; empty = none on disk)
RUNS = {
    "v2": (["results-full-lane1-v2.jsonl", "results-full-lane2-v2.jsonl"], []),
    "v4": (["results-full-lane1-v4.jsonl", "results-full-lane2-v4.jsonl"],
           ["full-lane1-v4bak", "full-lane2-v4bak"]),
    "v5": (["results-full-lane1-v5.jsonl", "results-full-lane2-v5.jsonl"],
           ["full-lane1-v5bak", "full-lane2-v5bak"]),
    "v7f": (["results-full-lane1-v7f.jsonl", "results-full-lane2-v7f.jsonl"],
            ["full-lane1-v7f-bak", "full-lane2-v7f-bak"]),
    "v7s": (["results-full-lane1-v7s.jsonl", "results-full-lane2-v7s.jsonl"],
            ["full-lane1-v7s-bak", "full-lane2-v7s-bak"]),
    "v100": (["results-full-lane1.jsonl", "results-full-lane2.jsonl"],
             ["full-lane1", "full-lane2"]),  # 2026-10-28
    "cur": (["results-cur-bank-l1.jsonl", "results-cur-bank-l2.jsonl"],
            ["cur-bank-l1", "cur-bank-l2"]),  # 2026-12-24
    "pc": (["results-pc-bank-l1.jsonl", "results-pc-bank-l2.jsonl"],
           ["pc-bank-l1", "pc-bank-l2"]),  # switch-on, helper enabled
}
SWITCH_OFF = ["v7f", "v7s", "v100", "cur"]
SWITCH_ON = "pc"
EARLY = ["v2", "v4", "v5"]  # much weaker stacks: reported, never defining
HELD_OUT = [*SWITCH_OFF, SWITCH_ON]
STRICT = [
    "task_002", "task_003", "task_024", "task_075", "task_098", "task_101",
    "task_072", "task_073", "task_093", "task_094", "task_095", "task_097",
]
NEAR_MISS_FRACTION = 0.5

NEAR_MISS_DOC = (
    "task fails in every defining run, but some failing episode with reward "
    "detail in the defining runs has a component at least half satisfied: "
    "DB state matched golden, or >= half the golden actions attempted "
    "(name match only, argument values not compared), or >= half the NL "
    "assertions met"
)


# ---------------------------------------------------------------------------
# pure helpers (tested in tests/test_tau3_screen.py on synthetic data)
# ---------------------------------------------------------------------------


def first_valid_row(rows: list[dict]) -> dict | None:
    """First non-invalid row (file order); invalid episodes are re-runs."""
    for row in rows:
        if not row.get("invalid"):
            return row
    return None


def passed_tasks(first_rows: dict[str, dict]) -> set[str]:
    """Tasks whose first valid episode scored reward 1.0."""
    return {task for task, row in first_rows.items()
            if row is not None and float(row["reward"]) == 1.0}


def episode_components(episode: dict) -> dict[str, list[bool]]:
    """component name -> satisfied flags, from one episode's reward detail.

    {} when the episode carries no per-check detail (older runs store
    reward_info with just reward + info; then no near-miss signal exists).
    Components are recorded whether or not they count toward the reward
    basis: the DB state matching golden on an ACTION-basis task, or the
    golden actions being attempted on a DB-basis task, are both real
    partial credit.
    """
    info = episode.get("reward_info") or {}
    if not any(key in info
               for key in ("db_check", "action_checks", "nl_assertions")):
        return {}
    components: dict[str, list[bool]] = {}
    if info.get("db_check"):
        components["DB"] = [bool(info["db_check"].get("db_match"))]
    if info.get("action_checks"):
        components["ACTION"] = [bool(c.get("action_match"))
                                for c in info["action_checks"]]
    if info.get("nl_assertions"):
        components["NL_ASSERTION"] = [bool(a.get("met"))
                                      for a in info["nl_assertions"]]
    return components


def near_miss_episode(episode: dict, threshold: float = NEAR_MISS_FRACTION,
                      reward: float | None = None) -> bool:
    """A failing episode with detail where some component is >= half met.

    A passing episode is never a near miss. *reward* overrides the
    episode's own field (for callers that already separated reward out).
    """
    if reward is None:
        reward = float(episode.get("reward", 0.0))
    if reward == 1.0:
        return False
    return any(sum(flags) >= threshold * len(flags)
               for flags in episode_components(episode).values())


def screen_from_runs(passes_by_run: dict[str, set[str]],
                     labels: list[str]) -> set[str]:
    """Tasks that passed in at least one of *labels* (screen a)."""
    passed: set[str] = set()
    for label in labels:
        passed |= passes_by_run.get(label, set())
    return passed


def near_miss_tasks(episodes_by_task: dict[str, list[dict]],
                    passed: set[str],
                    threshold: float = NEAR_MISS_FRACTION) -> set[str]:
    """Tasks that never passed but had a near-miss episode somewhere."""
    near: set[str] = set()
    for task, episodes in episodes_by_task.items():
        if task in passed:
            continue
        if any(near_miss_episode(e, threshold) for e in episodes):
            near.add(task)
    return near


def leave_one_run_out(passes_by_run: dict[str, set[str]],
                      near_miss_by_run: dict[str, set[str]],
                      universe: set[str], held: str,
                      defining: list[str]) -> dict:
    """Held-out passes inside/outside screens defined from *defining* runs.

    Screen (a) is the defining runs' passers; screen (c) adds tasks that
    never passed in the defining runs but were near-miss in one of them.
    """
    screen_a = screen_from_runs(passes_by_run, defining)
    near_c = set().union(*(near_miss_by_run.get(d, set()) for d in defining))
    near_c -= screen_a  # a defining run's passer is not a near miss
    screen_c = screen_a | near_c
    held_passes = passes_by_run.get(held, set()) & universe
    return {
        "defining_runs": list(defining),
        "held_passes": sorted(held_passes),
        "a": {"size": len(screen_a),
              "inside": sorted(held_passes & screen_a),
              "outside_new_passers": sorted(held_passes - screen_a)},
        "c": {"size": len(screen_c),
              "inside": sorted(held_passes & screen_c),
              "outside_new_passers": sorted(held_passes - screen_c)},
    }


def mean_sd(values: list[float]) -> dict:
    """Mean and sample standard deviation (ddof=1)."""
    if len(values) < 2:
        return {"mean": values[0] if values else None, "sd_sample": None,
                "n": len(values)}
    return {"mean": statistics.mean(values),
            "sd_sample": statistics.stdev(values), "n": len(values)}


def detail_coverage(episodes_by_task: dict[str, list[dict]]) -> tuple[int, int]:
    """(tasks with at least one detail episode, episodes with detail)."""
    tasks = sum(1 for episodes in episodes_by_task.values()
                if any(episode_components(e) for e in episodes))
    count = sum(1 for episodes in episodes_by_task.values()
                for e in episodes if episode_components(e))
    return tasks, count


# ---------------------------------------------------------------------------
# loading (the only part that touches disk)
# ---------------------------------------------------------------------------


def load_first_valid(paths: list[Path]) -> tuple[dict[str, dict], int]:
    """First valid row per task over several JSONL files, + invalid count."""
    rows_by_task: dict[str, list[dict]] = {}
    invalid = 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("invalid"):
                invalid += 1
            rows_by_task.setdefault(row["task"], []).append(row)
    first = {task: first_valid_row(rows)
             for task, rows in rows_by_task.items()}
    return first, invalid


def load_transcripts(dirs: list[str], base: Path) -> dict[str, list[dict]]:
    """Episodes per task from a run's transcript directories (missing = [])."""
    episodes: dict[str, list[dict]] = {}
    found_any = False
    for name in dirs:
        path = base / name
        if not path.is_dir():
            continue
        found_any = True
        for file in sorted(path.glob("*.json")):
            episode = json.loads(file.read_text(encoding="utf-8"))
            episodes.setdefault(episode["task"], []).append(episode)
    return episodes if found_any else {}


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts-dir", default=str(HERE / "transcripts"),
                    help="directory holding per-run transcript subdirs")
    ap.add_argument("--out", default=str(HERE / "results-screen-set.json"))
    args = ap.parse_args()
    base = Path(args.transcripts_dir)

    first_by_run: dict[str, dict[str, dict]] = {}
    invalid_by_run: dict[str, int] = {}
    for label, (files, _) in RUNS.items():
        first_by_run[label], invalid_by_run[label] = load_first_valid(
            [HERE / name for name in files])
    passes_by_run = {label: passed_tasks(first) for label, first in first_by_run.items()}
    universe = set().union(*(set(first) for first in first_by_run.values()))

    episodes_by_run = {label: load_transcripts(dirs, base)
                       for label, (_, dirs) in RUNS.items()}
    coverage = {label: detail_coverage(eps)
                for label, eps in episodes_by_run.items()}
    near_miss_by_run = {
        label: near_miss_tasks(eps, passes_by_run[label])
        for label, eps in episodes_by_run.items()
    }
    for label in HELD_OUT:
        near_miss_by_run.setdefault(label, set())

    # ---- per-task table --------------------------------------------------
    print(f"task universe: {len(universe)} tasks over {len(RUNS)} runs")
    for label in RUNS:
        n_invalid = invalid_by_run[label]
        cov = coverage[label]
        extra = f", transcript episodes with detail {cov[1]}, tasks covered {cov[0]}" if cov else ", no transcripts found"
        print(f"  {label:>4}: passes {len(passes_by_run[label]):>2}/{len(first_by_run[label])}, "
              f"invalid rows {n_invalid}{extra}")

    header = (f"  {'task':>9}  "
              + "  ".join(f"{label:>4}" for label in RUNS)
              + f"  {'off4':>4}  screens")
    print("\nper-task passes (P/F; off4 = total over " + ",".join(SWITCH_OFF)
          + "; screens = membership in a/b/c):")
    print(header)
    screens = {}
    screens["a"] = screen_from_runs(passes_by_run, SWITCH_OFF)
    screens["b"] = screens["a"] | set(STRICT)
    passed_off = screens["a"]
    near_off = set().union(*(near_miss_by_run.get(label, set())
                             for label in SWITCH_OFF if label in near_miss_by_run))
    near_off -= passed_off
    screens["c"] = passed_off | near_off
    for task in sorted(universe):
        marks = "  ".join(
            f"{('P' if task in passes_by_run[label] else '.') if task in first_by_run[label] else '-':>4}"
            for label in RUNS)
        off4 = sum(1 for label in SWITCH_OFF if task in passes_by_run[label])
        member = "".join(s for s in "abc" if task in screens[s])
        print(f"  {task:>9}  {marks}  {off4:>4}  {member or '-'}")

    # ---- screens ---------------------------------------------------------
    print(f"\nscreen (a) passed at least once in {','.join(SWITCH_OFF)}: "
          f"{len(screens['a'])} tasks")
    print(f"screen (b) = (a) + the 12 strict tasks: {len(screens['b'])} tasks "
          f"(added {sorted(set(STRICT) - screens['a'])})")
    print(f"screen (c) = (a) + near-miss: {len(screens['c'])} tasks "
          f"(added {sorted(near_off)})")
    print(f"  near-miss definition: {NEAR_MISS_DOC}")
    nm_labels = [label for label in SWITCH_OFF if coverage[label][0]]
    if not nm_labels:
        print("  WARNING: no transcripts with reward detail found; screen (c) "
              "degrades to screen (a)")
    else:
        print(f"  near-miss computed from switch-off runs with detail: {nm_labels}")
        for label in SWITCH_OFF:
            if not coverage[label][0]:
                print(f"    {label}: no transcripts with detail, contributed nothing")
        print("  per-run near-miss fail episodes / episodes with detail / total:")
        for label in SWITCH_OFF:
            eps = episodes_by_run.get(label, {})
            n_nm = sum(1 for task_eps in eps.values() for e in task_eps
                       if near_miss_episode(e))
            print(f"    {label:>4}: {n_nm} / {coverage[label][1]} / {sum(len(v) for v in eps.values())}")

    # ---- leave-one-run-out ------------------------------------------------
    print("\nleave-one-run-out (screen defined from the OTHER switch-off runs; "
          "outside = new passers the screen cannot see):")
    loro = {}
    for held in HELD_OUT:
        defining = [label for label in SWITCH_OFF if label != held]
        entry = leave_one_run_out(passes_by_run, near_miss_by_run,
                                  universe, held, defining)
        held_tasks = entry["held_passes"]
        cov_tasks = len(set().union(
            *(set(t for t, eps in episodes_by_run.get(d, {}).items()
                  if any(episode_components(e) for e in eps))
              for d in defining)))
        loro[held] = entry
        loro[held]["detail_tasks_of_defining"] = cov_tasks
        for name in ("a", "c"):
            part = entry[name]
            print(f"  held {held:>4} screen({name}) size {part['size']:>2}: "
                  f"inside {len(part['inside']):>2}, outside {len(part['outside_new_passers'])} "
                  f"{part['outside_new_passers']}")
        print(f"    (held-out passes {len(held_tasks)}: {held_tasks}; "
              f"defining runs {entry['defining_runs']}, near-miss detail covers "
              f"{cov_tasks}/97 tasks there)")

    # ---- noise ------------------------------------------------------------
    totals = [len(passes_by_run[label]) for label in SWITCH_OFF]
    print(f"\nnoise over the switch-off runs {SWITCH_OFF}:")
    print(f"  full-run totals {totals}: {mean_sd(totals)}")
    noise = {"full_run_totals": dict(zip(SWITCH_OFF, totals)),
             "full_run": mean_sd(totals)}
    for name in ("a", "b", "c"):
        counts = [len(screens[name] & passes_by_run[label]) for label in SWITCH_OFF]
        noise[f"screen_{name}_on_screen_passes"] = dict(zip(SWITCH_OFF, counts))
        noise[f"screen_{name}"] = mean_sd(counts)
        print(f"  screen ({name}) on-screen passes {counts}: {mean_sd(counts)} "
              f"(vs full totals: passes outside = "
              f"{[t - c for t, c in zip(totals, counts)]})")

    pooled = {}
    for name in ("a", "c"):
        held_total = outside = 0
        for entry in loro.values():
            held_total += len(entry["held_passes"])
            outside += len(entry[name]["outside_new_passers"])
        pooled[name] = {"held_out_passes": held_total, "outside": outside,
                        "outside_fraction": outside / held_total if held_total else None}
        print(f"  pooled over the {len(HELD_OUT)} held-out runs: screen ({name}) "
              f"misses {outside} of {held_total} held-out passes "
              f"({pooled[name]['outside_fraction']:.1%} blind)")

    for name in ("a", "b", "c"):
        saved = len(universe) - len(screens[name])
        print(f"  screen ({name}) saves {saved}/{len(universe)} episodes "
              f"({saved / len(universe):.1%})")

    # ---- JSON -------------------------------------------------------------
    out = {
        "generated_by": "screen.py",
        "task_universe": len(universe),
        "switch_off_runs": SWITCH_OFF,
        "near_miss_definition": NEAR_MISS_DOC,
        "near_miss_fraction": NEAR_MISS_FRACTION,
        "runs": {label: {
            "files": RUNS[label][0],
            "tasks_scored": len(first_by_run[label]),
            "invalid_rows": invalid_by_run[label],
            "passes": len(passes_by_run[label]),
            "transcript_episodes_with_detail": coverage[label][1],
            "transcript_tasks_with_detail": coverage[label][0],
        } for label in RUNS},
        "per_task": [{
            "task": task,
            "passes": {label: task in passes_by_run[label] for label in RUNS},
            "switch_off_total": sum(1 for label in SWITCH_OFF
                                    if task in passes_by_run[label]),
            "in_screens": [s for s in "abc" if task in screens[s]],
        } for task in sorted(universe)],
        "screens": {name: {
            "definition": {
                "a": f"passed at least once in the switch-off runs ({','.join(SWITCH_OFF)})",
                "b": "(a) plus the 12 strict product-calc tasks",
                "c": f"(a) plus near-miss tasks; {NEAR_MISS_DOC}",
            }[name],
            "size": len(screens[name]),
            "tasks": sorted(screens[name]),
            "added_vs_a": sorted(screens[name] - screens["a"]),
            "near_miss_computed_from": nm_labels if name == "c" else None,
            "episodes_saved": f"{len(universe) - len(screens[name])}/{len(universe)}",
            "episodes_saved_fraction": (len(universe) - len(screens[name])) / len(universe),
            "per_run_on_screen_passes": {label: len(screens[name] & passes_by_run[label])
                                         for label in SWITCH_OFF},
        } for name in "abc"},
        "leave_one_run_out": loro,
        "noise": noise,
        "pooled_blind_spots": pooled,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
