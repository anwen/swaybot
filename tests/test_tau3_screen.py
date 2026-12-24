"""Unit tests for the banking screen-set designer
(experiments/tau3-improve-20261024/screen.py).

Zero network, zero model calls, zero reads of the real result files or
transcripts: the screen definitions, the first-valid-row rule, the
near-miss rule, the leave-one-run-out accounting and the noise summary are
all pure functions over small synthetic inputs defined here.

No tau2 import, no .env read.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

spec = importlib.util.spec_from_file_location(
    "screen", REPO_ROOT / "experiments/tau3-improve-20261024/screen.py"
)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def _row(task, reward, invalid=False):
    return {"task": task, "reward": reward, "seconds": 1.0, "invalid": invalid}


def _episode(reward, db=None, actions=None, nl=None, detailed=True):
    """A transcript-like episode; components are None = absent."""
    episode = {"task": "task_x", "reward": reward}
    if not detailed:
        return episode
    info = {}
    if db is not None:
        info["db_check"] = {"db_match": db, "db_reward": 1.0 if db else 0.0}
    if actions is not None:
        info["action_checks"] = [{"action_match": a} for a in actions]
    if nl is not None:
        info["nl_assertions"] = [{"met": m} for m in nl]
    episode["reward_info"] = info
    return episode


# ---------------------------------------------------------------------------
# first_valid_row / passed_tasks
# ---------------------------------------------------------------------------


def test_first_valid_row_skips_invalid_reruns():
    rows = [_row("task_001", 0.0, invalid=True),
            _row("task_001", 0.0, invalid=True),
            _row("task_001", 1.0)]
    assert screen.first_valid_row(rows) == rows[2]


def test_first_valid_row_takes_the_first_valid_not_the_best():
    rows = [_row("task_001", 0.0), _row("task_001", 1.0)]
    assert screen.first_valid_row(rows) == rows[0]


def test_first_valid_row_returns_none_when_all_invalid():
    assert screen.first_valid_row([_row("t", 1.0, invalid=True)]) is None
    assert screen.first_valid_row([]) is None


def test_passed_tasks_reads_reward_and_tolerates_missing_rows():
    first = {"a": _row("a", 1.0), "b": _row("b", 0.0), "c": None,
             "d": _row("d", 0.5)}
    assert screen.passed_tasks(first) == {"a"}


# ---------------------------------------------------------------------------
# episode_components / near_miss_episode
# ---------------------------------------------------------------------------


def test_components_from_db_action_and_nl_detail():
    episode = _episode(0.0, db=False, actions=[True, True, False], nl=[True])
    components = screen.episode_components(episode)
    assert components == {"DB": [False], "ACTION": [True, True, False],
                          "NL_ASSERTION": [True]}


def test_old_schema_episode_has_no_components():
    assert screen.episode_components(_episode(0.0, detailed=True)) == {}
    assert screen.episode_components(_episode(0.0, detailed=False)) == {}
    assert not screen.near_miss_episode(_episode(0.0, detailed=False))


def test_near_miss_requires_a_fail_and_a_half_met_component():
    assert not screen.near_miss_episode(_episode(1.0, db=True))
    # DB-only-basis fail: db_match is necessarily false, so a DB check alone
    # can never make a DB-basis fail a near miss
    assert not screen.near_miss_episode(_episode(0.0, db=False))
    assert screen.near_miss_episode(_episode(0.0, db=True))
    # half the golden actions attempted (names only) is enough
    assert screen.near_miss_episode(_episode(0.0, db=False,
                                             actions=[True, True, False, False]))
    # just under half is not
    assert not screen.near_miss_episode(_episode(0.0, db=False,
                                                 actions=[True, False, False]))
    # NL assertions: 1 of 2 met qualifies, 0 of 1 does not
    assert screen.near_miss_episode(_episode(0.0, nl=[True, False]))
    assert not screen.near_miss_episode(_episode(0.0, nl=[False]))


def test_near_miss_threshold_is_respected():
    # 3 of 4 golden actions attempted = fraction 0.75
    episode = _episode(0.0, actions=[True, True, True, False])
    assert screen.near_miss_episode(episode, threshold=0.5)
    assert not screen.near_miss_episode(episode, threshold=0.8)
    # threshold 1.0 demands every golden action attempted
    assert screen.near_miss_episode(_episode(0.0, actions=[True, True]),
                                    threshold=1.0)
    assert not screen.near_miss_episode(_episode(0.0, actions=[True, False]),
                                        threshold=1.0)


def test_near_miss_reward_override():
    episode = _episode(0.0, db=True)
    assert screen.near_miss_episode(episode, reward=0.0)
    assert not screen.near_miss_episode(episode, reward=1.0)


# ---------------------------------------------------------------------------
# screen_from_runs / near_miss_tasks
# ---------------------------------------------------------------------------


def test_screen_a_is_the_union_of_passers():
    passes = {"v7f": {"task_001", "task_002"}, "v7s": {"task_002"},
              "cur": set()}
    assert screen.screen_from_runs(passes, ["v7f", "v7s", "cur"]) == \
        {"task_001", "task_002"}


def test_near_miss_tasks_exclude_any_defining_run_passer():
    episodes = {
        # near miss in this run, and the run's own failure
        "task_010": [_episode(0.0, db=False, actions=[True, True, False])],
        # near miss here, but the task passed in another run of the screen
        "task_014": [_episode(0.0, db=True)],
        # failed without ever getting close
        "task_018": [_episode(0.0, db=False, actions=[False, False])],
        # no detail at all (old schema)
        "task_077": [_episode(0.0, detailed=False)],
        # a pass: never a near miss even though the other episode failed
        "task_004": [_episode(0.0, db=False, actions=[True, True]),
                     _episode(1.0)],
    }
    near = screen.near_miss_tasks(episodes, passed={"task_014", "task_004"})
    assert near == {"task_010"}


# ---------------------------------------------------------------------------
# leave_one_run_out
# ---------------------------------------------------------------------------


def _loro_setup():
    """Three defining runs + one held-out run over six tasks.

    task_001 passes everywhere; task_002 passes in defining runs only;
    task_003 is a new passer (outside screen a) but near-miss in one
    defining run (so inside screen c); task_004 is a new passer with no
    near-miss history (outside both); task_005 never passes but was a
    near miss (in screen c only); task_006 never passes and was not close.
    """
    passes = {
        "d1": {"task_001", "task_002"},
        "d2": {"task_001"},
        "d3": {"task_001", "task_002"},
        "held": {"task_001", "task_003", "task_004"},
    }
    near = {
        "d1": {"task_003", "task_005"},
        "d2": set(),
        "d3": {"task_005"},
        "held": set(),
    }
    universe = {f"task_00{i}" for i in range(1, 7)}
    return passes, near, universe


def test_loro_splits_held_out_passes_into_inside_and_outside():
    passes, near, universe = _loro_setup()
    entry = screen.leave_one_run_out(passes, near, universe, "held",
                                     ["d1", "d2", "d3"])
    assert entry["held_passes"] == ["task_001", "task_003", "task_004"]
    assert entry["a"]["size"] == 2
    assert entry["a"]["inside"] == ["task_001"]
    assert entry["a"]["outside_new_passers"] == ["task_003", "task_004"]
    # screen c adds the defining runs' near-miss tasks that never passed
    # there (task_003, task_005); it catches task_003 but still misses 004
    assert entry["c"]["size"] == 4
    assert entry["c"]["inside"] == ["task_001", "task_003"]
    assert entry["c"]["outside_new_passers"] == ["task_004"]


def test_loro_screen_c_excludes_defining_run_passers_from_near_miss():
    passes, near, universe = _loro_setup()
    # task_005 near-missed in d1/d3 but then passed in d2: it belongs to
    # screen a via d2, and must not double count in c
    passes["d2"] = {"task_001", "task_005"}
    entry = screen.leave_one_run_out(passes, near, universe, "held",
                                     ["d1", "d2", "d3"])
    assert entry["a"]["size"] == 3  # 001, 002, 005
    # screen c = a (001, 002, 005) + the only remaining near-miss task (003)
    assert entry["c"]["size"] == 4
    assert entry["c"]["inside"] == ["task_001", "task_003"]
    assert entry["c"]["outside_new_passers"] == ["task_004"]


def test_loro_with_no_near_miss_data_degrades_to_screen_a():
    passes, _, universe = _loro_setup()
    entry = screen.leave_one_run_out(passes, {}, universe, "held",
                                     ["d1", "d2", "d3"])
    assert entry["c"] == entry["a"]


# ---------------------------------------------------------------------------
# mean_sd
# ---------------------------------------------------------------------------


def test_mean_sd_is_sample_sd():
    stats = screen.mean_sd([16, 16, 16, 15])
    assert stats["n"] == 4
    assert stats["mean"] == 15.75
    assert abs(stats["sd_sample"] - 0.5) < 1e-9


def test_mean_sd_of_one_value_has_no_sd():
    stats = screen.mean_sd([16])
    assert stats["mean"] == 16
    assert stats["sd_sample"] is None


# ---------------------------------------------------------------------------
# detail_coverage
# ---------------------------------------------------------------------------


def test_detail_coverage_counts_tasks_and_episodes_with_detail():
    episodes = {
        "task_001": [_episode(0.0, db=False), _episode(1.0, db=True)],
        "task_018": [_episode(0.0, detailed=False)],
        "task_077": [],
    }
    assert screen.detail_coverage(episodes) == (1, 2)
