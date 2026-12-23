"""Unit tests for the Phase 2 A/B driver (experiments/tau3-improve-20261024/kb_ab.py).

Zero network, zero API calls: only the pure planning / row-building logic is
exercised — the fixed interleaved arm order, the per-arm switch values, the
hard budget gate, and the (task, arm, attempt) dedup / resume rules. The
driver itself is invoked by the orchestrator from the main checkout.

No tau2 import, no .env read: kb_ab imports run_dev lazily inside
build_row / run_episodes only.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

spec = importlib.util.spec_from_file_location(
    "kb_ab", REPO_ROOT / "experiments/tau3-improve-20261024/kb_ab.py"
)
kb_ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kb_ab)


def _row(task, arm, attempt=1, invalid=False):
    return {"task": task, "arm": arm, "attempt": attempt, "invalid": invalid,
            "reward": 1.0 if not invalid else 0.0}


def _all_first_attempts(invalid_tasks_arms=()):
    """One attempt-1 row per (task, arm) of the fixed 20-task grid."""
    rows = []
    for position, task in enumerate(kb_ab.TASKS, start=1):
        for arm in kb_ab.arm_order_for(position):
            rows.append(_row(task, arm, invalid=(task, arm) in invalid_tasks_arms))
    return rows


# ---------------------------------------------------------------------------
# fixed interleaved arm order
# ---------------------------------------------------------------------------


def test_arm_interleaving_fixed_order():
    plan, over = kb_ab.plan_episodes([])
    assert over == []
    assert len(plan) == 2 * len(kb_ab.TASKS)  # 40 main episodes
    # odd-positioned tasks run A then B, even-positioned B then A
    assert (plan[0]["task"], plan[0]["arm"]) == ("task_029", "A")
    assert (plan[1]["task"], plan[1]["arm"]) == ("task_029", "B")
    assert (plan[2]["task"], plan[2]["arm"]) == ("task_039", "B")
    assert (plan[3]["task"], plan[3]["arm"]) == ("task_039", "A")
    # last task (position 20, even): B then A
    assert (plan[-2]["task"], plan[-2]["arm"]) == ("task_050", "B")
    assert (plan[-1]["task"], plan[-1]["arm"]) == ("task_050", "A")
    # back-to-back per task: episodes come in same-task pairs
    for i in range(0, len(plan), 2):
        assert plan[i]["task"] == plan[i + 1]["task"]
    # deterministic: the same inputs regenerate the same plan
    plan2, over2 = kb_ab.plan_episodes([])
    assert [(e["task"], e["arm"], e["attempt"]) for e in plan] == \
        [(e["task"], e["arm"], e["attempt"]) for e in plan2]
    assert over2 == []


def test_arm_order_by_position():
    assert kb_ab.arm_order_for(1) == ("A", "B")
    assert kb_ab.arm_order_for(2) == ("B", "A")
    assert kb_ab.arm_order_for(3) == ("A", "B")
    assert kb_ab.arm_order_for(20) == ("B", "A")


# ---------------------------------------------------------------------------
# per-arm switch values
# ---------------------------------------------------------------------------


def test_switches_per_arm():
    plan, _ = kb_ab.plan_episodes([])
    for ep in plan:
        if ep["arm"] == "A":
            assert ep["switches"] == ""  # off: byte-identical official stack
        else:
            assert ep["switches"] == "persist"
    assert kb_ab.SWITCHES_FOR_ARM == {"A": "", "B": "persist"}
    # every planned task appears exactly once per arm
    for task in kb_ab.TASKS:
        arms = [ep["arm"] for ep in plan if ep["task"] == task]
        assert sorted(arms) == ["A", "B"]


# ---------------------------------------------------------------------------
# budget gate (hard cap 60, existing attempts consume budget)
# ---------------------------------------------------------------------------


def test_budget_gate_counts_existing_and_flags_over_budget():
    def all_keys():
        out = []
        for position, task in enumerate(kb_ab.TASKS, start=1):
            for arm in kb_ab.arm_order_for(position):
                out.append((task, arm))
        return out

    # exactly fits: 20 of the 40 first attempts invalid -> 20 reruns wanted,
    # 40 consumed -> available 20 -> plan 20, over 0
    keys = all_keys()
    invalid_keys = set(keys[:20])
    rows = _all_first_attempts(invalid_tasks_arms=invalid_keys)
    assert len(rows) == 40
    plan, over = kb_ab.plan_episodes(rows)
    assert len(plan) == 20
    assert over == []
    assert all(ep["attempt"] == 2 for ep in plan)
    # budget ordering: grid order preserved among the reruns
    orders = [ep["order"] for ep in plan]
    assert orders == sorted(orders)

    # gate bites: 21 invalid first attempts -> 21 wanted, only 20 fit
    invalid_keys = set(keys[:21])
    rows = _all_first_attempts(invalid_tasks_arms=invalid_keys)
    plan, over = kb_ab.plan_episodes(rows)
    assert len(plan) == 20
    assert len(over) == 1
    assert all(ep["order"] < over[0]["order"] for ep in plan)

    # exhausted: 40 first attempts + 20 second attempts, all invalid = 60
    # consumed rows -> budget spent, nothing more may run
    rows = _all_first_attempts(invalid_tasks_arms=set(keys))
    for task, arm in keys[:20]:
        rows.append(_row(task, arm, attempt=2, invalid=True))
    assert len(rows) == 60
    plan, over = kb_ab.plan_episodes(rows)
    assert plan == []
    assert len(over) == 40


# ---------------------------------------------------------------------------
# (task, arm, attempt) dedup + resume rules
# ---------------------------------------------------------------------------


def test_resume_skips_valid_and_reruns_invalid_up_to_cap():
    rows = _all_first_attempts(invalid_tasks_arms={("task_029", "A")})
    plan, _ = kb_ab.plan_episodes(rows)
    key_set = {(ep["task"], ep["arm"]) for ep in plan}
    assert ("task_029", "A") in key_set  # invalid attempt 1 -> rerun
    assert ("task_029", "B") not in key_set  # valid attempt 1 -> never rerun
    ep = next(ep for ep in plan if (ep["task"], ep["arm"]) == ("task_029", "A"))
    assert ep["attempt"] == 2

    # exhausted: three invalid attempts -> no more episodes for that key
    rows.append(_row("task_029", "A", attempt=2, invalid=True))
    rows.append(_row("task_029", "A", attempt=3, invalid=True))
    plan, _ = kb_ab.plan_episodes(rows)
    assert all((ep["task"], ep["arm"]) != ("task_029", "A") for ep in plan)


def test_persist_not_fired_alone_is_not_rerun():
    # The switch not firing is a property of the task (its searches never
    # return a tool-naming document), not noise: a same-seed rerun burns
    # reserve budget to learn nothing. Such an episode stays invalid (n/a).
    rows = _all_first_attempts(invalid_tasks_arms={("task_029", "B"), ("task_039", "B")})
    for r in rows:
        if (r["task"], r["arm"]) == ("task_029", "B"):
            r["invalid_reason"] = "persist_not_fired"
        if (r["task"], r["arm"]) == ("task_039", "B"):
            r["invalid_reason"] = "model_failed,persist_not_fired"  # real noise too
    plan, _ = kb_ab.plan_episodes(rows)
    keys = {(ep["task"], ep["arm"]) for ep in plan}
    assert ("task_029", "B") not in keys  # deterministic n/a: never replanned
    assert ("task_039", "B") in keys      # a real failure shares the row: rerun


def test_dedup_on_exact_task_arm_attempt_key():
    # a duplicated row (e.g. crash between write and append) must not
    # corrupt the attempt numbering nor produce a duplicate plan entry
    rows = _all_first_attempts(invalid_tasks_arms={("task_029", "A")})
    rows.append(_row("task_029", "A", attempt=2, invalid=True))
    rows.append(_row("task_029", "A", attempt=2, invalid=True))  # duplicate
    plan, _ = kb_ab.plan_episodes(rows)
    ep = next(ep for ep in plan if (ep["task"], ep["arm"]) == ("task_029", "A"))
    assert ep["attempt"] == 3  # max(attempts) + 1, duplicates collapsed
    keys = [(ep["task"], ep["arm"], ep["attempt"]) for ep in plan]
    assert len(keys) == len(set(keys))


# ---------------------------------------------------------------------------
# row shape + invalid policy
# ---------------------------------------------------------------------------


def test_row_shape_required_fields():
    row = kb_ab.build_row(
        task="task_043", arm="B", attempt=1, reward=1.0, seconds=12.5,
        model_failures=0, judge_failures=0, kb_counts={"persist": 3},
    )
    for field in ("arm", "task", "switches", "kb_preserve_counts",
                  "model_failures", "invalid", "reward", "seconds", "attempt"):
        assert field in row
    assert row["arm"] == "B"
    assert row["switches"] == "persist"
    assert row["invalid"] is False
    assert "invalid_reason" not in row
    # run_dev's conventions underneath: model_failures always written,
    # judge_failures only when nonzero
    assert row["model_failures"] == 0
    assert "judge_failures" not in row
    row = kb_ab.build_row(
        task="task_043", arm="A", attempt=1, reward=0.5, seconds=9.0,
        model_failures=0, judge_failures=1, kb_counts={},
    )
    # control arm: kb_preserve_counts present even when empty, judge_failures
    # appears once nonzero
    assert row["kb_preserve_counts"] == {}
    assert row["judge_failures"] == 1


def test_invalid_policy_persist_not_fired_treatment_only():
    # treatment arm with persist == 0: invalid, distinguishable reason
    row = kb_ab.build_row(
        task="task_043", arm="B", attempt=1, reward=0.0, seconds=1.0,
        model_failures=0, judge_failures=0, kb_counts={},
    )
    assert row["invalid"] is True
    assert row["invalid_reason"] == "persist_not_fired"
    # control arm: persist == 0 is legitimate (the switch is off)
    row = kb_ab.build_row(
        task="task_043", arm="A", attempt=1, reward=0.0, seconds=1.0,
        model_failures=0, judge_failures=0, kb_counts={},
    )
    assert row["invalid"] is False
    assert "invalid_reason" not in row
    # model/judge failures stay invalid through run_dev's convention
    row = kb_ab.build_row(
        task="task_043", arm="B", attempt=1, reward=0.0, seconds=1.0,
        model_failures=2, judge_failures=0, kb_counts={"persist": 4},
    )
    assert row["invalid"] is True
    assert row["invalid_reason"] == "model_failed"
