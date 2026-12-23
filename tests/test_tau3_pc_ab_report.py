"""Unit tests for the product-calc A/B verdict script
(experiments/tau3-improve-20261024/pc_ab_report.py).

Zero network, zero API calls: the decision rule is pure arithmetic over
result rows, so it is tested on synthetic rows. The sentinel gate is read
by the amended rule recorded in PRODUCTCALC.md section 10 ("判读修订",
written before the first episode ran); the original rule's verdict is still
computed so the report can show both.

No tau2 import, no .env read.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

spec = importlib.util.spec_from_file_location(
    "pc_ab_report", REPO_ROOT / "experiments/tau3-improve-20261024/pc_ab_report.py"
)
pc_ab_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc_ab_report)


def _row(task, arm, reward, attempt=1, invalid=False, calc=None):
    row = {"task": task, "arm": arm, "attempt": attempt, "reward": reward,
           "seconds": 10.0, "invalid": invalid}
    if calc is not None:
        row["product_calc_calls"] = calc
    return row


def _grid(passing):
    """One valid attempt-1 row per (task, arm); *passing* = set of (task, arm) that pass."""
    rows = []
    for position, task in enumerate(pc_ab_report.STRICT + pc_ab_report.SENTINEL, start=1):
        for arm in ("A", "B"):
            rows.append(_row(task, arm, 1.0 if (task, arm) in passing else 0.0))
    return rows


# ---------------------------------------------------------------------------
# verdicts(): amended and original rule side by side
# ---------------------------------------------------------------------------


def test_clear_sentinels_win_under_both_rules():
    amended, original = pc_ab_report.verdicts(5, down=[], up=[])
    assert amended == "WIN: go to the full-run confirmation"
    assert original == "WIN: switch the default on"


def test_one_sentinel_flip_does_not_block_the_amended_rule():
    # the flip that killed the KB-preserve-style gate: 1 task_025-style lottery pass
    amended, original = pc_ab_report.verdicts(5, down=["task_025"], up=[])
    assert amended.startswith("WIN, provisional: 1 net sentinel loss")
    assert original.startswith("BLOCKED: a sentinel task flipped to fail (task_025)")


def test_reverse_flip_offsets_a_regression():
    amended, original = pc_ab_report.verdicts(5, down=["task_025", "task_050"],
                                              up=["task_007"])
    assert amended.startswith("WIN, provisional")  # net loss is 1, not 2
    assert original.startswith("NEVER SHIP")


def test_two_net_sentinel_losses_block():
    amended, original = pc_ab_report.verdicts(5, down=["task_025", "task_050"], up=[])
    assert amended.startswith("BLOCKED: sentinel net loss 2 (2 down, 0 up)")
    assert original.startswith("NEVER SHIP")


def test_win_below_threshold_is_ambiguous_whatever_the_sentinels_do():
    for diff in (1, 2, 3):
        amended, original = pc_ab_report.verdicts(diff, down=[], up=[])
        assert amended.startswith("AMBIGUOUS") and original.startswith("AMBIGUOUS")


def test_non_positive_difference_is_negative_even_with_sentinel_noise():
    amended, original = pc_ab_report.verdicts(0, down=["task_025", "task_050"], up=[])
    assert amended.startswith("NEGATIVE") and "sentinel net loss 2" in amended
    assert original.startswith("NEVER SHIP")
    amended, _ = pc_ab_report.verdicts(-2, down=[], up=[])
    assert amended == "NEGATIVE: keep the switch off by default"


def test_blocked_takes_precedence_over_ambiguous():
    amended, _ = pc_ab_report.verdicts(2, down=["a", "b"], up=[])
    assert amended.startswith("BLOCKED")


# ---------------------------------------------------------------------------
# judge(): the rule over whole result files
# ---------------------------------------------------------------------------


def test_judge_counts_pairs_and_sentinel_net():
    passing = {("task_002", "B"), ("task_003", "B"), ("task_024", "B"), ("task_075", "B"),
               ("task_072", "A"), ("task_073", "B"), ("task_093", "B"), ("task_094", "B"),
               ("task_095", "B"), ("task_097", "B"), ("task_101", "B"),
               # sentinels: A passes 001/007/025, B passes 001/016
               ("task_001", "A"), ("task_007", "A"), ("task_025", "A"),
               ("task_001", "B"), ("task_016", "B")}
    result = pc_ab_report.judge(_grid(passing))
    assert result["missing"] == []
    # conversions exclude the pair A pass / B fail on task_072 (that is a loss);
    # they are listed in the fixed task order, not in passing-set order
    assert result["conversions"] == ["task_002", "task_003", "task_024", "task_075",
                                     "task_101", "task_073", "task_093", "task_094",
                                     "task_095", "task_097"]
    assert result["losses"] == ["task_072"]
    assert result["diff"] == 10 - 1 == 9
    assert result["regressions"] == ["task_007", "task_025"]
    assert result["reverse_flips"] == ["task_016"]
    assert result["sentinel_net"] == -1
    assert result["verdict"].startswith("WIN, provisional")
    assert result["original_verdict"].startswith("NEVER SHIP")


def test_judge_uses_first_valid_attempt_and_lists_invalid_reasons():
    # the grid's attempt-1 row for (task_002, B) is replaced by an invalid
    # attempt 1 followed by a valid rerun; dedup is not what is tested here
    rows = [r for r in _grid(set()) if not (r["task"] == "task_002" and r["arm"] == "B")]
    rows += [_row("task_002", "B", 0.0, attempt=1, invalid=True),
             _row("task_002", "B", 1.0, attempt=2)]
    result = pc_ab_report.judge(rows)
    assert result["conversions"] == ["task_002"]
    assert result["verdict"].startswith("AMBIGUOUS")  # diff = +1
    table = {t["task"]: t for t in result["table"]}
    assert table["task_002"]["reasons"] == ["invalid"]


def test_missing_pair_makes_the_verdict_provisional_not_final():
    rows = [r for r in _grid(set()) if not (r["task"] == "task_101" and r["arm"] == "A")]
    result = pc_ab_report.judge(rows)
    assert result["missing"] == ["task_101"]


def test_treatment_rows_without_helper_calls_are_valid_outcomes():
    rows = _grid({("task_093", "B"), ("task_095", "B")})
    for row in rows:
        if row["arm"] == "B":
            row["product_calc_calls"] = {"compute_amount": 0}
            row["calc_not_called"] = True
    result = pc_ab_report.judge(rows)
    # a pass is a pass: "not called" is only reported for the failures
    assert result["not_called"] == [t for t in pc_ab_report.STRICT
                                    if t not in ("task_093", "task_095")]
    assert len(result["not_called"]) == 10
    assert result["diff"] == 2
