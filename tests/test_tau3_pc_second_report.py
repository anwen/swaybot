"""Unit tests for the second switch-on run's verdict script
(experiments/tau3-improve-20261024/pc_second_report.py).

The thresholds are the ones written into PRODUCTCALC.md section 15 before
the run started; the tests pin them at their boundaries so a later edit
cannot move them quietly. Synthetic rows only; no tau2 import, no .env.
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

spec = importlib.util.spec_from_file_location(
    "pc_second_report", REPO_ROOT / "experiments/tau3-improve-20261024/pc_second_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class TestVerdictFull:
    def test_reproduced_at_the_threshold_and_above(self):
        assert report.verdict_full(18.5).startswith("REPRODUCED")
        assert report.verdict_full(21.0).startswith("REPRODUCED")

    def test_positive_but_smaller_between_the_two_thresholds(self):
        assert report.verdict_full(18.49).startswith("POSITIVE, SMALLER")
        assert report.verdict_full(16.5).startswith("POSITIVE, SMALLER")

    def test_not_reproduced_below(self):
        assert report.verdict_full(16.49).startswith("NOT REPRODUCED")
        assert report.verdict_full(15.0).startswith("NOT REPRODUCED")

    def test_the_switch_off_mean_itself_would_not_count_as_reproduced(self):
        assert report.verdict_full(15.75).startswith("NOT REPRODUCED")


class TestVerdictRegression:
    def test_sixteen_passes_is_not_a_signal(self):
        assert report.verdict_regression(16, 26.0).startswith("NO REGRESSION SIGNAL")
        assert report.verdict_regression(26, 26.0).startswith("NO REGRESSION SIGNAL")
        assert "26.0 expected" in report.verdict_regression(26, 26.0)

    def test_fifteen_passes_is_a_signal(self):
        assert report.verdict_regression(15, 26.0).startswith("REGRESSION SIGNAL")


def test_the_switch_off_expectation_is_per_170_non_strict_episodes():
    # 52 non-strict passes over 4 x 85 non-strict episodes -> 26.0 per 170
    assert 52 * 170 / 340 == 26.0


def _row(task, reward, invalid=False):
    return {"task": task, "reward": reward, "invalid": invalid, "seconds": 1.0}


def test_first_valid_row_wins_and_invalid_rows_are_counted_per_file(tmp_path, monkeypatch):
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in [
        _row("task_001", 0.0, invalid=True), _row("task_001", 1.0), _row("task_002", 0.0)]))
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(r) for r in [
        _row("task_003", 0.0, invalid=True), _row("task_003", 0.0, invalid=True),
        _row("task_003", 1.0)]))
    monkeypatch.setattr(report, "HERE", tmp_path)
    rows, invalid = report.load(["a.jsonl", "b.jsonl", "missing.jsonl"])
    assert invalid == [1, 2, 0]
    assert rows["task_001"]["reward"] == 1.0 and rows["task_003"]["reward"] == 1.0
    assert set(rows) == {"task_001", "task_002", "task_003"}


def test_passes_filters_to_the_strict_tasks():
    rows = {"task_002": _row("task_002", 1.0), "task_001": _row("task_001", 1.0),
            "task_003": _row("task_003", 0.0)}
    assert report.passes(rows) == ["task_001", "task_002"]
    assert report.passes(rows, report.STRICT) == ["task_002"]
