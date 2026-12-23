"""Ledger rule 2: every cited number must be backed by committed evidence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_ledger  # noqa: E402

HEADER = "| 日期 | 域 | 分数 | 归因 | 证据 |\n|---|---|---|---|---|\n"


def _row(evidence: str) -> str:
    return f"| 2026-01-01 | a | 0.5 | why | {evidence} |\n"


def _repo(tmp_path: Path) -> tuple[list[str], list[Path]]:
    """A tiny fake repo: tracked results + report, a bulk transcript dir."""
    for rel in (
        "experiments/x/results.jsonl",
        "experiments/x/REPORT.md",
        "experiments/x/transcripts/run1/task.json",
        "experiments/x/untracked.jsonl",
        "tau3_results/old.json",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    tracked = ["experiments/x/results.jsonl", "experiments/x/REPORT.md"]
    on_disk = [p for p in tmp_path.rglob("*") if p.is_file()]
    return tracked, on_disk


def test_real_ledger_citations_resolve():
    assert check_ledger.check_ledger() == []


def test_tracked_results_and_legacy_evidence_pass(tmp_path):
    tracked, on_disk = _repo(tmp_path)
    text = HEADER + _row("`experiments/x/results.jsonl`") + _row(
        "`tau3_results/old.json`"
    )
    assert check_ledger.check_ledger(text, tmp_path, tracked) == []
    assert on_disk  # the fixture is only used by the bare-name lookup


def test_transcripts_alone_do_not_count(tmp_path):
    tracked, _ = _repo(tmp_path)
    problems = check_ledger.check_ledger(
        HEADER + _row("`experiments/x/transcripts/run1/`"), tmp_path, tracked
    )
    assert len(problems) == 1
    assert "cites no tracked evidence" in problems[0]


def test_legacy_evidence_absent_from_this_checkout_still_counts(tmp_path):
    # A fresh clone has no tau3_results/, score/ or transcripts/ at all.
    path = tmp_path / "experiments/x/results.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("{}\n", encoding="utf-8")
    tracked = ["experiments/x/results.jsonl"]
    text = (
        HEADER
        + _row("`tau3_results/old.json`")
        + _row("`score/data_x.csv`")
        + _row("`experiments/x/results.jsonl`、`experiments/x/transcripts/run1/`")
    )
    assert check_ledger.check_ledger(text, tmp_path, tracked) == []


def test_missing_and_untracked_citations_are_flagged(tmp_path):
    tracked, _ = _repo(tmp_path)
    problems = check_ledger.check_ledger(
        HEADER
        + _row("`experiments/x/nope.jsonl`")
        + _row("`experiments/x/untracked.jsonl`")
        + _row("同上"),
        tmp_path,
        tracked,
    )
    assert len(problems) == 3
    assert "`experiments/x/nope.jsonl` is missing" in problems[0]
    assert "`experiments/x/untracked.jsonl` is untracked" in problems[1]
    assert "cites no evidence" in problems[2]  # "同上" cannot inherit a failure


def test_plain_path_in_evidence_cell_counts(tmp_path):
    tracked, _ = _repo(tmp_path)
    assert check_ledger.check_ledger(HEADER + _row("experiments/x/REPORT.md"), tmp_path, tracked) == []
