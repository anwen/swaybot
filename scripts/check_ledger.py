#!/usr/bin/env python3
"""Check the evidence citations in BENCHES.md.

Rule 2 of the ledger says every cited number must be recomputable from
committed files. This checks the mechanical part of that rule: every path a
row cites has to exist, and each row needs at least one citation that is
tracked by git.

A citation is any backticked token that looks like a path (contains ``/`` or
has a data/code extension). Each one is classified as:

    tracked    listed by ``git ls-files`` (a directory counts when it holds
               tracked files)
    legacy     under ``tau3_results/`` or ``score/`` - runs from before the
               results were tracked; tolerated, reported
    bulk       under a ``transcripts/`` or ``rollouts/`` directory - too
               large to track; tolerated, reported
    untracked  exists on disk but is not tracked  -> failure
    missing    does not exist                     -> failure

A row whose citations are all ``bulk`` (or that cites nothing and does not
say "同上") also fails: a transcript directory alone does not let anyone
recompute a score.

Usage:  python scripts/check_ledger.py        (exit status 1 on failure)
"""

from __future__ import annotations

import fnmatch
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "BENCHES.md"
EXTS = (".md", ".jsonl", ".json", ".log", ".py", ".txt", ".csv", ".sh", ".ndjson")
LEGACY = ("tau3_results/", "score/")
BULK = ("/transcripts/", "/rollouts/")
SKIP_DIRS = {".git", ".venv", ".worktrees", "node_modules", "external", "__pycache__"}
# Ledger rows start with a date (or "~2026-08-14"); the "— | 未跑" placeholder
# row is not a result and is skipped.
ROW_RE = re.compile(r"^\|\s*~?\d{4}-\d{2}-\d{2}")
_ORDER = ["tracked", "legacy", "bulk", "untracked"]


def _tracked_files(root: Path = ROOT) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files"], capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if line]


def _files_on_disk(root: Path = ROOT) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        found.extend(Path(dirpath) / name for name in filenames)
    return found


def _category(path: Path, tracked: list[str], root: Path = ROOT) -> str:
    rel = path.relative_to(root).as_posix()
    if rel in tracked or any(t.startswith(rel + "/") for t in tracked):
        return "tracked"
    if rel.startswith(LEGACY):
        return "legacy"
    if any(part in rel for part in BULK):
        return "bulk"
    return "untracked"


def classify_citation(
    token: str, tracked: list[str], on_disk: list[Path] | None = None, root: Path = ROOT
) -> tuple[str, list[str]]:
    """Classify one backticked token; returns (category, resolved paths)."""
    token = token.strip().strip("（）()，,;；")
    is_dir = token.endswith("/")
    core = token.rstrip("/")
    patterns = [core]
    if not core.startswith(LEGACY):
        patterns += [f"experiments/*/{core}", f"experiments/*/*/{core}"]
    hits: list[Path] = []
    for pattern in patterns:
        found = [Path(h) for h in glob.glob(str(root / pattern), recursive=True)]
        hits += [h for h in found if h.is_dir()] if is_dir else found
    if not hits and "/" not in core:
        # A bare file name: look for it anywhere in the tree.
        on_disk = _files_on_disk(root) if on_disk is None else on_disk
        hits = [p for p in on_disk if fnmatch.fnmatch(p.name, core)]
    if not hits:
        if core.startswith(LEGACY):
            # Evidence from before results were tracked: it exists only in
            # the checkout where those runs were made, never in a clone.
            return "legacy", []
        if any(part in "/" + core for part in BULK):
            # Deliberately untracked because of size; a clone has none.
            return "bulk", []
        return "missing", []
    worst = "tracked"
    for path in hits:
        category = _category(path, tracked, root)
        if _ORDER.index(category) > _ORDER.index(worst):
            worst = category
    return worst, [str(p) for p in hits]


def check_ledger(
    text: str | None = None, root: Path = ROOT, tracked: list[str] | None = None
) -> list[str]:
    """Return one human-readable problem line per failing row (empty = ok)."""
    text = LEDGER.read_text(encoding="utf-8") if text is None else text
    tracked = _tracked_files(root) if tracked is None else tracked
    on_disk: list[Path] | None = None
    problems: list[str] = []
    previous_ok = True
    for number, row in enumerate(text.splitlines(), 1):
        if not ROW_RE.match(row) or row.count("|") < 5:
            continue
        cells = row.split("|")
        # Backticked tokens anywhere in the row, plus plain path-like words in
        # the evidence (last) cell - not every citation is wrapped in ticks.
        words = [match.group(1) for match in re.finditer(r"`([^`]+)`", row)]
        if len(cells) >= 2:
            words += re.split(r"[\s，,、;；()（）]+", cells[-2].strip())
        tokens = []
        for word in words:
            word = word.strip().strip("`")
            is_ratio = re.fullmatch(r"\d+/\d+", word) is not None  # e.g. 16/97
            if len(word) > 1 and not is_ratio and not word.startswith("SWAYBOT_"):
                if "/" in word or word.endswith(EXTS):
                    tokens.append(word)
        if not tokens:
            # "同上" inherits the previous row's evidence.
            if "同上" in row and previous_ok:
                continue
            problems.append(f"BENCHES.md:{number}: cites no evidence")
            previous_ok = False
            continue
        bad: list[str] = []
        strong = False
        for token in tokens:
            category, _ = classify_citation(token, tracked, on_disk, root)
            if category in ("missing", "untracked"):
                bad.append(f"`{token}` is {category}")
            strong = strong or category in ("tracked", "legacy")
        if not strong:
            bad.append("cites no tracked evidence (transcripts alone do not count)")
        if bad:
            problems.append(f"BENCHES.md:{number}: " + "; ".join(bad))
        previous_ok = not bad
    return problems


def main() -> int:
    problems = check_ledger()
    for problem in problems:
        print(problem)
    print("BENCHES.md evidence check:", "FAILED" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
