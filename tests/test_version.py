"""Version single-source invariant.

The only version literal lives in ``swaybot/__init__.py``; ``pyproject.toml``
derives it via setuptools' ``attr:`` hook, so a release bump touches exactly
one file (2026-12-24: this replaced the duplicated static version that had
drifted, 0.4.0 vs 0.5.0).
"""

from pathlib import Path

import swaybot

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_is_a_release_string() -> None:
    parts = swaybot.__version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)


def test_pyproject_has_no_static_version_literal() -> None:
    text = PYPROJECT.read_text(encoding="utf-8")
    assert 'version = {attr = "swaybot.__version__"}' in text
    # A static literal inside [project] would reintroduce the dual source.
    assert '\nversion = "' not in text
