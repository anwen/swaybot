"""The built wheel has to work outside the source checkout.

The checkout serves templates that never made it into the wheel (#3), so
GET / only failed after ``pip install``. This builds the wheel from a copy
of the packaging inputs, installs it into a temporary directory and
imports it from a process that cannot see the checkout.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# everything the setuptools build reads; copying only these keeps the
# build artefacts (build/, *.egg-info) out of the checkout
PACKAGING_INPUTS = ("pyproject.toml", "README.md", "swaybot")
PROBE = (
    "import swaybot, fastapi.testclient, swaybot.api; "
    "client = fastapi.testclient.TestClient("
    "swaybot.api.create_app(), raise_server_exceptions=False); "
    "print(swaybot.__file__); "
    "print(client.get('/health').status_code); "
    "print(client.get('/').status_code)"
)


def _pip(*args: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_installed_wheel_serves_the_webui_outside_the_checkout(tmp_path):
    missing = [n for n in ("fastapi", "httpx", "pip") if importlib.util.find_spec(n) is None]
    if missing:
        pytest.skip(f"not installed: {', '.join(missing)}")

    src, dist, site, outside = (tmp_path / name for name in ("src", "dist", "site", "outside"))
    for directory in (src, dist, site, outside):
        directory.mkdir()
    for name in PACKAGING_INPUTS:
        if (REPO / name).is_dir():
            shutil.copytree(REPO / name, src / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(REPO / name, src / name)

    _pip("wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(dist), str(src))
    wheel, = dist.glob("swaybot-*.whl")
    _pip("install", "--no-deps", "--target", str(site), str(wheel))

    env = {**os.environ, "PYTHONPATH": str(site)}
    env.pop("PYTHONHOME", None)
    probe = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=outside,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    module_file, health, root = probe.stdout.splitlines()[-3:]
    # the installed copy, not the checkout, answered
    assert Path(module_file).resolve() == (site / "swaybot" / "__init__.py").resolve()
    assert (health, root) == ("200", "200")
