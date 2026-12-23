"""The tau3bench package must not let tau2 fall back to a missing data directory.

tau2 reads TAU2_DATA_DIR when it is first imported, and importing
``benchmarks.tau3bench`` imports tau2 (package ``__init__``). Any caller that
imported the package before setting the variable used to get a task table
with none of our task ids (the product-calc A/B driver's first launch died
on exactly that). The package now defaults to the modelscope snapshot when
the variable is unset and the snapshot is installed.

Runs in a subprocess because the behaviour is import-time and this test
process already has TAU2_DATA_DIR set. Costs one tau2 import (~2 s), no
network, no API call.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(
    "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
).expanduser()
CODE = "import os, benchmarks.tau3bench; print(os.environ.get('TAU2_DATA_DIR'))"


def _data_dir_after_import(env: dict[str, str]) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", CODE], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=120, check=True,
    )
    return proc.stdout.strip().splitlines()[-1]


def test_unset_data_dir_defaults_to_the_modelscope_snapshot():
    if not SNAPSHOT.is_dir():
        # nothing to default to on this machine: tau2's own fallback applies
        import pytest
        pytest.skip("modelscope tau3 snapshot not installed")
    env = {k: v for k, v in os.environ.items() if k != "TAU2_DATA_DIR"}
    assert _data_dir_after_import(env) == str(SNAPSHOT)


def test_explicit_data_dir_is_never_overridden():
    env = dict(os.environ, TAU2_DATA_DIR="/an/explicit/path")
    assert _data_dir_after_import(env) == "/an/explicit/path"
