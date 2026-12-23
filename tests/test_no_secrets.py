"""Scanner regression tests: patterns fire, placeholders pass, repo is clean.

The scanner logic is imported from scripts/scan_secrets.py directly (no
subprocess string-building here); scan_repo() calls git internally. All
sample tokens below are assembled from parts so this file never contains
a scannable credential-shaped literal. Runs well under 2 seconds.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = ROOT / "scripts" / "scan_secrets.py"

_spec = importlib.util.spec_from_file_location("scan_secrets", _SCRIPT)
scan_secrets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan_secrets)


def _findings(text):
    return scan_secrets.scan_text(text)


def test_mask_format():
    assert scan_secrets.mask("a" * 32) == "aaaaaa…" + "a" * 4
    assert scan_secrets.mask("short") == "sh…rt"


def test_each_pattern_category_fires():
    cases = [
        ("bigmodel-key", "a" * 32 + "." + "B1c2D3e4F5g6H7i8"),
        ("openai-style", "sk-" + "a1" * 12),
        ("github-token", "ghp_" + "a1B2" * 8),
        ("github-token", "github_pat_" + "a1B2" * 8),
        ("slack-token", "xoxb-" + "a1" * 6),
        ("aws-key", "AKIA" + "A1B2C3D4E5F6G7H8"),
        ("jwt", "eyJ" + "a1" * 6 + "." + "eyJ" + "b2" * 6 + "." + "c3" * 8),
        ("encrypted-cred", "enc:" + "a1B2c3D4"),
        ("bearer", "Bearer " + "a1" * 11),
    ]
    for category, token in cases:
        found = _findings(token)
        assert found, f"pattern {category} did not fire on assembled sample"
        assert found[0][2] == category, (category, found)
        assert token not in found[0][3], "output must be masked"


def test_secret_assignment_fires():
    found = _findings("MY_API_TOKEN=" + "a1" * 8)
    assert found and found[0][2] == "secret-assignment"
    assert "MY_API_TOKEN=" in found[0][3]
    assert ("a1" * 8) not in found[0][3]


def test_placeholders_pass():
    benign = [
        "MY_TOKEN = your-" + "key" * 8,
        "API_KEY=" + "x" * 4 + "1234567890",
        "PASSWORD=change-" + "me" * 8,
        "sk-" + "x" * 8 + "1234567890123",
        "API_KEY = not-a-" + "real" * 4,
    ]
    for text in benign:
        assert _findings(text) == [], text


def test_benign_code_and_prose_pass():
    benign = [
        'TOKEN_KEYS = ("prompt_tokens", "completion_tokens")',  # 代码标识符
        "export KEY=$OTHER_VAR",  # 变量代指
        "the token count is 42",  # 散文
        "TOKEN=short",  # 值太短
        "total_tokens=12",  # 数字计数
    ]
    for text in benign:
        assert _findings(text) == [], text


def test_current_checkout_is_clean():
    findings = scan_secrets.scan_repo(ROOT)
    assert findings == [], (
        "tracked files contain credential-shaped strings; "
        f"review before committing: {findings[:10]}"
    )
