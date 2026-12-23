"""By-value secret redaction: module behavior + every persistence exit.

run9（experiments/life-20261023）防复发回归网。这里全部是合成假值，
拼接构造（扫描器不会在本文件命中整串），零联网、零真实密钥。
"""

import json

import pytest

from swaybot.agent_events import RunBegin, RunEnd, StepEnd
from swaybot.memory import Memory, MemoryStore
from swaybot.models import RecordingModel, ScriptedModel
from swaybot.run_log import RunLogRecorder
from swaybot.secrets import REDACTED, redact, redact_record
from swaybot.session import SessionManager
from swaybot.tools.shell import create_shell_tool

# 合成假密钥（>= 8 字符）；环境变量名含 KEY 才会被按值收集。
FAKE = "aaaa-bbbb-cccc" + "-dddd-9999"
FAKE_ENV = "SWAYBOT_TEST_" + "API_KEY"


@pytest.fixture
def fake_key(monkeypatch):
    monkeypatch.setenv(FAKE_ENV, FAKE)
    return FAKE


def test_bare_value_redacted_in_any_form(fake_key):
    out = redact(f"prefix {fake_key} suffix")
    assert fake_key not in out
    assert REDACTED in out


def test_bare_value_redacted_inside_json(fake_key):
    out = redact(json.dumps({"result": f"leak {fake_key}"}))
    assert fake_key not in out
    assert REDACTED in out


def test_assignment_form_redacted(fake_key):
    out = redact(f"{FAKE_ENV}={fake_key}")
    assert fake_key not in out
    assert f"{FAKE_ENV}={REDACTED}" in out


def test_assignment_form_redacted_even_when_not_in_env(fake_key):
    # 值不在当前环境（例如从文件读出的旧 key）也按 NAME=value 抹。
    out = redact("OTHER_" + "TOKEN=your-token-value-here")
    assert "your-token-value-here" not in out
    assert "OTHER_" + f"TOKEN={REDACTED}" in out


def test_ordinary_code_is_not_rewritten():
    # 按值抹除之外的那条兜底规则曾把 max_tokens、sort_keys、裸的 key= 当成密钥。
    code = (
        "brain = LLMBrain(max_tokens=1024, sort_keys=False, key=lambda x: x)\n"
        "token_count = 5; monkey = 'see'; TOKEN = 'abc'; password = 12345678\n"
    )
    assert redact(code) == code
    record = {"observation": code, "args": {"max_tokens": 1024}}
    assert redact_record(record) == record


def test_assignment_form_keeps_the_name_and_catches_common_shapes():
    out = redact(
        "export GITHUB_TOKEN=" + "ghp_" + "0123456789abcdefghij\n"
        "DB_PASSWORD=hunter2!\nopenai.api_key = 'x'\n"
    )
    assert f"GITHUB_TOKEN={REDACTED}" in out
    assert f"DB_PASSWORD={REDACTED}" in out
    assert "ghp_0123" not in out and "hunter2!" not in out
    assert "openai.api_key = 'x'" in out  # 不是 NAME=value 形态，交给按值抹除


def test_below_threshold_value_not_redacted(monkeypatch):
    monkeypatch.setenv(FAKE_ENV, "abc")  # < 8 字符阈值
    assert redact("value abc kept") == "value abc kept"


def test_plain_named_setting_not_redacted(monkeypatch):
    # 名字不像密钥的普通值（>= 8 字符）不得误伤。
    monkeypatch.setenv("SWAYBOT_TEST_" + "THEME", "dark-forest-green")
    assert redact("theme dark-forest-green kept") == (
        "theme dark-forest-green kept"
    )


def test_redact_record_walks_nested_and_keeps_scalars(fake_key):
    record = {
        "result": f"leak {fake_key}",
        "nested": [{"deeper": f"also {fake_key}"}],
        "count": 3,
        "none": None,
        "ratio": 1.5,
    }
    out = redact_record(record)
    assert fake_key not in json.dumps(out, ensure_ascii=False)
    assert REDACTED in out["result"]
    assert REDACTED in out["nested"][0]["deeper"]
    assert out["count"] == 3 and out["none"] is None and out["ratio"] == 1.5


def test_redact_record_is_idempotent(fake_key):
    once = redact_record({"result": f"leak {fake_key}"})
    assert redact_record(once) == once


def test_shell_tool_output_scrubbed_at_source(fake_key, tmp_path):
    """run9 的原始形态：printenv 只输出裸值，也必须在源头被抹掉。"""
    tool = create_shell_tool(tmp_path)
    tool._shell.set_guard_mode("danger")
    out = tool(command=f"printenv {FAKE_ENV}")
    assert fake_key not in out
    assert REDACTED in out


def test_shell_tool_name_value_form_preserves_name(fake_key, tmp_path):
    tool = create_shell_tool(tmp_path)
    tool._shell.set_guard_mode("danger")
    out = tool(command=f"env | grep {FAKE_ENV}")
    assert fake_key not in out
    assert f"{FAKE_ENV}={REDACTED}" in out


def test_run_log_record_scrubbed(fake_key, tmp_path):
    recorder = RunLogRecorder.for_memory(tmp_path / "memory.json")
    recorder(RunBegin(task="t", max_steps=3))
    recorder(
        StepEnd(
            step=1,
            action={"name": "run_shell_command", "args": {"command": "printenv K"}},
            result=f"leak {fake_key}",
        )
    )
    recorder(RunEnd(steps=1, done=True, status="finished"))
    text = (tmp_path / "runs.jsonl").read_text(encoding="utf-8")
    assert fake_key not in text
    assert REDACTED in text


def test_session_jsonl_scrubbed(fake_key, tmp_path):
    manager = SessionManager(base_dir=tmp_path)
    manager.append("sess1", {"role": "user", "content": f"leak {fake_key}"})
    text = (tmp_path / "sess1.jsonl").read_text(encoding="utf-8")
    assert fake_key not in text
    assert REDACTED in text
    assert manager.load("sess1")[0]["content"].endswith(REDACTED)


def test_rollout_recorder_scrubbed(fake_key, tmp_path):
    model = RecordingModel(ScriptedModel([{"text": "ok"}]), tmp_path)
    model.generate([{"role": "user", "content": f"leak {fake_key}"}])
    rollout = next(tmp_path.glob("model-io-*.jsonl"))
    text = rollout.read_text(encoding="utf-8")
    assert fake_key not in text
    assert REDACTED in text


def test_memory_store_persistence_scrubbed(fake_key, tmp_path):
    store = MemoryStore(path=tmp_path / "memory.json")
    store.add(Memory(content=f"leak {fake_key}"))
    text = (tmp_path / "memory.json").read_text(encoding="utf-8")
    assert fake_key not in text
    assert REDACTED in text
