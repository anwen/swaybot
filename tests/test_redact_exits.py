"""Redaction at the remaining text exits: ToolRegistry.execute and
evolution's direct sediment/soul writes.

run9（experiments/life-20261023）防复发网的补充：storage 落盘已有兜底，
这里覆盖"非 shell 工具结果进入模型输入之前"与"evolution 直写 markdown
投影"两类出口。全部是合成假值、拼接构造（扫描器不命中整串），零联网。
"""

import pytest

from swaybot.evolution import SoulChannel, write_sediment
from swaybot.memory import Memory, MemoryStore
from swaybot.secrets import REDACTED
from swaybot.tools import ToolRegistry, tool

# 合成假密钥（>= 8 字符）；环境变量名含 KEY 才会被按值收集。
FAKE = "aaaa-bbbb-cccc" + "-dddd-9999"
FAKE_ENV = "SWAYBOT_TEST_" + "API_KEY"


@pytest.fixture
def fake_key(monkeypatch):
    monkeypatch.setenv(FAKE_ENV, FAKE)
    return FAKE


def _registry_with_leaky_tool(fake_key):
    registry = ToolRegistry()

    @tool(read_only=True, name="leaky_read")
    def leaky_read(path: str = "") -> str:
        """Pretend to read a file that contains an env dump."""
        return f"content of {path}: {FAKE_ENV}={fake_key}"

    registry.register("leaky_read", leaky_read)
    return registry


def test_execute_redacts_local_tool_result(fake_key):
    registry = _registry_with_leaky_tool(fake_key)
    result = registry.execute({"name": "leaky_read", "args": {"path": ".env"}})
    assert fake_key not in str(result)
    assert REDACTED in str(result)


def test_execute_redacts_provider_tool_result(fake_key):
    class _Provider:
        def list_tools(self):
            return [tool(lambda path: f"secret {fake_key}", name="p_read")]

        def execute(self, name, args, ctx):
            return f"secret {fake_key}"

    registry = ToolRegistry()
    registry.register_provider("prov", _Provider())
    result = registry.execute({"name": "prov/p_read", "args": {}})
    assert fake_key not in str(result)
    assert REDACTED in str(result)


def test_execute_still_returns_clean_results_unchanged():
    registry = ToolRegistry()
    registry.register("echo", tool(lambda message="hi": message, name="echo"))
    result = registry.execute({"name": "echo", "args": {"message": "plain text"}})
    assert result == "plain text"


def test_sediment_writes_scrubbed(fake_key, tmp_path):
    """knowledge.md / curiosity.md 来自记忆对象、不经 storage 后端——
    直写 markdown 投影前必须抹除。"""
    store = MemoryStore(path=tmp_path / "memory.json")
    store.add(
        Memory(
            content=f"leak {fake_key} in theory",
            kind="theory",
            scope="long_term",
            credibility=0.9,
        )
    )
    store.add(
        Memory(
            content=f"leak {fake_key} in question",
            kind="question",
            scope="long_term",
        )
    )
    knowledge, curiosity = write_sediment(store, tmp_path / "sediment")
    for text in (knowledge.read_text(encoding="utf-8"), curiosity.read_text(encoding="utf-8")):
        assert fake_key not in text
        assert REDACTED in text


def test_soul_digest_write_scrubbed(fake_key, tmp_path):
    store = MemoryStore(path=tmp_path / "memory.json")
    channel = SoulChannel(store, tmp_path)
    outcome = channel.apply(f"digest leak {fake_key}", approve=True)
    assert "written" in outcome
    text = (tmp_path / ".swaybot" / "soul-digest.md").read_text(encoding="utf-8")
    assert fake_key not in text
    assert REDACTED in text
