"""By-value secret redaction — the bottom line under every text exit.

生命实验 run9（experiments/life-20261023）把 SWAYBOT_API_KEY 的真实值原样
写进了 runs.jsonl：旧清洗只认 NAME=value 形态且只作用于 shell 输出，
`printenv KEY` 这类裸值输出和非 shell 出口（记忆、会话日志、rollout）
全部漏过。本模块在调用时收集进程环境里"名字像密钥"的变量值
（名字含 KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL，值长度 >= 8），把它们的值
无论以什么形态出现在文本里都替换为 [REDACTED]；同时保留原有的
NAME=value 形态抹除。零依赖。
"""

import os
import re

REDACTED = "[REDACTED]"

# 值短于该长度不视为密钥（避免误伤普通单词/路径）。
_MIN_VALUE_LEN = 8

_SECRET_NAME_RE = re.compile(r"(?i)(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)")

# NAME=value 形态：连不在当前环境里的值也拦（例如从文件读出的旧 key）。
# 名字必须以密钥词作为最后一个下划线段（SWAYBOT_API_KEY、GITHUB_TOKEN、api_key，
# 或裸的 PASSWORD）——不能只是更长单词的一个片段，否则 max_tokens=1024、
# sort_keys=False 这类普通代码会被改写（落盘的记忆里混进 [REDACTED] 会被模型
# 原样写回代码）。值还须像密钥：>= 8 字符、不是纯数字或布尔字面量。
# 按值抹除是主线，这一形态只是兜底。
_ASSIGNMENT_RE = re.compile(
    r"\b([A-Za-z0-9]+(?:_[A-Za-z0-9]+)*"
    r"_(?:key|token|secret|password|credential|KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)"
    r"|KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)=(\S+)"
)
_NOT_SECRET_VALUES = frozenset({"true", "false", "none", "null"})


def _redact_assignment(match: "re.Match[str]") -> str:
    value = match.group(2)
    if len(value) < _MIN_VALUE_LEN or value.isdigit() or value.lower() in _NOT_SECRET_VALUES:
        return match.group(0)
    return f"{match.group(1)}={REDACTED}"

# (当前环境命中的值元组, 编译好的按值正则) 缓存；环境变了自动重建。
_value_cache: tuple[tuple[str, ...], re.Pattern[str] | None] | None = None


def _secret_values() -> tuple[str, ...]:
    """Values of secret-looking env vars, longest first (prefix safety)."""
    values = {
        value
        for name, value in os.environ.items()
        if len(value) >= _MIN_VALUE_LEN and _SECRET_NAME_RE.search(name)
    }
    return tuple(sorted(values, key=len, reverse=True))


def _value_pattern() -> re.Pattern[str] | None:
    """Compiled alternation over current env secret values, or None."""
    global _value_cache
    values = _secret_values()
    if not values:
        return None
    if _value_cache is not None and _value_cache[0] == values:
        return _value_cache[1]
    pattern = re.compile("|".join(re.escape(value) for value in values))
    _value_cache = (values, pattern)
    return pattern


def redact(text: str) -> str:
    """Erase known env secret values and NAME=value assignments from text."""
    pattern = _value_pattern()
    if pattern is not None:
        text = pattern.sub(REDACTED, text)
    return _ASSIGNMENT_RE.sub(_redact_assignment, text)


def redact_record(obj):
    """Recursively redact every string in a JSON-like structure.

    Returns a new structure: dicts/lists/tuples are walked, strings (keys
    and values) pass through redact(), other scalars are untouched. One
    env scan per call, so cheap enough to sit on every persistence write.
    """
    pattern = _value_pattern()

    def walk(node):
        if isinstance(node, str):
            text = pattern.sub(REDACTED, node) if pattern is not None else node
            return _ASSIGNMENT_RE.sub(_redact_assignment, text)
        if isinstance(node, dict):
            return {walk(key): walk(value) for key, value in node.items()}
        if isinstance(node, list):
            return [walk(item) for item in node]
        if isinstance(node, tuple):
            return tuple(walk(item) for item in node)
        return node

    return walk(obj)
