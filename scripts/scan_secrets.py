#!/usr/bin/env python3
"""Scan git-tracked content for credential-shaped strings.

零依赖（stdlib）。这是这个仓库的第二次泄露（2026-10-23 run9 把
SWAYBOT_API_KEY 写进了 runs.jsonl 并推上公开远端）之后的常驻扫描器：
提交前扫暂存文件，推送前扫将要推送的全部 blob（历史里已有密钥也能拦）。

输出只含 文件:行号 + 类别 + 掩码片段（前 6 位 + … + 后 4 位），
绝不输出完整值。有命中时退出码为 1。

用法：
  python3 scripts/scan_secrets.py                  # 扫描全部 git 跟踪文件
  python3 scripts/scan_secrets.py --staged         # pre-commit：只扫暂存文件
  python3 scripts/scan_secrets.py --push-ref SHA   # pre-push：SHA 可达的全部 blob
  python3 scripts/scan_secrets.py --files f1 f2    # 显式指定文件
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

MAX_BLOB_BYTES = 5_000_000  # 推送扫描跳过超大 blob（文本才扫）

PATTERNS = (
    # bigmodel/zhipu key：<32 位 hex>.<16 位字母数字>
    ("bigmodel-key", re.compile(r"\b[0-9a-f]{32}\.[A-Za-z0-9]{16}\b")),
    # sk- 开头、总长 >= 20 的 key（OpenAI 风格）
    ("openai-style", re.compile(r"\bsk-[A-Za-z0-9_-]{17,}\b")),
    ("github-token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    # JWT：三段 base64url，前两段以 eyJ 开头（{" 的编码）
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    # enc: 开头的加密凭据
    ("encrypted-cred", re.compile(r"\benc:[A-Za-z0-9+/=_-]{8,}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b")),
)

# NAME= 像密钥（大写环境变量风格——小写代码标识符一律不算）、值 >= 12
# 且是凭据字符集（排除代指/元组/散文）。值两侧允许引号。
ASSIGNMENT_RE = re.compile(
    r"\b([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)[A-Z0-9_]*)"
    r"\s*=\s*[\"']?([A-Za-z0-9+/=_-]{12,})[\"']?"
)

# 值含这些子串视为占位符，不算命中（小写比较）。
PLACEHOLDER_SUBSTRINGS = (
    "your", "example", "redacted", "xxxx", "****", "<", ">",
    "placeholder", "dummy", "change-me", "not-a-real", "sample",
)

# 仓库里已存在的整串占位字面量（按精确匹配跳过）。
WHITELIST = frozenset({
    "sk-super-secret-value",  # tests/test_shell.py 的合成 fixture
})


def mask(text: str) -> str:
    """掩码：长值前 6 + … + 后 4；短值只留首尾各 2。"""
    if len(text) <= 12:
        return text[:2] + "…" + text[-2:]
    return text[:6] + "…" + text[-4:]


def _is_placeholder(token: str) -> bool:
    if token in WHITELIST:
        return True
    lowered = token.lower()
    return any(sub in lowered for sub in PLACEHOLDER_SUBSTRINGS)


def scan_text(text: str, label: str = "<text>") -> list[tuple]:
    """Scan one text blob; return (label, line, category, masked) tuples."""
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for category, pattern in PATTERNS:
            for match in pattern.finditer(line):
                token = match.group(0)
                if _is_placeholder(token):
                    continue
                findings.append((label, lineno, category, mask(token)))
        for match in ASSIGNMENT_RE.finditer(line):
            name, value = match.group(1), match.group(2)
            if _is_placeholder(value) or _is_placeholder(name + "=" + value):
                continue
            findings.append((label, lineno, "secret-assignment", f"{name}={mask(value)}"))
    return findings


def scan_content(data: bytes, label: str) -> list[tuple]:
    if b"\x00" in data or len(data) > MAX_BLOB_BYTES:
        return []
    return scan_text(data.decode("utf-8", errors="replace"), label)


def scan_files(root: Path, names: list[str]) -> list[tuple]:
    findings = []
    for name in names:
        path = root / name
        if not path.is_file():
            continue
        findings.extend(scan_content(path.read_bytes(), name))
    return findings


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", *args], cwd=str(root), input=stdin,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return result.stdout


def scan_repo(root: Path) -> list[tuple]:
    names = _git(root, "ls-files", "-z").decode().split("\0")
    return scan_files(root, [n for n in names if n])


def scan_staged(root: Path) -> list[tuple]:
    out = _git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    names = [n for n in out.decode().split("\0") if n]
    return scan_files(root, names)


def scan_push_ref(root: Path, ref: str) -> list[tuple]:
    """Scan every blob reachable from ``ref`` — catches secrets already in history."""
    paths: dict[str, str] = {}
    shas: list[str] = []
    for line in _git(root, "rev-list", "--objects", ref).decode().splitlines():
        sha, _, path = line.partition(" ")
        shas.append(sha)
        if path:
            paths[sha] = path
    check = _git(
        root, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        stdin=("\n".join(shas) + "\n").encode(),
    ).decode()
    blobs = [
        sha for line in check.splitlines()
        if len(line.split()) == 3 and line.split()[1] == "blob"
        for sha in [line.split()[0]]
        if int(line.split()[2]) <= MAX_BLOB_BYTES
    ]
    findings = []
    if not blobs:
        return findings
    stream = _git(root, "cat-file", "--batch", stdin=("\n".join(blobs) + "\n").encode())
    pos = 0
    while pos < len(stream):
        nl = stream.index(b"\n", pos)
        header = stream[pos:nl].decode()
        sha, _, size_text = header.rpartition(" ")
        size = int(size_text)
        start = nl + 1
        findings.extend(
            scan_content(stream[start : start + size], paths.get(sha, sha[:12]))
        )
        pos = start + size + 1  # cat-file --batch 在内容后补一个换行
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--staged", action="store_true", help="scan staged files (pre-commit)")
    parser.add_argument("--push-ref", help="scan all blobs reachable from a commit (pre-push)")
    parser.add_argument("--files", nargs="*", help="scan explicit files")
    args = parser.parse_args(argv)

    root = Path(subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE, check=True,
    ).stdout.decode().strip())

    if args.push_ref:
        findings = scan_push_ref(root, args.push_ref)
    elif args.staged:
        findings = scan_staged(root)
    elif args.files:
        findings = scan_files(root, args.files)
    else:
        findings = scan_repo(root)

    for label, lineno, category, masked in findings:
        print(f"{label}:{lineno} [{category}] {masked}")
    print(f"scan_secrets: {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
