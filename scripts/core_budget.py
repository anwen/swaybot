#!/usr/bin/env python3
"""核心规模预算：把 PRINCIPLES.md 的"小"机械化。

core = `python -m swaybot --brain echo`（默认工具注册表）按 import 图实际加载的闭包。
顶层 import（含顶层 try/except ImportError）算 eager——实测 openai/jinja2 全缺时
models/prompts 内部降级、__init__ 的 try 照样成功，llm_brain 仍会加载，预算宁可按
"会加载"计；函数/类体内的算 lazy（某些配置才加载）；DEFAULT_PATH_FUNCS（默认注册
表构造器）体内的 import 也按 eager 计；TYPE_CHECKING 忽略；动态 import 不追踪
（本包无此用法）。闭包已与真实运行的 sys.modules 核对（tests/test_core_budget.py）。

用法：python scripts/core_budget.py           # 超线/超 slack 退出码 1
      python scripts/core_budget.py --update  # 天花板重写为当前值
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "swaybot"
BUDGET_PATH = Path(__file__).resolve().parent / "core_budget.json"
SLACK = 0.10  # 核心缩水超过这个比例就必须降天花板
MEASURES = ("files", "sloc", "defs")
ENTRYPOINTS = ("swaybot", "swaybot.__main__")  # python -m swaybot 的必经点
DEFAULT_PATH_FUNCS = ("swaybot.tools:build_default_registry",)

# ── core/optional 边界：人工判定记录，改这里 = 改边界，必须可评审 ──────
# 边界要点：skills/models 被 agent/brain 顶层 import，默认必加载，拆出前先改源码；
# llm_brain/loop_guards/prompts 被包 __init__ 顶层 try 加载且永不失败（models/
# prompts 缺 openai/jinja2 时内部降级），实测每次默认运行都加载——变回可选层需
# 先把 __init__ 改成模块级 __getattr__ 懒加载；secrets 是核心工具出口与落盘的
# 安全不变量，没有"可选"形态；tools.* 与 guards 随默认注册表（build_default_
# registry）入核心；memory/reflection/run_log 是 PRINCIPLES 的成长原语（经验
# 沉淀 + 可复现），且都在默认路径上。
CORE: dict[str, str] = {
    "swaybot": "包 __init__，-m 必经", "swaybot.__main__": "-m 入口",
    "swaybot.cli": "CLI 与 inspect（离线复盘口子）",
    "swaybot.agent": "循环本体", "swaybot.agent_events": "类型化事件流（透明性输出口）",
    "swaybot.perception": "上下文组装", "swaybot.brain": "Brain 协议 + EchoBrain（可替换接缝）",
    "swaybot.task_state": "环境抽象", "swaybot.parsing": "动作解析与 fallback_action",
    "swaybot.permission": "权限策略闸", "swaybot.violations": "权限违例类型与记录",
    "swaybot.guards": "shell/fs 命令与路径闸", "swaybot.request_context": "工具执行的 contextvars",
    "swaybot.logging": "log_event 审计", "swaybot.instructions": "项目指令进上下文",
    "swaybot.skills": "技能库；agent 顶层 import，默认必加载",
    "swaybot.llm_brain": "LLM 大脑；__init__ 顶层 try 实际必加载（判定见上）",
    "swaybot.loop_guards": "防呆守卫，随 llm_brain 加载", "swaybot.prompts": "模板加载，随 llm_brain 加载",
    "swaybot.memory": "成长原语：经验沉淀", "swaybot.reflection": "成长原语：run→反思→记忆",
    "swaybot.run_log": "成长原语：runs.jsonl + inspect 回放（可复现）", "swaybot.storage": "JSON 落盘后端",
    "swaybot.utils": "通用小函数", "swaybot.dotenv": "零依赖 .env 加载",
    "swaybot.explorer": "探索模式（默认任务即 explore）",
    "swaybot.models": "Model 协议所在文件；brain 顶层 import，协议拆出前归核心",
    "swaybot.secrets": "密钥防线：按值抹除；安全不变量，不可选",
    "swaybot.tools": "Tool 协议/注册表 + echo/add/done/final_answer",
    "swaybot.tools.env": "env_info 工具", "swaybot.tools.todos": "todo 工具",
    "swaybot.tools.fs": "文件读写搜工具", "swaybot.tools.shell": "shell 工具",
    "swaybot.tools.web": "web 工具（随默认注册表入核心）", "swaybot.tools.output_limits": "输出截断",
    "swaybot.tools.file_locks": "文件锁（fs 用）", "swaybot.tools.code_quality": "质量钩子（fs 用）",
}
# 可选层：只在部分配置下加载。evolution 只被 cli 函数内 import（--life/--auto-
# evolve）——判定：它是"自我修改"的上层建筑，不是最小循环的经验沉淀。API 层
# （api extra）→ api/async_agent/bus/session/events；goals 与 metrics 挂在 API 上，
# 去留待用户决定，先按可选层守住。tools.provider 只被 TYPE_CHECKING 引用。
OPTIONAL: set[str] = {
    "swaybot.evolution", "swaybot.api", "swaybot.async_agent", "swaybot.bus",
    "swaybot.session", "swaybot.events", "swaybot.goals", "swaybot.goals.coordinator",
    "swaybot.goals.scheduler", "swaybot.metrics", "swaybot.tools.provider",
}

try:
    import tomllib
except ModuleNotFoundError:  # py<3.11：退化用正则判断 dependencies 空/非空
    tomllib = None  # type: ignore[assignment]

_DEPS_RE = re.compile(r"^dependencies\s*=\s*\[(.*)\]", re.S | re.M)


def discover(root: Path = PACKAGE) -> dict[str, Path]:
    """swaybot 包内全部 .py 模块 → 点号模块名。"""
    out: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out[".".join(("swaybot", *parts))] = path
    return out


def _targets(node, modname: str, modules: set[str], is_pkg: bool) -> set[str]:
    """一条 import 语句指向的包内模块（包外依赖不在预算内，忽略）。"""
    if isinstance(node, ast.Import):
        return {a.name for a in node.names if a.name in modules}
    # from-import 以所在包为基准；__init__.py（is_pkg）的所在包是它自己。
    parts = modname.split(".") if is_pkg else modname.split(".")[:-1]
    if node.level > 1:
        parts = parts[: len(parts) - (node.level - 1)]
    if node.module is None:  # from . import x —— x 可能是子模块，也可能只是名字
        pkg = ".".join(parts)
        hits = {f"{pkg}.{a.name}" for a in node.names if f"{pkg}.{a.name}" in modules}
        return hits or ({pkg} if pkg in modules else set())
    base = ".".join(parts + [node.module])
    return {base} if base in modules else set()


def _scan(tree: ast.Module, modname: str, modules: set[str], is_pkg: bool):
    """返回 (eager, lazy)；lazy 按 "模块:限定名" 归属到函数。"""
    eager: set[str] = set()
    lazy: dict[str, set[str]] = {}
    top_defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def walk(node, prefix: str) -> None:
        nonlocal eager
        for child in ast.iter_child_nodes(node):
            if isinstance(child, top_defs):
                walk(child, f"{prefix}.{child.name}" if prefix else child.name)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                hits = _targets(child, modname, modules, is_pkg)
                if prefix:
                    lazy.setdefault(f"{modname}:{prefix}", set()).update(hits)
                else:
                    eager |= hits
            else:
                walk(child, prefix)

    for stmt in tree.body:
        if isinstance(stmt, ast.If) and "TYPE_CHECKING" in ast.unparse(stmt.test):
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            eager |= _targets(stmt, modname, modules, is_pkg)
        elif isinstance(stmt, ast.Try):  # 顶层 try 的 import 也算 eager（见 docstring）
            for inner in ast.walk(stmt):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    eager |= _targets(inner, modname, modules, is_pkg)
        else:  # 顶层函数/类从这里进入，其体内的 import 才算 lazy
            walk(stmt, stmt.name if isinstance(stmt, top_defs) else "")
    return eager, lazy


def graph(modules: dict[str, Path]):
    """每模块的度量（行/SLOC/def 数）与 eager 邻接表（已并入种子 lazy 边）。"""
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    measures, adjacency = {}, {}
    for name, path in modules.items():
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        eager, lazy = _scan(tree, name, set(modules), path.name == "__init__.py")
        for seed in DEFAULT_PATH_FUNCS:
            eager |= lazy.get(seed, set())
        lines = src.splitlines()
        measures[name] = {
            "lines": len(lines),
            "sloc": sum(1 for ln in lines if ln.strip() and ln.strip()[0] != "#"),
            "defs": sum(isinstance(n, defs) for n in ast.walk(tree)),
        }
        adjacency[name] = eager
    return measures, adjacency


def closure(seeds, adjacency) -> set[str]:
    seen: set[str] = set()
    todo = list(seeds)
    while todo:
        mod = todo.pop()
        if mod not in seen and mod in adjacency:
            seen.add(mod)
            todo.extend(adjacency[mod])
    return seen


def pyproject_dependencies(root: Path = ROOT) -> list[str]:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(text).get("project", {}).get("dependencies", [])
    body = _DEPS_RE.search(text)
    return [] if not body or not body.group(1).strip() else ["<nonempty>"]


def totals_for(measures, core, modules) -> dict[str, int]:
    """core 组的总量：files / sloc / defs。"""
    names = set(core) & set(modules)
    totals = {"files": len(names)}
    for key in ("sloc", "defs", "lines"):
        totals[key] = sum(measures[n][key] for n in names)
    return totals


def core_totals(modules=None, core=None) -> dict[str, int]:
    modules = discover() if modules is None else modules
    return totals_for(graph(modules)[0], CORE if core is None else core, modules)


def check(modules=None, budget=None, core=None, optional=None) -> list[str]:
    """返回问题列表（空 = 在预算内）。参数可注入，供测试用。"""
    modules = discover() if modules is None else modules
    budget = json.loads(BUDGET_PATH.read_text(encoding="utf-8")) if budget is None else budget
    core = CORE if core is None else core
    optional = OPTIONAL if optional is None else optional
    fresh = sorted(set(modules) - set(core) - set(optional))
    if fresh:
        return [f"新模块未分类（core 还是 optional 必须显式决策）：{', '.join(fresh)}；"
                "编辑 scripts/core_budget.py 的 CORE/OPTIONAL 表"]
    if stale := sorted((set(core) | set(optional)) - set(modules)):
        return [f"CORE/OPTIONAL 表里有已不存在的模块（删除要落成表项修改）：{', '.join(stale)}"]
    if dup := sorted(set(core) & set(optional)):
        return [f"同时归入 core 与 optional：{', '.join(dup)}"]
    problems = []
    if off := sorted(closure(ENTRYPOINTS, graph(modules)[1]) - set(core)):
        problems.append(f"这些模块被默认 echo 运行实际加载，却归在 optional：{', '.join(off)}；"
                        "先把源码顶层 import 改成函数内懒加载，或显式升入 core")
    if deps := pyproject_dependencies():
        problems.append(f"pyproject project.dependencies 必须为空（零必需运行时依赖），现在是：{deps}")
    totals = totals_for(graph(modules)[0], core, modules)
    ceilings, slack = budget["core"], budget.get("slack", SLACK)
    for key in MEASURES:
        actual, ceiling = totals[key], ceilings[key]
        if actual > ceiling:
            problems.append(f"核心 {key} 超预算：{actual} > {ceiling}。涨核心要有意识：改 "
                            "scripts/core_budget.json（或 python scripts/core_budget.py "
                            "--update）并在提交里写明理由")
        elif actual < ceiling and 1 - actual / ceiling > slack:
            problems.append(f"核心 {key} 缩水到 {actual}（天花板 {ceiling}，余量 "
                            f"{1 - actual / ceiling:.0%} 超过 slack {slack:.0%}）：把天花板"
                            "降下来（python scripts/core_budget.py --update）——删代码与改天花板同等级")
    return problems


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    modules = discover()
    measures, adjacency = graph(modules)
    loaded = closure(ENTRYPOINTS, adjacency)
    print(f"核心闭包（python -m swaybot --brain echo 实际加载，{len(loaded)} 个模块）：")
    for name in sorted(loaded):
        m = measures[name]
        print(f"  {name}  {m['lines']} 行 / {m['sloc']} SLOC / {m['defs']} defs")
    if "--update" in argv or "update" in argv:
        totals = totals_for(measures, CORE, modules)
        budget = {"note": "核心规模天花板。调整必须带理由写进提交；--update 按当前值重写。",
                  "slack": SLACK, "core": {k: totals[k] for k in MEASURES}}
        BUDGET_PATH.write_text(json.dumps(budget, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"天花板已重写为当前值：{budget['core']}")
        return 0
    problems = check(modules)
    totals = totals_for(measures, CORE, modules)
    ceilings = json.loads(BUDGET_PATH.read_text(encoding="utf-8"))["core"]
    print(f"core 总量：{totals['files']} 文件 / {totals['sloc']} SLOC / {totals['defs']} defs"
          f"（天花板 {ceilings['files']}/{ceilings['sloc']}/{ceilings['defs']}）")
    print(*problems, "core budget: " + ("FAILED" if problems else "ok"), sep="\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
