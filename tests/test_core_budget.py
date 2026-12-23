"""core_budget：把 PRINCIPLES.md 的"小"机械化（核心规模预算）。

script 与闭包的对应关系是这套预算的地基：test_closure_matches_runtime
把 AST 静态闭包与真实运行（--brain echo，可选依赖全部屏蔽）加载的
sys.modules 逐模块对比，静态分析一旦漂移立刻暴露。
"""

import subprocess
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import core_budget  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# 在子进程里屏蔽全部可选依赖（openai/jinja2/...），模拟零依赖安装下
# `python -m swaybot --brain echo` 的一次真实运行，回显实际加载的模块。
_PROBE = textwrap.dedent(
    """
    import sys

    class _BlockOptionalDeps:
        blocked = ("openai", "jinja2", "fastapi", "uvicorn", "pydantic",
                   "httpx", "croniter")

        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in self.blocked:
                raise ModuleNotFoundError(f"blocked: {name}", name=name)

    sys.meta_path.insert(0, _BlockOptionalDeps())
    from swaybot.cli import main

    main(["--brain", "echo", "--max-steps", "1", "--no-memory", "budget-probe"])
    print("\\n".join(sorted(m for m in sys.modules if m.startswith("swaybot"))))
    """
)


def test_real_repo_is_within_budget():
    assert core_budget.check() == []


def test_every_module_is_classified():
    modules = set(core_budget.discover())
    assert core_budget.CORE.keys() | core_budget.OPTIONAL == modules
    assert not core_budget.CORE.keys() & core_budget.OPTIONAL


def test_project_dependencies_are_empty():
    assert core_budget.pyproject_dependencies() == []


def test_closure_matches_runtime_sys_modules():
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, cwd=ROOT
    )
    assert out.returncode == 0, out.stderr
    runtime = {t for t in out.stdout.split() if t == "swaybot" or t.startswith("swaybot.")}
    _, adjacency = core_budget.graph(core_budget.discover())
    expected = core_budget.closure(core_budget.ENTRYPOINTS, adjacency)
    # python -m 经 runpy 把 __main__.py 以 "__main__" 之名执行，该文件不会
    # 以 "swaybot.__main__" 出现在 sys.modules 里；它照样是必经的入口代码。
    expected.discard("swaybot.__main__")
    assert runtime == expected


def test_over_budget_fails_and_says_how_to_raise():
    totals = core_budget.core_totals()
    budget = {"slack": 0.10, "core": {**totals, "sloc": totals["sloc"] - 10}}
    problems = core_budget.check(budget=budget)
    assert len(problems) == 1
    assert "核心 sloc 超预算" in problems[0]
    assert "--update" in problems[0]  # 消息要说明如何有意识地抬天花板


def test_shrunken_core_demands_a_lower_ceiling():
    totals = core_budget.core_totals()
    budget = {"slack": 0.10, "core": {**totals, "sloc": int(totals["sloc"] * 1.2)}}
    problems = core_budget.check(budget=budget)
    assert len(problems) == 1
    assert "核心 sloc 缩水" in problems[0]
    assert "--update" in problems[0]  # 删代码之后必须把天花板降下来


def test_unclassified_module_forces_a_decision():
    modules = {**core_budget.discover(), "swaybot.brand_new": Path("nope.py")}
    problems = core_budget.check(modules=modules)
    assert len(problems) == 1
    assert "swaybot.brand_new" in problems[0]
    assert "未分类" in problems[0]


def test_default_run_loading_an_optional_module_fails():
    core = {k: v for k, v in core_budget.CORE.items() if k != "swaybot.utils"}
    problems = core_budget.check(core=core)
    assert len(problems) == 1
    assert "swaybot.utils" in problems[0]
    assert "optional" in problems[0]
