# SwayBot 工程原则

> SOUL.md 是 agent 的灵魂——它如何思考与成长；本文是项目的工程原则——我们如何构建它。
> 原则约束的是每个贡献者的决策，包括未来的 agent 自己修改这些代码时。

## 核心原则

> **用尽可能小、透明、可替换的核心，让 Agent 的每次经验积累和每次自我修改都能被观察、验证和复现。**
>
> 这才是它从早期原型逐步走向研究平台的关键。

"小、透明、可替换"是对核心的约束；"可观察、可验证、可复现"是对每次成长的要求——无论是记忆的沉淀还是代码的自我修改。两者合在一起定义了"研究平台"：任何行为变化都能被归因、被对照、被重放。

## 落到现有实践的判据

- **小** —— 核心包保持零必需运行时依赖；新能力默认问"能否作为可选层挂上"，而不是"加进核心"。删代码与加代码同等级。
- **透明** —— agent 循环对外的唯一输出口是类型化事件流（`swaybot/agent_events.py`）；持久化用可读的 JSON/JSONL；提示词是模板文件而非硬编码字符串。
- **可替换** —— Brain / Model / Tool / Hook / 存储均为协议或注册件；任何一层都能被换掉或 mock（`ScriptedModel` 即为此存在）。
- **可观察** —— 每步的模型输入输出、token、耗时、错误随事件与 `runs.jsonl` 落盘，`swaybot inspect` 可离线复盘。
- **可验证** —— 行为变化必须带回归测试（如提示词缓存前缀不变量、guard 触发）；基准分数是最终的事实源。
- **可复现** —— 评测确定性优先；同一任务可用脚本化模型重放，真实运行按 run log / session JSONL 归档。

## 核心规模预算：把"小"机械化

"小"由 `scripts/core_budget.py` 守住：用 AST 算出 `python -m swaybot --brain echo`（默认工具注册表）实际加载的模块闭包，作为核心的机械定义——入口/循环/事件流/权限/记忆与反思等成长原语在核心，LLM 之外的自演化层、API 服务层（bus/session/events/api/goals）、metrics 等只在部分配置下加载的都是可选层。天花板存在 `scripts/core_budget.json`（文件数 / SLOC / def 数），超线即测试失败；涨核心 = 改 `scripts/core_budget.py` 的 CORE/OPTIONAL 判定表 + 抬天花板，都要在提交里说明理由。核心缩水超过 slack（10%）也失败：删代码之后必须把天花板降下来（`python scripts/core_budget.py --update` 按当前值重写）——删代码与改天花板同等级。零必需运行时依赖同票检查：`pyproject.toml` 的 `project.dependencies` 必须为空。

## 改动前的问题清单

1. 这会让核心变大吗？能否放在核心之外达到同样效果？
2. 改动带来的行为差异能否被观察（事件/日志）与验证（测试/基准）？
3. 换掉这个部件时，其余部分是否不受影响？

若答案是"看不见、测不了、拆不开"，先改设计，再写代码。

## 记录在案的移除标准

- **文本模式（`SWAYBOT_FORCE_TEXT_MODE` + `system.j2` + `parsing.py` 回退层）**：**已按本条标准删除
  （2026-12-24）**。证据：本地全量证据扫描——`experiments/` 下 1087 个文件与 `~/.swaybot` 全部 7 个文件
  （runs/sessions/memory/violations）里 `model.text_mode_fallback` 事件与全部自动降级签名零触发；
  tracked 文件中的命中均为源码/测试/文档本身。端点拒绝 tool call 现在显式报错（`metadata["error"]` →
  `model_failed`），不再静默降级；`PROSE_TOOL_TAG_RE` / `fallback_action` 等仍有非文本模式活调用者的
  助手保留在 `parsing.py`。
