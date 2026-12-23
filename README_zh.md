# SwayBot

> 一个轻量优雅、会自己成长进化的 Agent。

SwayBot 的设计追求小而美：体积轻巧、结构清晰、能力开放。它不会在一开始就做尽所有事情，而是从一个最小内核出发，通过经验不断扩展自身——习得新技能、优化行为方式、适应新的任务。

## 愿景

我们相信，下一代 Agent 不应该是庞大的单体系统，而应该具备以下特质：

- **轻量** —— 易于运行、易于理解、易于修改。
- **优雅** —— 每个部分都有其存在的理由。
- **自我进化** —— 能够观察、记忆，并随时间不断改进自己的行为。

SwayBot 就是一次让这种 Agent 成真的尝试。

## 核心理念

- **最小内核，生长式边界** —— 从简单开始，通过学习能力而非硬编码来扩展。
- **经验即结构** —— 把学到的东西转化为可复用的模式、工具和工作流。
- **与人类意图对齐的进化** —— 成长由目标、反馈和明确边界共同引导。

## 快速开始

SwayBot 基于 Python 3.10+ 构建，核心无运行时依赖。

```bash
# 克隆仓库
git clone https://github.com/askender/swaybot.git
cd swaybot

# 以可编辑模式安装
pip install -e .

# 运行 Agent
python -m swaybot "count to 3" --max-steps 5
```

### 运行测试

```bash
pip install -e ".[dev]"
pytest
```

基准适配器测试还需要 tau2-bench / MiniHack 环境（未打包成可选依赖）；缺少它们时少数测试会在 import 阶段失败（环境差异，不是回归）。

## 架构

最小循环为 `感知 → 思考 → 行动 → 观察 → 循环`：

- `Environment`（`swaybot/task_state.py`）保存任务、步数计数器和观察历史。
- `Brain`（`swaybot/brain.py`）决定下一步动作。默认的 `EchoBrain` 是确定性大脑，无需 API 密钥。
- `ToolRegistry` 将动作分发给工具。内置工具包括 `echo`、`add`、`done`、`final_answer`、`env_info`、`todo_read`/`todo_write`、`web_search`/`web_fetch`，以及工作区/shell 工具（`read_file`、`write_file`、`edit_file`、`list_directory`、`search_files`、`grep`、`run_shell_command`）；文件与 shell 访问受权限模式约束。
- `Agent` 将它们串联起来，运行到任务完成或步数耗尽。

CLI 支持 `--brain {echo,llm}`、`--reflect`、`--plan`、`--explore`、`--permission-mode {read-only,workspace-write,danger}`、`--output-format {text,json}`、记忆路径 `--data-dir` / `--memory` / `--no-memory`，以及生活/进化模式旗标（`--life`、`--auto-evolve`、`--allow-soul-edit`）；完整列表见 `python -m swaybot --help`。

## 技能

SwayBot 默认从 `./skills` 加载技能库（可用 `--skills` 覆盖）。每个技能是一个 Markdown 文件（nanobot 风格 `skills/<name>/SKILL.md` 或扁平 `skills/*.md`），带 YAML frontmatter（`name`、`description`、`tags`）。每一轮，名称、描述或标签与任务匹配的技能会被注入 system prompt。

## 记忆

SwayBot 可选地使用 `MemoryStore` 来记录经验、事实、理论、猜想和灵感。记忆按 `scope` 区分为 `short_term`（单次运行的原始经验）和 `long_term`（经过反思验证的长期知识）。每条记忆都携带来源、证据、可信度、意外程度和标签，以便 Agent 后续检索相关的长期上下文或寻找反例。短期步骤超过步数或上下文预算时会自动压缩（归档为长期记忆）——默认开启，可用 `--no-compaction` 关闭。

```python
from swaybot import Agent, MemoryStore

store = MemoryStore(path="~/.swaybot/memory.json")
agent = Agent(memory=store)
agent.run("explore a topic", max_steps=5)
```

## 反思

一次运行结束后，SwayBot 可以对发生的事情进行反思：总结经历、标记意外事件、检测记忆中的矛盾，并根据已存储的事实验证主张。反思结果会被存为 `long_term` 的 `theory` 记忆，形成一个自我改进的循环——原始经验逐渐转化为结构化知识。

```bash
python -m swaybot "explore colors" --max-steps 5 --reflect
```

输出以可读的工具调用形式呈现：

```text
Step 1: echo(message="thinking...") → thinking...
Step 2: done() → finished
```

## 大模型大脑

SwayBot 可以将 OpenAI 兼容的聊天模型作为大脑。安装可选依赖后使用 `--brain llm` 运行：

```bash
pip install -e ".[llm]"
export SWAYBOT_API_KEY="your-key"
export SWAYBOT_API_BASE="https://api.example.com/v1"
export SWAYBOT_MODEL="your-model"
python -m swaybot "2+2 等于多少？" --brain llm --max-steps 3 --reflect
```

或者在项目根目录创建 `.env` 文件（参考 `.env.example`），CLI 会自动加载。默认情况下，记忆会持久化到 `~/.swaybot/memory.json`；可使用 `--data-dir` 或 `--memory` 自定义位置，或使用 `--no-memory` 禁用持久化。

默认大脑仍是 `EchoBrain`，因此核心包保持无额外依赖。

## 自我进化与生活模式

SwayBot 可以运行自己的成长循环：从记忆中挑出未解问题，为其设计可证伪的实验（在沙箱中执行、面对真实工具面），执行后按预设判据裁决并记录一切——猜想是一等公民，其可信度随证据升降；无结论的问题会分解为更尖锐的子问题；周期性的"梦境"在不跑新实验的情况下把实验整理为理论；一条慢速、需批准的 soul 通道把稳定知识的摘要以 diff 形式提出，需显式批准才写入。两份沉淀视图自动维护：`knowledge.md`（按可信度排序、带证据链的信念）和 `curiosity.md`（未解问题优先级清单）。

```bash
# 持续自主生活直到中断（Ctrl-C）：探索、好奇、做梦
python -m swaybot --life "探索：我是谁？这个世界是怎样的？我做什么是有价值的？" --brain llm
```

## HTTP API 与 WebUI

启动服务：

```bash
pip install -e ".[api]"
python -m swaybot.api
```

提供 OpenAI 兼容的 `/v1/chat/completions` 端点（含 SSE 流式）、会话消息/历史，以及 `/v1/goals` 下的长任务目标协调器。

## 现状与基准（2026-12）

分数以 `BENCHES.md` 为唯一事实源——每行带归因，负结果照实记录。近期正式成绩，均为 `glm-5.3-flash`：

- tau3-bench `banking_knowledge`，97/97 题单次实测：**0.165**（16 过）；airline **0.800**、retail **0.450–0.550**（各 n=20 抽样；这两个数后来查明主要是测量工件——NL 评审的回复在每轮带断言的 10 题里有 6-7 题解析失败，用修好的评审对同批轨迹重评为 0.650 与 0.700，属于测量更正而非新跑，见 `BENCHES.md`；在当前栈上重跑 3 次的新基线是 **0.767**（分别为 17、15、14 题 / 20）。单次评测噪声带 ±2-3 题（用户模拟器路径分岔）。这些跑批的 agent 与用户模拟器两侧都是 glm-5.3-flash，而官方 tau3 表的用户模拟器是 GPT-5.2(low)，两边**不可直接比较**，这些数字不与官方 pass^1 表对照。
- banking 81 个失败题的逐题普查（`experiments/tau3-improve-20261024/CENSUS.md`）给出的主导失败机制是：所需工具调用从未建立（81 题中 58 题涉及，其中 33 题没有任何参数错误），且集中在长任务（golden 动作数增多时通过率从 53% 跌到 4%）。
- NetHack/MiniHack：经验注入只在接近模型能力边缘的任务上有效（Room 1/4 → 4/4）。Wield 三模式消融（感知 / harness 算格子 / 模型自写代码）指向同一方向——只有 harness 算格子的模式通关——但这三种模式都没有已入库的脚本，`BENCHES.md` 已把该结果标注为不可复现。可复现的后续工作是 `benchmarks/nethack/navigation.py`，runner 与结果在 `experiments/nethack-modes-20261223/`。

跨基准结论：把不稳定的符号/空间计算外包给确定性代码，模型只负责语义决策；harness 强制与知识注入都补不了模型的基础执行能力缺口（知识注入 0/20 翻转、显式思考 0/20、harness 强制机制 0/39——每条都作为负结果记在 `BENCHES.md`）。

## 文档

- `AGENTS.md` —— 给在此仓库工作的 coding agent 的入口（硬性约定、文档地图、环境事实）。
- `PRINCIPLES.md` / `SOUL.md` —— 工程原则；agent 的成长章程。
- `BENCHES.md` —— 基准分数台账（分数的唯一事实源）。
- `TODO.md` —— 当前状态与下一步。
- 实验报告：`experiments/*/REPORT.md`（tau3 主线战役 v2–v10、知识迁移 A/B、NetHack/MiniHack 泛化、RSI ladder 等），以及 `experiments/tau3-improve-20261024/CAMPAIGN.md` 与 `CENSUS.md`。

## 仓库卫生

- `scripts/scan_secrets.py` + `scripts/install_hooks.sh` —— 零依赖凭据扫描器，接为 pre-commit/pre-push hook（输出只含掩码片段，绝不出完整值）。
- `scripts/check_ledger.py` —— 校验 `BENCHES.md` 引用的每条证据路径都存在且被 git 跟踪。

## 路线图

- [x] 定义最小 Agent 循环
- [x] 构建记忆原语
- [x] 构建反思原语
- [x] 接入大模型推理
- [x] 增加自我改进机制
- [ ] 记录成长模式与示例

## 许可

MIT © 2026 anwen
