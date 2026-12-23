# AGENTS.md — coding agent 入口文档

> 给任何在此仓库工作的 coding agent（ZCode / Claude Code / Codex 等）。
> 目标：读完这一页 + 下面的文档地图，就能接上正在进行的工作，不重跑已知实验、不重复已证伪的弯路。

## 硬性约定（用户明确要求，勿违反）

1. **不要直接推送到 GitHub。** 2026-11 起用户明确要求；本地提交即可，推送必须经用户重新明确授权。
2. **API key 绝不写进 git、文档或任何落盘文件。** key 只存在于 `.env`（已 gitignore）。
3. **分数变化必须记入 `BENCHES.md`**，带一句归因；被证伪的归因不删行，加"证伪"标注。
4. 每个实验一个目录 `experiments/<主题>-<日期>/`，写 `REPORT.md`；负结果照实记录，不冒充完整结果。
5. 后台实验跑批前先确认没有同名旧进程（历史上多次被 pgrep/pkill 自匹配误杀、双写污染结果文件）。

## 必读文档地图

| 文档 | 内容 |
|---|---|
| `PRINCIPLES.md` | 工程原则：小、透明、可替换的核心；可观察、可验证、可复现的成长 |
| `SOUL.md` | agent 的灵魂——它如何思考与成长 |
| `BENCHES.md` | 基准分数台账（唯一事实源），含被证伪的假设与负结果 |
| `docs/API-EXAMPLES.md` | bigmodel 端点 curl 示例：hello world、function calling、thinking、完全独立于 swaybot 的直调 |
| `experiments/tau3-improve-20261024/REPORT.md` | tau3 主线战役 v2-v10 全记录（协议编译器、论文对齐、三杠杆消融、RSI） |
| `experiments/tau3-knowledge-20261023/REPORT.md` | 知识迁移 A/B 首战（+0.2，架构首个正信号） |
| `experiments/tau3-improve-20261024/CAMPAIGN.md` / `RSI-DEMO-DESIGN.md` | 战役方法论与四代 RSI driver 设计 |
| `experiments/nethack-20261028/REPORT.md` | NetHack/MiniHack 泛化验证全记录（三臂、普查、三模式消融） |
| `DEV_SESSION_ARCHIVE.md` | 早期开发会话存档 |

## 环境关键事实

- **`.env` 只有 `SWAYBOT_API_KEY` / `SWAYBOT_API_BASE` / `SWAYBOT_MODEL` 三个变量；没有 `GLM_API_KEY`**（2026-11-12 用户问过并实测）。需要独立第三方 key 请用户自己创建。
- 端点：`https://open.bigmodel.cn/api/coding/paas/v4`（**编程套餐端点**；标准端点 `api/paas/v4` 对该 key 会失败）。模型 `glm-5.3-flash`。
- **thinking 陷阱（实测）**：不显式传参时 reasoning 可能吃光输出预算——128/1024 `max_tokens` 均 content 为空、`finish_reason=length`。要么 `"thinking": {"type": "disabled"}`，要么 max_tokens 给足（4096+）。详见 `docs/API-EXAMPLES.md`。
- ZCode 配置里的内置凭据是 `enc:` 加密值，实验脚本不读取它；脚本一律从 `.env` 读。
- `TAU2_DATA_DIR` 必须在任何 tau2 import **之前**设置（坑过 run_full.py）。
- minihack 环境需要 `setuptools<81`（否则缺 `pkg_resources`）。
- 测试：在 py312 环境里跑，基线 **491 passed**（2026-12-24）。命令：
  `TAU2_DATA_DIR="$HOME/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master" /opt/homebrew/Caskroom/miniforge/base/envs/py312/bin/python -m pytest -q`
  实验依赖（tau2 / minihack / litellm / ruff）只装在这个 py312 环境里；仓库内的 `.venv` 缺这些包，在那里跑时 tau3 相关测试会因 ImportError 失败，属于环境差异而非回归。
- **账户级限流（2026-12-23 实测）**：bigmodel 编程套餐端点限流时返回 HTTP 429 + 体码 `1302`。它是账户级的——单条实验线时约一半请求被限，11 个子代理并发时达到 100%，所以并发代理保持在 5 个左右。模型层 `OpenAIModel` 对 429 重试 3 次、约 7 秒后**静默返回 None**，agent 随即走回退动作，实验数据会被悄悄污染（修复见 `agent/ratelimit` 分支）。
- **并行工作流**：每个子代理一个 git worktree（`.worktrees/<名字>`，分支 `agent/<名字>`，`.env` 软链接到主工作树）。代理只在自己的分支提交；编排者跑全量测试、把分支变基到 main 后快进合并。`.worktrees/` 已 gitignore。

## 项目现状快照（2026-12-24）

- 远端停在 `157d99d`，其后的本地提交**均未推送**。`2450aca` 更正了台账与报告里"我们 0.196 已超 Gemini-3-Flash-high"的定位（不成立），`57d6846` 加了 tau3 指导文本的 23 个 golden 快照测试（`tests/test_tau3_prompt_snapshots.py`，改任何措辞都会表现为有意的 golden diff）。
- **已知可复现性缺口**：`e46af1d`（harness 算格子 7 步通关 Wield）只提交了 REPORT.md，产出它的脚本不在仓库；codemode 在 Wield 上的结果没有结果文件。全量审计进行中——在补上之前，引用这两条结论时要注明"不可复现"。
- tau3 正式成绩（glm-5.3-flash，v7 栈 + 100 步）：banking_knowledge **单次 0.165（16/97）**；0.196 是跨次折算值，不是单次实测，**不得**拿它与官方 pass^1 表比较（官方用户模拟器为 GPT-5.2-low，我方为 glm-5.3-flash）；airline 0.800、retail 0.450-0.550、telecom 小样本满分。单次评测噪声带 ±2-3 题（用户模拟器路径分岔）。
- **跨基准统一结论**：把不稳定的符号/空间计算外包给确定性代码（harness 算格子 7 步通关 Wield，模型脑内数格子 0 通关），模型负责语义决策；harness 与知识补不了模型的基础执行能力缺口。
- codemode（模型每步自写代码）对 glm-5.3-flash 不可靠（>50% 代码无 print/报错），留给更强模型档重测。
- 知识/记忆的边界已用实验钉死：tau3 剩余失败是执行能力而非知识缺口（知识注入 0/20 翻转）；NetHack Room 上经验注入有效（1/4→4/4，步数 -39%），MazeExplore 上记忆与知识均无效。
- 根目录的 `run-*.log` 与 experiments 下 `*.bak`/`ids-*`/临时结果为运行残留，可清理或归档，勿误提交。

## 授权与当前优先级

- 2026-12-23 用户要求"派出尽可能多的子代理推进这个项目"，次日确认继续。实测类实验要设预算上限（局数 × 步数）并在启动时告知用户；**推送仍需单独授权**。
- 当前优先级（2026-12-23 给用户的建议，按序）：
  1. 记录可信——对比口径已更正；待做：台账每行必须指向已提交的脚本与结果文件，并由检查器验证。
  2. 模型调用不得静默降级——限流重试，加上"一局里有调用失败即记无效并重跑"的 runner 规则。
  3. 把"计算放代码里"推广到 tau3（先看 banking 失败普查的结论）。
  4. 在有提升空间的难度阶梯上做带对照的多代自我改进实验。
  5. 压噪声（重复 3 次、补报 pass^2）；固定快筛集与调用缓存；推送前密钥扫描；给核心规模设预算。
