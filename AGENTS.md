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
- 测试：`pytest`，464 项通过；`test_code_quality.py::test_quality_hooks_run_configured_commands` 在干净树上也会失败，是环境预置问题，与本仓库改动无关。

## 项目现状快照（2026-11-12 交接）

- main 本地最新提交 `e380708`，**未推送**（远端停在 `e77227e`）。近期提交均为 API 文档与实验记录。
- tau3 正式成绩（glm-5.3-flash，v7 栈 + 100 步）：banking_knowledge **单次 0.165（16/97）**；0.196 是跨次折算值，不是单次实测，**不得**拿它与官方 pass^1 表比较（官方用户模拟器为 GPT-5.2-low，我方为 glm-5.3-flash）；airline 0.800、retail 0.450-0.550、telecom 小样本满分。单次评测噪声带 ±2-3 题（用户模拟器路径分岔）。
- **跨基准统一结论**：把不稳定的符号/空间计算外包给确定性代码（harness 算格子 7 步通关 Wield，模型脑内数格子 0 通关），模型负责语义决策；harness 与知识补不了模型的基础执行能力缺口。
- codemode（模型每步自写代码）对 glm-5.3-flash 不可靠（>50% 代码无 print/报错），留给更强模型档重测。
- 知识/记忆的边界已用实验钉死：tau3 剩余失败是执行能力而非知识缺口（知识注入 0/20 翻转）；NetHack Room 上经验注入有效（1/4→4/4，步数 -39%），MazeExplore 上记忆与知识均无效。
- 根目录的 `run-*.log` 与 experiments 下 `*.bak`/`ids-*`/临时结果为运行残留，可清理或归档，勿误提交。

## 授权边界

- 此前"自主推进、除非喊停"的战役已完成并全部提交；**启动新实验前先问用户**。
- 曾讨论、未授权启动的方向：hardcalc 分工推广到 tau3 多卡对账、更强模型档重测 codemode、scaffold 并行工具调用、MiniHack 17 机制族完整统计、为 LifeRunner/RSI 找 headroom 更大的模型档或更难基准。
