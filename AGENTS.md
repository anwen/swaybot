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
| `experiments/tau3-improve-20261024/CENSUS.md` / `DOMAIN-CENSUS.md` / `GUARD.md` | banking 81 败逐题普查 / airline·retail 逐题归因（含 NL 评审工件）/ tau3 调用守卫第 1 阶段离线回放 |
| `experiments/tau3-improve-20261024/DOCGAP.md` | banking 文档缺口归因：检索不是瓶颈，信息丢在检索之后（摘要截断 / 上下文驱逐 / 检索到未用） |
| `experiments/tau3-improve-20261024/KB-PRESERVE.md` | 针对上一行的 harness 修复：默认关闭的信息保全文开关、离线回放数字、A/B 设计与决策规则（A/B 结果：负，0/15） |
| `experiments/tau3-improve-20261024/PRODUCTCALC.md` | 产品选型/金额确定性计算器的可行性普查：12 道题的标准答案可被求解器精确复现，上界 +0.124 |
| `experiments/tau3-improve-20261024/SCREEN.md` | banking 快筛集：三组候选（31 / 35 / 61 题）与留一跑量出的盲区；"只收历史通过者"的筛子看不见新通过题 |
| `experiments/tau3-judge-20261224/REPORT.md` | NL 评审故障的诊断、修复与对两轮 retail 历史轨迹的重评 |
| `experiments/nethack-20261028/REPORT.md` | NetHack/MiniHack 泛化验证全记录（三臂、普查、三模式消融） |
| `experiments/nethack-modes-20261223/REPORT.md` | NetHack 决策模式统一 runner 与确定性导航模块：@4096 三模式对照（同 seed 48 局）、机制族普查、环境缺陷清单（末尾的"编排者核实"更正了预算、pilot 数字与"窗口 3/16 → 11/16"的读法）；文末依次是其余 9 族的同 seed 两模式对照、加 seed 复核、WoD 上我方配置找错字符的根因（`probe_wod.py` 离线逐步回放）与修复后的实测——calc 的必要性有两族证据（Wield、MazeWalk-9x9） |
| `docs/commit-map-20261226.txt` | 2026-12-26 历史改写的新旧提交哈希对照（203 条）：文档里 2026-10-23 之后的旧哈希在这里查 |
| `DEV_SESSION_ARCHIVE.md` | 早期开发会话存档 |

## 环境关键事实

- **`.env` 只有 `SWAYBOT_API_KEY` / `SWAYBOT_API_BASE` / `SWAYBOT_MODEL` 三个变量；没有 `GLM_API_KEY`**（2026-11-12 用户问过并实测）。需要独立第三方 key 请用户自己创建。
- 端点：`https://open.bigmodel.cn/api/coding/paas/v4`（**编程套餐端点**；标准端点 `api/paas/v4` 对该 key 会失败）。模型 `glm-5.3-flash`。
- **thinking 陷阱（实测）**：不显式传参时 reasoning 可能吃光输出预算——128/1024 `max_tokens` 均 content 为空、`finish_reason=length`。要么 `"thinking": {"type": "disabled"}`，要么 max_tokens 给足（4096+）。详见 `docs/API-EXAMPLES.md`。**新写的实验 runner 一律显式设置（`LLMBrain(max_tokens=4096)` 或关 thinking），并在结果行里记下 `max_tokens`。** 2026-12-24 两个在跑的实验都因为沿用 1024 而中招：RSI 阶梯试点在 Corridor-R3 上 77/120 步 raw 为空（看起来像"地板"，其实是参数）；NetHack calc 实测前 12 局有 19% 的步 raw 为空、几乎每步靠回退动作。两者都改成两臂统一的 4096 后重跑，1024 的局只作"pilot@1024"记录，不与 4096 的局混算。tau3 不受此影响：注册表默认 `max_tokens=16384`（`benchmarks/tau3bench/adapter.py`），tau3 的 A/B 两臂都要保持这个正式栈参数，不要改。
- **NL 评审陷阱（2026-12-24 发现）**：retail 按 `DB × NL_ASSERTION` 计分，NL 部分由 LLM 评审给出，harness 把 tau2 写死的 gpt-4.1 改映射到同一个 glm-5.3-flash。tau2 的评审调用不带 `max_tokens`、不带 thinking 参数，并要求严格 JSON（`expectedOutcome` / `metExpectation` / `reasoning`）。`benchmarks/tau3bench/__init__.py` 里有两处静默兜底：解析异常被 `_safe_eval_nl` 记成 `met=False` + `"judge parse error"`（**虚假失败**）；调用失败或内容为空时返回 `{"results": []}`，而 tau2 对空结果判"全部满足"（**虚假通过**）。两次 retail 跑批里带断言的 10 题分别有 7 题、6 题中招。**评审失败必须记无效，不能记 0，也不能当通过。**
  **已修复并合并**：根因是旧 `_coerce_judge_json` 去掉围栏、校验成功，却没把去掉围栏的文本写回。现在评审路径在 `benchmarks/tau3bench/judge.py`（调用关 thinking、`max_tokens` ≥ 4096、宽容解析、完整性校验、最多 3 次重试），重试循环与模型改映射在 `gateway.py`；仍失败则登记 `judge_failures`，`run_dev.py` / `run_full.py` 把该局记为 invalid。注意 tau2 是以 `cls.evaluate_nl_assertions(...)` 调用评审器的——给评审器打补丁时别漏了 `cls` 参数（整合时踩过，回归测试见 `tests/test_tau3_nl_judge.py::TestTau2Entrypoint`）。修复后对两轮 retail 历史轨迹的重评：v100 13/20、sample 14/20（BENCHES.md 2026-12-24 重评行；测量更正，不是新跑）。
- ZCode 配置里的内置凭据是 `enc:` 加密值，实验脚本不读取它；脚本一律从 `.env` 读。
- `TAU2_DATA_DIR` 必须在任何 tau2 import **之前**设置（坑过 run_full.py）。2026-12-24 又坑了 `pc_ab.py`：`benchmarks/tau3bench/__init__.py` 一导入就 `import tau2`，所以**任何 `benchmarks.tau3bench.*` 的导入都必须排在 `run_dev._setup()` 之后**（它负责设这个变量）；`--dry-run` 不走这条路，事前检查检不出来。症状是 tau2 回退到不存在的数据目录、任务表里没有我们的题号（`unknown task ids`），好在开跑前就退出、不消耗调用。已根治：包 `__init__` 在变量未设且 modelscope 快照存在时补默认值（`tests/test_tau3_data_dir.py`）；新 runner 仍建议在命令里显式设置。
- minihack 环境需要 `setuptools<81`（否则缺 `pkg_resources`）。
- **历史栈对照要核对步数上限**：tau2 的 `TextRunConfig.max_steps` 按**消息**计（agent 一条 + tool 一条算 2），被截断的局表现为"最后一条是 tool 消息、总消息数 ≈ 上限 + 2"。`948e25a` 及更早的 `run_dev.py` 把它写死为 50、不读 `SWAYBOT_MAX_STEPS`（10-26 的 `1e45403` 才接上环境变量；brain 自己的上限一直是 100）。2026-12-24 用旧栈做 airline 对照时踩了：旧栈在 50 条上限下跑，2 题被截断，与当前栈的 100 步不可比，白烧 22 局。检出历史提交做对照时，先看那个提交的 runner 怎么设 `max_steps`，对齐后再跑。
- **网关会漂移**：同一份代码（`948e25a`）在 airline 上 10 月是 16/20，12-24 是 17.33/20（n=3）。跨月比较任何基准的分数之前，先用旧代码在当天重跑一次对照，否则会把漂移读成改动效果（2026-12-24 airline 的 +0.10 就差点被这样记下）。
- 测试：在 py312 环境里跑，基线 **793 passed**（2026-12-25）。命令：
  `TAU2_DATA_DIR="$HOME/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master" /opt/homebrew/Caskroom/miniforge/base/envs/py312/bin/python -m pytest -q`
  实验依赖（tau2 / minihack / litellm / ruff）只装在这个 py312 环境里；仓库内的 `.venv` 缺这些包，在那里跑时 tau3 相关测试会因 ImportError 失败，属于环境差异而非回归。
- **账户级限流（2026-12-23 实测）**：bigmodel 编程套餐端点限流时返回 HTTP 429 + 体码 `1302`。它是账户级的——单条实验线时约一半请求被限，11 个子代理并发时达到 100%，所以并发代理保持在 5 个左右。模型层 `OpenAIModel` 原先对 429 重试 3 次、约 7 秒后**静默返回 None**，agent 随即走回退动作，实验数据会被悄悄污染（已修：`swaybot/models.py` 现在对限流专用重试 5 次、退避 2/4/8/16/30 秒，发 `model.rate_limited` / `model.rate_limit_exhausted` 事件，用尽后由 `model_failed` 标记把该局判无效）。
- **并行工作流**：每个子代理一个 git worktree（`.worktrees/<名字>`，分支 `agent/<名字>`，`.env` 软链接到主工作树）。代理只在自己的分支提交；编排者跑全量测试、把分支变基到 main 后快进合并。`.worktrees/` 已 gitignore。
- **密钥防线（2026-10-23 泄露事故后建立）**：`swaybot/secrets.py` 在工具结果产生处（shell）和全部 JSON/JSONL 写入口（`storage.py` 的三个写方法、rollout 记录器）按值抹除环境里的密钥值。落盘文本不要绕过 storage 后端直写文件。提交前扫描：`python3 scripts/scan_secrets.py`。hook 已安装（`./scripts/install_hooks.sh`，加 `remove` 卸载）：pre-commit 扫暂存文件，pre-push 扫将要推送的全部 blob。**钩子扫描的是被推送引用可达的全部历史，所以只要密钥进过历史，推送就会被拦到历史改写为止——这是设计使然，不要用 `--no-verify` 绕过。**（2026-10-23 泄露的那个 blob 已于 2026-12-26 通过改写历史清除，见"项目现状快照"。）
- **台账证据检查**：`python3 scripts/check_ledger.py`（也是测试 `tests/test_ledger_evidence.py`）。BENCHES.md 每行引用的证据路径必须存在，且至少有一个是已入库的；只引用 transcript 目录不算。
- **核心规模预算**：`python3 scripts/core_budget.py`（也是测试 `tests/test_core_budget.py`，天花板在 `scripts/core_budget.json`）。核心 = `python -m swaybot --brain echo` 实际加载的 37 个模块（5081 SLOC）。两向棘轮：超过天花板失败；余量超过 10% 也失败（删了代码要把天花板降下来，`--update`）。新模块必须显式归类为核心或可选层。说明见 PRINCIPLES.md「核心规模预算」。
- **文本模式已删除（2026-12-24）**：`SWAYBOT_FORCE_TEXT_MODE`、`system.j2`、散文解析工具调用的回退层都没了——PRINCIPLES.md 的预登记标准（`model.text_mode_fallback` 零触发）经 1094 个证据文件复核成立。端点拒绝工具调用时现在显式报错并标记 `model_failed`，不再静默降级。`supports_tools` 仍是模型的能力标志（脚本化/回放模型在用）；`parsing.py` 里 `PROSE_TOOL_TAG_RE`、`fallback_action` 等因为有非文本模式的调用者而保留。
- **shell 是 zsh**：未加引号的 `$VAR` **不分词**。给 runner 传任务列表用 `--tasks-file`（或 zsh 的 `${=VAR}`），否则 20 个题号会被当成一个参数（2026-12-24 踩过，runner 在开跑前就退出，未消耗调用）。
- **检查命令不要接管道再串提交**：`check && git commit` 这种链里，若 `check` 写成 `python3 scripts/check_ledger.py | tail -2`，失败会被 `tail` 的退出码掩盖，提交照常进行（2026-12-24 踩过：台账检查报"证据未入库"时提交已经发生）。要么先 `git add` 再检查，要么在链首 `set -o pipefail`，要么把检查单独跑、看结果再提交。台账证据必须在**同一个提交里**入库：先 `git add` 结果文件，再跑 `check_ledger.py`，再 `git commit`。
- **无效局约定**：模型调用彻底失败时 `LLMBrain.think` 会把 `metadata["model_failed"]` 置为 True（`metadata["error"]` 在重试成功后不清除，不能作判据）。runner 遇到它应把该局记为 invalid：不计入分母，同 seed 重跑最多 2 次。tau3 的 `run_dev.py` / `run_full.py` 已实现（结果行里的 `model_failures` / `invalid`）。
- **实验布局要可重放**：MiniHack 用 `make_env(task, seed=k)`——`env.reset(seed=)` 不控制 NetHack 引擎的随机数。tau3 的逐题结果文件必须入库。
- **NetHack 提示词里的 HP 曾经恒为 `0/上限`（2026-12-24 修复）**：`render_observation` 把 NLE 状态向量的第 9、10 槽当成 HP 与上限，实际是 9 = 分数、10 = HP、11 = 上限（以库自带的 `NLE_BL_*` 常量为准）。此前所有 NetHack 局的提示词都带着这条错误观测；已测任务里没有依赖 HP 的决策，已记的分数不受影响，但此后的局与之前的提示词不完全相同。回归测试 `tests/test_nethack_observation.py` 直接对着库常量钉槽位。**改一个观测字段前后，同一条回放能逐步复现旧局**（`probe_wod.py` 的做法），这类错误才藏不住。
- **源码目录里能跑，不代表装出来的包能跑**（2026-12-25，GitHub issue #3）：wheel 里的非 `.py` 资源靠 `pyproject.toml` 的 `[tool.setuptools.package-data]` 显式列出，`templates/webui.html` 此前漏了，装出来的包 `GET /` 返回 500。往 `swaybot/` 里加资源文件时把路径加进去；`tests/test_wheel_package.py` 会把打包输入复制到临时目录、构建并安装 wheel，再从 checkout 外请求 `/health` 与 `/`（约 7 秒，不需要网络）。

## 项目现状快照（2026-12-26）

- 远端 `main` 与本地一致（2026-12-26 历史改写并强推之后；改写前的远端顶端 `157d99d` 对应现在的 `e48e1bd`）。
- **待用户处理的安全事项**
  1. **吊销旧 API key**：2026-10-23 泄露的是智谱 bigmodel 平台的一把 API key——当时 swaybot 用的 `SWAYBOT_API_KEY`，走标准端点 `api/paas/v4`，和现在 `.env` 里的编程套餐 key 不是同一把。生命实验 run9 把它原样写进了 `experiments/life-20261023/run9-data/runs.jsonl`，随 v0.4.0 的提交进了公开远端的历史；12-24 检查时它仍能通过鉴权（余额为零）。
     **历史已于 2026-12-26 改写并强推**（用户 12-25 授权推送、12-26 授权改写与强推）：在临时克隆里 `git filter-repo --replace-text`（只替换 key 值，替换表从坏 blob 生成、用完即删）之后，带 `--force-with-lease` 推送 `main` 与 v0.4.0 / v0.5.0 两个标签。推送前核对过：367 个提交的作者、时间、提交信息逐条不变，顶端代码树与改写前逐字节相同（克隆里全量测试 793 passed），203 个提交换哈希、164 个不变，全历史扫描 0 命中。GitHub 上没有 fork、PR、Release，远端只有 `main` 与 4 个标签，所以现在没有任何引用指向旧提交；**但按 SHA 直接访问旧提交的缓存可能还在，key 也仍能鉴权——吊销仍要用户在控制台做**。
     本地仓库：`main` 与 21 个 `agent/*` worktree 分支都已对齐到新历史；`refs/replace/*`（203 条）让旧哈希名在本地仍能解析到对应的新提交；改写前的历史留在 `refs/backup/pre-rewrite-20261226/`（要看真实的旧历史，加 `GIT_NO_REPLACE_OBJECTS=1`）。新旧哈希对照表入库在 `docs/commit-map-20261226.txt`——文档里 2026-10-23 之后的旧哈希在那里查（`442e60d` → `b84f215`、`948e25a` → `95a602e`、`928151c` → `fd8ca49`、`157d99d` → `e48e1bd`）。**在新旧哈希混存的本地仓库里，`git rev-list A..B`、`merge-base --is-ancestor`、`git status` 都可能失真**（12-26 实测：把"全是祖先"显示成"各领先 1 个提交"、把干净的 worktree 显示成有改动），判断亲缘关系或干净与否时加 `GIT_NO_REPLACE_OBJECTS=1`。
  2. 已入库的实验证据里有 **958 处 `/Users/askender/...` 路径（24 个文件：`life-20261023` 19 个、`skill-transfer-20261023` 2 个、`tau3-knowledge-20261023` 与 `queens-compare-20261022` 各 1 个）**；另有**一个出口公网 IP 及其城市级归属（28 处）和局域网主机地址（72 处）**，分布在 `life-20261023` 与 `skill-transfer-20261023` 的 7 个文件里（skill-transfer 做环境自检时查的出口 IP）。这些都在公开远端的顶端 `157d99d` 里——只改工作树去不掉历史里的副本，彻底清除要和第 1 项一起做历史改写。是否脱敏由用户决定（范围于 2026-12-24 重新量过，此前写的"少量内网 IP"低估了）。2026-12-26 的历史改写**没有动这些**（用户未选择范围）；要清的话按第 1 项同样的做法再做一次改写和强推。
- tau3 banking_knowledge：全量 97 题有两次同口径单次——10-28 栈 **0.165**（16/97，台账正式行）与当前栈 `928151c` **0.155**（15/97，2026-12-24 重跑，零无效）；产品计算器开关打开的全量有两次：**21/97 = 0.216**（`PRODUCTCALC.md` §13）与 **25/97 = 0.258**（§15，helper 含舍入修复；两次均值 0.237），严格题 4/12 与 8/12，非严格题没有回退信号（两次 34/170，关态折合期望 26.0）；25 是盘上 9 次覆盖全部 97 题的跑里最高的单次分（不是默认栈）；逐题一致 82/97；盘上 7 次全量跑里只有 task_001 全过、66 题从未通过（`stability.py` 重算）。0.196 是折算值，**不得**与官方 pass^1 表比较（官方用户模拟器为 GPT-5.2-low，我方为 glm-5.3-flash）；airline 新基线：当前栈上重跑 3 次均值 **0.900**（18/17/19 题 / 20；21 是五次全败的稳定失败），比历史的两次 0.800 高约 2 题；**旧栈对照已做**：`948e25a` 今天同题跑 3 次均值 17.33/20（0.867），与当前栈的 18.0 分不出高下（差 0.67 题，不到 1σ），所以这 +0.10 主要是环境漂移而不是栈的改动——**跨月比较分数前，先用旧代码在当天重跑一次对照**；**retail 的原始记录 0.450 / 0.550 不能当能力度量**（评审故障，见上面的"NL 评审陷阱"）；评审修复后对同批轨迹重评为 **0.650 / 0.700**（测量更正，不是新跑，`experiments/tau3-judge-20261224/`）；**retail 新基线：当前栈上重跑 3 次，均值 0.767（14–17/20，单次 sd 1.5 题）**，13 题三次全过、100 与 105 三次全败、5 题翻转；telecom 小样本满分。
- **tau3 失败普查**（`experiments/tau3-improve-20261024/CENSUS.md`）：81 败中"参数组装"只是 20 题的唯一障碍；主导机制是所需工具/动作从未建立（58 题），失败集中在长任务（golden 动作 ≥9 的通过率 4%）；73 题在 8 次跑批里从未通过；两次完整 v7 跑总分相同但逐题一致率只有 85.6%。
- **台账独立复核（2026-12-24，子代理逐行从证据文件重算，零调用）**：2026-12-23/24 各行的分数全部对上；3 处表述出入已就地加更正标注——RSI 设计 R 的"每步动作格式正确"只对 16 局败局里的 3 局成立、试点的空输出是 76 步不是 77、评审调用次数的括号分解加起来是 60 不是 59；另把 KB 信息保全的"53 个文档对、23 题"更正为 24 题（23 题是其中 51 对的子集）。它指出"helper 的推荐与 golden 一致"只靠不入库的 transcript 支撑，已补：`pc_helper_log.py` 从 transcript 派生带 `winner` / `eligible_winners` 的 helper 日志（`results-pc-bank-helper.jsonl`、`results-pc-strict-on-helper.jsonl`、`results-pc097v2-helper.jsonl`），推荐类的结论现在能只靠入库文件复算。
- **跨基准结论（已按实测收窄）**：空间计算放在确定性代码里、模型负责语义决策——这在**空间密集任务**上是必要的，在模型自己能导航的任务上不是必需。NetHack 上的 LLM 实测是 `experiments/nethack-modes-20261223/`：同 seed 的 calc / perception 对照覆盖 13 族 50 对（`max_tokens=4096`，各批共 118 局零无效），calc 44 胜、perception 37 胜（WoD 的 calc 用配置修复后的六局），41 对结果相同。**calc 必要的有两族**：Wield（3/4 对 0/4；perception 179 步解析成功仍输，是空间计算缺口）与 MazeWalk-9x9（6/6 对 2/6；perception 的败局 60 步走不到、解析失败只有 0–3 步，是暗迷宫里的导航执行缺口）。其余 11 族两模式逐 seed 打平——物品链 Zap / Wear / PutOn / Read 与 Eat、Room-5x5、Room-Trap、MazeWalk-Mapped、Corridor-R2（perception 自己也 4/4 或 2/4）、ClosedDoor 两模式都败。WoD 上 calc 0/6 对 perception 5/6——**这一处是我方配置错误，不是 calc 的代价**：牛头人在观测里渲染为 `H`，任务配置找的是 `M`，导航器每一步都报 explore；calc 模式又不给模型看地图，规则把开火条件挂在 harness 行上（`probe_wod.py` 用零调用的离线重放逐步复现）。配置改成找 `H` 之后 calc 5/6，与 perception 相当。它留下两条教训：calc 模式下模型只有 harness 行这一条感知通道，配置一错就没有兜底；**把差异归因到"模式/架构"之前，先做离线重放**——我先把 WoD 记成了"calc 有害"，回放后当天撤回。离线、零调用的复现在 `benchmarks/nethack/navigation.py`（calc 模式 13 局全胜）。此前那份"7 步通关"的日志没有脚本，以新 runner 的结果为准。
- **已被审计更正、不要再引用的旧结论**：Eat"修复后 8/8"（之后一次重跑是 0/4、1/4）；Corridor-R2"修复前 0/12"（实为 1/12）；机制族普查"4/17"（实为 16 族 3 PASS）；thinking"耗时 2.1 倍"（实为 1.34 倍）；2026-08-12 四行的分数（逐题重算为 0.25 / 0.30 / 0.55 / 0.20）；Wield"harness 算格子 7 步通关"（只有未入库的日志，不可复现）；"16.5 挤进官方表 frontier-high 邻居位置"（用户模拟器不同，不是同类比较，CAMPAIGN.md 已加限定）；NetHack"calc 把能力窗口从 3/16 扩到 11/16"（不是同口径比较：perception@4096 只测了 4 族、其中 3 族 perception 自己也过）与"1024 pilot 18/20 胜"（按入库数据是 17/20）；"calc 新增翻转 Zap / Wear / PutOn / Read"与"calc 最差也打平"（同 seed 对照里 perception 在这四族上同样 4/4；WoD 上 calc 0/2 对 perception 2/2，n=2）；WoD"calc 有害"（**同日撤回**：牛头人渲染为 `H`、配置找的是 `M`，是我方 bug；加 seed 复核后 calc 0/6 对 perception 5/6 全部源于它）。详见 BENCHES.md 的更正标注与各 REPORT 末尾的更正小节。
- **tau3 调用守卫第 1 阶段**（`experiments/tau3-improve-20261024/GUARD.md`，默认关闭 `SWAYBOT_TAU3_CALL_GUARD`）：离线回放 97 题后上界大幅收窄——`ids` 开关 3 次拦截、0 误伤、够到 3 题；`names` 够到 9 题但所需工具 0 次在已知名单里（文档没检索到，被 A 类缺口压制）；`give` 的 17 次剥离里 14 次剥的是与 golden 一致的正确预填，且 7 道 extra_args 题全是 DB 计分，直接得分上界≈0。普查的"纯参数类 20 题 ≈ +0.21"里多数是"用会话里见过的真实 ID 挑错对象"，守卫按定义够不到。
- 进行中（2026-12-26）：无（全部后台实验已收尾并落账）。已完成：GitHub issue #1–#3 的修复（2026-12-25：裁决回退只认完整的裁决词、待办候选先筛状态再截断、wheel 带上模板；三个 issue 已关闭，修复提交 `b55f62e` 已在远端）、历史改写与强推（2026-12-26，见"待用户处理的安全事项"第 1 项）、banking 开关打开的全量第 2 跑（25/97 = 0.258，严格题 8/12；全量增益复现，非严格题无回退信号；`PRODUCTCALC.md` §15）、NetHack WoD 与 MazeWalk-9x9 的加 seed 复核（22 局零无效；MazeWalk-9x9 上 calc 必要，6/6 对 2/6；WoD 配置修复后 calc 5/6）、产品计算器全量确认（CONFIRMED：开关打开 17/36 对关闭 6/36；全量单次 21/97 = 0.216；默认值仍是关）、airline 旧栈对照（17.33/20，增益归因于环境漂移）、产品计算器 A/B（配对转化差 +5，WIN）、NetHack 三模式对照（LLM 实际 78 局，预算上限 84，余 6）、NetHack 其余 9 族的同 seed 两模式对照（48 局零无效；calc 只在 Wield 上必要；WoD 上的差异是我方任务配置找错字符，已撤回归因并修复）、banking 快筛集设计（`SCREEN.md`，零调用）、retail 重跑 3 次（均值 0.767）、airline 重跑 3 次（均值 0.900，增益主要是环境漂移）、banking 全量重跑（15/97 = 0.155，零无效，与 16/97 同一噪声带）、KB 信息保全 A/B（负结果）、产品计算器可行性普查、RSI 阶梯缩减设计 R（零结果，37/37 局）。

## 授权与当前优先级

- 2026-12-23 用户要求"派出尽可能多的子代理推进这个项目"，次日确认继续。实测类实验要设预算上限（局数 × 步数）并在启动时告知用户；**推送仍需单独授权**。
- 当前优先级（按序）：
  1. 记录可信——对比口径已更正，证据文件已入库，`check_ledger.py` 与测试守住。**测量仪器优先**：NL 评审不可靠时 retail 的任何分数都不成立。评审已修复（`benchmarks/tau3bench/judge.py`）、旧轨迹已重评、retail 已用修好的评审重跑 3 次（均值 0.767）。
  2. 模型调用不得静默降级——限流重试、失败标记、无效局约定已落地；评审失败同样走无效局。
  3. tau3，按 `DOCGAP.md` 的"丢在哪一步"排序：(a) **产品对比与利息的确定性计算器**——可行性普查（`PRODUCTCALC.md`，`productcalc.py` / `productcalc.jsonl`）确认 12 道题的唯一障碍是选型或金额，且 12/12 都被确定性求解器**精确复现了标准答案**（选型 6、金额 6；约 400 条属性值逐条回验知识库，0 失败，另有 3 处已定位的知识缺口），上界 +12 题 = 0.165 → 0.289（+0.124）。与之前两个杠杆不同，这个上界不是"假设行为会改变"，而是答案本身可复算；剩下的不确定性只有"模型会不会调用、会不会照着结果执行"，由 A/B 来测——**已测（2026-12-24）：配对转化差 +5**（12 道严格题处理臂 6/12 对对照臂 1/12，转化 003 024 093 094 095，反向 0；`PRODUCTCALC.md` §11），修订规则判 WIN；**全量确认已通过**（`PRODUCTCALC.md` §12–13：开关打开 17/36 对关闭 6/36，helper 无效时概率 0.05%；全量单次 21/97 = 0.216），**默认值仍是关，是否改成开由用户定**。第 2 次开态全量（`PRODUCTCALC.md` §15，2026-12-24）复现了全量增益：25/97，严格题 8/12（5 道提交的就是 helper 的结果），非严格题两次 34/170 对关态折合期望 26.0，没有回退信号；严格题合并开态 19/36 对关态 13/60。**编排者的建议因此改为可以改成开**（依据：两次全量、36 局 A/B、无回退信号），代价是 banking 基线从约 0.162（n=4）变成约 0.237（n=2）、默认值的测试与快照要跟着改——这一步等用户点头，不要自行改默认值。实现：`benchmarks/tau3bench/product_calc.py`，开关 `SWAYBOT_TAU3_PRODUCT_CALC`；helper 只出现在 brain 的工具列表里，由适配器本地执行后同轮重调 brain，不进 tau2 环境；A/B 驱动 `pc_ab.py`、判读 `pc_ab_report.py`、逐局归因 `pc_ab_attrib.py`）；(b) "工具名就在眼前却没建立"（37 题，上界 +0.196）是最大的一块，但两种 harness 侧手段都不转化——v6 命令式提示 0/39、KB 信息补全 `persist` 0/15（2026-12-24 A/B，`KB-PRESERVE.md` §10）——**暂无可靠抓手，不要再从可见性或提示这个方向试**；(c) 调用守卫的真实 A/B（只测 `ids` 臂，预期收益小）。**不要做**：查询改写、搜索触发提示、语义检索升级（官方跑里两类失败都是 0 题）；top-10 截断的 k=20 变体（信息补全已被证明不转化，单独放大 k 没有依据）。
  4. 在有提升空间的难度阶梯上做带对照的多代自我改进实验——**已做，零结果**（`experiments/rsi-ladder-20261223/REPORT.md`）：带内的只有 Corridor-R2 一级，缩减设计下三代 test ≈ control（留出 1/9 对 1/9），18 条行为规则全部注入仍未转化，瓶颈是寻路执行。在这个模型档的导航任务上不要再做同款；要做需要更强的模型档或执行方差更小的任务族。
  5. 压噪声（重复 3 次、补报 pass^2——retail 已做 3 次）；固定快筛集与调用缓存。给核心规模设预算已完成（`scripts/core_budget.py`）。**快筛集已设计**（`experiments/tau3-improve-20261024/SCREEN.md`，`screen.py` 零调用重算）：只收"历史上通过过的题"的 31 题筛，在留一跑检验里漏掉 20% 的通过——漏掉的正是新通过题，用它去确认产品计算器会漏掉 6 个转化里的 4 个；加上"差一点"的题并并入 12 道严格题是 62 题、漏 6%。之后的 banking A/B 按目的选筛子：看改进用 62 题，回归检查用 31 题。banking 四次关态跑的总分是 16 / 16 / 16 / 15（标准差 0.5），但逐题翻转多。调用缓存未做。
