# SwayBot TODO

按优先级排序的后续改进项。完成一项后更新状态，并持续分析下一步最值得做的事。

## 当前状态与下一步（2026-12）

> 本节从 BENCHES.md 与各实验 REPORT 的结论推导；下方各节按时间累积保留，是历史记录。

**已被负结果关闭的方向**（不要再试同款方案；证据见 BENCHES.md 对应行）：

- 知识/记忆注入：tau3 held-out 20 题 **0/20** 翻转——教训已随 v2-v7 蒸馏进静态指导，运行时注入只留给新领域冷启动；NetHack MazeExplore 上记忆与知识均无效（Room 上经验注入有效，1/4→4/4）。
- 推理预算：`SWAYBOT_THINKING` 显式开启 **0/20** 翻转，20 题均值耗时 **1.34×**（逐题比值中位 1.30）——三杠杆（知识/步数/推理）在 glm-5.3 族上全部关闭，栈饱和。
- harness 强制机制（v6 声明守卫/长 hint/断路器）：**0/39** 翻转，已回滚。
- KB 信息补全（`SWAYBOT_TAU3_KB_PRESERVE=persist`，把 harness 在检索之后丢掉的工具名补回视图）：A/B **0/15** 转化——开关在机械上生效（处理臂每题 12–33 次计数），15 道失败题两臂全败；瓶颈在执行而非可见性（`experiments/tau3-improve-20261024/KB-PRESERVE.md` §10）。连同 v6，"工具没建立"这个方向上的两种 harness 侧手段（命令式提示、信息补全）都已关闭。
- 跨局地图记忆、局内 visited 注入：均无效——地图每局随机，跨局累积无意义；瓶颈是迷宫规模 vs 步数预算，不是撞墙循环。
- codemode（模型每步自写代码）：对 glm-5.3-flash 不可靠（>50% 代码无 print/报错）。注意 BENCHES 的可复现性注记：2026-10-31 消融的三种模式原始脚本未入库，引用须注明"不可复现"。可复现 runner 已交付并完成 LLM 实测（`experiments/nethack-modes-20261223/`）：同 seed 的三模式对照（`max_tokens=4096`，48 局零无效）里，**Wield 上 calc 3/4 对 perception 0/4**（perception 179 步解析成功仍输，是空间计算缺口），Eat、Room-5x5、Corridor-R2 三模式打平——"空间计算放 harness"只在空间密集任务上必要。"calc 把能力窗口从 3/16 扩到 11/16"**不是同口径比较**（perception@4096 只测了 4 族），不要当增益引用。后续的同 seed 两模式对照（其余 9 族，48 局零无效，`control4096/`）把这条结论钉住：物品链 Zap / Wear / PutOn / Read 的 perception 也是 4/4，不是 calc 翻转的；13 族 42 对里 calc 35 胜、perception 33 胜，只有 Wield 与 MazeWalk-9x9 两族上 calc 必要（加 seed 复核后：Wield 3/4 对 0/4，MazeWalk-9x9 6/6 对 2/6；其余 11 族打平）。WoD 上 calc 0/6 对 perception 5/6 是**我方配置错误**（牛头人渲染为 `H`，任务配置找的是 `M`；calc 模式不给模型看地图，导航器因此永远报 explore），不是 calc 的代价，配置已修。两条教训：calc 模式下模型只有 harness 行这一条感知通道；把差异归因到模式之前先做零调用的离线重放（`probe_wod.py`）。
- RSI 多代自我改进（带对照）：MiniHack 难度阶梯缩减设计 R 是**零结果**（留出级 test 1/9 对 control 1/9，三代成功率差都是 0；18 条行为规则全部注入仍未转化，瓶颈是寻路执行）。在这个模型档的导航任务上不要再做同款；要做需要更强的模型档或执行方差更小的任务族。

**栈的当前定位**：tau3 banking_knowledge 全量 97 题有两次同口径单次——10-28 栈 **0.165**（16/97，正式口径）与当前栈 **0.155**（15/97，2026-12-24 重跑，零无效），逐题一致 82/97；盘上 7 次全量跑里只有 task_001 每次都过、66 题从未通过（`experiments/tau3-improve-20261024/stability.py` 重算），单次噪声带 ±2-3 题；0.196 是跨次折算值，且不与官方 pass^1 表并列（用户模拟器不同）。81 败的主导机制是"所需工具/动作从未建立"（58/81 涉及，33 题无任何参数错误），集中在长任务——见 `experiments/tau3-improve-20261024/CENSUS.md`。其中检索侧的疑问已由离线分析回答（`experiments/tau3-improve-20261024/DOCGAP.md`）：**检索不是瓶颈**——官方跑里"需要时没搜"和"搜了打不中"都是 0 题；信息要么丢在检索之后（摘要截断、上下文驱逐，23 题），要么名字可见却没建立（37 题）。调用守卫的离线回放（`GUARD.md`）已把"纯参数类"的上界收窄：多数是"用会话里见过的真实 ID 挑错对象"，守卫够不到。

**测量仪器（优先于任何分数）**：retail 按 `DB × NL_ASSERTION` 计分，原始分数 0.450 / 0.550 主要是评审故障——harness 的 `_coerce_judge_json` 去掉 markdown 围栏、校验成功却没写回，而模型加不加围栏是随机的，所以带断言的 10 题里分别有 7 题、6 题被兜底记成"不满足"。**已修复**（`benchmarks/tau3bench/judge.py`，评审失败记无效），对同批轨迹的重评是 **0.650 / 0.700**（测量更正，不是新跑；`experiments/tau3-judge-20261224/`）。用修复后的栈在当前 main 上重跑 retail 3 次，**新基线 0.767**（17/15/14 题 / 20；13 题三次全过，100 与 105 三次全败，5 题翻转）——`results-jfix-retail*.jsonl`；评审失败一律记无效（BENCHES.md 记新行规则 7）。**网关会漂移**：同一份代码（`948e25a`）在 airline 上 10 月是 16/20、12-24 是 17.33/20（n=3），当前栈的 18.0 与它分不出高下——跨月比较分数前，先用旧代码在当天重跑一次对照。

**压噪声与快筛（2026-12-24）**：banking 四次关态全量跑的总分是 16 / 16 / 16 / 15（标准差 0.5），总分很稳，但逐题翻转多——当前栈那跑的 15 道通过里 5 道是另外三次都没过的，所以全量总分对"小而集中的改进"不敏感。快筛集已设计（`experiments/tau3-improve-20261024/SCREEN.md`，`screen.py` 零调用重算）：只收"历史通过者"的 31 题筛，在留一跑检验里漏掉 20% 的通过，而且漏掉的正是新通过题（用它确认产品计算器会漏掉 6 个转化里的 4 个）；加"差一点"的题并并入 12 道严格题是 62 题、漏 6%。**之后的 banking A/B 按目的选筛子**：看某个手段有没有让新题通过，用 62 题；只做回归检查，用 31 题。不要手工维护名单，全量结果每多一次就重跑脚本。调用缓存未做。

**开放方向**：

- RSI 增益演示：tau3 已无 headroom 域；MiniHack 难度阶梯已做、零结果（见上）。tau3 上的复活条件 = 更强模型档位或更难基准（CAMPAIGN.md 未竟事项）。
- tau3 上第一个在 A/B 里转化的 harness 侧手段：产品对比/利息的确定性计算器（本地 helper，默认关，`experiments/tau3-improve-20261024/PRODUCTCALC.md`）。A/B（2026-12-24）：12 道"唯一障碍是选型或金额"的题上配对转化差 **+5**（处理臂 6/12 对对照臂 1/12；转化 003 024 093 094 095），34 局零无效；若 helper 无效，出现这个结果的概率约 1%。全量确认已通过：开关打开 17/36 对关闭 6/36（helper 无效时概率 0.05%），全量单次 21/97 = 0.216（PRODUCTCALC.md §13）。增益集中在商务卡/信用卡选型与利息差额金额两类（024、094、095 三题贡献净增 11 局里的 8 局）；推荐类在输入齐全时推荐正确（099、100 与 101 重跑的通过提交的就是 helper 的推荐）；外卡费率因知识缺口目前帮不上忙；购买类别、是否计关系加成这些语义判断仍由模型做。默认值仍是关，是否改成开待用户定。开关打开的第 2 次全量已跑完（PRODUCTCALC.md §15）：25/97，严格题 8/12，全量增益复现（两次均值 23.0 对关态 15.75），非严格题没有回退信号（34/170 对期望 26.0）；严格题合并开态 19/36 对关态 13/60。编排者建议可以改成开（代价：banking 基线从约 0.162 变成约 0.237）。下一步候选：让推荐类的参数更不容易漏（`referral_deposit`、`referral_scope`、推荐人 tenure 是主要的调用失败）；Silver / Silver Plus 账户在模型没有表态时同时给出计与不计关系加成的两种金额。舍入修复已在 097 上实测（3 局过 1 局，修复前 0/3；剩下的是四个账户没处理完的流程问题）。未转化的 6 题各卡在不同地方：模型没调用（073）、选型仍错（075）、流程没走到写动作（098 072 101）、金额差一分钱（097）。与此前不转化的两种手段（命令式提示 0/39、信息补全 0/15）相比，差别在接口：这是模型自己决定调用的工具，不是往上下文里加东西——这个区别值得在别的方向上沿用。
- tau3 调用守卫的真实 A/B（只测 `ids` 臂）：离线回放上界只有 3 题，预期收益小，排在产品计算器之后。
- NetHack 同口径测量：13 族已有同 seed 的 calc / perception 对照，只差 KeyRoom（环境缺陷）、River 与 CorridorBattle（只有 scripted 局）。值得加 seed 复核的是 n=2 的那处差异：MazeWalk-9x9 上 calc 多 1 胜【已复核 2026-12-24：加到 6 对后是 calc 6/6 对 perception 2/6，calc 在该族必要】。WoD 的任务配置错误已修（找 `H`），修复后 calc 5/6，与 perception 的 5/6 相当（6 局，`control4096-fix/`）；其余 18 个任务配置的目标字符已用零调用的探索回放逐个核对（`probe_glyphs.py` → `probe_glyphs.txt`），只有 WoD 写错。导航器的已知缺口仍是门后地图未知时的前沿探索（ClosedDoor、Corridor 败局）和 pacifist 设定（CorridorBattle），KeyRoom 是环境缺陷（自动解锁大小写敏感）。
- scaffold 并行工具调用：唯一未试的 harness 杠杆；预期收益有限（普查显示主导失败是流程没走完，截断只占 9 题，不是步数不够）。
- 曾讨论、未授权启动：更强模型档重测 codemode；为 LifeRunner/RSI 找 headroom 更大的模型档或更难基准；hardcalc 分工推广到 tau3 多卡对账。

**待用户决定（2026-12 核心审计产出）**：

- `swaybot/metrics.py`（113 行，可插拔指标层）：swaybot 内部无任何挂载点，唯一消费者是 `tests/test_metrics.py`；删除需用户决定。
- `swaybot/goals/`（46+377+290 = 713 行）+ `api.py` 的 5 个 `/v1/goals` 端点：模块自述"实验性扩展层"，唯一活消费者是 goals API（agent 循环/CLI/explorer/benchmarks 均不依赖）；删除需用户决定。
- **旧 API key（2026-10-23 泄露的那把）仍能通过鉴权**（零余额），且在公开远端的历史里：吊销要用户在控制台操作；改写历史并强推要用户授权（pre-push 在历史改写前会拦一切推送，不要绕）。
- **产品计算器是否改成默认开**（`SWAYBOT_TAU3_PRODUCT_CALC`，默认关）：开关打开的全量两次是 21/97 与 25/97（均值 0.237），关态四次 15–16（均值 0.162）；严格题开态 19/36 对关态 13/60，非严格题无回退信号。编排者建议改成开，代价是 banking 基线的定义随之改变（`PRODUCTCALC.md` §15）。
- 已入库实验证据的脱敏：958 处个人路径（24 个文件）、一个出口公网 IP 及城市级归属（28 处）、局域网主机地址（72 处，与前者合计 7 个文件）。都已在公开远端的顶端提交里，只改工作树不够，要连同旧 key 的历史改写一起做（范围见 AGENTS.md"待用户处理的安全事项"第 2 项）。

## P0 — 立刻提升稳定性

### [x] 给 LLM 大脑发送工具签名描述
- **问题**：当前系统提示只列出工具名，LLM 不知道参数，容易传错（如 `done(result=...)`）。
- **方案**：把 `ToolRegistry.describe()` 输出整理进 system prompt，包含参数名和简短说明。
- **文件**：`swaybot/llm_brain.py`, `swaybot/tools/__init__.py`, `swaybot/agent.py`
- **验收**：LLM 调用准确率提升，fallback 减少；测试覆盖 describe 拼接。
- **状态**：已完成（2026-07-15）。`Agent` 把 `tool_descriptions` 注入 perception；`LLMBrain` 优先使用签名描述生成 system prompt。

### [x] 增加 `@tool` 装饰器与 JSON Schema 描述
- **问题**：手写工具 schema 容易错，且无法从函数签名/docstring 自动推导。
- **方案**：参考 smolagents，新增 `@tool` 装饰器、`Tool` 数据类、`ToolRegistry.schemas()`，自动从类型注解和 docstring 生成 JSON schema。
- **文件**：`swaybot/tools/__init__.py`, `swaybot/agent.py`, `swaybot/llm_brain.py`, `tests/test_tools.py`, `pyproject.toml`
- **验收**：`@tool` 能推断参数类型、默认值和描述；LLM system prompt 包含 JSON schema；pytest 只收集 `tests/` 目录。
- **状态**：已完成（2026-07-15）。46 个测试全部通过。

### [x] Phase 2：YAML/Jinja 提示词模板
- **问题**：系统提示和用户提示硬编码在 Python 中，调试和迭代不直观。
- **方案**：把 prompt 拆成 `swaybot/prompts/*.j2`，用 Jinja2 渲染；`jinja2` 作为 `[llm]` optional dependency；`pyproject.toml` 打包模板文件。
- **文件**：`swaybot/prompts.py`, `swaybot/prompts/system.j2`, `swaybot/prompts/user.j2`, `swaybot/llm_brain.py`, `tests/test_prompts.py`, `pyproject.toml`
- **验收**：`LLMBrain` 使用模板渲染 system/user prompt；测试覆盖变量渲染、条件循环、默认模板存在性；52 个测试全部通过。
- **状态**：已完成（2026-07-15）。

### [x] Phase 3：Typed Memory Steps
- **问题**：`Memory` 是扁平结构，运行时步骤和长期知识混在一起，难以渲染成 LLM 上下文。
- **方案**：引入 `MemoryStep` 基类与 `TaskStep`、`ActionStep`、`ObservationStep`、`ReflectionStep`，每个子类实现 `to_messages()`；`MemoryStore` 通过 `step_kind` 反序列化；`Agent` 用步骤构建 messages 并注入 `LLMBrain`。
- **文件**：`swaybot/memory.py`, `swaybot/agent.py`, `swaybot/reflection.py`, `swaybot/llm_brain.py`, `tests/test_memory.py`, `tests/test_agent.py`, `tests/test_llm_brain.py`
- **验收**：运行时存储为类型化步骤；LLM 收到 system + 相关长期记忆 + 短期步骤 messages；步骤可持久化并原样加载。

### [x] PlanningStep 支持
- **问题**：Agent 直接开始执行，没有显式规划阶段。
- **方案**：新增 `--plan` 标志；`Agent.run` 在任务开始时调用 `_create_plan()`；`EchoBrain` 与 `LLMBrain` 都支持 `planning` 模式并返回 `{"name": "plan", "args": {"steps": [...]}}`；新增 `swaybot/prompts/plan.j2`。
- **文件**：`swaybot/agent.py`, `swaybot/brain.py`, `swaybot/llm_brain.py`, `swaybot/prompts/plan.j2`, `swaybot/cli.py`, `tests/test_agent.py`, `tests/test_llm_brain.py`, `tests/test_cli.py`
- **验收**：`--plan` 产生 `PlanningStep`；`LLMBrain` 能解析 JSON 数组或 `{"steps": [...]}`；63 个测试全部通过。
- **状态**：已完成（2026-07-15）。

## P1 — 记忆与可维护性

### [x] 短期记忆自动归档/遗忘
- **问题**：`short_term` 经验永久写入 `~/.swaybot/memory.json`，文件无限增长。
- **方案**：`--reflect` 后将已归档的短期记忆清理；`MemoryStore` 新增 `prune(scope, tag, keep_last)`。
- **文件**：`swaybot/memory.py`, `swaybot/agent.py`, `tests/test_memory.py`
- **验收**：`--reflect` 后同一任务的 short_term 步骤被清除，只保留长期反思；未启用 `--reflect` 时短期步骤保留；58 个测试全部通过。
- **状态**：已完成（2026-07-15）。

### [x] 改进记忆检索（相关性 > 标签）
- **问题**：`_memory_context` 只按 `tag` 匹配，跨任务相关知识无法复用。
- **方案**：`MemoryStore` 新增 `query_relevant(query, scope, limit)`，基于内容关键词重叠（Jaccard 风格）+ 标签匹配 boost 排序，stdlib 无外部依赖。
- **文件**：`swaybot/memory.py`, `swaybot/agent.py`, `tests/test_memory.py`, `tests/test_agent.py`
- **验收**：不同任务但语义相关的记忆能被召回；Agent 的 memory_context 已改用 `query_relevant`；64 个测试全部通过。
- **状态**：已完成（2026-07-15）。

## P2 — 自我进化

### [x] 反思结果反馈到行为
- **问题**：反思只生成 `theory` 记忆，不改变 Agent 行为。
- **方案**：`Agent` 在每次决策前从长期记忆中检索高可信度 `ReflectionStep`，将其内容作为 `behavior_guidance` 注入 system prompt，影响后续工具选择。
- **文件**：`swaybot/agent.py`, `swaybot/prompts/system.j2`, `swaybot/llm_brain.py`
- **验收**：高可信度反思内容会出现在 system prompt 的 "Lessons learned" 区块；低可信度或无关内容被过滤。
- **状态**：已完成（2026-07-15）。67 个测试全部通过。

### [x] API 调用重试与退避
- **问题**：LLM 调用失败直接 fallback，没有重试。
- **方案**：`LLMBrain._chat()` 对临时错误做最多 `max_retries` 次指数退避重试（`backoff * 2^attempt`），全部失败后返回 `None` 并由上层 fallback。
- **文件**：`swaybot/llm_brain.py`
- **验收**：模拟连续失败后能重试并成功；全部重试耗尽后优雅 fallback。
- **状态**：已完成（2026-07-15）。

## P3 — 体验增强

### [x] 空闲时主动探索
- **问题**：无人对话时 Agent 什么都不做（SOUL.md 提到应主动探索）。
- **方案**：新增 `Explorer` 模块与 `--explore` CLI 标志。`Explorer` 让 brain 自己生成假设/任务（LLM 或 EchoBrain 的默认题库），然后调用 `Agent.run()` 执行并记录反思；长期记忆中会留下新的 reflection。
- **文件**：新增 `swaybot/explorer.py`、`swaybot/prompts/explore.j2`；修改 `swaybot/brain.py`、`swaybot/llm_brain.py`、`swaybot/cli.py`、`tests/test_explorer.py`、`tests/test_cli.py`
- **验收**：`python -m swaybot --explore` 能自主产生任务、执行、打印结果，并生成长期 reflection；74 个测试全部通过。
- **状态**：已完成（2026-07-15）。

### [x] 流式响应支持
- **问题**：LLM 必须等完整响应返回。
- **方案**：支持 SSE/流式输出，便于观察思考过程。
- **文件**：`swaybot/llm_brain.py`、`swaybot/async_agent.py`、`swaybot/cli.py`
- **状态**：基本完成。API `/v1/chat/completions` 支持 step-level SSE；agent 循环现以类型化事件流（`swaybot/agent_events.py`：RunBegin/StepBegin/StepEnd/TokenDelta/ReasoningDelta/RunEnd）为唯一输出口，CLI `--output-format json/text` 实时渲染事件、token/reasoning 增量以 TokenDelta/ReasoningDelta 事件下发（`Agent.run(..., stream=True)` + `on_event` 消费）。AsyncAgent/token 级 SSE 接线待按需补充。

## P4 — 借鉴 smolagents 补齐关键能力

### [x] Final answer 机制
- **问题**：当前 Agent 靠 `done` 工具结束任务，小模型常在 max_steps 边界忘记收尾（如 LLM explore 跑了两步 `add` 都没调 `done`）。
- **方案**：新增 `final_answer` 工具；`Environment.observe()` 将其与 `done` 同样视为终止动作；system prompt 明确 instruct 模型在得到答案时调用 `final_answer(answer=...)`。
- **文件**：`swaybot/prompts/system.j2`, `swaybot/task_state.py`, `swaybot/tools/__init__.py`, `tests/test_agent.py`, `tests/test_tools.py`
- **验收**：调用 `final_answer` 后 Agent 提前结束并保留答案；`done` 保持兼容；78 个测试全部通过。
- **状态**：已完成（2026-07-16）。

### [x] 工具输入校验
- **问题**：`ToolRegistry.execute()` 直接执行，不检查参数类型、必填项，LLM 传错参数时可能报错或行为异常。
- **方案**：在 `Tool` 中加入 `validate_arguments()`，根据 JSON schema 检查 required 和类型；`ToolRegistry.execute()` 先校验再执行；`Agent.run()` 用 try/except 捕获工具执行错误，把错误信息作为 observation 让 LLM 在下一步纠正。
- **文件**：`swaybot/tools/__init__.py`, `swaybot/agent.py`, `tests/test_tools.py`, `tests/test_agent.py`
- **验收**：缺失必填参数或类型错误时返回可理解的错误信息，Agent 不崩溃；81 个测试全部通过。
- **状态**：已完成（2026-07-16）。

### [x] 更详细的 ActionStep 与基础监控
- **问题**：`ActionStep` 只记录动作本身，没有原始模型输入、token 用量、耗时，难以复盘和优化。
- **方案**：扩展 `ActionStep` 记录 `model_input_messages`、`raw_output`、`token_usage`、`duration_ms`；`LLMBrain._chat()` 在每次调用中采集这些字段；`Agent.run()` 通过 `metadata` 字典接收并写入 `ActionStep`。
- **文件**：`swaybot/memory.py`, `swaybot/llm_brain.py`, `swaybot/agent.py`, `swaybot/brain.py`, `tests/test_memory.py`, `tests/test_llm_brain.py`
- **验收**：每个 action 能追溯到原始 LLM 输出、token 用量和耗时；83 个测试全部通过。
- **状态**：已完成（2026-07-16）。

### [x] 运行复盘与 inspect 命令
- **问题**：`ActionStep` 已记录原始输出、token 和耗时，但反思后会清理短期记忆，且 CLI 没有离线查看入口，监控数据无法形成复盘闭环。
- **方案**：新增与 `memory.json` 同级的 `runs.jsonl` 运行日志；`Agent.run()` 在结束时写入任务、假设、final answer、每步 action/result/raw_output/token/duration/error 和反思摘要；新增 `python -m swaybot inspect --last/--task` 离线查看。
- **文件**：`swaybot/run_log.py`, `swaybot/agent.py`, `swaybot/cli.py`, `tests/test_run_log.py`, `tests/test_cli.py`
- **验收**：`--reflect` 清理短期记忆后仍能 inspect；输出包含 raw output、token、耗时和错误；87 个测试全部通过。
- **状态**：已完成（2026-07-16）。

### [x] 验证后的信念更新闭环
- **问题**：`Explorer` 验证了之前的疑问/矛盾后，只生成 `verification` reflection，不会更新原有记忆的置信度，Agent 可能反复验证同一问题。
- **方案**：`Reflector._update_beliefs()` 在 hypothesis 被支持/反驳后，根据 `query_relevant()` 找到相关事实/经验记忆，提升或降低其 `credibility`；同时生成 `belief_update` reflection 进入长期记忆；`Explorer` 挑选候选假设时会跳过已有 `verification` 标签的已验证问题。
- **文件**：`swaybot/reflection.py`, `swaybot/explorer.py`, `tests/test_reflection.py`, `tests/test_explorer.py`
- **验收**：支持的假设让相关记忆置信度上升，反驳的下降；已验证问题不再被 `Explorer` 重复选中；95 个测试全部通过。
- **状态**：已完成（2026-07-16）。

### [x] 多模型 backend 抽象
- **问题**：`LLMBrain` 直接依赖 `openai` 包，换本地模型或其他 API 时需要重写。
- **方案**：提取 `Model` 基类，把 `LLMBrain` 改名为 `OpenAIModel` 或拆出 `OpenAIModel`；后续可添加 `TransformersModel` / `MockModel` 等。
- **文件**：`swaybot/models.py`（新）、`swaybot/llm_brain.py`（重构）、`tests/test_models.py`（新）
- **验收**：`Agent` 接收任意 `Model` 实现，核心逻辑不依赖 `openai`。
- **状态**：已完成（2026-07-17）。`swaybot/models.py` 定义 `Model` Protocol、`ToolCall`/`ModelResponse`、`FallbackModel`；`LLMBrain` 内部使用 `OpenAIModel` 并可接 fallback 链。非 OpenAI 实现可后续按同一协议添加。

### [ ] 可选的 CodeAgent / 本地 Python 沙箱
- **问题**：JSON action 一次只能调用一个工具，复杂多步组合需要多次 LLM 调用。
- **方案**：参考 smolagents `CodeAgent`，让 LLM 生成 Python 代码块，在受限的 `LocalPythonExecutor` 中执行；默认关闭，通过 `--code-agent` 开启。
- **文件**：新增 `swaybot/code_agent.py`、`swaybot/local_python_executor.py`、`swaybot/prompts/code_agent.j2`
- **验收**：开启后 Agent 能用代码一次组合多个工具，且危险操作被沙箱拦截。
- **状态（2026-12 核对）**：仍未实现（仓库无 `code_agent.py` / `local_python_executor.py`）。部分替代已存在：`CommandGuard` 三档让 danger 模式可直接跑解释器（2026-10-22 完成，八皇后 3 步收工，见下方"沙箱执行策略"条目）。模型每步自写代码（codemode）在 NetHack Wield 消融中对 glm-5.3-flash 不可靠（>50% 代码无 print/报错，BENCHES 2026-10-31 行——引用须带"不可复现"注记，原始脚本未入库；可复现 runner 见 `experiments/nethack-modes-20261223/`，LLM 实测待放行）。留给更强模型档重测。

## P5 — 长期进化方向

### [ ] 语义检索（embedding）【优先级降低】
- **问题**：关键词检索对同义词、改写不敏感。
- **方案**：可选引入 sentence-transformers 或 openai embedding，把记忆内容编码为向量，按余弦相似度召回。
- **文件**：`swaybot/memory.py`
- **验收**：语义相关但用词不同的记忆能被召回。
- **备注**：当前关键词检索已覆盖主要场景，embedding 属于锦上添花；待多模型 backend 抽象和 CodeAgent 等更核心能力稳定后再考虑。
- **状态（2026-12 核对）**：仍未实现——`memory.py` 检索保持 stdlib 关键词匹配（`query_relevant`），代码注释明示"embeddings can be swapped in later"，无任何 embedding 依赖。优先级降低的备注不变。

### [x] 主动搜索外部信息
- **问题**：Agent 只能依赖已有记忆和内置工具，无法主动搜索互联网、本地文件或 API 获取新证据，难以满足 SOUL.md 中“主动探索世界、搜索材料”的要求。
- **方案**：新增通用 `search` 工具族（如 `web_search`、`file_search`、`api_search`）或 MCP/搜索工具接口；`Explorer` 在生成假设时、`Reflector` 在验证假设时均可自动调用。
- **文件**：`swaybot/tools/__init__.py`（新增工具）、`swaybot/explorer.py`、`swaybot/reflection.py`
- **验收**：`--explore` 或验证阶段能主动搜索外部信息，并将搜索结果作为 evidence 写入记忆。
- **状态**：已完成（2026-07-17，以通用工具形态落地）：`web_search` / `web_fetch` 默认注册进 `ToolRegistry`（`swaybot/tools/web.py`，`tests/test_web.py`），文件搜索由 `search_files` / `grep` 覆盖；探索/验证任务中模型可直接调用，搜索结果作为 observation 进入记忆。原方案里 Explorer/Reflector 的"自动触发"未单独实现——调用权在模型侧。

### [ ] 主动寻找反例
- **问题**：当前 `find_counterexamples` 只在已有记忆中匹配否定词/惊喜标记，不能主动设计查询或搜索去发现反例。
- **方案**：在 `Reflector` 验证高置信度信念后，触发 `_seek_counterexamples()`：优先使用外部搜索工具（若已实现）查询反例，再回退到现有记忆；`Explorer` 也可生成“寻找 X 的反例”类探索任务。
- **文件**：`swaybot/reflection.py`、`swaybot/explorer.py`
- **验收**：对高置信度命题能主动尝试发现反例，并生成 `contradiction` 或 `verification` 记忆。
- **备注**：可与“主动搜索外部信息”一起实现；当前可先利用 `find_counterexamples` 做轻量版，待搜索工具就绪后再扩展。

### [x] 从记忆矛盾/问题生成探索假设
- **问题**：`Explorer` 目前靠 LLM 或固定题库生成假设，没有利用已有反思中的矛盾和未解问题。
- **方案**：`reflection_to_memory()` 保留 `question` / `contradiction` 等 kind；`Explorer._candidate_hypotheses_from_memory()` 从长期记忆中检索这些条目；生成探索任务时优先把它们作为候选假设传给 LLM 探索提示，EchoBrain 则直接选择第一个候选；无候选时才回退到默认题库或 LLM 自由生成。
- **文件**：`swaybot/explorer.py`, `swaybot/reflection.py`, `swaybot/prompts/explore.j2`, `tests/test_explorer.py`, `tests/test_reflection.py`
- **验收**：长期记忆中存在 question/contradiction 时，`--explore` 会生成对应的验证任务；LLM 探索提示包含候选假设列表；91 个测试全部通过。
- **状态**：已完成（2026-07-16）。

## 从 nanobot 借鉴的长期方向

### [x] 模型 preset 与 fallback 链
- **问题**：单模型失败时无备用；不同任务需要不同模型，目前只能换环境变量或参数。
- **方案**：参考 nanobot `model_runtime.py`，在多模型 backend 抽象上支持 `modelPresets` 与 `fallbackModels`，按名称切换与故障转移。
- **文件**：`swaybot/models.py`
- **验收**：配置中可定义多个 preset 和 fallback；某模型失败时自动切换并继续任务。
- **状态**：已完成（2026-07-16）。

### [x] 统一 ContextBuilder
- **问题**：`Agent` 内部 `_memory_context`、`_behavior_guidance`、`_build_messages` 散落拼装，新增上下文来源时容易改动核心循环。
- **方案**：提取 `ContextBuilder`，统一组装 system prompt、SOUL/identity、长期记忆、行为指导、短期历史、运行时上下文。
- **文件**：新增 `swaybot/perception.py`
- **验收**：新增上下文来源只需修改 ContextBuilder，`Agent.run()` 保持不变。
- **状态**：已完成（2026-07-16）。

### [x] AgentHook 生命周期
- **问题**：缺乏迭代级/工具级/运行级回调，难以低侵入地实现日志、指标、审计、流式输出。
- **方案**：参考 nanobot `hook.py`，定义 `AgentHook` 协议与 `CompositeHook`，在 before/after iteration、tool、run 等阶段触发。
- **文件**：新增 `swaybot/hook.py`
- **验收**：可编写独立 hook 记录每次迭代与工具调用，不影响核心逻辑。
- **状态**：已完成（2026-07-16）。

### [x] MCP 动态工具接入
- **问题**：每新增外部能力都要手写 wrapper，扩展成本高。
- **方案**：实现轻量 MCP client（stdio/SSE），让 swaybot 动态发现并加载 MCP server 的工具。
- **文件**：`swaybot/tools/provider.py`（MCP 专用 client 已在结构清理中移除）
- **验收**：配置 MCP server 后，其工具自动出现在 registry 中并可被调用。
- **状态**：已完成（2026-07-16）。

### [x] WebSearch / WebFetch 工具
- **问题**：Agent 无法联网，难以满足 SOUL.md 主动探索世界、搜索材料的要求。
- **方案**：增加 `web_search` 与 `web_fetch` 工具，支持多 provider 适配与基础 SSRF 防护，供 `Explorer`/`Reflector` 调用。
- **文件**：`swaybot/tools/__init__.py`（或新建 `swaybot/tools/web.py`）
- **验收**：验证假设时能搜索网络并引用结果作为 evidence。
- **状态**：已完成（2026-07-17）。

### [x] 工具并发语义
- **问题**：多个工具调用只能串行执行，读-only/安全工具无法并行，效率低。
- **方案**：给 `Tool` 增加 `read_only`、`concurrency_safe`、`exclusive` 元数据；`ToolRegistry.execute_batch` 按语义分组并发执行。
- **文件**：`swaybot/tools/__init__.py`
- **验收**：可并发工具真正并行，exclusive 工具单独顺序执行，测试覆盖分组逻辑。
- **状态**：已完成（2026-07-17）。

### [x] 两阶段记忆（Consolidator + Dream）
- **问题**：`memory.json` 增长后难以审阅、回滚与持续演化，长期知识与原始经历混在一起。
- **方案**：参考 nanobot：短期 `history.jsonl` 自动压缩归档；定期用 LLM 编辑 durable memory 文件（如 `SOUL.md`/`MEMORY.md`）。
- **文件**：`swaybot/memory.py`、`swaybot/reflection.py`
- **验收**：长期记忆可版本化、可回滚、可人工审阅；运行历史与长期知识分离。
- **状态**：已完成（2026-07-17）。**2026-10-16 移除**：`Consolidator`/`Dream` 落地后从未接入任何活路径（反思路径实际由 `Reflector`+`prune` 与 `AutoCompact` 覆盖），按 PRINCIPLES.md 删除死代码。

### [x] 子代理与后台自动化（已清理）
- **问题**：当前单线程顺序执行，空闲时无法并发探索，也缺少定时任务。
- **方案**：后台 `SubagentManager` 支持并行子任务；`Automation` 支持基于时间间隔的后台心跳/定时任务。
- **文件**：新增 `swaybot/subagent.py`、`swaybot/automation.py`（均已在结构清理中移除）
- **验收**：空闲时可并发执行多个探索任务，定时触发心跳/反思。
- **状态**：已完成（2026-07-17），相关模块在后续结构清理中移除。

### [x] 目标权限控制（Goal Permission）
- **问题**：Agent 可能执行危险操作（文件删除、网络写、调用付费 API），缺少按风险分级校验。
- **方案**：给 `Tool` 增加 `risk_level` 元数据；`Agent` 通过 `permission_level` 在执行前检查，不足时返回权限错误。
- **文件**：`swaybot/tools/__init__.py`、`swaybot/agent.py`
- **验收**：高风险工具在无授权时被拒绝；显式授权后可执行；测试覆盖默认拒绝与授权通过。
- **状态**：已完成（2026-07-17）。

### [x] AutoCompact 会话压缩
- **问题**：长对话后上下文超出模型窗口，且历史未压缩，token 浪费。
- **方案**：当短期历史长度超过阈值时，调用可插拔 brain 将早期步骤压缩为摘要长期记忆，并替换原始步骤。
- **文件**：`swaybot/memory.py`、`swaybot/agent.py`
- **验收**：长对话触发压缩后短期步骤数下降；摘要保留关键决策和最终答案。
- **状态**：已完成（2026-07-17）。

## 当前聚焦（历史快照，2026-07-16；已被顶部 2026-12 节取代，保留原文）

P3 的流式响应可先放一放。P4/P5 中 Final answer、工具校验、监控、inspect、矛盾驱动探索和信念更新闭环已完成。

## 下一批：nanobot 深度对比后的 10 项

### [x] #65 异步消息总线 + 每会话锁
- **文件**：`swaybot/bus.py`、`swaybot/async_agent.py`、`tests/test_bus.py`
- **状态**：已完成（2026-07-17）。9 个测试通过。

### [x] #66 持久化 SessionManager（JSONL 历史）
- **文件**：`swaybot/session.py`、相关测试
- **状态**：已完成（2026-07-17）。按 session 写入 `{id}.jsonl`，路径做安全转义。

### [x] #67 OpenAI-compatible API / WebUI / Python SDK
- **文件**：`swaybot/api.py`、`swaybot/sdk.py`（Python SDK 已在结构清理中移除）
- **状态**：已完成（2026-07-17）。FastAPI 提供 `/v1/chat/completions`、SSE 流式与 SDK 同步调用。

### [x] #68 Provider 抽象 + 原生 tool calls
- **文件**：`swaybot/models.py` 扩展
- **状态**：已完成（2026-07-17）。`Model` Protocol、`FallbackModel`、原生 OpenAI tool-call 解析。

### [x] #69 Streaming 与 reasoning hooks
- **文件**：`swaybot/hook.py`、`swaybot/llm_brain.py`
- **状态**：部分完成（2026-07-17）。`AgentHook` 已支持 `on_token` / `on_reasoning`，`OpenAIModel.generate` 也支持流式回调；但 CLI 与 `AsyncAgent` 尚未把 `stream=True` 传给 `agent.run`，因此实时 token/reasoning 流式默认未启用。

### [x] #70 工具插件加载器
- **文件**：`swaybot/plugin_loader.py`（已在结构清理中移除）
- **状态**：已完成（2026-07-17）。可发现目录/模块中 `@tool` 装饰的函数。

### [x] #71 沙盒文件系统与 shell 工具
- **文件**：`swaybot/tools/fs.py`、`swaybot/tools/shell.py`
- **状态**：已完成（2026-07-17）。路径限制在 workspace，shell 命令经白名单/元字符过滤。

### [x] #72 Markdown skill 系统
- **文件**：`swaybot/skills.py`、`skills/*.md`（skills 模块已在结构清理中移除）
- **状态**：已完成（2026-07-17）。frontmatter 解析、标签查询、上下文渲染。

### [x] #73 持续目标 / 长任务协调器
- **文件**：`swaybot/coordinator.py`
- **状态**：已完成（2026-07-17）。`GoalCoordinator` 拆解目标、串行执行子任务并持久化状态。

### [x] #74 安全加固（workspace 范围、路径穿越防护、重复违规升级）
- **文件**：`swaybot/security.py`（聚合 re-export）、`swaybot/violations.py`（异常 + `SecurityManager`）、`swaybot/permission.py`（`PermissionMode`/`PermissionPolicy`）、`swaybot/guards.py`（`PathGuard`/`CommandGuard`）、各工具集成
- **状态**：已完成（2026-07-17）。新增 `PathGuard`、`CommandGuard`、`SecurityManager`；文件/Shell 工具复用统一安全层；新增 `tests/test_security.py`。全部 203 个测试通过。
- **备注**：2026-07-24 将 `security.py`（288 行）按职责拆为 `violations.py`/`permission.py`/`guards.py`，`security.py` 保留为 re-export 入口，所有 `from swaybot.security import ...` 不变。

## Harness 生产模式借鉴

### [x] Phase 1 — Storage abstraction + EventBus foundation
- **文件**：`swaybot/storage.py`、`swaybot/events.py`、`swaybot/session.py`、`swaybot/memory.py`、`swaybot/run_log.py`、`swaybot/security.py`、`tests/test_storage.py`、`tests/test_events.py`
- **状态**：已完成（2026-07-17）。统一 `StorageBackend` 协议与 JSON/JSONL/内存实现；`SessionManager`/`MemoryStore`/`RunLog`/`SecurityManager` 接入；新增 `InMemoryEventBus`。

### [x] Phase 2 — Generic job scheduler
- **文件**：`swaybot/scheduler.py`、`swaybot/api.py`、`tests/test_scheduler.py`（`automation.py` 包装器已在结构清理中移除）
- **状态**：已完成（2026-07-17）。async `Scheduler` 支持 interval/cron、`max_running`、取消与状态持久化；`Automation` 重写为线程包装器；API lifespan 接入。全部 225 个测试通过。

### [x] Phase 3 — State-machine-driven long-running goals
- **文件**：`swaybot/coordinator.py`、`swaybot/api.py`、`tests/test_coordinator.py`、`tests/test_api.py`
- **状态**：已完成（2026-07-17）。`GoalStateMachine` 持久化目标状态；`GoalCoordinator` 通过 `Scheduler`/`EventBus` 调度子任务；新增 resume/retry/cancel 与 goal API。

### [x] Phase 4 — Request context + structured logging
- **文件**：`swaybot/request_context.py`、`swaybot/logging.py`、`swaybot/api.py`、`swaybot/agent.py`、`swaybot/async_agent.py`、`swaybot/security.py`、`swaybot/tools/__init__.py`
- **状态**：已完成（2026-07-17）。`RequestContext` 通过 `contextvars` 贯穿 API->Agent->Tools；新增 JSON 结构化日志与 `StructuredLoggingHook`。238 个测试全部通过。

### [x] Phase 5 — Pluggable tool providers + metrics sink
- **文件**：`swaybot/tools/provider.py`、`swaybot/metrics.py`、`swaybot/hook.py`、`swaybot/agent.py`、`swaybot/tools/__init__.py`、`tests/test_tool_provider.py`、`tests/test_metrics.py`
- **状态**：已完成（2026-07-17）。新增 `ToolProvider` 协议与 `LocalToolProvider`、`ShellToolProvider`；`ToolRegistry` 支持 `provider/tool` 命名空间分发；新增 `MetricSink`、`InMemoryMetricSink`、`LoggingMetricSink` 与 `MetricsHook`。`Agent` 默认附加 `MetricsHook(LoggingMetricSink())`，指标由 hook 转发，`Agent` 核心循环不直接 emit 指标。

## OpenCode 借鉴 — 代码能力三件套

### [x] 项目级可进化指令（AGENTS.md / .swaybot/rules.md）
- **问题**：SwayBot 的 system prompt 和项目规范硬编码在模板/代码里，难以随项目演进。
- **方案**：参考 OpenCode 的 `AGENTS.md` 与 `.opencode` 配置做法，从当前目录向上遍历到 git 根目录，自动收集 `AGENTS.md` 和 `.swaybot/rules.md` / `.swaybot/*.md`，注入 system prompt。
- **文件**：`swaybot/instructions.py`、`swaybot/perception.py`、`swaybot/llm_brain.py`、`swaybot/prompts/system.j2`、`tests/test_instructions.py`
- **验收**：存在 `AGENTS.md` 或 `.swaybot/rules.md` 时会被加载到 prompt；根目录规则先加载、子目录规则后加载（更具体）；无文件时行为不变。259 个测试全部通过。
- **状态**：已完成（2026-07-17）。

### [x] 写后自动 format / lint / typecheck hook
- **问题**：`edit_file`/`write_file` 写完后，模型无法立刻知道是否引入了语法/类型错误，容易一错再错。
- **方案**：参考 OpenCode 的 `packages/opencode/src/format/index.ts`，在写文件后自动调用已安装的 `ruff format`、`ruff check`、`pyright`（仅 Python 文件），把诊断信息追加到工具返回值。
- **文件**：`swaybot/tools/code_quality.py`、`swaybot/tools/fs.py`、`tests/test_code_quality.py`
- **验收**：无外部工具时静默跳过；有工具时返回格式化/lint/typecheck 结果；失败时明确标记 `failed`。271 个测试全部通过。
- **状态**：已完成（2026-07-17）。

### [x] 工具输出截断 + 溢出文件
- **问题**：`read_file`、`grep`、`run_shell_command` 可能返回超大内容，直接撑爆上下文。
- **方案**：参考 OpenCode 的 `packages/core/src/tool-output-store.ts`，超过阈值时把完整内容写入 `.swaybot/overflows/<uuid>.txt`，只给模型返回预览 + 文件路径。
- **文件**：`swaybot/tools/output_limits.py`、`swaybot/tools/fs.py`、`swaybot/tools/shell.py`、`tests/test_output_limits.py`、`tests/test_fs.py`
- **验收**：文本/列表输出在阈值内原样返回；超出时生成溢出文件并附带路径；`read_file`、`grep`、`run_shell_command` 均接入。271 个测试全部通过。
- **状态**：已完成（2026-07-17）。

### [x] 可配置权限规则（PermissionMode / PermissionPolicy）
- **问题**：`Agent` 只有基于 `risk_level` 的粗略权限检查，没有显式命名模式，CLI/API 无法切换 read-only / workspace-write / danger 模式，也不能按工具 allow/deny。
- **方案**：参考 Claw Code 的 `PermissionMode` + `PermissionPolicy`，新增 `read-only`、`workspace-write`、`danger` 三种模式；`Tool` 根据 `read_only`/`risk_level` 推导 `required_permission`；`Agent` 优先按 `PermissionPolicy` 校验，回退到原有 `permission_level` 风险检查；CLI 增加 `--permission-mode`；API 默认根据 `permission_level` 映射模式。
- **文件**：`swaybot/security.py`、`swaybot/tools/__init__.py`、`swaybot/agent.py`、`swaybot/cli.py`、`swaybot/api.py`、`tests/test_permissions.py`
- **验收**：`read-only` 拒绝写入和危险工具；`workspace-write` 允许文件读写但拒绝 shell；`danger` 放行全部；denied/allowed 列表生效；原有 `permission_level` 测试保持兼容。283 个测试全部通过。
- **状态**：已完成（2026-07-18）。

### [x] 按路径文件锁
- **问题**：`write_file`/`edit_file` 在同一进程内可能被并发调用（多子代理、并发子任务），导致写覆盖或读到半写状态。
- **方案**：新增 `PathLockManager`，按规范化路径维护 `threading.Lock`；`write_file` 和 `edit_file` 在解析目标路径后获取锁，整个读-改-写周期受保护。
- **文件**：`swaybot/tools/file_locks.py`、`swaybot/tools/fs.py`、`tests/test_file_locks.py`
- **验收**：并发线程对同一文件递增 200 次结果正确；不同文件可并发；等价路径共享同一把锁。289 个测试全部通过。
- **状态**：已完成（2026-07-18）。

### [x] NDJSON 结构化 CLI 输出
- **问题**：SwayBot CLI 只能输出人类可读文本，难以被其他 agent/CI 消费。
- **方案**：CLI 增加 `--output-format {text,json}`；`json` 模式以 NDJSON 输出 `run_start`、`step`、`run_end` 事件，包含 action、result、error、brain、permission_mode 等字段；`text` 模式保持原样。
- **文件**：`swaybot/cli.py`、`tests/test_cli.py`
- **验收**：`--output-format json` 输出可解析的 NDJSON；`explore` 模式同样支持；默认 `text` 不变。289 个测试全部通过。
- **状态**：已完成（2026-07-18）。

### [x] API 入口加载项目根目录 .env
- **问题**：CLI 会自动加载 `.env`，但 API 入口 `python -m swaybot.api` 不会，导致启动服务时还要手动 export 环境变量。
- **方案**：把 `_load_dotenv` 抽到 `swaybot/dotenv.py` 作为 `load_dotenv()`；CLI 和 API 入口都调用它；不覆盖已存在的环境变量。
- **文件**：`swaybot/dotenv.py`（新）、`swaybot/cli.py`、`swaybot/api.py`、`tests/test_dotenv.py`
- **验收**：API 启动前自动读取当前目录 `.env`；注释/空行被忽略；已存在的环境变量不被覆盖。293 个测试全部通过。
- **状态**：已完成（2026-07-18）。

## 当前聚焦（历史快照，2026-07-18；已被顶部 2026-12 节取代，保留原文）

OpenCode/Claw Code 借鉴中，下一步可考虑：交互式 ask/allow/deny 确认、持久化外部存储后端。

## 扩展点（按当前架构重新接入）

### [x] Skills 技能库加载
- **问题**：需要能加载独立的 `skills/` 文件夹作为技能库，按任务匹配后注入 system prompt。
- **方案**：新增 `swaybot/skills.py` 的 `SkillLibrary`，支持 nanobot 风格 `skills/<name>/SKILL.md` 与扁平 `skills/*.md`，解析 frontmatter（name/description/tags/metadata）；`ContextBuilder` 接受可选 `skills`，把 `render_context(task)` 注入 `perception["skill_context"]`；`system.j2` 新增 skills 区块；`Agent` / CLI `--skills` 接入。
- **文件**：`swaybot/skills.py`、`swaybot/perception.py`、`swaybot/agent.py`、`swaybot/cli.py`、`swaybot/prompts/system.j2`、`tests/test_skills.py`、`tests/test_perception.py`
- **验收**：能加载 `external/nanobot/nanobot/skills` 下全部技能；按任务匹配返回相关技能；无匹配时为空；292 个测试全部通过。
- **状态**：已完成（2026-07-23）。

### [ ] 工具插件加载器（PluginProvider）
- **问题**：需要加载自定义 tools（目录或模块中的 `@tool` 函数 / `Tool` 实例）。
- **方案**：按 `ToolProvider` 协议新增 `swaybot/tools/plugin_provider.py`，用 `importlib` 从 trusted directories 加载并收集工具，`execute` 调用对应函数；通过 `registry.register_provider("plugins/<name>", provider)` 接入，工具自动获得命名空间。
- **文件**：新增 `swaybot/tools/plugin_provider.py`、`tests/test_plugin_provider.py`
- **验收**：配置目录后其 `@tool` 函数出现在 registry 中并以 `plugins/` 前缀调用；非 trusted 目录被拒绝。
- **备注**：旧的 `swaybot/plugin_loader.py` 已在结构清理中移除，应按 provider 接口重新实现，而非直接恢复原文件。
- **状态（2026-12 核对）**：仍未实现——`swaybot/tools/` 下无 `plugin_provider.py`。已就位的是 `ToolProvider` 协议与 `LocalToolProvider` / `ShellToolProvider`（`swaybot/tools/provider.py`，`tests/test_tool_provider.py`），按协议新增目录加载器的方案仍然有效。

### [ ] MCP 工具接入（McpProvider）
- **问题**：需要支持连接外部 MCP server 动态加载工具。
- **方案**：按 `ToolProvider` 协议新增 `swaybot/tools/mcp_provider.py`，启动 MCP server（stdio/SSE），`list_tools()` 调用 `tools/list` 转 `Tool`，`execute` 调用 `tools/call`，`close()` 终止子进程；命名空间 `mcp/<server>/<tool>`；在 API lifespan / CLI 启动时初始化与关闭。
- **文件**：新增 `swaybot/tools/mcp_provider.py`、`tests/test_mcp_provider.py`
- **验收**：配置 MCP server 后其工具出现在 registry 中并可调用；生命周期正确启停。
- **备注**：旧的 `swaybot/mcp_client.py` 已在结构清理中移除，应按 provider 接口重新实现。
- **状态（2026-12 核对）**：仍未实现——`swaybot/tools/` 下无 `mcp_provider.py`。`tests/fake_mcp_server.py` 是旧 client 移除后留下的假服务器夹具，当前没有任何测试引用它；重写 McpProvider 时可直接复用。

## 2026-10-22 八皇后对照实验暴露的缺口（experiments/queens-compare-20261022/）

### [x] 沙箱执行策略：让 agent 能运行自己写的代码
- **问题**：`CommandGuard` 允许列表只有 9 个只读命令（无任何解释器），且与权限模式无关——
  danger 模式下 `python`/`pytest` 仍被拒。"写代码 → 运行验证"任务结构性无法完成；
  对照实验中同模型在 zcode-cli（yolo）上 2 次调用收工，swaybot 12 步失败收场（4 万 input tokens 耗在重试循环）。
- **方案**：按权限模式分级——`danger` 放开解释器执行；`workspace-write` 允许受限执行
  （白名单加 `python`/`python3`/`pytest`，禁网络类命令）；或引入可配置命令白名单。同时让
  CommandGuard 的拒绝文案与提示词里的"权限拒绝即终局"引导语义对齐（当前模型未能把
  guard 错误关联到该引导）。
- **文件**：`swaybot/guards.py`、`swaybot/tools/shell.py`、`swaybot/prompts/*.j2`
- **验收**：八皇后任务在 `--permission-mode danger` 下 5 步内完成并验证 92。
- **状态**：已完成（2026-10-22）。`CommandGuard` 分三档（read-only 检视命令 /
  workspace-write +解释器单命令 / danger 全 shell 含管道），Agent 把权限策略接进 guard，
  拒绝文案带"终局"语义。八皇后 danger 模式 **3 步完成**（write_file → 运行验证 →
  final_answer），与 zcode-cli（3 次模型调用）同级。
