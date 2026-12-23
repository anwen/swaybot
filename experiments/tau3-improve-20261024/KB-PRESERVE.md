# KB-PRESERVE.md — KB 信息保全开关（第 4 阶段）：摘录截断与上下文驱逐的离线修复 + 回放上界

日期：2026-12-24。上游：`DOCGAP.md`（检索不是瓶颈；harness 在检索之后丢信息：摘录截断 31 个文档对 + 上下文驱逐 22 个文档对，23 个失败题，紧上界 +0.103）。本阶段把 DOCGAP §5 的修复候选 #1/#2 做成**默认关闭的代码**并离线回放每个子开关的逐对恢复能力。**纯离线：零模型调用、零预算；对 transcripts 只读。**

- 代码：`benchmarks/tau3bench/kb_preserve.py`（新），从 `adapter.py` 接线；开关 `SWAYBOT_TAU3_KB_PRESERVE`（逗号分隔子开关 `summ,procedure,persist,hints` 或 `all`；未设/空 = 全关；未知 token **抛错**，与 `call_guard.enabled_switches` 同约定）。
- 测试：`tests/test_tau3_kb_preserve.py`（36 条，零网络）；golden 新增 5 个（3 个开态摘要快照、1 个 persist 引导快照、1 个**关态全消息 fixture**——用改动前的树（`eb5ab38`）录制，逐字节对比交给 brain 的完整消息）。既有 22+2 个 golden 关态逐字节不变（全量套件通过即证）。
- 回放：`kbpreserve_replay.py`；逐对结果 `kbpreserve-replay.jsonl`（已入库，53 行，重跑逐字节一致已验证）。
- 计数器：`GUARD_COUNTS` 同款（进程级表 + `take_kb_preserve_counts` + `log_event("tau3.kb_preserve", ...)`）；`run_dev.py` 结果行仅在非零时写 `kb_preserve_counts`（与 `guard_counts` 同约定）。

## 1. 结论先行

| 子开关 | 恢复文档对 | 触及失败题 | tight / tight_clean | 绝对分上界（/97） |
|---|---|---|---|---|
| `persist` | **51 / 53**（22 驱逐 + 29 截断） | **23** | **10 / 5** | **0.268（+0.103）**（clean 0.216） |
| `summ` | 23 / 53（21 截断 + 2 驱逐） | 14 | 4 / 1 | 0.206（+0.041）（clean 0.175） |
| `procedure` | 20 / 53（全截断） | 14 | 4 / 1 | 0.206（+0.041）（clean 0.175） |
| `hints` | **0 / 53** | 0 | 0 / 0 | 0.165（+0.000） |
| 并集（= persist） | 51 / 53 | 23 | 10 / 5 | 0.268（+0.103）（clean 0.216） |

- **`persist` 一个开关就够到 harness_drop 家族的全部紧上界**（DOCGAP 表：tight 10 / clean 5 / +0.103 / clean 0.216——逐字重合，互为一致性检验）。summ/procedure 恢复的对 persist 全覆盖（题级），并集不增益。
- **`hints`（原始文本扫描协议语言）对 53 个被丢文档对恢复 0 个**：适配器的协议正则只取每条结果**第一个**匹配，而所需工具名极少是第一个匹配；它对 retrieved_unused 族（本任务范围外）才有意义。
- **`procedure` 有真实代价**：结果平均 +2481 字符（`summ` 仅 +254），并在 296 个需求视图点中的 66 个造成 74 个 KB 结果块被额外驱逐、4 个原本可见的文档对变不可见——上界却不如 persist。**Phase 2 臂里不启 procedure。**
- 被排除的 2 个文档对（079 order_debit_card_5739、081 get_bank_account_transactions_9173）：工具名在需求时刻经**其他通道**（用户文本/另一命名文档）已可见，"恢复"无物可复——它们属于 execution gap，不是信息缺口。
- persist 引导行长度（需求时刻）：平均 974 字符、最大 1263 字符（上界 40 个名字排序逗号行；官方跑最长会话在需求前见过 37 个不同工具名——这正是把守卫式 12 名上限放大到 40 的原因，12 名会按字母序把所需名字挤出去，回放实测 9/22 个驱逐对因此漏救）。

## 2. 实现概述（全部 informational，无命令式提示）

v6 教训（命令式 harness 提示在本模型上 0/39 转化）→ 本模块只陈述事实（"这份文档点名了这些工具"），不说"你该做什么"：

- `summ`：摘录每篇文档时扫描其**原始全文**（含被编号行切断的后续段）中的 discoverable 工具名（离线编译的 43 个 agent 侧 golden 目标，即 docgap 的 corpus→tool 映射；懒构建、失败显式抛错不静默降级），在该文档条目末尾追加一行 `Tools named in this document: a, b`（排序去重；无名不追加）。
- `procedure`：匹配适配器既有 `_PROCEDURE_HINT_RE` 的**被切断**文档（pieces>1）不再腰斩，编号步骤整篇保留（cap 1200/1800 → 保留态 4000）；非 procedure 文档逐字节走原逻辑。
- `persist`：每条 KB 原始结果到达时把 (工具 → 文档标题) 记入 `SwayBotState.kb_tools_seen`（整局存活），并从首个 KB 结果起每轮在 behavior_guidance 追加 `Discoverable tools named in retrieved documents so far: <排序逗号行>`（有界 40、确定性、无 satisfy/cap 生命周期——它的全部意义就是扛驱逐）。
- `hints`：`_collect_protocol_hints` 改扫原始 KB 文本（开态）；关态完全走原摘要扫描。

关态逐字节保证：`_summarize_kb_search` 原函数未动一行；接线点在调用侧。三重验证：(a) 端口等价——`summarize_kb_search(off,off)` vs 官方摘要器在**全部 1101 条官方 KB 结果**上 1101/1101 逐字节一致；(b) 既有 22+2 golden 全绿零改动；(c) 关态全消息 fixture（改前树录制）逐字节相等。

## 3. 回放方法（与 docgap 同口径）

- 数据：官方跑 transcripts（`SWAYBOT_TAU3_DIR` 指主检出；脚本默认自身目录）+ 已入库的 `docgap.jsonl`（97 行分类）。
- 复用 `docgap.walk_session` / `docgap.view_at`（导入使用，不修改 docgap.py；换摘要器靠临时替换 `docgap.SUMMARIZE_KB` 绑定后还原）。point of need、strict 视图（首次尝试的决策时刻严格早于该消息）与 docgap 完全一致。
- 每个子开关**单独**评估：`summ`/`procedure` = 该文档自己的摘录条目含工具名 **且** 换装后的 60k 视图在需求时刻仍含该名（驱逐重放）；`persist` = 需求前有原始结果点名该工具 **且** 在 40 名排序界内（引导行按构造不驱逐）；`hints` = 需求前某原始结果里协议正则首个匹配即该工具名，且 6 轮注入上限未过（轮数按收据到尝试间的 assistant 事件数估计）。
- 每题视图点重放 296 个（每个 needed 工具一个），覆盖**全部 97 题**（含通过题——驱逐回归证据）。
- 确定性：`kbpreserve-replay.jsonl` 重跑逐字节一致（已验证两次）；stdout 汇总同样可重放。

## 4. 尺寸与驱逐代价（全部 1101 条官方 KB 结果）

| | 平均增量 | 中位 | 最大 | 变大的结果 | 需求点额外驱逐（KB 块） | 文档对可见性损失 |
|---|---|---|---|---|---|---|
| `summ` | +253.8 字符 | +169 | +1084 | 724/1101 | 43 块 / 43 个视图点 | 1 对（task_086 close_debit_card_4721） |
| `procedure` | +2481.4 字符 | +1184 | +12957 | 689/1101 | 74 块 / 66 个视图点 | **4 对**（049/086/088×2） |
| `persist` | 摘录 0 增量；引导行 avg 974 / max 1263 字符 | — | — | — | **0（按构造）** | **0** |

注意：连 +254 字符的 `summ` 都在 43 个视图点挤出额外驱逐（60k 窗口从尾部累积，KB 结果本是最大消息，微增即前移窗口边界）。`persist` 不动消息流，把"保信息"与"挤窗口"彻底解耦——这是它单独够到天花板的结构性原因。

## 5. 上界口径与假设（照抄 docgap，诚实声明）

- tight = 该题**全部**所需工具未建立、类属 harness_drop、且**全部**被丢文档对被该开关集恢复；tight_clean 另要求 census 原因 ⊆ {A_missing_doc, B_tool_never}。
- 假设：**DB 哈希全有全无**（一题的 golden 写动作全部正确才过）；**家族修复即整题翻**。这是上界不是预期值：名字可见 ≠ 模型会照做（retrieved_unused 37 题 101 对的执行缺口原样压在头上）。
- persist 的 tight 10：029 039 043 047 074 083 084 085 087 091；tight_clean 5（0.216）。绝对分 0.268 = (16+10)/97。

## 6. 效度威胁

- 单次跑：两次完整 v7 跑逐题翻转率 ~14%。touched 23 题全部是稳定失败题（8 个不稳定题 002/003/015/033/036/051/094/098 无一在内），机制级结论对稳定失败更可信，但绝对数仍带 ±2-3 题噪声。
- "可见"≠"读到"：上界假设模型看到名字就会 unlock/give/call——retrieved_unused 族（37 题，名字一直在视图里仍未建立）是反面证据，persist 的真实转化率可能远低于 10 题。
- hints 轮数估计：收据→尝试间的 assistant 事件数近似 generate 轮数；若线上每次工具往返多算/少算一轮，6 轮上限的判定会偏移（但 hints 本来就是 0/53，不影响主结论）。
- 回放的视图重放保真度继承 docgap 的（error 结果未复刻 augment 加长；60k/60 常量硬编码）——KB 结果 0 错误，不受影响。
- persist 的 40 名上界从官方跑观测（37 名）外推：更长的会话（更多步数预算）可能触界，届时按排序挤尾。
- `_PROCEDURE_PRESERVE_CAP=4000` 是从 corpus 分布（中位 2135 / 最大 6302）选的：保留态下仍有 >4000 字符的文档被截（回放中 procedure 20/53 已含此损失）。

## 7. 与 GUARD.md / CENSUS.md 的对账

- **GUARD.md §2 names 推断被证伪（确认 DOCGAP §4.4）**：GUARD 称"这些任务恰恰是所需 KB 文档没检索到（A 类信息缺口）"。回放（承 docgap）证实：9 个 agent 侧幻觉 unlock 题（021 026 039 048 079 080 083 084 085）的 golden 命名文档**全部**曾在原始 KB 结果中出现；其中 5 题的命名文档被 dropped_by_harness（039 048 079 080 083），persist 恢复了其中 4 个文档对（079 的工具名经用户文本通道在需求时刻本就可见，无物可复，归执行缺口），4 题（021 026 084 085）为 retrieved_unused。9 题中的 039/083/084/085 落在 persist tight 10 内。"已知名单为空"的根因是**视图里没有**（视图丢失可修），不是语料里没有；但名字可见后能否建立工具仍是执行缺口（GUARD 的 0 次 golden 命中不变）。
- **CENSUS.md §5 建议 (a) 的信息半边被本实现落地**：CENSUS 建议编译"KB 文档名→discoverable 工具的确定性映射表"并配"流程完成度检查/禁无证据宣称"（命令式半边）。本阶段只做信息半边（名字浮出），命令式半边按 v6 的 0/39 证据不做。CENSUS 的 A=64 题口径（required_documents 信息文档缺口）不在本阶段范围——工具命名文档已证全部检索到，缺的是信息文档。
- **CENSUS §3/§4 引用不变**：B 58 题、纯 B 33 题、73 稳定失败等数字本回放未触及；与 docgap 的一致性已在 DOCGAP §4.1 对账（差 4 题为定义边缘）。

## 8. Phase 2 A/B（已批准 2026-12-24；预算上限：≤60 局 × ≤100 步；驱动 `kb_ab.py`）

**问题**：`persist`（+可选 `summ`）在真实跑批里能否把 harness_drop 家族的失败题转成通过？真实转化率相对 +0.103 的上界打几折？

- **臂**：
  - A（对照）：`SWAYBOT_TAU3_KB_PRESERVE` 设为**空串**（等价于未设，官方栈逐字节不变）。
  - B（处理）：`SWAYBOT_TAU3_KB_PRESERVE=persist`（回放单独够到天花板的开关）。
  - 两臂唯一差异就是这个开关；`max_tokens` **不动**——都用 tau3 注册表默认 16384（`adapter.py` 的 `llm_args.get("max_tokens", 16384)`），与 0.165 基线同栈同参；改任何模型参数都会使对照臂与基线不可比。
  - procedure **不进**任何臂（+2481 字符/结果、4 对可见性损失、上界无增益）。`summ` 不进主对比：它的 23 对恢复被 persist 全覆盖，且自身有 43 个视图点的额外驱逐；若 B 出正信号且预算有余，可加 C 臂（`persist,summ`）测冗余价值——预注册为可选，不算主结论。
- **任务集（20 题；来源**：回放触及的 23 个失败题全部是 8 次跑批中从未通过的稳定失败题——8 个不稳定题 002/003/015/033/036/051/094/098 无一在内**）**：
  - 失败 15：persist tight 全部 10 题（029 039 043 047 074 083 084 085 087 091——主转化对象）+ loose 中恢复对最多的 5 题（081 069 086 082 049，各 2-3 对）。
  - 回归 5：稳定通过且 KB 使用最重的题（001 13 次 / 032 8 次 / 076 6 次 / 007 5 次 / 050 3 次 KB 搜索；刻意避开 017/025/037 等 v7f 翻转的"通过"题，防止把噪声读成回归）。
- **交错排序**：同一题在 A/B 两臂下背靠背跑（题内交错），臂顺序按题交替（奇数题先 A 后 B，偶数题先 B 后 A），固定顺序不随机，抵消账户级限流随时间的漂移；单题两次跑的翻转基线 ~14%，比较用同题配对差分而非两批总分。
- **预算**：20 题 × 2 臂 = 40 局主对比（每局 `SWAYBOT_MAX_STEPS=100`；最坏 40×100=4000 步）+ 20 局预留（无效局同题同臂同 seed 重跑最多 2 次，计入预算）。总上限 60 局 × 100 步。驱动 `kb_ab.py`：`--dry-run` 打印完整局计划（零调用）；`results-kbab.jsonl` append-only、按 (task, arm, attempt) 去重、可断点续跑；每局在 `run_single_task` 之前设置开关环境变量；transcript 写 `transcripts/kbab/<task>-<arm>.json`。
- **无效局约定**：`model_failures>0` 或 `judge_failures>0` 的局记 invalid（run_dev 已实现），不计分母，同 seed 重跑 ≤2 次；**处理臂自检：`kb_preserve_counts.persist == 0` 的局同样记 invalid**（`invalid_reason=persist_not_fired`），行内带 `invalid_reason` 便于区分。**编排者补充（开跑前）：仅因 `persist_not_fired` 无效的局不重跑**——开关没打火是题目的确定性属性（它的搜索本来就不会返回含工具名的文档，例如纯产品对比题），同 seed 重跑只会白烧预备预算；这类局记为"不适用"并在报告单列。同一行里若还有模型/评审失败（`model_failed,persist_not_fired`），照常重跑。
- **判读规则（预注册；n 很小，只报逐局数据，不宣称统计显著性）**：
  - 主指标：15 个失败题上的配对转化差 = B 过题数 − A 过题数（同题配对）。
  - 胜：差 ≥ +3 且 5 个回归题 **0 个翻败**（~14% 翻转率在 15 题上的噪声约 ±1.5 题，+3 超过 2σ）。
  - 模糊带 +1~+2：不合并、不关默认，把 tight 10 题的 A/B 重跑一遍后再判。
  - 差 ≤ 0：维持默认关闭，负结果照实记 BENCHES（附回放上界与真实转化的折扣）。
  - 任何超过 1 题的回退：无论主指标如何都**不上线**（informational 开关不允许引入回退）。
  - 计数器核对：B 臂 `kb_preserve_counts.persist` 应 ≈ 每题新见工具数；若为 0 说明开关没生效（配置错误，数据作废）。

## 10. A/B 结果（2026-12-24）：**负结果，开关保持默认关闭**

判读由 `kb_ab_report.py` 按上面预注册的规则计算（逐局数据 `results-kbab.jsonl`，40 局，零无效，预算用 40/60；transcripts 在 `transcripts/kbab/`，未入库）。

| 题组 | 对照臂（关） | 处理臂（`persist`） | 处理臂 `persist` 计数 |
|---|---|---|---|
| tight 10（029 039 043 047 074 083 084 085 087 091） | 0/10 | **0/10** | 19–32 / 题 |
| loose 5（081 069 086 082 049） | 0/5 | **0/5** | 12–33 / 题 |
| 回归 5（001 032 076 007 050） | 5/5 | 4/5（task_050 翻败） | 1–26 / 题 |

- **配对转化差 = 0**（转化 0，反向 0）；回退 1 题（task_050）——单题，在 ~14% 的逐题翻转噪声之内，不归因，也不改变判读。**判词：保持默认关闭。**
- **开关在机械上生效了**：15 道失败题的处理臂每题都记录到 12–33 次新见工具名，被 harness 丢掉的信息确实被补回了视图。**补回可见性不改变任何一道题的结果。**
- **与回放上界的关系**：离线回放说"这个家族完全修复"的上界是 +0.103（tight 10 题）；真实转化是 0。上界假设"信息到位即会执行"，这一假设被证伪——和 `DOCGAP.md` 里最大的一类（`retrieved_unused`，37 题：名字就在视图里、工具仍未建立）指向同一个结论：**瓶颈在执行，不在可见性**。这和 v6 的命令式提示（0/39）从两个方向夹住了同一个结论：这个模型档上，无论用命令式提示还是用信息补全去碰"工具没建立"，都不转化。
- 处理臂没有显示出系统性拖慢，但单局耗时噪声大：失败题上两臂互有快慢（043：对照 106 s、处理 56 s；074：对照 198 s、处理 261 s），回归题上也是（001：67 s 对 42 s；007：36 s 对 82 s）。不据此下结论。
- 局限：单次 A/B、n=15；15 道失败题都是 8 次跑批里的稳定失败题，逐题翻转风险低，所以"零转化"不太可能是运气；但回归题只有 5 道，对"是否有小幅回退"的检出力很弱。

**后续**：`retrieved_unused`（37 题，上界 +0.196）仍是 banking 最大的一块，但现有两种 harness 侧手段都不转化，没有可靠抓手，暂不投入；接下来按杠杆排序做产品对比/利息的确定性计算器（先离线做可行性普查）。

## 9. 复现

```bash
# 回放（零调用；transcripts 未入库，指向做官方跑的检出）
SWAYBOT_TAU3_DIR=/path/to/main-checkout/experiments/tau3-improve-20261024 \
  $PY experiments/tau3-improve-20261024/kbpreserve_replay.py
# → kbpreserve-replay.jsonl（53 行，重跑逐字节一致，已验证）

TAU2_DATA_DIR=~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master \
  $PY -m pytest -q                      # 全量 661 passed（合并时；main 基线 625 + 新增 36；既有 golden 零改动）

# 关态 fixture 重录（证明用）：改前树 + 本测试模块的 run_off_stream
git archive eb5ab38 | tar -x -C /tmp/kbpreserve-base
# sys.path = [/tmp/kbpreserve-base, <worktree>/tests] 后调 run_off_stream 写
# tests/golden/tau3-kbpreserve-off-messages.json（本次录制的 3 轮消息流 35,970 字节）
```

验证证据：全量 `677 passed, 3 warnings in 55.10s`（py312）；ruff 对触碰文件 `All checks passed!`；`scan_secrets: 0 finding(s)`；`kbpreserve-replay.jsonl` 与 stdout 汇总重跑逐字节一致；既有 22+2 tau3 golden 关态零改动。
