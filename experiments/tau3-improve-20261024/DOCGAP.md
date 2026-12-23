# DOCGAP.md — 文档缺口归因：所需 KB 文档为什么没有被用上（第 3 阶段离线分析）

日期：2026-12-24。纯离线：**零模型调用、零预算、对 transcripts/results 只读**。
脚本：`docgap.py`；逐题结果：`docgap.jsonl`（97 行 = 全部任务；重跑逐字节再生，已验证）。
上游：CENSUS.md（81 败普查，A=缺文档 64 题 / B=工具未建立 58 题）与 GUARD.md（names 回放 9 题幻觉后推断"命名文档没被检索到"）。本阶段回答的正是这个推断的真伪。

## 1. 结论先行（与假设相反）

普查与守卫回放给出的三个候选机制——(1) 需要时没搜、(2) 搜了但被 k/线上一刀切掉、(3) 检索到了没使用——在官方 97 题跑上的实测分布是：

| 机制 | 失败题数（非建立工具对 116 个） | 判定 |
|---|---|---|
| never_searched（需要前 0 次搜索） | **0** | 不存在 |
| query_miss（搜了但 doc 进不了任何查询的 top-200） | **0** | 不存在 |
| cut_by_k（top-200 内但 > 固定 top-10） | 15 题（62 个文档对，rank 11-89，中位 22） | 次要 |
| dropped_by_harness（原始结果里有、但 agent 工作视图里没有） | 23 题（53 个文档对：摘录截断 31 + 上下文驱逐 22） | 重要 |
| retrieved_unused（命名文档就在眼前、工具仍未建立） | **37 题（101 个文档对）** | **主导** |

**"命名文档没被检索到"这个前提被证伪**：78 个含 agent 侧 discoverable golden 目标的任务里，63 题的所需文档全部在原始 KB 结果中检索到过；15 题有缺口，而缺口的机理全部是 cut_by_k 或 harness 截断/驱逐，没有一个是"没搜"或"查询打不中"。GUARD.md §2 names 一节"这些任务恰恰是所需 KB 文档没检索到"的推断需要更正：9 个幻觉 unlock 题的 golden 命名文档**全部**曾在原始结果里出现（只是不在决策时刻的视图里，或工具名被摘录截断）。

同一口径下，通过率对比也很直白：所需文档全部检索到的 63 题只过了 6 题（0.095）；有缺口的 15 题 0 过；无 agent 侧 discoverable 目标的 19 题过 10（0.526）。**文档到手 ≠ 会用**——瓶颈在"检索之后"，不在"检索"。

## 2. 数据与方法

- 官方单次跑：`transcripts/full-lane1/`（49）+ `full-lane2/`（48）= 97 题，16 过 / 81 败，0 无效局；逐题 reward 与 `results-full-lane{1,2}.jsonl` 逐条核对一致（0 差异）。transcripts 未入 git，从 worktree 跑时用 `SWAYBOT_TAU3_DIR` 指向主检出实验目录。
- 分析对象：**每个 golden agent 侧动作所指向的 discoverable 工具**（unlock/call 的 `agent_tool_name`、give 的 `discoverable_tool_name`；requestor=user 的 golden 用户调用不计入）。78 题 296 个 (题,工具) 对，会话内已成功建立（unlock/give/call 任一 ok）180 个；失败题中"至少 1 个所需工具未建立"的 54 题、全部建立的 18 题（失败在参数/多余写/截断，归 census C/D/E）、无 discoverable 目标的 9 题。
- 文档→工具映射：离线扫描 tau2 快照的 banking KB 全语料（698 篇），对全部 43 个 golden 目标工具做子串匹配。**每个工具都有命名文档（1-4 篇，中位 1）**，且没有任何工具只出现在标题里——映射表可以低成本离线编译。
- BM25 重放：用与生产完全相同的代码路径建索引（`get_knowledge_base()` + `get_or_create_docs()` + `BM25Okapi`，语料顺序 = `documents.values()` = glob 序），查询按 `query.lower().split()` 分词、稳定降序排序。**保真度检验：1101 条 KB_search（全部只有 query 参数、0 条报错）的重放 top-10 与 transcript 原始结果的文档序列 1101/1101 完全一致**。
- "agent 实际看到的"两级重放（直接调用生产适配器的静态函数，不重写实现）：
  1. 摘录：`_summarize_kb_search`（adapter.py，纯函数）作用于每条原始结果；
  2. 视图：按会话序重建 `state.messages` 后逐时刻调用 `_trim_messages_for_context`（60k 字符 / 60 条上限）。判定"需要时可见"用**严格早于**第一次尝试那一刻的视图，尝试自身的参数不能自证"见过"。
- point of need：工具第一次被 agent 侧调用的消息位；从未尝试则取会话末尾。
- 分类漏斗（每个文档取它**到达的最远阶段**；工具取各命名文档的最好阶段）：
  `established → retrieved_unused → dropped_by_harness(context_evicted|summarization_cut) → cut_by_k → query_miss → never_searched → no_naming_doc`。

## 3. 在 tau2/适配器源码里核实过的事实（file:line，py312 site-packages）

1. 官方跑用的是 `bm25` 检索变体：`run_dev.py:179-180`（`--retrieval` 默认 `"bm25"`）→ `tau2/runner/build.py:344-350`（`retrieval_config` → `retrieval_variant`）。
2. 该变体的 `KB_search(query)` **没有 k 参数**：`tau2/domains/banking_knowledge/retrieval_mixins.py:63-74`（transcripts 佐证：1101 次调用的参数键全部只有 `query`）。top_k 固定 10：`retrieval.py:304`（`PipelineSpec.top_k: int = 10`）与 `:562-568`（bm25 变体注册项）。适配器的 k-clamp（`benchmarks/tau3bench/adapter.py:549-565`）在该 schema 下不注入 k。**即 k 不是 agent 选的，是变体写死的 10。**
3. 语料与打分：文档 = `doc.content`，按 `text.lower().split()` 分词（`tau2/knowledge/document_preprocessors/bm25_indexer.py:39-43`），语料顺序 = `knowledge_base.documents.values()`（`tau2/domains/banking_knowledge/retrieval.py:145-156`；`data_model.py:46-50` glob 装载）；查询 `query.lower().split()`，`BM25Okapi.get_scores` 后稳定降序、截 `min(top_k, N)`（`tau2/knowledge/retrievers/bm25_retriever.py:39-47`）。
4. 摘录器：`adapter.py:730-796`。条目按 `\n(?=\d+\.\s)` 切分（:754），每条只保留 title + `Content:` 捕获，**捕获在正文里第一个行首 `N. ` 处截断**（:782-785），随后每文档 cap 1200 字符 / 程序类 1800（:764-775）。`ID: doc_...` 行不在保留区。实测（task_043 的真实结果，22,244 字符 → 摘录 11,268）：三个工具名（位于正文第 879/1550/2311 字符）**全部**不在摘录里——凡是正文含行首编号列表的文档，编号行之后的正文对 agent 不可见，工具名因此丢失。
5. 上下文预算：`_MAX_CONTEXT_CHARS=60_000`、`_MAX_CONTEXT_MESSAGES=60`（`adapter.py:105-106`），裁剪函数 `_trim_messages_for_context`（:798-866）保留头锚点 + 末尾窗口。97 题里 40 题 >60 条消息，多数长会话都在裁剪区运行——早期 KB 结果会被整体驱逐。
6. 既有"协议提示"机制（`_collect_protocol_hints`，`adapter.py:640-665`，持久注入直到对应 give/unlock 出现）**只扫描摘录后的文本**（`last_kb_content` = 已摘要内容，:959-967），因此被 4 的截断与 5 的驱逐连坐。

## 4. 数字

### 4.1 漏斗分布（81 失败题、116 个未建立 (题,工具) 对）

| 工具级类 | 失败题数 | 其中纯 B（33） | 文档对数 |
|---|---|---|---|
| retrieved_unused | 37 | 24 | 101 |
| dropped_by_harness | 23 | 12 | 53（context_evicted 22 / summarization_cut 31） |
| cut_by_k | 15 | 8 | 62 |
| never_searched / query_miss | 0 | 0 | 0 |

- retrieved_unused 的 57 个有通道判定的文档对里 55 个只经 KB 结果可见（2 个另有用户文本通道）——工具名确实主要来自文档摘录。
- cut_by_k 的 best rank：min 11 / 中位 22 / max 89；**62 个里 27 个 ≤20（k=20 即可捞到）、50 个 ≤50**。
- context_evicted 全部发生在 66-102 条消息的长会话（14 题）。
- 54 个被 docgap 触及的失败题 vs census B 的 58 题：差 4 题（006 023 031 041），其 golden agent 侧工具全部已建立（B 证据来自用户侧 golden 调用未发生或参数形态），属于定义边缘而非矛盾。

### 4.2 通过率切分（见 §1 表后文字）

### 4.3 与 census-A 的对账

census A_missing_doc 共 64 题，但那是 `required_documents`（作者标注的"相关信息"全集，平均每题多篇）。docgap 口径（工具命名文档）只有 15 题存在缺口且这 15 题全部在 census-A 内；**其余 49 个 census-A 题的工具命名文档其实都检索到了**——缺的是信息文档，不是工具文档。A 作为"信息缺口"信号仍然成立，但把它当成"工具没被建立的检索侧原因"不成立。

### 4.4 GUARD.md names 推断更正

9 个 agent 侧幻觉 unlock 题（021 026 039 048 079 080 083 084 085）的 golden 命名文档**全部**曾在原始 KB 结果中出现：4 题直到决策时刻仍可见（retrieved_unused），5 题被驱逐/截断（dropped_by_harness）。幻觉不是"没检索到"造成的——"已知工具名单"为空的根因是视图里没有，不是语料里没有。

## 5. 修复候选（按上界排序；本任务不实现）

上界口径：`tight` = 该题全部所需工具未建立且类属同一家族（该家族完全修复才有机会翻题）；`tight_clean` = tight 且 census 无 C/D/E/F 因（文档缺口是唯一可见障碍）。绝对分 = (16 + tight)/97。**假设：家族修复后整题过（DB 哈希全有全无）**——这是上界不是预期值。

| # | 家族 | loose | tight | tight_clean | 绝对分上界 | clean |
|---|---|---|---|---|---|---|
| 1 | execution_after_retrieval | 37 | 19 | 12 | **0.361 (+0.196)** | 0.289 |
| 2 | harness_drop（摘录截断 + 上下文驱逐） | 23 | 10 | 5 | 0.268 (+0.103) | 0.216 |
| 3 | retrieval_k（k=10 写死） | 15 | 6 | 1 | 0.227 (+0.062) | 0.175 |
| — | 搜索触发 / 查询改写 | 0 | 0 | 0 | 0.165 (+0.000) | — |
| — | **#1∪#2 合并（"检索后浮出"一族）** | 48 | **39** | **21** | **0.567 (+0.402)** | **0.381** |
| — | 全部文档缺口族并集（=#1∪#2∪#3） | 54 | 54 | — | 0.722（文档修复的理论天花板） | — |

1. **检索后工具名浮出（最大杠杆，+0.402 上界 / clean +0.216）**：在适配器收到 KB 原始结果时（摘要**之前**），用离线编译的 文档/语料→discoverable 工具名 规则（模式 `*_\d{3,4}` + 已知 43 个 golden 目标即覆盖本基准）扫描**原始文本**，把命中的工具名变成持久 directive（复用现成的 `protocol_hints` 注入通道，`adapter.py:640-665` 与 `SwayBotState.protocol_hints`）。同时治三种病：summarization_cut（原始文本绕开摘录截断）、context_evicted（hint 持久重注入，不随消息驱逐）、retrieved_unused（把"看过"升级成"被点名"）。改动点单一、任务无关、零模型调用增量。
2. **别把程序文档拦腰砍断（+0.103）**：`_summarize_kb_search` 的 Content 捕获在正文首个行首编号行截断（adapter.py:782-785），对含编号步骤的程序文档是灾难（043 实证：3 个工具名全丢）。最小修法：程序类文档（已有 `_PROCEDURE_HINT_RE`）豁免编号截断或大幅提高 cap；注意与 60k 预算的互动（更大结果 → 更早驱逐，需与 #1 的持久 hint 配套）。
3. **k 提升到 20（+0.062，现实中打折）**：62 个 cut_by_k 文档 27 个 rank ≤20。但 k 变体把 k 写死在 schema 里（KB_search 无 k 参数），需要变体级改动；且结果变大加剧驱逐，依赖 #1。
4. **明确不值得做**：查询改写 / 搜索触发提示 / 语义检索升级——query_miss 与 never_searched 均为 0，这个方向在 bm25 变体上没有可回收的失败。

## 6. 效度威胁

- **单次跑**：两次完整 v7 跑逐题翻转率 ~14%（CENSUS §4），54 个触及题里有 8 个属"别次跑通过"的不稳定题（033 051 058 090 等——完整名单见 census 的 unstable 集）；机制级结论对稳定失败题（73 题）更可信。
- **"可见"≠"读到"**：retrieved_unused 只证明工具名在决策时刻的视图里，不能证明模型注意到了；2 个文档对的名字另有用户文本通道。
- **视图重放保真度**：`_trim_messages_for_context` 与 `_summarize_kb_search` 是原函数重放（确定性），但 transcript 里 error 结果的重放没有复刻 `augment_tool_error` 的加长（只影响长度估计，KB 结果 0 错误不受影响）；60k/60 条常量若线上另有变化会偏移。
- **point of need 的定义性**：从未尝试的工具取会话末尾为需要时刻；"早结束的会话"（STOP/TRANSFER 后仍在收尾消息）可能高估可见窗口。
- **established 是宽口径**（unlock/give/call 任一 ok），census B 按 golden 精确匹配计——两套口径差 4 题（§4.1 末）。
- **上界假设强**：DB 哈希全有全无 + "家族修复即整题过"；tight_clean 已剔除 census 可见的其他障碍，但不可见的（如推荐语义错误，006 型）仍可能压住一部分。
- required_documents 缺口（census-A 的信息文档部分）不在本分析范围；15 个工具文档有缺口的题之外，信息文档缺失对 63 个"全检索到"题的影响未量化。
- BM25 语料顺序沿用 glob 序，跨进程稳定性由 1101/1101 保真度检验背书（同机同目录）。

## 7. 复现

```bash
# transcripts 未入库；从 worktree 跑时指向做正式跑的那个检出（CENSUS.md §1 同款约定）：
SWAYBOT_TAU3_DIR=/path/to/main-checkout/experiments/tau3-improve-20261024 \
  $PY experiments/tau3-improve-20261024/docgap.py        # 重建 docgap.jsonl + 汇总（已验证逐字节一致）
  $PY experiments/tau3-improve-20261024/docgap.py --task task_018   # 单题全量证据
TAU2_DATA_DIR=~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master \
  $PY -m pytest -q                                        # 全量测试须保持 605 passed
```
