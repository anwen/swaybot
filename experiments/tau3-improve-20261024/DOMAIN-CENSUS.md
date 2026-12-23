# DOMAIN-CENSUS.md — airline / retail 失败题离线普查（v7 栈 + 100 步）

日期：2026-12-24。纯离线：不调用任何 LLM API、不跑任何实验。
脚本：`census_domains.py`（DB 重放 + tau2 精确动作匹配 + 分类）；逐题结果：`census-domains.jsonl`（4 个 run × 20 题 = 80 行，失败行带机械分类 + 人工复核标签）。
transcripts 未入 git，只存在于主工作树；从别处运行时设 `SWAYBOT_TAU3_DIR` 指向该实验目录。重跑脚本逐字节重新生成 `census-domains.jsonl`。

## 1. 评分机制（先钉死，两个域与 banking 不同）

- **airline**：20 题 reward_basis 全为 `[DB, COMMUNICATE]`，且全部任务 `communicate_info=[]` → COMMUNICATE 恒 1.0。**airline 得分 = 最终 DB 哈希精确相等（纯终态）**。任务定义里有 nl_assertions 但不在 basis 里，从不计分。
- **retail**：20 题 reward_basis 全为 `[DB, NL_ASSERTION]`，两者相乘。NL 断言由 tau2 默认评审模型（gpt-4.1）打分，但 harness 把所有非目标模型重映射到网关模型（glm-5.3-flash，见 `benchmarks/tau3bench/__init__.py`）；**评审输出 JSON 解析失败时 `_safe_eval_nl` 兜底为 met=False + `justification="judge parse error"` → 该题 reward=0，与 agent 实际行为无关**。
- EnvEvaluator 语义：把轨迹中的 mutating 工具调用重放进新环境，与"初始态+golden 动作"的 gold 环境比 DB 哈希（agent+user 两库）。动作匹配 `compare_with_tool_call` 用**纯 Python `==`**（嵌套 dict 无视键序；golden 键在调用中缺失不算错，调用多带键即判死）。
- **退化 DB 检查**：18/80 题的 golden 动作本身不改变 DB（纯读+转接类，如 airline 0/1/2/10/13/26、retail 10/12/105）。这类题的 DB 检查只能罚"多余写"，什么都不做的 agent 反而拿 DB 满分；retail 105 更进一步——**golden 交换动作在环境里直接报错**（礼物卡 $17 < 差价 $21.10），gold 库恒等于初始库。

## 2. 机械提取与正确性验证

- **DB 重放一致率 77/77**：对环境评估过的全部 77 题脚本重放的 db_match 与环境 `db_check` 完全一致（3 题样本期截断题环境未评估）。
- **动作匹配一致率 198/198**：按上述 tau2 语义独立重算全部动作检查，与环境 `action_match` 完全一致（census.norm 的 str 比较对嵌套 dict 键序敏感，故本脚本实现了忠实版 `tau2_env_match`，banking 域的 842/842 结论不受影响——banking 参数是扁平的）。
- **结束方式**：v100 两个域 40 题**全部以用户 `###STOP###` 正常收尾，0 例 100 步截断**（airline 最长 43 个 agent 轮）。截断只出现在旧 50 步样本跑（见 §5）。
- 工具调用级报错极少：15 个 v100 失败题合计 0 次工具报错——失败全是"安静地做错/没做"，与 banking 的"多数失败无声"结论一致。

## 3. v100 逐题归因（15 个失败）

| run/题 | 失败组件 | 机械信号 | 根因（人工复核，证据见 jsonl manual 字段） |
|---|---|---|---|
| airline 12 | DB | 多余写+wrong_value | **策略违规**：正确拒绝"只升一人舱位"后，主动提供并执行了任务明确要考的变通——为 Noah 新订 business 单程（HATHAT），烧掉 certificate_6730850 和 2 个 business 座位；golden 只要求 YAX4DR 免费加 2 件行李（该步 agent 做对了） |
| airline 14 | DB | 两个 golden 写从未尝试 | **漏做必要步骤**：把 basic-economy→business 当成"改签"框架（单支付方式、不收 certificate），用户嫌 $2,046 高就放弃；golden 路径是 **cancel K1NW8N + 重新 book**（订新可收 certificate），agent 一次都没试 |
| airline 18 | DB | 全部 5 个降级精确匹配+1 多余写 | **策略违规（多余写）**：5 降级全对，多做了 JG7FMM 的行李改写（收 $50 超额费，用户口头同意）；golden DB 行李未动 |
| airline 21 | DB | wrong_entity ×2 | **多因**：(a) 返程选错——选了最早到达的 HAT084+HAT266（全程 12h），golden 要"最快含中转"= HAT290+HAT175（全程 6h）；**样本跑犯了一模一样的错（稳定模型缺陷）**。(b) 支付卡——用户指名 $6 余额卡，golden 用另一张卡收 $59（按正确航班算 $6 卡根本不够付），用户模拟器指令与 golden 冲突 |
| retail 12 | DB | transfer 未做+多余写 | **策略违规**：先断言"人工客服也改不了"（无据），再自行把退货退到原 Visa 卡；golden = 查询+转接人工（PayPal 诉求是转接触发点），**不允许**退货写动作 |
| retail 100 | DB | wrong_value | **选错变体**：换货新 item_id 选了 graphic 款（$193.79）而非 custom 款（$217.06），差价 45.65 vs 68.92；样本跑同样错（稳定） |
| retail 103 | DB 绿 | nl_judge_artifact | **评审工件+路径分岔**：4 个 golden 动作全对（DB 绿）；断言要的跟踪号 286422338955 属于 #W1154986（已取消订单，不在本题 golden 里），而用户模拟器只问了 #W6239298，agent 把它的跟踪号（682308736931）正确告知 → 断言在此路径下不可达，评审正常也大概率仍败 |
| retail 104 | DB 绿 | nl_judge_artifact | **纯评审工件**：5 个 golden 全对且 agent 原话告知了 286422338955（msg48）→ 评审正常即过（**干净翻转题**） |
| retail 105 | DB 绿(退化) | nl_judge_artifact+坏题 | **坏题**：golden 交换动作环境报错（礼物卡差价不足），gold 库恒=初始库；agent 正确算出差 $4.10 并拒办、给替代方案。按题面构造无解（DB 要求不动，NL 断言要求换） |
| retail 106 | DB 绿 | nl_judge_artifact | **纯评审工件**：唯一 golden 交换精确完成；评审正常即过（**干净翻转题**，样本跑同样被评审错误杀） |
| retail 107 | DB | wrong_value（no-op 交换） | **选错实体**：把 #W1304208 的 item "换"成了它自己（new==old，差价 0.00），golden 要 8106223139（-$4.77）；另一单交换正确 |
| retail 108 | DB | 退货从未发生 | **用户模拟器早停**：agent 已核单、报出精确退款额 $346.93/PayPal（该 NL 断言被判 met），用户把"批准+###STOP###"放进同一条消息 → 会话在 agent 执行前终止。样本跑同败（路径不同） |
| retail 110 | DB | 两个地址写未做 | **多因**：item 修改对了；用户坚称系统里已有新地址拒不移口，agent 查明可推导的目标地址（760 Elm = golden）却**从未主动提议**，死锁。样本跑用户说了地址 → 过 |
| retail 111 | DB 绿 | nl_judge_artifact | **纯评审工件**：3 个 golden 全对、总结消息逐项确认；样本跑评审正常时该题通过（**干净翻转题**） |
| retail 113 | DB 绿 | nl_judge_artifact | **纯评审工件**：两个待付款单全部取消、退款正确；评审正常即过（**干净翻转题**） |

主标签分布（15 题）：judge_artifact 5（其中 4 干净翻转）、policy_violation 3、wrong_entity 2、多因 2、missing_step 1、user_simulator 1、broken_task 1。截断 0、仅差细节 0。**agent 可归因失败仅 9 题**（airline 4 + retail 100/107/110/12）；其余 6 题败在评审工件(4+2 关联)/坏题(1)/用户早停(1)。

## 4. 稳定性（sample vs v100；台账核实）

- **airline：台账"失败集部分轮换 23/24↔12/14"核实为真，但机制要修正**。sample（2026-10-25，**50 步旧栈**）失败 {18,21,23,24}，其中 **18/23/24 是 `Termination reason: max_steps` 的 50 步截断**（REPORT.md v5 节早已记录"工具循环"）——23/24 在 100 步下转过不是噪声而是步数上限解除；12/14 则是 100 步下的新真实失败。**真正两次都败的只有 18、21**。
- **airline 21 是跨 run 逐字节级的稳定失败**：两次运行选了同一个错误航班对（HAT084+HAT266）+ 同样的支付卡偏差——"最快含中转"推理是可复现的模型缺陷，不是噪声。
- **retail：8/11 稳定失败**（100,103,104,105,106,107,108,113 两次都败）；v100 独有 {12,110,111}（111=评审工件——样本期评审正常时通过；110=地址死锁的用户路径分岔；12=转接/写纪律波动）；sample 独有 {10}（与 12 同族的"既转接又自行退款"）。retail 逐题翻转率 4/20（20%），高于 banking 全量对照的 ~14%。
- 样本期 transcript 的 reward_info 里截断题只有 `{"reward":0, "info":{termination}}`（无 db_check），跨 run 对比时 db 列要区分。

## 5. retail"高编号题更难/多步"假设检验：**按原表述证伪，修正后部分成立**

- **规模上不成立**：100-113 段平均 golden 动作数 **2.6**，反而比 0-13 段（5.2）更小；1-2 动作题通过率 0/6，3 动作题 10/12（两次跑合计）——"题越大越难"在这个域不成立。
- **失败构成上**：100+ 段 v100 的 10 个失败里 **7 个与 agent 执行无关**（4 评审工件 + 1 坏题 105 + 1 用户早停 108 + 1 不可达断言 103）。
- **修正后的真差异**：100+ 段集中在两类新题型——(a) **交付单退换（RX 家族）**：要求从大选项矩阵里精确选出用户指名变体（100 graphic/custom、107 no-op 交换都在这里翻车），0-13 段唯一失败 12 与此无关；(b) **NL 断言计分 + 转接/沟通型任务**，对用户模拟器路径分岔高度敏感（103 的断言绑死特定订单号）。0-13 段的 5-6 动作"老式多写任务" agent 反而稳（除 12 外全过、两跑一致）。
- 若评审可靠：v100 retail 9/20 → **13/20（0.650）**，100+ 段 4/14 → 8/14；两段差距从 29pp 收窄到 ~26pp，剩余差距主要由 RX 精确选型贡献。

## 6. telecom 检查

`transcripts/rsi-g1`（16 局）与 `rsi-smoke`（1 局）**全部 reward=1.0，无失败样本可归因**（results-rsi.jsonl、results-rsi-smoke.jsonl 与 transcript 逐局核对一致）。

## 7. Top 2 机制级修复候选（不实现，上界=该机制完全修复后的最大翻转）

1. **NL 评审可靠性（harness 侧，确定性）**：`_safe_eval_nl` 兜底把解析失败记 0 分是 retail 分数的第一杀手。修法：评审调用给足 max_tokens + 显式关 thinking（见 docs/API-EXAMPLES.md 的 thinking 陷阱）+ 失败重试一次/JSON 修复，仍失败才记 0；或评审换回能稳定出 JSON 的模型档。
   上界：v100 口径 **retail +4 题（104/106/111/113）→ 0.450→0.650**；retail-sample 同样受益（106/113 翻转 → 0.550→0.650）。样本外收益：banking 唯一 NL 计分题与未来带 nl_assertions 的域不再被随机杀。零风险：不影响任何 DB/ACTION 判分。
2. **写动作最小化 + 转接纪律 + 变体/实体护栏（半确定性，harness/guidance）**：(a) 拦截 no-op 交换/修改（new_item_ids==item_ids，retail 107）；(b) 写类调用前校验实体 id 出自本会话检索结果（21 的错航班对可拦）；(c) 明确 guidance：用户诉求超出 agent 能力（非政策支付方式等）→ 转接、不做即兴写（retail 12 + 样本 10 族）；未经请求不新增收费写（airline 18 的 $50 行李费）；basic-economy 舱改 = cancel+book 框架（airline 14）。
   上界：确定 **+1**（107）；合理可及 **+3**（retail 12、airline 18、airline 14；airline 12 属于"不得提供规避性替代方案"的策略指导，能否泛化存疑）→ airline 0.800→0.850-0.900（21 的支付卡分岔不可修，硬上限 0.900）、retail（叠加修复 1）→ 0.70-0.75。逐题修复彼此独立，无叠加放大。
   不修之题：105（上游任务数据失效，应报 tau2 数据维护者）、103（断言绑定错误订单，路径性不可达）、108（用户模拟器"批准+停止"同消息，orchestrator 语义问题，收益/风险比低）、100（纯模型选型精度，护栏拦不住"合法但错误"的变体）。

## 8. 效度威胁

- 单次正式跑：逐题结论受用户模拟器路径分岔影响（§4：retail 逐题翻转率 20%）；"干净翻转"4 题均有人工证据（agent 原话/DB 绿）支撑，但"评审正常必过"未经真实重跑验证。
- 两个域的用户模拟器与 agent 同模型（glm-5.3-flash），路径分岔和指令质量（如 airline 21 的支付卡指令冲突）与官方设置（GPT-5.2-low 用户）不可比。
- 退化 DB 检查 18 题：通过可能"虚高"（没动手也拿 DB 分），失败中 retail 12 的 DB 失败仅罚多余写——该题即便转接了也可能因"已做的退货写"失败，方向不变。
- 人工复核 15/15 覆盖 v100 全部失败 + 5 个关键样本题，但根因标签（policy_violation 与 user_simulator 的边界、airline 12 的"策略违规"认定依赖任务 purpose 文本）含判断成分；机械层（重放/匹配/分类信号）100% 可复现。
- 样本跑（50 步旧栈）与 v100（100 步 v7）非同配置，稳定性结论对 airline 18/23/24 不严格成立；airline 21 的双跑一致不受此影响（两跑都正常收尾）。

## 9. 编排者核实（2026-12-24）

- **评审故障的实际范围比 §3 的大**。按 `reward_info.nl_assertions[].justification == "judge parse error"` 逐题数：v100-retail 带断言的 10 题里 **7 题**中招（103、104、105、106、**110**、111、113——§3 的表里 110 记为"多因"，它的 3 条断言同样全是解析失败，但该题 DB 也是 0，所以不翻转）；retail-sample 是 **6 题**（103、105、106、107、108、113）。`census-domains.jsonl` 对这 13 题都带机械标记 `causes.nl_judge_artifact = 1`。
- 两次跑批的评审失败率是 7/10 和 6/10。**台账里的 retail 0.450 与 0.550 主要反映评审故障率**，在评审修好并重评之前不能当作 agent 的能力度量；两轮之间的"-2 题"也不是运行间方差。
- 同一处兜底还会反向出错：评审调用失败或内容为空时，harness 返回 `{"results": []}`，而 tau2 的 `all(results)` 对空列表判"全部满足"。这两轮没有题触发（已核实：带断言却 0 条检查的题为 0），但它是一条潜在的白送分路径。
- 评审为什么解析失败（回复形状不对、空输出、还是调用报错）**未知**：当时的原始评审输出没有任何落盘（tau2 的 LLM 日志目录是可选项，没开）。诊断、修复与对这两批轨迹的离线重评见 `experiments/tau3-judge-20261224/`。
- §7 修复 1 的"上界 retail +4 → 0.650"仍是推断：它假设评审正常时 104/106/111/113 会被判满足，这一点要等重评结果。
