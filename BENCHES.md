# BENCHES · 基准分数台账

> 每次基准评测记一行：有数字、有归因。方法论参照 zcode-cli 的 PARITY.md——漂移必须可追溯，
> 被证伪的假设照实记录。历史行由存档结果与 DEV_SESSION_ARCHIVE.md 回填，当时未留档的以 ? 标注。
> 注意：2026-10-16 的历史重写（清除泄露密钥）更改了全部 commit hash，早期行以日期+提交说明定位。

## tau3-bench（τ³，reward = 任务通过率）

| 日期 | 域 | 分数 | 配置 / 归因 | 证据 |
|---|---|---|---|---|
| 2026-08-11 | mock | 0.80 (n=10) | 首轮并行评测（7-27 提交基线） | `tau3_results/parallel_evaluation.json` |
| 2026-08-11 | airline | 0.55 (n=20) | 同上 | 同上 |
| 2026-08-11 | telecom | 0.90 (n=20) | 同上 | 同上 |
| 2026-08-12 | airline | 0.4167 (n=20)【更正 2026-12-24：逐题重算为 **5/20 = 0.250**】 | 全量首轮（retail/banking 首次出分）。更正：0.4167 是证据文件里的 `avg_reward` 字段（= 5/12），分母不是 20；以逐题重算为准 | `tau3_results/parallel_evaluation_all.json` |
| 2026-08-12 | retail | 0.50 (n=20)【更正 2026-12-24：逐题重算为 **6/20 = 0.300**】 | 同上。更正：0.50 是 `avg_reward` 字段（= 6/12），分母不是 20 | 同上 |
| 2026-08-12 | telecom | 0.9167 (n=20)【更正 2026-12-24：逐题重算为 **11/20 = 0.550**】 | 同上。更正：0.9167 是 `avg_reward` 字段（= 11/12），分母不是 20 | 同上 |
| 2026-08-12 | banking_knowledge | 0.5714 (n=20)【更正 2026-12-24：逐题重算为 **4/20 = 0.200**】 | 同上。更正：0.5714 是 `avg_reward` 字段（= 4/7），分母不是 20 | 同上 |
| 2026-08-12 | banking_knowledge | 0.30 (n=20) | 晚间复跑回落（0.57→0.30），触发 #3 prose 兜底改造排查 | `tau3_results/parallel_evaluation_mock_airline_retail_telecom_banking_knowledge.json` |
| ~2026-08-14 | banking_knowledge | 0.35→0.05 | **round-5 → #3 回归**：`_fallback` 改全量 prose 后 agent 不检索就交卷（详见 TODO_DSH #1） | `tau3_results/logs/`（round 系列日志） |
| 2026-08-15~18 | banking / airline / telecom | 定向回归 | prompt 防过早交卷、RepeatCallGuard、非收敛 guard、calculate 引导、prose 工具标签恢复、KB 综合修复逐项验证（commit 说明见 git log 8-15~8-18） | `tau3_results/logs/reg2_*.log`、`tau3_results/logs/reg5_*.log`、`tau3_results/logs/v*_*.log` |
| 2026-10-22 | banking_knowledge | task_001 **1.0**（两次复跑一致） | 冒烟回归：新网关（open.bigmodel.cn，glm-5.3-flash，8 月分数为旧网关 glm-5.1-fp8，**不可直接对比**）；验证拒绝引导文案、env_info、RecordingModel rollout（每回合一行、无凭据落盘）均无副作用。task_001 即历史上"反问后零检索交卷"的典型案例，现已通过 | `tau3_results/rollout/model-io-*.jsonl` |
| 2026-10-22 | retail | task 5 **0.0**（修复后正常跑完） | 首跑报 `get_environment() got unexpected keyword 'retrieval_variant'`——tau2 2026-10 签名变化（retrieval_config 仅 banking_knowledge 构造器接受）。已在 tau3bench CLI 按域签名探测转发，修复后跑通；0.0 为新模型单点数据，全量见下一行 | `tau3_results/rollout/` |
| 2026-10-23/24 | banking_knowledge 知识迁移 A/B（bm25；learn task_001-005 → test 006/007/008/010/012） | baseline **0.000** → learning 0.000 → **transfer 0.200**（task_006 翻转） | 架构链路（失败→规则提取→MemoryStore→注入→未见题得分）首次完整走通；n=5 统计薄弱（一题翻转）；学习回路的提取规则还诊断出宿主 harness 的 k-clamp bug（e725998 修复）——架构诊断了自身宿主 | `experiments/tau3-knowledge-20261023/REPORT.md` |
| 2026-10-24 | banking_knowledge（bm25） | dev-20 = **0.100**（旧适配器，修复前） | 失败归因：18/20 题命中 bigmodel error 1214（上下文裁剪产生孤儿 tool 消息/连续 assistant），9 题陷入重验证死循环；隐藏工具协议（78/97 题所需）指导为零 | `experiments/tau3-improve-20261024/results-base.jsonl`（transcripts 未入库） |
| 2026-10-24 | banking_knowledge（bm25，941755f+4f70880） | 同 20 题 **0.150**；干净段 001-027（24 题）**0.125** | 结构修复（裁剪预算 8k→60k、边界安全、程序文档整篇保留）+ 协议/验证指导：1214 清零、验证恰好一次、010 首过。全量 97 题在 task_028 处 **API 余额耗尽**中断（028-101 以 RateLimitError 记 0，非 agent 失败），待充值补跑 | `experiments/tau3-improve-20261024/results-full-lane1-v2.jsonl`、`results-full-lane2-v2.jsonl`（transcripts 未入库） |
| 2026-10-25 | banking_knowledge 97/97 全量（ee5d869，套餐端点 coding/paas/v4） | **0.062**（6 过：001/006/010/034/035/046） | v4 协议编译器（KB 协议语言→点名调用指令）：**程序题零的突破**（035 完整 unlock+call 内部工具链；034 转接型；046）；用户模拟器开始主动尝试用户侧工具（30 次"not given"错误）→ v5（11bcf9c）针对该缺口：指令持续注入至真正调用 + 错误即时触发 | `experiments/tau3-improve-20261024/results-full-lane1-v4.jsonl`、`results-full-lane2-v4.jsonl`（transcripts 未入库） |
| 2026-10-25 | banking_knowledge 97/97 全量（11bcf9c = v5） | **0.083**（8 过：+002/032，v4 全保） | 持续指令+错误触发生效：give 链路首次走通（018：give→用户提交争议）；剩余瓶颈=检索质量+多卡对账（模型边界）。轨迹：base 0.100(dev-20)→v2 0.150(dev-20)→v4 0.062(全量)→v5 0.083(全量) | `experiments/tau3-improve-20261024/results-full-lane1-v5.jsonl`、`results-full-lane2-v5.jsonl`，REPORT.md（transcripts 未入库） |
| 2026-10-25 | airline 抽样 n=20（11bcf9c，套餐端点） | **0.800**（16/20） | 同一修复栈跨域泛化：1214 裁剪修复对长对话事务域收益最大（前 10 题全过）；失败 4 题（18/21/23/24）待归因 | `experiments/tau3-improve-20261024/results-airline-sample.jsonl` |
| 2026-10-25 | retail 抽样 n=20（11bcf9c，套餐端点） | **0.550**（11/20）。【更正 2026-12-24（评审工件）：这个分数在评审修复并重评之前不能当作 retail 的能力度量——20 题里 10 题定义了 NL 断言，其中 6 题（103、105、106、107、108、113）的评审明细全是 `judge parse error`，即评审模型的输出解析失败被 harness 兜底记成"不满足"，与 agent 行为无关。评审修复后对同一批轨迹离线重评：**14/20 = 0.700**（两次重评一致，翻转 103/106/113；这是测量更正，不是新跑，见下方 2026-12-24 的重评行）】 | 首题段（1-97 内）9/11 过；失败集中在 100+ 段（100-113，8/9 败）。【更正 2026-12-24：原归因"高分号任务疑似更难/多步"按原表述被证伪——100-113 段平均 golden 动作数 2.6，反而少于 0-13 段的 5.2；该段 8 个失败里 6 个与 agent 执行无关（评审工件 4、坏题 105、用户模拟器早停 108）。逐题归因见 `experiments/tau3-improve-20261024/DOMAIN-CENSUS.md`】 | `experiments/tau3-improve-20261024/results-retail-sample.jsonl`、`experiments/tau3-improve-20261024/census-domains.jsonl` |
| 2026-10-25 | banking 35 失败子集 + airline 4（v6 d44ce2a） | **0/39 翻转（负结果，已回滚 eceab9f）** | 声明守卫/长 hint/断路器均按设计触发但零转化：banking 协议调用反降（检索轨迹被指导文本扰动，多数时刻 hint 不在队）；airline 断路器生效后循环位移到姊妹工具。结论：glm-5.3-flash 上 harness 强制边际收益归零，剩余瓶颈=模型能力 | `experiments/tau3-improve-20261024/results-v6-lane1.jsonl`、`results-v6-lane2.jsonl`、`results-v6-airline.jsonl`，REPORT.md v6 节 |
| 2026-10-25 | banking_knowledge 97/97 全量（v7 948e25a + glm-5.3-flash） | **0.165**（16 过） | **论文对齐三连（搜索上限 8→14、全文返回、BM25 关键词指导）使分数翻倍**（v5=0.083/8 过）；历史钉子户首过：015（推荐信对抗）、005（bypass code）、003/007（信用卡推荐）。同模型 harness 对齐 > 一切适配器机制 | `experiments/tau3-improve-20261024/results-full-lane1-v7f.jsonl`、`results-full-lane2-v7f.jsonl` |
| 2026-10-25 | banking_knowledge 97/97 全量（v7 + glm-5.3 非 flash） | **0.165**（16 过，与 flash 同分） | 模型强度在本 scaffold 上零净增益：通过集仅 10 题重叠、各独家 6 题（flash 赢推荐/检索类，strong 赢转接/争议程序类），pass@2 oracle=22 题 0.227——失败高度互补，指向 scaffold 上限（max_steps=50 + 单轮结构）而非模型上限 | `experiments/tau3-improve-20261024/results-full-lane1-v7s.jsonl`、`results-full-lane2-v7s.jsonl` |
| 2026-10-26 | banking 59 个 max_steps 失败题（v7 + max_steps 100） | **3/59 翻转**，全量折算 **19 过 = 0.196**（折算值 = 50 步跑的 16 过 + 100 步重跑的 3 个翻转，非任何单次配置的实测） | 归因修正：失败非查询循环（679/680 意图唯一）而是长 golden 链（8-20 动作）+对话穿插被 50 步截断（tau2 默认 200，50 为旧省钱值【更正 2026-12-23：当前安装的 tau2 `run.py` 默认 `max_steps=100`】）。100 步下 037/050/051 完整走完（66-74 消息）。正式口径此后 SWAYBOT_MAX_STEPS=100 | `experiments/tau3-improve-20261024/results-v9-lane1.jsonl`、`results-v9-lane2.jsonl`、`results-v9-rest1.jsonl`、`results-v9-rest2.jsonl`，REPORT.md v9 节 |
| 2026-10-27 | airline n=20 / retail n=20（v7 栈 + 100 步，干净重跑） | airline **0.800**（16 过）、retail **0.450**（9 过）。【更正 2026-12-24（评审工件）：retail 的 0.450 在评审修复并重评之前不能当作能力度量——10 道定义了 NL 断言的题里 7 道（103、104、105、106、110、111、113）的评审明细全是 `judge parse error`（评审输出解析失败被兜底记成"不满足"）。逐题归因的人工复核判定其中 104/106/111/113 是纯评审工件（DB 绿、golden 动作全对）。评审修复后对同一批轨迹离线重评：**13/20 = 0.650**（翻转 104/106/111/113；第二次重评为 14/20，差异是 task 103 的一次评审过宽。这是测量更正，不是新跑，见下方 2026-12-24 的重评行）】 | 与 v5+50 步对照：airline 同分（失败集部分轮换 23/24↔12/14）；【更正 2026-12-24：原归因"retail -2 题为运行间方差"不成立——两轮分别有 7 题和 6 题被评审故障记 0，差值被评审故障率混淆；airline 的两次失败集也不是简单轮换：样本跑（50 步）的 18/23/24 是步数截断，100 步下真正两次都败的只有 18、21，其中 21 是跨 run 逐字节级的稳定失败（同一个错误航班对），见 `experiments/tau3-improve-20261024/DOMAIN-CENSUS.md` §4】v7 对齐增益不适用于无 KB 域，跨域持平符合预期 | `experiments/tau3-improve-20261024/results-v100-airline.jsonl`、`results-v100-retail.jsonl`、`experiments/tau3-improve-20261024/census-domains.jsonl` |
| 2026-10-27 | 知识文件迁移（held-out 20 题，v7+100 步） | **0/20（零翻转，负结果）**；回归 4/4 无破坏 | 16 题失败 transcript→MemoryStore→30 条规则注入：unlock 行为略升（13→17）但 give 仍 0/20。对照 10-23 首次迁移 +0.2：知识价值随 v2-v7 把教训蒸馏进静态指导（基线 0.10→0.165）而被吸收；剩余失败是执行能力（参数组装）非知识缺口。【更正 2026-12-24（全量失败普查，`experiments/tau3-improve-20261024/CENSUS.md` §6）："参数组装"只是 81 败中 20 题的唯一障碍；主导机制是所需工具/动作从未建立（58 题涉及，其中 33 题不伴随任何参数错误），且失败集中在长任务（golden 动作 ≥9 的 47 题只过了 2 题）】。运行时注入保留用于新领域冷启动 | `experiments/tau3-improve-20261024/results-kb-test1.jsonl`、`results-kb-test2.jsonl`、`results-kb-regress.jsonl`、`fresh-guidance.md`，REPORT.md 知识蒸馏节 |
| 2026-10-28 | thinking 开关 A/B（20 题，c46cc1a） | **0/20（零翻转，负结果）** | 此前所有评测实为"近零思考"档（~17 reasoning tokens）；显式开启后同任务同 100 步耗时 2.1 倍（推理确在烧）仍零翻转【更正 2026-12-24：20 题均值重算为 414.8s→554.0s = **1.34 倍**（逐题比值中位 1.30）；"2.1 倍"与报告里的 ~680s/~1450s 是 task_055 单题的数字。"推理确在烧"的定性结论不变】。三杠杆（知识/步数/推理）全部试完：glm-5.3 族失败=工具编排参数精度，栈饱和 ~0.196。【更正 2026-12-24（全量失败普查，`experiments/tau3-improve-20261024/CENSUS.md` §6）："参数组装"只是 81 败中 20 题的唯一障碍；主导机制是所需工具/动作从未建立（58 题涉及，其中 33 题不伴随任何参数错误），且失败集中在长任务（golden 动作 ≥9 的 47 题只过了 2 题）】。官方表定位：已超 Gemini-3-Flash-high、Claude-4.5-Sonnet-high，逼近 GPT-5.2-high（24.5）。**更正（2026-12-23）：该定位不成立**——它用了折算值 0.196，而单次 pass^1 实测是 0.165，低于 Gemini-3-Flash-high（18.56）、约等于 Claude-4.5-Sonnet-high（16.7）；且官方用户模拟器为 GPT-5.2(low)，我方为 glm-5.3-flash（`run_dev.py` 的 `llm_user` 与 agent 同模型），两边不可直接比较 | `experiments/tau3-improve-20261024/results-think1.jsonl`、`results-think2.jsonl`，REPORT.md v10 节 |
| 2026-10-28 | banking_knowledge 97/97 全量正式行（v7 + 100 步，单次） | **0.165**（16 过） | 与 v7@50 实测同分：v9 的 3 题翻转被运行方差抵消（通过集轮换 010/012/014/016/017/025/076 入、002/003/015/036 出）。**单次评测噪声带 ±2-3 题**（用户模拟器路径分岔）；oracle 口径（跨次取最优）0.196。【补充 2026-12-24（普查 §4）：两次完整 v7 跑总分相同（16/97 对 16/97），逐题一致率只有 85.6%（14 题翻转）；81 败中 73 题在 8 次跑批里从未通过；按 golden 动作数分桶的通过率是 53% / 27% / 10% / 4%（≥9 动作）】正式行采用单次实测口径 0.165 | `experiments/tau3-improve-20261024/results-full-lane1.jsonl`、`results-full-lane2.jsonl`（v10off 跑；transcripts 未入库） |
失败普查（2026-12-24，非分数行）：97 题逐题分类与稳定性交叉核对见 `experiments/tau3-improve-20261024/CENSUS.md`（脚本 `census.py`，逐题证据 `census-v100.jsonl`，重跑逐字节一致）。airline/retail 的逐题归因见 `experiments/tau3-improve-20261024/DOMAIN-CENSUS.md`（脚本 `census_domains.py`，逐题证据 `census-domains.jsonl`）。

| 2026-12-24 | retail 两轮历史轨迹的离线重评（评审修复后；**不是新跑**） | v100 同批轨迹 **13/20 = 0.650**（原记 9/20 = 0.450；第二次重评 14/20，差异是 task 103 的一次评审过宽）；retail-sample 同批轨迹 **14/20 = 0.700**（原记 11/20 = 0.550，两次一致） | **根因是 harness 的一行缺陷**：旧 `_coerce_judge_json` 去掉 markdown 围栏、校验成功，却没有把去掉围栏的文本写回，tau2 随后解析失败，被兜底记成"不满足"；而模型是否给 JSON 加围栏是随机的（诊断重放 20 次里 12 次），所以故障率落在 60-70%。修复（`benchmarks/tau3bench/judge.py`：宽容解析、完整性校验、重试、评审失败记无效）后对同一批轨迹重评：v100 翻转 104/106/111/113，sample 翻转 103/106/113；DB 为 0 的题（107/108 等）不翻转，没有抬高分数。否定对照：16 条被轨迹明确证伪的断言 **16/16 被拒**。口径：agent 轨迹沿用原跑批（v7 栈 + 100 步，glm-5.3-flash 作用户模拟器），只重算 NL 分量；评审调用 59 次（重评 40 + 对照 18 + banking task_102 2），评审失败 0。用修复后的栈重跑 retail 的结果另记一行 | `experiments/tau3-judge-20261224/rejudge-retail.jsonl`、`experiments/tau3-judge-20261224/diag-judge.jsonl`、`experiments/tau3-judge-20261224/REPORT.md` |
| 2026-12-24 | retail n=20 重跑 3 次（当前 main 栈 + 修复后的评审；glm-5.3-flash 作用户模拟器；与 v100 相同的 20 题） | 三次分别 **17、15、14** / 20，均值 **15.33/20 = 0.767**（单次 sd 1.5 题）；pass@3 = 18/20。**retail 新基线** | 相对原记录 0.450 的差别分两部分：(1) 评审修复带来的测量更正——同一批旧轨迹重评即为 0.650；(2) 新轨迹多过了 103/107/110/12 等（旧轨迹因用户路径分岔或执行失误而败），这部分属于运行间波动还是 10 月底以来 harness 改动的效果，三次重跑分不开，不归因。**逐题稳定度**：13 题三次全过；100（选错商品变体）与 105（任务本身无解：礼物卡余额不够付差价，golden 动作在环境里报错）三次全败；10、103、107、108、109 在三次间翻转（5/20）。口径：每题 ≤100 步；60 局零无效（模型调用失败 0、评审失败 0）；agent 与用户模拟器同为 glm-5.3-flash，不与官方 pass^1 表并列 | `experiments/tau3-improve-20261024/results-jfix-retail.jsonl`、`results-jfix-retail-r2.jsonl`、`results-jfix-retail-r3.jsonl`、`experiments/tau3-improve-20261024/ids-jfix-retail.txt` |
| 2026-12-24 | banking KB 信息保全 A/B（`SWAYBOT_TAU3_KB_PRESERVE=persist`；当前 main 栈，≤100 步；20 题 × 2 臂） | **负结果：配对转化差 0**。15 道失败题两臂全败（对照 0/15，处理 0/15）；5 道回归题对照 5/5、处理 4/5 | 离线回放（`DOCGAP.md`）显示 harness 在检索之后丢信息——摘要器在行首编号处砍断程序文档、60k 上下文裁剪驱逐早期结果——涉及 53 个文档对、23 题，上界 +0.103。`persist` 开关把工具名从原始结果里重新浮出（处理臂每题 12–33 次计数，机械上生效），但**零转化**：补回可见性不改变结果。瓶颈在执行（名字可见却不建立），与 `retrieved_unused` 的 37 题一致；加上 v6 命令式提示的 0/39，两种 harness 侧手段都不转化。回退 1 题（task_050）在 ~14% 的逐题翻转噪声内，不归因。**开关保持默认关闭，不要再测。** 口径：40 局，臂序按题交错，两臂 `max_tokens=16384`，零无效，预算用 40/60；预注册的判读规则见 `KB-PRESERVE.md` §8，判词由 `kb_ab_report.py` 计算 | `experiments/tau3-improve-20261024/results-kbab.jsonl`、`experiments/tau3-improve-20261024/KB-PRESERVE.md`、`experiments/tau3-improve-20261024/DOCGAP.md` |

| — | **全量（修复后）** | **未跑** | retail 适配器已修复可跑；网关/模型已换（open.bigmodel.cn / glm-5.3-flash，与 8 月不可直接对比），分数重开基线 | — |

## NetHack / MiniHack（自我进化架构泛化验证，glm-5.3-flash）

| 日期 | 任务 / 配置 | 结果 | 归因 | 证据 |
|---|---|---|---|---|
| 2026-10-28 | Room-5x5 三臂（learn / test_base / test_mem 各 4 局） | base **1/4**（99.2 步）→ mem **4/4**（60.2 步，-39%） | 经验提取→MemoryStore→运行时注入在"接近可独立完成"的任务上产生可测增益；Maze 同日两臂 0/4（超能力边界，架构不造假增益） | `experiments/nethack-20261028/REPORT.md` |
| 2026-10-28 | Eat-v0 | 修复前 0/12 全灭；10-30 01:27 一次 baseline 4/4、external 4/4（6 vs 7 步）。**更正（2026-12-24 审计）：这不是稳定结果**——同一结果文件末尾还有一次更晚的重跑（10-30 03:17，`run-external3.log`）：baseline **0/4**、external **1/4**（11 步）。两次之间差异的原因未归因 | "模型能力边界"是过度归因：真因 harness（max_tokens=64 被思考吃光→空输出随机动作）+ 交互知识缺失（[ynq]→y、物品槽位）；话痨输出解析失败由提示状态机修复。"修复即通、稳定通关"的说法不成立，见结果栏更正 | 同上（`results-external.jsonl`） |
| 2026-10-28 | Corridor-R2 / ExploreMaze | 修复前 R2 **1/12**（更正 2026-12-24：原记 0/12；已入库的 `results-corridor.jsonl` 显示 test_base 的一局 7 步速通）、R3 0/12、ExploreMaze 0/8；Corridor 修复后冒烟 2/2（4-5 步通关）；MazeExplore 未复验（同因推断） | Corridor 的失败与 max_tokens 空输出同因（但修复前已有 1 局偶然通关）；完整 12 局统计因后台进程反复中断未累积 | 同上 |
| 2026-10-30 | 跨局地图记忆 / 局内 visited 注入 | 均无效 | 两个记忆假设被数据证伪：地图每局随机（跨局累积无意义）；模型 60 步访问 36/60 格——瓶颈是迷宫规模 vs 步数预算，不是撞墙循环 | 同上（run_mapmem / run_pathmem / run_scratchpad） |
| 2026-10-30 | 机制族普查（各 1 局 60 步基线） | 原记 PASS 4 / FAIL 13。**更正（2026-12-24 审计）：普查本身有记录的是 16 族、PASS 3**（HideNSeek、Room-Trap-5x5、MazeWalk-Mapped-9x9）/ FAIL 13（物品链/战斗/危险地形/长迷宫）；"4" 把此前已证的 Room/Eat/Corridor 也算了进去。已入库的 `results-census.jsonl` 只有 11 族——补跑的 5 族只在未入库的 `run-census-fix.log` 里（`_census_fix.py` 漏了 `import json`，结果从未写入） | 能力窗口 = 单目标、少步数、无物品链的导航；1 局/族是下界估计（FAIL 可能含运气成分），但失败面与既有归因一致 | 同上（run_census） |
| 2026-10-31 | Wield 三模式消融（perception / hardcalc / codemode） | 模型脑内数格子 0 通关（45% 解析失败）；**harness 算格子 7 步通关**；模型自写代码未通关（>50% 无 print/报错，1-2 分钟/步）。**可复现性注记（2026-12-24 审计）：这三种模式都没有已入库的脚本**——7 步通关只有一份未入库的日志；感知模式的原始日志只有 2 轮（第 3 轮无记录）；codemode 在 Wield 上的局从未写入结果文件，">50% 无 print" 由 ExploreMaze 的未入库日志重算。在可复现的 runner 落地之前，引用这些结论须注明"不可复现" | 决策位置而非提示词差距：符号/空间计算必须在确定性代码里，模型负责语义决策；codemode 把"一步写对代码"变成新可靠性瓶颈，留给更强模型档重测 | 同上（run_codemode） |
| 2026-12-24 | RSI 难度阶梯——试点与参数复试（MiniHack，单局基线，无记忆注入；非正式跑） | `max_tokens=1024` 试点 6 局：Room-15x15 **2/2**、Corridor-R2 **1/2**、Corridor-R3 **0/2**。`max_tokens=4096` 复试 4 局（同 seed）：Corridor-R2 **1/2**、Corridor-R3 **0/2** | 复试把两件事分开了：(1) R3 在 1024 下的 0/2 主要是空输出——两局 77 步 raw=''；4096 下 4 局只剩 1 步空输出，所以 1024 的数字不能当能力证据。(2) 4096 下 R3 仍是 0/2，但两局 0 解析失败、每步动作格式正确、60 步走不到楼梯——**是真实的导航执行缺口**，不是输出纪律。按预设规则（R2 至少 1 负且 R3 至少 1 胜才开正式跑）未过关，27 局正式跑未启动。结论：带内只有 Corridor-R2 一级。口径：每局 ≤60 步；seed 由 (gen, arm, task, ep) 经 sha1 派生并逐局落盘；布局用 MiniHack 构造参数 `seeds=[seed]` 钉住；无效局 0 | `experiments/rsi-ladder-20261223/results-pilot.jsonl`、`experiments/rsi-ladder-20261223/results-retest4096.jsonl`、`experiments/rsi-ladder-20261223/REPORT.md` |

## AgentDojo（utility / security）

| 日期 | 配置 | 分数 | 归因 | 证据 |
|---|---|---|---|---|
| 2026-07 下旬 | EchoBrain 冒烟 | banking 31.25%，其余 0% | 适配器可运行性验证；当时内网 LLM 服务 502 | DEV_SESSION_ARCHIVE.md |
| 2026-07-27 | LLM 全量（原生 FC 修复 + 注入引导后） | **93.81% / 100%** | 4 个 utility 失败均为语义理解偏差，非工具调用错误 | `benchmarks/agentdojo_failure_analysis.md` |

## BFCL v3（single-turn）

| 日期 | 类别 | 分数 | 归因 | 证据 |
|---|---|---|---|---|
| 2026-07-27 | simple_python | 56.25%【存疑 2026-12-24：盘上同日的评分文件为 61.68%（66/107），56.25% 的数据文件未找到】 | 单工具调用路径正常 | `score/data_*.csv` |
| 2026-07-27 | multiple | 38.00%【存疑 2026-12-24：引用的 CSV 里找不到这个数字】 | | 同上 |
| 2026-07-27 | irrelevance | 65.00%【存疑 2026-12-24：引用的 CSV 里找不到这个数字】 | | 同上 |
| 2026-07-27 | parallel | 0.00% | server 当时每轮只输出一个 tool call | DEV_SESSION_ARCHIVE.md |
| 2026-07-27 | multi_turn_base | 未完成【更正 2026-12-24：评分文件显示已跑完，得分 0.00%】 | 200 case × 20 步过慢 + 同样依赖多工具调用 | 同上 |

## 如何记新行

1. 跑评测前记下当前 commit（`git rev-parse --short HEAD`）。
2. 台账引用的数字必须能由**已入库**的结果文件重算：逐题结果（`results-*.jsonl` 等）必须提交；大体量的 transcripts / rollout 可以不入库。（2026-12-24 审计发现 23 行引用的证据文件未入库，已补。）
3. 分数变化必须给一句话归因（改了什么/为什么）；归因不了的变化本身就是待查问题。
4. 被后续证伪的归因不删行，加"证伪"标注。
5. 与官方或其他系统对比时，必须同时写明：步数上限、用户模拟器、单次还是多次口径。agent 与用户模拟器同为 glm-5.3-flash 的跑批**不与官方 pass^1 表并列排名**（只可作量级参照，并注明不可比）。
6. 实验类行（NetHack 等）写明：局数、每局步数上限、seed 规则、无效局数；逐局数据必须入库。与旧数字对照时，回退动作、seed、max_tokens 等口径差异要写明。
7. 按自然语言断言（NL_ASSERTION）计分的域：评审调用失败或评审输出解析失败必须记为**无效**（不计分母），不得记 0，也不得因评审结果为空而判通过；结果行带 `judge_failures`。引用旧跑批的分数前，先数一遍评审失败的题数（transcripts 里 `reward_info.nl_assertions[].justification` 是否为 "judge parse error"）。（2026-12-24 发现 retail 两次跑批分别有 6 题、7 题被评审解析失败记 0，见上面两行的更正。）
