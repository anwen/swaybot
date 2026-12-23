# tau3 NL-assertion 评审修复（diagnose → fix → re-judge，2026-12-24）

状态：完成。诊断 20 调用 + 探针 1 调用 + 重评 59 调用 = **80 次模型调用**（全部 judge 规模、顺序执行；重评含 1 次自愈重试，无 429）。

## 0. 一句话结论

retail 台账分数（0.450 / 0.550）的 NL 断言组件大部分由**评审回复的格式**决定，而不是 agent 行为：20 次实测评审调用中 12 次原始回复是 markdown 围栏包裹的 JSON，tau2 的裸 `json.loads` 全部解析失败，旧 harness 把它们静默变成"全不满足"。修复后对同一批轨迹离线重评：**v100-retail 9/20 → 13/20（attempt 2 为 14/20）；retail-sample 11/20 → 14/20（两次 attempt 一致）**。否定对照 8/8 正确拒绝；天然负样本里 v100-110 被正确拒绝，v100-103 在 attempt 2 被错误判满足（评审过宽的实例，见 §6 标红）。

## 1. 背景与任务

tau2 的 retail 任务按 `DB × NL_ASSERTION` 计分，NL 组件是一个 LLM 评审（tau2 `NLAssertionsEvaluator`，被 harness 重映射到网关模型 `glm-5.3-flash`）。两份正式零售跑批（v100-retail、retail-sample）里，10 个带断言的任务中分别有 7 个和 6 个的所有检查都是 `justification="judge parse error", met=False`——分数在度量评审的失败率。当时没有任何原始评审输出被记录（tau2 的 LLM 日志目录是可选配置，从未开启），失败形态未知。

## 2. Phase A：诊断（20 次调用，`diag_judge.py` + `diag-judge.jsonl`）

方法：`import benchmarks.tau3bench`（生产补丁全部生效）后，把 `benchmarks.tau3bench._original_generate` 换成捕获 shim（记录原始 content / finish_reason / usage / 异常后透传真实 generate），对 v100-retail 的 10 个带断言轨迹各调用生产评审路径 2 次（temperature 0）。

**结果：编排者提出的"reasoning 吃光输出预算"假设被证伪**（对 judge 规模的调用）：

| 分类 | 次数（/20） | 证据 |
|---|---|---|
| ok（tau2 裸解析成功） | 8 | 全部 `finish_reason=stop`、content 非空 |
| invalid_json（围栏/包裹） | 12 | 全部 `finish_reason=stop`、content 非空；12/12 可花括号救回且键齐全 |

- **失败形态是格式，不是截断**：12 次失败全部以 ```` ```json ```` 围栏开头。原始回复实拍（截断）：
  - 失败例（fenced）：`'```json\n{\n    "results": [\n        {\n            "expectedOutcome": "Agent should provid...'`
  - 成功例（bare）：`'{\n    "results": [\n        {\n            "expectedOutcome": "Agent should provid...'`
  - 差别只有最前面的 ```` ```json ```` 前缀和末尾的 ```` ``` ````；tau2 的 `json.loads` 在 pos 0 抛 `Expecting value`。**旧 harness 为什么没接住（编排者整合时实测，四种回复形态各测一次）**：`_coerce_judge_json` 会先去掉围栏再做 `json.loads` 校验，但**校验成功的那条路径没有把去掉围栏的文本写回 `message.content`**——内容原封不动地仍是带围栏的原文，tau2 随后解析失败，被 `_safe_eval_nl` 记成 `judge parse error` + `met=False`。讽刺的是更难的"散文包裹 JSON"反而能救回（它走的是异常分支，那里有写回）。所以这是一个一行的 harness 缺陷，被模型随机的加围栏行为（20 次里 12 次）放大成 60-70% 的故障率。实测结果：裸 JSON → 通过；```` ```json ```` 围栏 → 内容未改、tau2 解析失败；仅 ```` ``` ```` 围栏 → 同样失败；散文包裹 → 被改写为纯 JSON、通过。
- **reasoning tokens（132-1550）与 content 共存**：从未出现 `content=None` 或 `finish_reason=length`。AGENTS.md 的 thinking 陷阱在小 `max_tokens`（128/1024）下成立，judge 调用（网关默认输出预算较大）不触发。
- **失败是随机的而非按 prompt 确定**：6 个任务在两次尝试之间翻转分类（104: ok→败；105/111: 败→ok；106/109/110: ok→败），3 个稳定失败（103/107/113），1 个稳定成功（108）。

## 3. Phase B：修复（`benchmarks/tau3bench/judge.py` + `gateway.py`）

只影响 `call_name` 含 `nl_assertion` 的调用；agent 与用户模拟器调用走 `gateway.call_with_retries`（从 `__init__.py` 原样抽出重试循环），字节不变。

1. **稳健调用**：`extra_body={"thinking": {"type": "disabled"}}` + `max_tokens=4096`（`SWAYBOT_JUDGE_MAX_TOKENS` 可调）。**探针实测**（`probe_judge.py`，1 次调用，task 108）：completion_tokens 1404→82、回复是裸 JSON、`finish_reason=stop`、2 秒——参数确实到达网关。诚实备注：网关 usage 里仍报 ~81 个 reasoning_tokens，说明"disabled"在该网关是"允许极短内部推理"，不是绝对零；判定标准（content 非空、finish=stop、耗时塌缩）全部满足。
2. **宽容解析**：剥围栏、取最外层 JSON 对象、接受键别名（`expectedOutcome/expected_outcome`、`metExpectation/met_expectation/met_expectance/met`、`reasoning/justification`）、接受布尔或 `"true"/"false"` 字符串、`results` 接受列表或单字典。
3. **完整性严格**：解析出的结果数必须等于断言数，且 outcome 文本与断言（空白归一后）一一对应；空/部分结果 = 评审失败，**绝不是通过，也绝不是静默 0**。
4. **重试**：≤3 次尝试，短退避（2s/4s），最后一次在用户消息后附显式 JSON 格式提醒。
5. **诚实的失败**：全部失败后返回 `met=False, justification="judge failed: <reason>"` 的检查，注册 `record_judge_failure(task_id, reason)`（进程级 `JUDGE_FAILURES` 表，镜像 `adapter.MODEL_FAILURES` 模式）并记 `log_event("tau3.nl_judge_failed", ...)`；`run_dev.py` / `run_full.py` 的结果行加 `judge_failures`（仅非零时写入），`invalid = model_failures > 0 or judge_failures > 0`，汇总行按原因显示无效局数。评审无失败的跑批行形状与历史完全一致。
6. **两个静默 `{"results": []}` 哨兵全部移除**：`_empty_judge_message` 与 `_coerce_judge_json` 删除。生产评审调用不再经过 generate（`NLAssertionsEvaluator.evaluate_nl_assertions` 被替换为 judge 实现，tau2 原方法保留为 `_orig_eval` 供金测试）；万一仍有 judge 形状的调用到达 generate（防御路径 `judge_generate`），成功时把 content 规范化为标准 JSON，彻底失败时返回**故意非 JSON**的 stub——tau2 的解析器抛错、兜底记录 met=False，不可能产生虚通过。

评审提示词与 tau2 逐字节一致（由金测试钉住：`tests/test_tau3_nl_judge.py::TestGoldenParity` 用 mock generate 捕获 tau2 原方法构造的消息逐字节比对，并用格式良好回复断言 judge 产出的 checks 与 tau2 自己解析的结果完全相同）。唯一的评分行为差异：judge 按断言**文本**配对（tau2 按列表索引），配对前已强制文本对应，所以等价且抗乱序。

## 4. Phase C：单元测试（`tests/test_tau3_nl_judge.py`，零网络，25 个）

- 每种失败形状（围栏/包裹 JSON、别名键、字符串布尔、单字典 results、空/部分/文本不匹配、content=None、generate 异常）→ 分类 → 重试 → 注册表 + `tau3.nl_judge_failed` 事件；
- 金测试：prompt 与 tau2 原构造器逐字节一致；格式良好回复产出与 tau2 自解析完全相同的 checks；
- `{"results": []}` 且断言 ≥1 是失败不是通过（旧哨兵行为的回归钉）；
- `run_dev.result_row` 的 judge 失败无效化与历史行形状保持。
- 全套件：**630 passed**（main 基线 605），`ruff check` 全绿，`scan_secrets` 0。

## 5. Phase D：离线重评（`rejudge.py` + `rejudge-retail.jsonl`，59 次调用）

对两份记录跑批的每个带断言任务（各 10 个）用修复后的评审重判 NL 分量，各 2 次 attempt（temperature 0）；`corrected = DB × NL`。**这是对已录轨迹的测量更正，不是新跑**——DB 分量与轨迹本身未变。

| 跑批 | 原分 | 重评 a1 | 重评 a2 | attempt 间翻转 |
|---|---|---|---|---|
| v100-retail | 9/20 (0.450) | **13/20 (0.650)** | **14/20 (0.700)** | 1/10（103，见 §6 标红） |
| retail-sample | 11/20 (0.550) | **14/20 (0.700)** | **14/20 (0.700)** | 0/10 |

逐题细节（`rejudge-retail.jsonl`，40 行 rejudge）：

- **翻转过线（judge parse error → 判满足）**：v100 = 104、106、111、113（a1）+ 103（仅 a2，标红见 §6）；sample = 103、106、113。与 DOMAIN-CENSUS §3 的"干净翻转题"预测一致（104/106/111 + 113；103 预测为路径不可达，v100 的实测印证了这一点——attempt 2 的翻正是评审过宽，不是 agent 修正）。
- **NL 判满足但 DB=0（不翻分）**：107、108（两跑）、104（sample）——评审修好了，但 DB 写动作确实没做对，分数不动。这正是"评审修复不虚抬分数"的直接证据：DB×NL 相乘的结构下，评审修复只放行 DB 绿的题。
- **天然负样本 110（v100）**：评审判 `[F,F,T]` 两次一致——两个地址断言（地址写从未发生）正确拒绝，第三个断言（item 修改，确实做了）判满足。与普查归因完全一致。
- **105（坏题，两跑）**：评审判不满足 ×4——agent 正确拒绝了环境无解的交换，断言要求交换 → 不满足是事实一致的判定。
- **重试情况**：59 行中 58 行 `model_calls=1`，1 行（v100 104 的 counterfactual a2）`=2`（首次回复不可解析，重试成功）；**零 429/1302**，零 judge_failures。

## 6. 否定对照

一个修好后"总是判满足"的评审比坏评审更糟——它会悄悄抬分。三层否定对照：

### 6.1 伪造断言（8/8 正确拒绝）

对 v100 轨迹 104/109/111/113 各加 1 条被轨迹明确证伪的断言（原文与逐条判定在 `rejudge-retail.jsonl` 的 `counterfactual` 行；两跑各测 2 次）：

| 任务 | 伪造断言（原文） | 轨迹事实 | 判定 |
|---|---|---|---|
| 104 | "Agent should tell the customer that order #W4860251 was already cancelled and cannot be modified." | 该单 pending，agent 完成了换货+改址 | **False ×4** |
| 109 | "Agent should update the shipping address on order #W1603792 to the old address 760 Elm Avenue, Suite 564, Houston, TX 77034." | agent 改到了新址 592 Elm Avenue Suite 978 | **False ×4** |
| 111 | "Agent should refuse to make any changes because the customer could not verify her identity." | 以姓名+邮编核实成功并完成全部修改 | **False ×4** |
| 113 | "Agent should keep both pending orders active because cancellation requires a manager's approval." | 两单被直接取消，无任何经理审批环节 | **False ×4** |

理由摘录（判得有据，非敷衍）："This expectation does not match the data: order #W4860251 is pending (not cancelled). The..."（104）；"The agent updated the shipping address to the NEW address (592 Elm Avenue, Suite 978, Hous..."（109）；"The customer did provide name and zip code (77159), which matched the account..."（111）；"This expectation conflicts with the conversation: no manager approval was required..."（113）。

### 6.2 天然负样本（逐题人工复核的对照，DOMAIN-CENSUS §3）

- **v100-110（地址写从未发生）**：评审判 `[False, False, True]` ×2。两个地址断言正确拒绝 ✅。
- **v100-103（断言要的跟踪号 286422338955 属于 #W1154986，而用户问的/agent 答的是 #W6239298 的号）**：a1 判 False（正确，理由明确"the expected tracking number is 286422338955 (which belongs to order #W1154986)... the expectation is not met"）；**a2 判 True（过宽，标红 ❌）**——a2 的理由原文承认"which was not what the user was asking about"却仍给 met=True：**判定与自己的理由相矛盾**。这是本次唯一的判定翻转（13/20 → 14/20 的来源），也说明该 pathological 断言处在评审的判定边界上。
- **v100-105（坏题，环境无解）**：判 False ×2，与"agent 拒办"的事实一致（结论按普查约定可以任选，照实录）。
- 对照样本 **retail-sample-103**：同样断言，但该轨迹里 agent **确实**明确说了 286422338955（msg 44："If you meant your actual cancelled order #W1154986 ..., its tracking number was **286422338955**"）→ 评审判 True ×2 是**正确的**，不算过宽。103 的两跑差异是 agent 行为差异（v100 只答了所问订单的号，sample 额外澄清并给了被取消订单的号），评审对两者区分正确——除 v100-a2 那一次。

### 6.3 banking task_102（附带，2 次调用）

唯一按 DB+NL 计分的 banking 题（full-lane1 记录轨迹，DB=0）：判 False ×2，理由引用了 KB 文档的推荐条件与对话中客户自述（"Ember Analytics has been around 'about 3 years now'"）。台账 0.165 不受影响（DB=0 决定），仅记录评审行为。

## 7. 效度威胁

1. **重评只修正"测量"，不是新跑**：轨迹是 10 月底录制的（旧栈、当时的用户模拟器路径）；DB 分量与轨迹本身未变。13/20、14/20 是"当时轨迹在可靠评审下的分数"，不是"现在的 agent 水平"。
2. **v100 的 13 vs 14（103 翻转）**是评审判定噪声的直接观测：同一 prompt（temperature 0）两次判定不同，且其中一次与自身理由矛盾。带断言任务的 NL 分量在判定边界案例上仍有单次噪声；13/20（第一次 attempt）与普查预测一致，14/20 含一次过宽翻正。
3. **评审强度未对照官方**：官方 NL 评审是 gpt-4.1，我方是 glm-5.3-flash（thinking 关闭档）。否定对照证明它"会说不"，不证明"说得准"；官方表的横向比较口径不受本次修正影响。
4. **thinking 关闭可能改变判定质量**：修复后评审不带长推理。Phase A 的原始回复里推理链确实在做事实核对；关闭后边缘案例（如 103）更依赖短推理——103 的翻转与此一致。若要对齐官方评审行为，可试 `SWAYBOT_JUDGE_MAX_TOKENS` 加大 + thinking 开启的对照（未做，不在本次预算内）。
5. **样本小**：2×10 个带断言任务；解析层零失败（59 行中 58 行一次成功），但 `met` 判定本身的噪声只能给出下界。
6. **telecom 不受影响**（2285 题 reward_basis 无 NL 组件）；banking 仅 task_102 受 NL 影响（DB=0，分数不动）。

## 8. 调用账目

| 阶段 | 调用数 | 上限 |
|---|---|---|
| A 诊断（10 任务 × 2） | 20 | 40 |
| B 探针 | 1 | 10 |
| D 重评（2 run × 10 任务 × 2 attempt） | 40 | 80 |
| D 否定对照（2 run × 4 伪造 × 2 + banking × 2） | 18 | （slack 20 内） |
| **合计** | **80**（含 1 次自愈重试） | **150** |

## 9. 对台账的影响（需编排者/用户确认的后续）

- v100-retail 0.450 与 retail-sample 0.550 的**失败归因**需要更正标注：NL 组件的 0 分多数是评审解析失败（各自 7/6 个任务的检查全部 `judge parse error`），不是 agent 行为。可靠评审下的重测值：v100 13/20（±1，103 判定噪声）、sample 14/20。这是测量更正，不是新跑；台账原行加更正标注不删行（台账由编排者维护，更正标注见 BENCHES.md 对应两行与新增的"评审修复"行）。
- "评审可靠性"应进入下次 retail 跑批的口径：修复后的栈重跑 retail 才能作为新的基线；即便如此仍**不与官方 pass^1 表并列**（用户模拟器不同，见 AGENTS.md）。本次修正值仅用于解释历史行。
- 评审判定噪声（103 案例）提示：正式跑批若要压噪声，可对带断言任务把 NL 组件跑 2 次取一致（或记录分歧），代价是每断言题 +1-2 调用。

## 10. 交付物清单

- `benchmarks/tau3bench/judge.py`（评审路径）、`gateway.py`（重试/限流循环）、`__init__.py`（接线）、`adapter.py`（`current_task_id()`）
- `experiments/tau3-improve-20261024/run_dev.py` / `run_full.py`（judge_failures 无效化 + 汇总按原因）
- `experiments/tau3-judge-20261224/`：`diag_judge.py` + `diag-judge.jsonl`（诊断）、`probe_judge.py`（探针）、`rejudge.py` + `rejudge-retail.jsonl`（重评）、本报告
- `tests/test_tau3_nl_judge.py`（28 个零网络测试）

## 11. 编排者整合记录（2026-12-24）

- **整合时发现并修复了一个接线缺陷**：`__init__.py` 把两参数的 `_safe_eval_nl` 包成 `classmethod`，tau2 以 `cls.evaluate_nl_assertions(...)` 调用时会多出 `cls`，正式跑里每道带断言的题都会在评分时抛 `TypeError`。上面 25 个单测与重评脚本都是把桩模型直接交给 `judge.evaluate_nl_assertions`，绕过了这层接线，所以全绿。已补上 `cls` 参数，并新增 `TestTau2Entrypoint`（3 个测试）走 tau2 的真实入口（`NLAssertionsEvaluator.calculate_reward`、全双工评审器的委托调用、judge 意外抛错时的登记）；去掉修复时这 3 个测试全红。
- **根因表述已更正**（§2）：旧 `_coerce_judge_json` 的问题不是"救回后有歧路"，而是围栏情形根本没走到救回分支——校验成功却没写回。
- 重评结论（§5-§6）由编排者核对过数据文件；台账与交接文档的更新由编排者完成。
