# GUARD.md — tau3 确定性调用守卫（第 1 阶段：实现 + 离线回放）

日期：2026-12-24。分支 `agent/tau3-argguard`（worktree `.worktrees/tau3-argguard`）。
第 1 阶段全程离线：**未调用任何 LLM API，未读取 .env，未花任何预算**。
上游输入：CENSUS.md（81 失败题普查）§3/§6/§7 的机制级修复建议 1(a)(b)(c)。

## 1. 做了什么

- 新模块 `benchmarks/tau3bench/call_guard.py`（226 行，含 docstring；三个开关的核心逻辑约 80 行，
  各开关均未超 120 行）：`SessionGuard` 纯函数式会话状态 + 检查，仅 stdlib，不依赖 tau2。
  - `ids`：agent 工具调用参数里所有 `*_id` 键的值（含 wrapper `arguments` JSON 串内层）必须在本会话
    观察文本（非 error 工具结果 + 用户消息）中出现过，否则拦截，错误文案列出同键已知 ID（同类优先，cap 12）。
  - `names`：unlock/call/give discoverable 工具的目标名必须出现在观察文本中，否则拦截并列出已知工具名
    （编号工具 + 反引号签名两种提取）。
  - `give`：剥离 `give_discoverable_user_tool` 的 `arguments` 键（不拦截，只改写，独立计数）。
  - 成员判定刻意宽松：值/名出现在观察文本的任何位置即算"见过"（substring + token 双通道）。理由：
    误拦会污染整局（DB 哈希全有全无），漏拦零成本。error 结果**不进**观察集——幻觉名/坏 ID 不能借
    环境报错文本把自己洗白。
- 开关全部默认关闭：`SWAYBOT_TAU3_CALL_GUARD` 未设置时 `get_init_state` 不创建 guard，正式栈行为
  逐字节不变；设 `ids,names,give`（或 `all`）开启；未知开关名**抛错**（typo 不可能静默失效）。
- 可观察：每次拦截/剥离记 `log_event("tau3.call_guard", task, switch, action, tool, value)` +
  进程级 `GUARD_COUNTS`（与 MODEL_FAILURES 同款模式），run_dev 结果行在非零时附 `guard_counts`。
- 守卫文案入 `prompts/guard_ids_error.txt`、`prompts/guard_names_error.txt`（无尾换行，与既有
  提示词同机制），golden 快照 `tests/golden/tau3-guard-{ids,names}-error.txt`（新建，既有 22 个
  golden 未动）。
- 接线最小化：adapter.py +82/-5（观察入口 `_observe_for_guard`、ToolCall 构造前的 check/strip、
  state.guard 字段）；run_dev.py +29/-5（结果行 + take_guard_counts）。净新增：模块 226 + 测试 435
  + 回放脚本 343 + 文案 2 + golden 2。
- 测试 `tests/test_tau3_call_guard.py`（28 项）：每开关正/反例、开关关闭零介入、用户消息中的 ID
  算已见、error 结果不洗白、大小写/空白容忍、wrapper 内层 JSON 解析、计数器、适配器集成
  （默认关闭产出 ToolCall、开启产出拦截文案/剥离）、2 个 golden 快照。

## 2. 离线回放数字（guard_replay.py → guard-replay.jsonl，97 题官方跑逐题）

回放语义：按会话顺序重放，guard 只观察生产适配器真正能看到的东西（agent 调用的非 error 结果 +
用户文本；用户侧工具调用及结果不经过 agent，跳过）。每开关独立一路（独立 SessionGuard，归因干净）。

| 开关 | 拦截/剥离次数 | 涉及题数 | 16 通过题被触 | 81 失败题触达 |
|---|---|---|---|---|
| ids | 3 次拦截 | 3 题（073 080 081） | **0** | 3 |
| names | 11 次拦截 | 9 题（021 026 039 048 079 080 083 084 085） | **0** | 9 |
| give | 17 次剥离 | 11 题（017 022 031 036 037 038 039 040 041 053 061） | **2 题 3 次**（017×2、037×1） | 11 |
| ids∪names | — | 11 失败题 | 0 | 11 |

### ids：3 次拦截全部是"凭空构造/幻觉 ID"，且正确候选都已在会话里

- 073：write 内层 `account_id=chk_kj93a7b2e1_3_2025_11`（真实账号 `chk_kj93a7b2e1_3` 后拼日期），
  环境原跑报 "Account not found"；golden 的 3 个账号 ID **全部**已见于会话 → 错误文案可直接给对。
- 080：`card_id=dbc_tm92c4d7e8_green_ff`（真实卡号后双后缀）；golden 3 卡全已见 → 可直接给对。
- 081：`user_id=usr_9283746d`（整段幻觉，前缀模式都不对）；原跑环境**成功执行**并返回空账户列表
  （误导 agent 顺着假用户走）；本任务 golden 动作不含该工具（golden_ids=None），但错误文案会列出
  会话里真实的 `tm92c4d7e8`，仍可执行。
- **误伤率估计：0/16 通过题。**
- 对普查的修正：CENSUS §7 建议 1(a) 点名的 078/080/081"错卡"里，只有 080 属幻觉 ID；078 关/冻的
  `_lb`/`_green`/`_lg` **全部**真实存在于早前 get_debit_cards 结果里（是"见过的 ID 挑错"，不是
  幻觉），ids 守卫按定义拦不住；040 的"错交易"同理——`txn_a1b2c3d4e5xx` 是用户交易历史里的真实
  记录，agent 挑错了对象。**17 个 C_wrong_entity 失败题中守卫可触达的只有 3 个**（073/080/081）。

### names：11 次拦截全部是 agent 侧幻觉 unlock 目标；修复可执行性弱

- 9 题 11 次（原跑环境对这些名字全部报 "Unknown agent tool"，13 次报错 vs 回放 11 次拦截：083 等
  处第 2 次尝试的名字是真实工具名去后缀的前缀，宽松 substring 判定放行——设计取舍，宁漏勿误）。
- **误伤率估计：0/16 通过题。**
- **修复可执行性弱**：11 次拦截里 golden 所需工具在"已知名单"中的比例 = **0**。原因：这些任务
  恰恰是所需 KB 文档没检索到（A 类信息缺口），错误文案列不出正确工具名，只能把 agent 推回
  "先去检索文档"。【**编排者更正（2026-12-24）**：这个原因判断**被证伪**。`DOCGAP.md` §4.4 用
  与生产逐条一致的 BM25 重放（1101/1101）核实：这 9 题的 golden 命名文档**全部**曾在原始 KB
  结果里出现——4 题直到决策时刻仍在视图里（检索到未用），5 题被 harness 丢掉（摘要器在行首编号处
  截断，或 60k 上下文裁剪把早期结果驱逐）。"已知名单"为空是因为视图里没有，不是语料里没检索到。
  后续修的是 harness 的检索后信息保全（`KB-PRESERVE.md`），而不是检索本身。】
- 对任务书假设的修正：普查的 65 次幻觉 discoverable 工具名**全部来自用户模拟器**（055 的 53 次循环、
  057、029 等），不经过 agent 适配器，本守卫在生产中**够不到**；B_attempt_error 的 5 题（020 027
  029 055 057）多为 user_tool_not_given/用户侧幻觉，同样够不到。names 开关的真实触达面是另外
  9 个 agent 侧幻觉 unlock 题。

### give：17 次剥离里 14 次剥掉的是**正确**预填——单独评估是对的

- 11 题 17 次 give 带 arguments（原跑全部执行成功）。与 golden 对照：
  - `matches_golden_user_call=True` 14/17——预填参数与 golden 期望的用户调用**完全一致**
    （get_card_last_4_digits 的 `credit_card_account_id`、submit_cash_back_dispute 的 txn 等），
    剥离是在**删掉正确且有用的信息**，逼用户模拟器自己填它可能根本不知道的 ID。
  - 裸 give 本可匹配 golden give 动作：15/17（036 的 golden 无 give 动作，053 有 give 无用户调用）。
  - **2 个通过题被触**：017（2 次）、037（1 次）——这两题靠预填把用户调用引到了 golden 期望的
    参数上，剥离有真实回退风险。
- 计分影响面的硬事实：**普查 C_extra_args 的 7 题全部是 DB reward_basis**——give 多带键只是
  ACTION 诊断层面的失配，在本跑批中**没有一道题因 give 格式丢分**。give 开关的直接得分上界≈0，
  唯一潜在收益是间接的（改变用户模拟器收到的预填 → 改变其后续调用 → 改变 DB），方向不定。

## 3. 解读：哪个开关值得进 A/B

1. **ids：建议进 A/B（臂最小、风险最低、证据最干净）。** 触达 3 个失败题 + 0 通过题触达。
   价值定位要诚实：这不是"防 DB 污染"的主杠杆（环境对不存在的账号/卡本来就会报错拒绝），
   真实价值是 (a) 081 型"环境对假 ID 返回成功"的唯一纠错点；(b) 比 "Account not found" 更可执行的
   反馈（直接列候选 ID）。上界：≤3 题 ≈ +0.03 绝对分。
2. **names：可进 A/B，但预期收益有限。** 触达 9 失败题 + 0 通过题触达，拦截的都是本来就会失败的
   unlock 尝试；收益 = 更好的错误信息（列出已知工具、提示先检索），但 11 次里 golden 工具 0 次在
   已知名单里——信息缺口（A 类）仍在。步数成本与原环境报错路径相当（都耗一个来回）。上界：≤9 题
   但现实大概率 ≪，因为它救不了"文档没检索到"。
3. **give：不建议进第一轮 A/B。** 计分上界≈0（全 DB basis）、17 次剥离 14 次剥掉正确预填、触碰
   2 个通过题。若第 2 轮还要试，单独成臂、只对 022 型（用户调用 golden 参数 ≠ 预填）预期有益，
   且必须接受 017/037 型回退风险。

## 4. 验证证据

- 全量测试：`598 passed`（基线 570 + 新增 28；含 22 个既有快照测试逐字节通过、既有 golden 零改动）
  ——`TAU2_DATA_DIR=... python -m pytest -q --no-header -p no:cacheprovider` 最后一行 `598 passed, 3 warnings in 53.55s`。
- ruff：`All checks passed!`（call_guard.py / adapter.py / run_dev.py / guard_replay.py / 测试文件）。
- 密钥扫描：`scan_secrets: 0 finding(s)`。
- 快照：既有 22 个 tau3 快照全绿；新增 2 个 golden（tau3-guard-ids-error、tau3-guard-names-error）。

## 5. 回放方法论的已知局限（诚实清单）

- 回放对"同一幻觉 ID 重复尝试"会**低估**生产拦截数：原跑里第一次尝试已被环境执行，其（非 error）
  结果把坏 ID 洗进了会话，第二次尝试在回放里判为已见（081 只记 1 次拦截，生产会是 2 次）。首次
  拦截数不受影响。
- 回放无法模拟拦截后模型的后续行为（错误文案是否让它改对、步数省在哪），只能给触达面与候选
  可执行性——这正是第 2 阶段 A/B 要测的。
- 通过题 0 触达是"对这 16 条既有轨迹零误伤"的估计；A/B 里模型行为分岔仍可能产生新的误伤形态。

## 6. 复现

```bash
# transcripts 未入库，只存在于做正式跑的那个检出里；从别的检出（如 git worktree）回放时：
SWAYBOT_TAU3_DIR=/path/to/main-checkout/experiments/tau3-improve-20261024 \
  $PY experiments/tau3-improve-20261024/guard_replay.py        # 重建 guard-replay.jsonl + 汇总
TAU2_DATA_DIR=~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master \
  $PY -m pytest -q --no-header -p no:cacheprovider             # 603 passed（合并时）
UPDATE_GOLDEN=1 $PY -m pytest tests/test_tau3_call_guard.py    # 仅当有意改文案时
```
