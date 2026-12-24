# NetHack 决策模式统一 runner 与确定性导航模块（2026-12-23/24，A+B 阶段完结）

**命题**：把 2026-10-31 的一次性 hardcalc 结果（harness 算格子 7 步通关 Wield，
脚本从未入库）变成可复现的模块 + runner，并回答：空间计算外包给代码
（calc 模式）后，glm-5.3-flash 的 MiniHack 能力窗口扩到多少。

**TL;DR**（B 阶段实测，LLM 局 74/84 上限，scripted 局 10 局不计入）：
1. **窗口从修正基线 3/16 扩到 11/16**（每族 ≥1 局胜的口径）：新增翻转
   Wield、Eat、Room-5x5、MazeWalk-9x9、Zap、Wear、PutOn、Read 共 8 族。
   **【编排者核实 2026-12-24：3/16 → 11/16 不是同口径比较，不能读作 calc 相对
   perception 的增益；Eat/Room/Corridor 在 perception@4096 下结果相同，不属于
   calc 的翻转。站得住的是第 2、3 条。见文末"编排者核实"。】**
2. **三模式对照给出干净判别**（@4096）：
   - Wield：calc 3/4 vs perception 0/4 vs fewshot 0/4——perception 输局里
     179/240 步解析成功、模型一直在走但找不到/数不出武器 → 输在**空间计算**，
     不是输出纪律（4096 下输出基本非空）。
   - Eat/Room-5x5：三模式全 4/4——**1024 时代"perception 全灭"的读法被推翻**，
     主因是 thinking 吃光 1024 输出预算（19% 空步），不是模型算不对。
   - Corridor-R2：三模式全部 2/4——胜负由布局（楼梯是否近/可见）主导，
     fewshot 与 perception 无差异。
3. **架构结论修正版**："空间计算放 harness"在**空间密集任务**上是必要的
   （Wield 判别），但在导航可自行完成的任务上模型 4096 下已能独算；
   calc 模式没有在对照任务上输给 perception（最差打平），同时把
   单目标语义链任务全部翻转为稳定通关。
   **【编排者补充 2026-12-24：后两句被文末的同 seed 两模式对照收窄——
   物品链四族 perception@4096 同样 4/4，不是 calc 翻转的；WoD 上 calc 0/2
   对 perception 2/2（n=2），"最差打平"不成立。站得住的只有"Wield 上必要"。】**
   **【再更正 2026-12-24：WoD 那一处是我方配置错误（任务配置找的字符写错，
   牛头人是 `H` 不是 `M`），不是 calc 模式的代价；见文末"根因更正"。"没有在
   对照任务上输给 perception"在剔除了这个错误之后重新成立。】**
   **【复核后 2026-12-24：加 seed 之后 MazeWalk-9x9 也达到"calc 必要"的阈值
   （6/6 对 2/6）。必要性有两族证据：Wield、MazeWalk-9x9。见文末。】**

## 预算账本（口径按编排者裁定：scripted 局不计入 84 上限）

| 类别 | 局数 | 说明 |
|---|---|---|
| LLM @1024 pilot | 20 | Wield calc 4 + 普查 B1 8 + B2 8（seeds 2100-2201） |
| LLM @4096 对照 | 48 | 4 任务 × 3 模式 × 4 局（seeds 2300-2303） |
| LLM @4096 普查 | 6 | ClosedDoor/KeyRoom/WoD ×2（seeds 2400-2401） |
| **LLM 合计** | **74** | 上限 84，余 10（含无效局重跑额度；实际无效局 0）。**【编排者更正：实际执行 78 局、余 6——Eat calc@4096 的 4 局在续跑键修复前被跑了两遍，见文末。】** |
| scripted 普查（不计入） | 10 | Room-Trap/MazeWalk-Mapped/MazeWalk-9x9/River/CorridorBattle ×2（seeds 2500-2504） |

全部 88 局记录在 `results-modes.jsonl`（episode 行，含 max_tokens/seed/attempt）+
`steps-modes.jsonl`（逐步 raw/解析/回退/model_failed）。逐步归因表可用
`$PY analyze.py` 复现（分类：empty / go / unparseable / parsed）。

## pilot@1024（单列，不与 4096 混算）

AGENTS.md 的 thinking 陷阱实锤：1024 下 220 步里 19% raw 为空
（model_error=no_final_answer:echo）。**但在 calc 模式下确定性导航器在模型
大量沉默时仍完成全部语义链任务**：Zap/Wear/PutOn/Read 8/8、Wield 3/4、
MazeWalk×2 与 Room-Trap 4/4——fallback 吸收空步，胜局步数 5-8 步。
这本身是一个发现：**calc 架构对模型输出退化有韧性**。

## 三模式对照 @4096（48 局，逐类归因，analyze.py 输出）

| 任务 | calc | perception | fewshot | 三类步数（empty/go/unparse/parsed）要点 |
|---|---|---|---|---|
| Wield-Fixed | **3/4** | 0/4 | 0/4 | perception：179/240 步**解析成功**仍 60 步全耗尽；empty 71 步集中在 Wield（长空间推理再吃预算）；判别=空间计算 |
| Eat-v0 | 4/4 | 4/4 | 4/4 | perception ep1-3 **零解析失败**；4 步内通关 |
| Room-5x5 | 4/4 | 4/4 | 4/4 | perception 零~1 解析失败；calc 侧 14/15 步是 'go'（by design，导航全包） |
| Corridor-R2 | 2/4 | 2/4 | 2/4 | 三模式同胜率：胜局=楼梯出生可见（2-3 步速通），败局=60 步探索不及；布局主导 |

口径说明：calc 的 parse_fail 大多是模型按提示回 'go'（harness 接管导航），
是设计行为而非格式失败；perception 的 unparseable 极少（@4096）。
**旧读法推翻**：2026-10-28 报告的"Eat/Corridor/Room 全灭→模型能力边界"
在 4096 下不成立；"经验注入窗口"章的基线数（Room base 1/4）同样受 1024 污染。

## 机制族普查（每族 2 局）

**LLM @4096 普查**（seeds 2400+）：ClosedDoor 0/2、KeyRoom 0/2、WoD 0/2。
**scripted 普查**（零调用，seeds 2500+）：Room-Trap 2/2、MazeWalk-Mapped 2/2、
MazeWalk-9x9 2/2、River 0/2、CorridorBattle 0/2。
**pilot@1024 LLM 普查**：Zap/Wear/PutOn/Read 8/8、Wield 3/4、Room-Trap/
MazeWalk-Mapped/MazeWalk-9x9 6/6、ClosedDoor 0/2。

### 能力窗口表（16 实测可用族，判感=该族任意配置 ≥1 局胜）

| 族 | 结果 | 语义决策（模型侧）证据 |
|---|---|---|
| Wield | **PASS** 3/4+3/4 | pickup→w→槽位字母链（离线 scripted 同链 5 步复现 3/3） |
| Eat | **PASS** 4/4×3 模式 | eat→yes；perception 独算也过 |
| Room-5x5 | **PASS** 4/4×3 模式 | 无需语义决策 |
| Corridor-R2 | **PASS**(部分) 2/4×3 | 无需语义决策；布局主导 |
| Room-Trap | **PASS** 2/2+2/2 scripted | 无需语义决策 |
| MazeWalk-Mapped | **PASS** 2/2+2/2 scripted | 无需语义决策 |
| MazeWalk-9x9(暗) | **PASS** 2/2+2/2 scripted | 无需语义决策（边界探索打通） |
| Zap | **PASS** 2/2 | pickup→zap→"itself"自击方向 |
| Wear | **PASS** 2/2 | pickup→wear→槽位字母 |
| PutOn | **PASS** 2/2 | pickup→put on→槽位字母 |
| Read | **PASS** 2/2 | pickup→read→菜单槽位字母 |
| WoD | census 0/2；机制可赢 | 离线 scripted 3 步（zap→f→east）2/2；LLM 局布局不同（M 未入视野即死亡）【更正 2026-12-24："M 未入视野"不对——牛头人渲染为 `H`、一直在视野里，是配置找错了字符，见文末"根因更正"】 |
| ClosedDoor | FAIL 0/4（1024+4096） | 模型 'open'×19 次正确，但 open→方向链未完成、'>' 未入视野（nav 前沿 2 步后死亡——harness 探索缺口） |
| KeyRoom | FAIL 0/2（环境缺陷，见下） | 模型 48×'go' 未答 key 相位（1 次 pickup/1 次 apply 未接上） |
| River | FAIL 0/2 scripted | 深水 '}' 阻断、不可达 |
| CorridorBattle | FAIL 0/2 scripted | 导航器 pacifist：mark_blocked 使 BFS 永久绕开怪格，无法战斗穿过 |

（未实测：Quest-Easy 可用但 500 步地图超预算未跑；HideNSeek 无导航目标未跑；
Sink 经 3 seeds×80 步核证 chars 里水槽 glyph 永不渲染、不可赢；Freeze-Wand-Fixed
id 从未注册——旧普查该行本就缺失；MultiRoom/LavaCrossing/SimpleCrossing/Boxoban
环境不可用，与旧普查一致。）

**窗口答案**：16 实测族中 calc 模式 PASS 11 族（69%），对比修正基线
perception 3/16（19%）——**扩大 +8 族**（Wield、Eat、Room-5x5、MazeWalk-9x9、
Zap、Wear、PutOn、Read）。其中 5 族需要模型语义决策且模型完成了链
（Wield/Zap/Wear/PutOn/Read），3 族纯代码即可（MazeWalk-9x9/Room-Trap/
MazeWalk-Mapped 的 scripted 复跑证明不需要模型）。未翻转族的阻断点全部
在环境/harness 侧（门菜单、表征缺失、战斗表达、地图规模），不在
"模型算不对空间"。

## 关键工程事实（本阶段新钉死）

1. **gymnasium `reset(seed=)` 不控制 NetHack 引擎 RNG**：同 seed 两次 reset
   布局不同。必须用 MiniHack 构造参数 `gym.make(id, seeds=[k])` + 每局一建。
2. **出生格 glyph 被 '@' 遮挡**：Room-5x5 出生在 '<' 上；KeyRoom 出口渲染为
   '<' 而 '>' 从不渲染（10 seeds 核证）。
3. **KeyRoom 自动解锁在本构建失效**：`key_in_inventory("key")` 大小写敏感
   匹配 "The Master Key of Thievery" 永不命中；apply 菜单答案不在受限动作
   空间内；菜单打开时 chars 显示菜单文本而非地图。
4. **Sink-Fixed 的水槽 glyph 在 chars 里从不渲染**（3 seeds×80 步核证）。
5. resume 去重键必须含 seed（(mode,task,ep) 会撞不同轮次的同任务局）。
6. **提示词里的 HP 一直是错的**（2026-12-24 发现并修复）：`render_observation` 读的是状态向量的第 9、10 槽（分数、HP），不是第 10、11 槽（HP、上限），所以每一步都显示 "HP: 0/16"。本报告所有 LLM 局都带着这条错误观测；已测任务里没有依赖 HP 的决策，已记的分数不受影响，但此后的局提示词不完全相同。回归测试 `tests/test_nethack_observation.py` 对着 NLE 自带的 `NLE_BL_*` 常量钉槽位。
7. **任务配置的目标字符要对着实测的渲染核对**（见文末 WoD 的根因）：`probe_glyphs.py` 让替身回 `go`、看导航器找不找得到每个任务配置里的目标。

## 复现命令

```bash
PY=/opt/homebrew/Caskroom/miniforge/base/envs/py312/bin/python
$PY experiments/nethack-modes-20261223/verify_calc_offline.py   # 离线 27 局，无 API
$PY experiments/nethack-modes-20261223/analyze.py               # 逐步归因 + 账本
$PY experiments/nethack-modes-20261223/run_modes.py --brain llm --modes calc \
    --tasks MiniHack-Wield-Fixed-v0 --episodes 4 --base-seed 2100
$PY experiments/nethack-modes-20261223/run_modes.py --brain scripted \
    --modes calc --episodes 2 --base-seed 2500 --tasks <族 id>
```

## 局限（照实）

- 每族普查 2 局是下界（PASS 判定稳健，FAIL 可能含布局运气——Corridor 的
  2/4 三模式打平即例证）。
- 对照矩阵与普查共用 seeds 2300/2400 段，与 pilot（2100/2200）不同段；
  跨段布局不可逐局配对。
- ClosedDoor/Corridor 的败局暴露 nav 前沿探索的缺口（门后地图未知时
  前沿死亡→nav 闲置）；修复属 Phase C 候选，未在本预算内做。
- Eat 的 4/4×3 模式与 2026-10-28 "8/8" 及其后 "0/4 重跑" 的摇摆说明该族
  对 seed/预算敏感——本次 12 局（4×3 模式）是当前最可信的读数。

## 编排者核实（2026-12-24，合并前）

用已入库的 `results-modes.jsonl` / `steps-modes.jsonl` 独立重算（不经过 `analyze.py`）：

| 项 | 报告写的 | 重算结果 |
|---|---|---|
| 三模式对照 @4096（Wield / Eat / Room-5x5 / Corridor-R2；seeds 2300–2303；每局 ≤60 步） | 3/4·0/4·0/4；4/4 ×3；4/4 ×3；2/4 ×3 | **一致**。48 个不同的（任务, 模式, seed），零无效，`model_failed_steps` 合计 0 |
| Wield perception 的步数归因 | "179/240 步解析成功" | 179 步解析成功**属实**；分母是 271 步（4 局的实际步数，不是 4×60 的上限），其中 71 步 raw 为空、21 步解析失败。fewshot：252 步里 197 步解析成功，同样 0/4 |
| 实际执行的 LLM 局数 | 74（"余 10"） | **78，余 6**。Eat calc@4096 的 4 局在续跑键修复（`53f3458`）之前被完整跑了两遍（run_id `…025402` 与 `…025620` 各有逐步记录和耗时）。不同的（任务, 模式, seed）仍是 74 个 |
| pilot@1024 | "220 步里 19% raw 为空"；"18/20 胜" | 282 步里 **49 步（17%）** raw 为空；**17/20 胜**（Wield 3/4、ClosedDoor 0/2，其余 7 族各 2/2） |

**对"窗口从 3/16 扩到 11/16"的限定**：这不是同口径比较。

1. perception@4096 只测了 4 族。其中 Eat、Room-5x5（4/4）与 Corridor-R2（2/4）在 perception 下结果相同，不属于 calc 带来的翻转；TL;DR 第 1 条把它们算进"新增翻转 8 族"是错的。
2. calc 侧 11 个有胜局的族，证据口径混杂：4 族有 @4096 对照（Wield、Eat、Room-5x5、Corridor-R2），4 族只有 @1024 的 LLM 局（Zap、Wear、PutOn、Read），3 族是 @1024 LLM 加零调用的 scripted 局（Room-Trap、MazeWalk-Mapped、MazeWalk-9x9）。
3. 其余 12 族没有 perception@4096 对照——Zap/Wear/PutOn/Read 在 4096 的 perception 下能不能过，未测。

站得住的同口径结论是 TL;DR 第 2、3 条：Wield 上 calc 必要（空间计算），Eat/Room/Corridor 上三模式无差别。"calc 下 16 个实测族里 11 族至少 1 局胜"可以当描述引用，不能写成相对 perception 的增益。

台账行按这个口径写在 BENCHES.md 的 NetHack 节（2026-12-24"MiniHack 决策模式三模式对照"），没有采用下面那条行建议。

## 编排者补充实验：其余族的同 seed 两模式对照（预注册，开跑前写，2026-12-24）

缺的是同口径比较：除 Wield / Eat / Room-5x5 / Corridor-R2 外，其余族只有 calc 的证据，其中 Zap / Wear / PutOn / Read 只有 @1024 的 LLM 局。本实验在 `max_tokens=4096` 下、同 seed 配对地跑 calc 与 perception（输出在 `control4096/`）：

- 物品链四族 Zap / Wear / PutOn / Read：两种模式 × seeds 2600–2603，共 32 局。
- 纯导航三族 Room-Trap / MazeWalk-Mapped / MazeWalk-9x9：两种模式 × seeds 2600–2601，共 12 局。
- ClosedDoor / WoD：perception × seeds 2400–2401，共 4 局（calc 在这两个 seed 上已有 @4096 记录，全败）。KeyRoom 是环境缺陷，不跑。
- 共 48 局，每局 ≤60 步。

读法（按族，不做汇总"窗口"）：calc 胜局数减 perception 胜局数 ≥ 2 记"calc 在该族必要"；两模式都接近全胜记"模型 4096 下自己能做"；都全败记"两模式都解决不了"。n=2 或 4，不宣称显著性。

### 结果（2026-12-24；48 局，零无效，`max_tokens` 全 4096，每局 ≤60 步）

新跑的 48 局是 48 个不同的（任务, 模式, seed），`model_failed_steps` 合计 0。证据：`control4096/results-modes.jsonl`（局）与 `control4096/steps-modes.jsonl`（476 步），运行日志 `control4096-itemchains.log` / `control4096-nav.log` / `control4096-failures.log`。下表里 ClosedDoor / WoD 的 calc 两行取自上文普查的 @4096 局（seeds 2400–2401，`results-modes.jsonl`），不是本次新跑。

| 族 | seeds | calc | perception | 读法 |
|---|---|---|---|---|
| Zap-Fixed | 2600–2603 | 4/4 | 4/4 | 模型 4096 下自己能做 |
| Wear-Fixed | 2600–2603 | 4/4 | 4/4 | 同上 |
| PutOn-Fixed | 2600–2603 | 4/4 | 4/4 | 同上 |
| Read-Fixed | 2600–2603 | 4/4 | 4/4 | 同上 |
| Room-Trap-5x5 | 2600–2601 | 2/2 | 2/2 | 同上 |
| MazeWalk-Mapped-9x9 | 2600–2601 | 2/2 | 2/2 | 同上 |
| MazeWalk-9x9 | 2600–2601 | 2/2 | 1/2 | 差 +1，未达阈值（n=2） |
| ClosedDoor | 2400–2401 | 0/2 | 0/2 | 两模式都解决不了 |
| WoD-Easy-Restricted | 2400–2401 | 0/2 | 2/2 | perception 全胜、calc 全败，差 −2（n=2） |

预注册的读法只给"calc 占优"的那一头定了阈值，没有给 WoD 这种"perception 胜、calc 败"命名。它就是"calc 必要"的镜像，照实记在表里，同样不宣称显著性。

**把两次对照合起来看**（13 族、42 对同 seed 局，全部 @4096；`results-modes.jsonl` 的 2300–2303 段加上表）：calc 35 胜、perception 33 胜，42 对里 36 对结果相同。不同的 6 对是 Wield 三对（只有 calc 胜）、WoD 两对（只有 perception 胜）、MazeWalk-9x9 一对（只有 calc 胜）。

1. **物品链四族不需要 calc。** perception 在同 seed 下同样 4/4，胜局步数相当（Zap / Wear / Read 两模式都是 5–6 步；PutOn calc 5 步、perception 5–8 步），而且几乎每步解析成功（Zap / Wear / Read 零回退，PutOn 1 步）。TL;DR 第 1 条把 Zap / Wear / PutOn / Read 记作 calc 的"新增翻转"不成立：它们此前只在 @1024 的 calc 下测过，calc 在那里起的作用是替模型吸收空步（见"pilot@1024"），不是空间计算。
2. **calc 相对 perception 的必要性只在 Wield 上有证据**（3/4 对 0/4）。Eat、Room-5x5、Corridor-R2 与上表六个打平的族，两模式逐 seed 结果相同；Corridor-R2 四局里胜的是同两个 seed。
3. **calc 不是没有代价。** WoD 上 perception 4 步和 8 步通关，核心是 `zap` → `f` → `east`；calc 两局全败。步级日志里，calc 模式的模型几乎每步都回 `go`（seed 2400：6 步里 5 步；seed 2401：50 步里 42 步，另有 1 步 `open`、6 步空输出），一次 `zap` 也没发；导航器先 `explore`，随后 43 步停在 `no_target` 等待。日志能确定的是"模型把每一步都交给了导航器，导航器没有可去的目标"；"calc 模式的提示让模型不再自己出战术"是我对它的解释，没有单独验证。它是否与 CorridorBattle 的 pacifist 设定同一个缺口，也没有验证。
   **【更正 2026-12-24（离线回放之后，见下面"根因更正"）：这条不成立。WoD 上 calc 全败的原因是任务配置找错了字符——牛头人渲染为 `H`，配置写的是 `M`——不是 calc 模式的代价。上面"解释"的那一句也错了：模型不是不出战术，而是在按规则等 harness 行报目标，而那一行因为配置错误永远报不出来。】**
4. **ClosedDoor 两模式都 0/2。** perception 这边解析基本成功（120 步里 8 步 raw 为空），仍然走不到楼梯，缺口在导航器与表征（门后地图未知），换模式解决不了。

对"能力窗口表"的影响：那张表是 calc 单模式的普查，PASS 判定不变；但其中 Zap / Wear / PutOn / Read / Room-Trap / MazeWalk-Mapped 六族的 PASS 不能记在 calc 头上，perception 自己也过。有同 seed 对照的现在是 13 族；没有对照的是 KeyRoom（环境缺陷，没跑）、River 与 CorridorBattle（只有 scripted 局）。

### 加 seed 复核（预注册，开跑前写，2026-12-24）

上表只有两处模式间差异——WoD（perception 2/2 对 calc 0/2）与 MazeWalk-9x9（calc 多 1 胜），都只有 n=2。在 seeds 2700–2703 上给这两族各补 4 对：16 局，每局 ≤60 步，`max_tokens=4096`，输出在 `control4096-rep/`。读法与首测合并，每族 6 对，无效局不计：

- WoD：perception 胜局数减 calc 胜局数 ≥ 4 记"calc 在该族有害，复核成立"；2–3 记"方向保持，未达阈值"；≤ 1 记"首测的差异未复现"。
- MazeWalk-9x9：calc 胜局数减 perception 胜局数 ≥ 3 记"calc 在该族必要"；1–2 记"未达阈值"；≤ 0 记"首测的差异未复现"。

n 仍然很小，不宣称显著性。

### 根因更正（2026-12-24，离线回放，零调用）：WoD 的 calc 全败是配置错误

**上面"结果"第 3 条（"calc 不是没有代价"）不成立，更正如下。** `probe_wod.py`（输出 `probe_wod.txt`）把六局 calc 的 WoD（首测 seeds 2400–2401、复核 seeds 2700–2703）用一个每步都回 `go` 的替身离线重放。MiniHack 的布局与引擎随机数由构造 seed 钉住，六局的步数与导航器状态序列逐步一致（6 / 50 / 6 / 50 / 7 / 6 步）。

- **牛头人在这个环境里渲染为 `H`（NetHack 的人形怪），`TASK_CONFIGS` 里写的是 `M`。** 六局的观测里每一步都有 `H`（距离 8 → 1，同一行正东），`M` 从未出现。
- 导航器找的是 `M`，所以每一步都是 `explore`（或探索完之后的 `no_target`），给模型的那一行一直是 "no minotaur in sight; exploring -- next step: east"。
- calc 模式不给模型看地图，任务规则又写的是"**harness 行里出现牛头人时**回 `zap`，否则回 `go`"。模型照规则等一个不可能到来的信号；导航器的探索正好带着它迎着 `H` 走，四局在距离 1 时被杀，两局贴脸之后等了 43 步到上限。
- perception 的六局里 `H` 同样一直在地图上：5 局模型在它同排 3–8 格远时回 `zap` → `f` → `east` 打中；1 局（seed 2701）走到贴脸没有开火，被杀。
- 把配置改成找 `H` 后，harness 行在第 0 步就是 "the minotaur 'H' is 8 east of you (8 steps away); next step: east"（六个 seed 相同）。配置已改（`run_modes.py`，带注释）。
- 其余 18 个任务配置的目标字符用同样的办法核对过（`probe_glyphs.py` → `probe_glyphs.txt`：让替身回 `go`、看导航器找不找得到）：Wield、Eat、Room-5x5、Room-Trap、两个 MazeWalk、Zap、Wear、PutOn、Read、CorridorBattle、KeyRoom 的目标都被找到过；40 步内没找到的是 Corridor-R2、ClosedDoor、River、Quest-Easy（都是下楼梯 `>`，同字符在别的族上被找到过）、Sink（已知在这个构建里不渲染）和没有目标的 HideNSeek。只有 WoD 写错。

所以 WoD 上 calc 0/6 说的是：**calc 模式下模型只有 harness 行这一条感知通道，配置一错它就完全没有兜底**。它不是"calc 模式本身有害"的证据，也不能拿来和 perception 比空间能力。上文能力窗口表里对 WoD 的注记"M 未入视野即死亡"同样不对。

### 修复后的实测（预注册，开跑前写，2026-12-24）

配置改成找 `H` 之后，calc 模式在 WoD 上跑 6 局：seeds 2400、2401、2700–2703（与上面六局相同的布局），每局 ≤60 步，`max_tokens=4096`，输出在 `control4096-fix/`。读法：calc 胜局数 ≥ 4 记"全败由 glyph 配置错误解释，修正后与 perception 的 5/6 相当"；2–3 记"配置错误只解释一部分，交接另有缺口"；≤ 1 记"修正后仍输，glyph 不是主因"。

### 复核结果与修复后的实测结果（2026-12-24）

加 seed 复核 16 局，零无效（`control4096-rep/`）。与首测合并，每族 6 对：

| 族 | 首测 seeds 2400–2401（calc / perception） | 复核 seeds 2700–2703 | 合并 6 对 | 按预注册规则 |
|---|---|---|---|---|
| WoD-Easy-Restricted | 0/2 / 2/2 | 0/4 / 3/4 | 0 / 5 | perception 多 5 局，≥ 4：照规则记"calc 在该族有害，复核成立"。**判词照录，不当作结论**——见上面的根因：这是我方配置错误 |
| MazeWalk-9x9 | 2/2 / 1/2 | 4/4 / 1/4 | 6 / 2 | calc 多 4 局，≥ 3："calc 在该族必要" |

- MazeWalk-9x9：calc 六局 3–37 步通关。perception 的四局败局都是 60 步走不到，解析失败只有 0–3 步——动作格式没有问题，是暗迷宫里的导航执行缺口（与 Corridor-R3 在 4096 下的现象同类）；唯一赢的 seed 2703 用了 8 步。
- WoD perception 败的那局（seed 2701）走到贴脸没有开火，被杀（`probe_wod.txt` 的回放逐步可见）。

修复后的 calc 实测（配置找 `H`；seeds 2400、2401、2700–2703；6 局零无效；`control4096-fix/`）：**calc 5/6**。五局照规则 3–4 步通关：harness 行在第 0 步就报 found，`zap` → `f` → `east`。败的一局（seed 2702）射线没打中，牛头人随后离开视野，导航器报 `no_target`。按预注册规则（≥ 4）记"全败由 glyph 配置错误解释，修正后与 perception 的 5/6 相当"。

**把三批对照合起来看**（同 seed、全部 @4096；WoD 的 calc 用修复后的六局）：13 族、50 对，calc 44 胜、perception 37 胜，41 对结果相同。不同的 9 对：Wield 3 对只有 calc 胜，MazeWalk-9x9 4 对只有 calc 胜，WoD 各有 1 对（seed 2701 只有修复后的 calc 胜，seed 2702 只有 perception 胜）。按原始记录（WoD 的 calc 没修）是 calc 39 对 perception 37。

**现在能说的**：

1. calc 相对 perception 的必要性有两族证据——Wield（数格子）与 MazeWalk-9x9（暗迷宫导航）。
2. 其余 11 族两模式打平；物品链四族与 Room-Trap、MazeWalk-Mapped 在 4096 下模型自己就能做。
3. WoD 修复后两模式相当；修复前的 0/6 是配置错误。

## 给 BENCHES.md 的行建议（未采用——"对照 3/16 基线"与"18/20"两处见上面的核实；实际入账的行见 BENCHES.md）

```
| 2026-12-24 | MiniHack 16 族 calc/对照（glm-5.3-flash @4096，LLM 74 局+scripted 10 局） | calc 窗口 11/16 族 PASS（对照 3 基线 3/16）；三模式对照：Wield calc 3/4 vs perception 0/4（179 解析成功步仍输=空间归因）、Eat/Room 三模式全 4/4（1024 旧读法系 thinking 吃输出预算污染）、Corridor 三模式均 2/4（布局主导） | 空间计算放 harness 在空间密集任务上必要；导航类任务模型 @4096 可独算；calc 对输出退化有韧性（1024 pilot 19% 空步仍 18/20 胜） | experiments/nethack-modes-20261223/REPORT.md + results-modes.jsonl + analyze.py |
```
