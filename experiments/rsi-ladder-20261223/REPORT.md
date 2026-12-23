# RSI 难度阶梯：多代自我改进 + 留出对照（2026-12-23 起）

**命题**：在确有提升空间（成功率既非 0 也非 1）的任务族上，多代累积经验、
每代留出对照的 RSI 循环能否产生可测增益？既有证据的缺口：tau3 telecom 四代
驱动器 gen1 即饱和（域无提升空间）；NetHack Room-5x5 只有单代单任务族
（1/4→4/4）。

**状态：A 阶段完成（驱动器 + 离线验证 + 联网冒烟），B 阶段未开始，
等编排者给预算后再跑。**本文所有数字均可由入库脚本 + 结果文件复现。

## 设计

- **难度阶梯**（4 级，全部用本地 gym 注册表离线核实存在）：
  1. `MiniHack-Room-5x5-v0`（底部：历史基线 1/4，"有时能过"带）
  2. `MiniHack-Room-15x15-v0`（同机制、更长导航）
  3. `MiniHack-Corridor-R2-v0`（走廊精确导航）
  4. `MiniHack-Corridor-R3-v0`（更长走廊）
  - 候选中的 `Room-10x5` / `Room-Random-15x11` 不存在；替代阶梯由
    Room 尺寸（5x5→15x15）与 Corridor 长度（R2→R3）构成。真实存在的
    Room-Random-15x15 / Room-Trap-5x5 / MazeWalk-Mapped-9x9 为试点备选。
- **每代 g**：学习臂在 L(g-1) 上跑 L 局（带累积记忆注入）；每局结束提取
  ≤2 条规则（LLMBrain → MemoryStore，`add()` 佐证合并）→ 重投影 guidance
  （credibility 降序，上限 24 条活规则，沿用 run_rsi.py 约定）；然后在
  **留出级 L(g)** 上跑 T 局测试臂（带记忆）与 T 局对照臂（不带记忆），
  **两臂交错**（test0, ctrl0, test1, ctrl1 …）抵消漂移；temperature=0。
- **记账**：append-only JSONL，按 (gen, arm, task, ep) 去重、可断点续跑；
  每局记录 成功/步数/解析失败步数/模型调用失败步数/invalid/attempt/事件。
- **无效局规则**（编排者 2026-12-24 约定）：模型调用彻底失败的步
  （`metadata["model_failed"]`，或本分支尚未合并 06f5b59 时的等价信号
  ——generate() 返回 None 导致 think() 回退 echo/done 且消息含
  "LLM call failed"）计为基础设施失败；一局内出现过即 invalid，
  不计任何臂分母，重跑最多 2 次。**解析失败是模型自己的输出纪律问题，
  属有效失败，照常计分。**`call_info["error"]` 不作判据（重试成功后
  不清除）。
- **规则账本**：`*-ledger.jsonl` 记录每条规则的 credibility、是否被佐证
  （corroborated tag）、出现在哪些代的 guidance 投影里、是否从未被投影。

## A 阶段结果

### 离线验证（FakeBrain，零联网）

`run_ladder.py --offline-test` 三段全过（证据在 `offline/`，已入库）：

1. **happy path**：gen1 在 L0 学 2 局 → 每局提取 2 条占位规则 → MemoryStore
   → guidance 165 字符 → 注入断言全对：learn ep0 提示词无规则（规则尚不存在）、
   learn ep1 与留出 test 臂提示词含规则、**对照臂提示词确认无规则**、
   lesson brain 收到 transcript。
2. **无效局重跑**：第一次 learn 尝试注入 model_failed（mf=1）→ 行标
   invalid=true → 自动 attempt1 重跑成功且不重复提取。
3. **断点续跑**：同配置重放 → 0 新增行（按 gen/arm/task/ep 去重生效）。

### 联网冒烟（真实 LLMBrain，5 次调用，预算 ≤15）

`run_ladder.py --smoke`，Room-5x5-v0，≤10 步：

- 局：**success=True，4 步通关**（reward=1.00），pf=0，mf=0，invalid=false。
- 提取：1 次真实 LLMBrain 调用返回 2 条规则（"小房间直奔目标方向重复走
  即可达标"、"中间步零奖励属正常，坚持直线路线勿中途换向"），写入
  `ladder-memory-smoke.json`，投影到 `ladder-memory-smoke-guidance.md`。
- 限流：未触发（模型层限流重试约定已由 main 的模型层处理，本分支合并后生效）。

### 交付物

- `run_ladder.py`：单一 runner（阶梯/局式循环、JSONL 记账、MemoryStore、
  guidance 投影、账本、三种模式 offline-test / smoke / 正式 ladder）。
- 分支 `agent/rsi-ladder`，本地提交，未推送（硬性约定）。

## B 阶段：4096 复试（2026-12-24，4 局，全部有效）——按规则停下

编排者决定（方案 C + 两臂统一 max_tokens=4096）后，正式跑前先复试：
Corridor-R2 ×2、Corridor-R3 ×2，与 1024 试点**同 seed**（571427055 /
1844367641 / 4099312884 / 1115487382 见行），逐局数据
（results-retest4096.jsonl，均带 max_tokens=4096 字段）：

| 级 | ep | seed | 结果 | steps | parse_fail | 其中 raw='' 空输出 |
|---|---|---|---|---|---|---|
| Corridor-R2 | 0 | 571427055 | **胜** | 3 | 0 | 0 |
| Corridor-R2 | 1 | 1844367641 | 负 | 60 | 1 | 1（step59） |
| Corridor-R3 | 0 | 4099312884 | 负 | 60 | **0** | **0** |
| Corridor-R3 | 1 | 1115487382 | 负 | 60 | **0** | **0** |

**判定：未过关 → 按约定停下**（规则要求 R2 至少 1 负 **且** R3 至少 1 胜；
实测 R2 1/2 有提升空间，但 R3 仍 0/2）。正式 27 局未启动，未换级、未加试点。
预算消耗：6（1024 试点）+ 4（4096 复试）= 10 / 37。

**与 1024 试点的归因更正**：max_tokens=4096 后空输出基本消失
（4 局共 1 步 empty_output vs 1024 试点 4 局共 89 步）——确认 R3 在 1024 下的
0/2 主要是 harness 参数问题。**但 4096 下 R3 仍 0/2，且两局 parse_fail=0、
total_reward 恰为 0.0**：模型每步都给出格式正确的动作，60 步内仍未走到楼梯。
Corridor-R3 的地板现在是**真实导航执行缺口**（长走廊寻路），不是输出纪律，
记忆规则可修复的迹象消失。Corridor-R2 的负局同理（仅末步 1 次空输出，
失败是 60 步没走到）。

**给编排者的数据要点**：若仍想用 C 阶梯跑正式，唯一带内 holdout 是
Corridor-R2（gen1/gen3 两代都只能用同族难度，gen3 无带内留出级）；
是否存在其他带内候选（Room-Random-15x15 / Room-Trap-15x15 /
Room-Monster-15x15 / HideNSeek / MazeWalk-Mapped-15x15 等）未测——
是否追加试点或缩减阶梯，请编排者决定。

## B 阶段：1024 试点（2026-12-24，6 局，全部有效；max_tokens=1024，历史记录）

seed 全部落盘（sha1 派生，见 results-pilot.jsonl），0 模型失败、断路器未触发：

| 级 | ep0 | ep1 | 带 | 判定 |
|---|---|---|---|---|
| Room-15x15 | 胜 18 步 (pf=1) | 胜 17 步 (pf=1) | **2/2** | 顶棚——按约定应换出 holdout 位 |
| Corridor-R2 | 胜 3 步 (pf=1) | 负 60 步 (pf=11) | **1/2** | 提升空间带——保留 |
| Corridor-R3 | 负 60 步 (pf=42) | 负 60 步 (pf=35) | **0/2** | 地板——按约定应换出 |

实测难度梯度：Room-15x15（2/2，~17.5 步）< Corridor-R2（1/2）< Corridor-R3（0/2）。

**机制发现**：Corridor-R3 两局 77/120 步 parse_fail 且 `raw=''`（空答案）——
在长走廊大地图提示词下，max_tokens=1024 的可见输出被 reasoning 吃空的
老问题重现（AGENTS.md thinking 陷阱）。这是 harness 参数而非模型能力；
若正式跑含 R3 级，应统一（两臂同等）提高到 4096 再开跑，否则空输出
噪声会淹没记忆效应。Corridor-R2 负局（11 次 parse_fail）同因但程度轻。

**阶梯定稿候选**（按"换备选级"规则，两个端点级都需要处置）：
- 方案 C（零额外预算，推荐）：Room-5x5 → Room-15x15 → Corridor-R2 →
  Corridor-R3，但接受 Room-15x15 作 holdout 只有步数信号（成功率顶棚）、
  Corridor-R3 大概率 test≈control≈0（其唯一活口是"空输出纪律"能否被
  规则修复）。gen2 holdout=Corridor-R2 是成功率信号的主射程。
- 方案 A（+4~6 试点局）：换成 Room-5x5 → Room-Random-15x15 →
  Corridor-R2 → Room-Monster-15x15（或 Trap-15x15），每个新 holdout 级
  先试点 2 局确认带内再进正式——总预算超 33，需编排者批准追加。

## B 阶段计划（正式跑，待编排者批准方案后执行）

1. 正式 3 代：L=3, T=3 → 每代 3 学习 + 3 测试 + 3 对照 = 9 局，
   3 代共 27 局 × ≤60 步，与试点合计 ≤ 33 局（方案 C）。
2. 信号：每代 (test − control) 留出成功率差、成功局平均步数、规则账本
   （含哪些规则实际出现在留出级提示词里）。n 很小，只报逐局数据，
   不宣称统计显著性。
3. 若正式跑全程对照≈测试：照实写，这就是结论。

## 边界与诚实务忘录

- 审计更正已吸收：Eat "8/8" 不稳定、Corridor-R2 冒烟 2/2 非稳定结论——
  阶梯定稿以 B 阶段自跑试点数据为准，不预设"哪级一定能过"。
- 本分支（agent/rsi-ladder，基于 f42b8c5）尚未含 main 近期提交
  （限流重试、model_failed 标记、审计更正等）；`_model_call_failed()`
  已按双约定实现，合并后两条信号并存、语义一致。集成由编排者处理。
- BENCHES.md 归编排者维护（本目录无权修改）；B 阶段出分后需补台账行。
