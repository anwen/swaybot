# NetHack 决策模式统一 runner 与确定性导航模块（2026-12-23/24，A 阶段）

**命题**：把 2026-10-31 的一次性 hardcalc 结果（harness 算格子 7 步通关 Wield，
只留下 REPORT.md 文字和一份 run-wield-calc.log，**产出脚本从未入库**）变成
可复现的模块 + runner，然后用它回答悬而未决的问题：空间计算外包给代码
（calc 模式）后，glm-5.3-flash 的 MiniHack 能力窗口从 4/17 扩到多少。

**状态**：A 阶段（代码 + 离线验证）完成，**未调用任何 LLM API**。
B 阶段（LLM 实测）等待编排者放行与预算。

## 产出

| 文件 | 内容 |
|---|---|
| `benchmarks/nethack/navigation.py` | 纯 stdlib 确定性导航：可走性分类、8 向 BFS（节点上限）、相对方位→自然语言、Navigator（地图记忆 + 边界探索 + 失败格标记） |
| `benchmarks/nethack/adapter.py`（小改） | `make_env(seed=...)`：经 MiniHack 构造参数 `seeds=[seed]` 钉住每局布局（见下"新踩的坑"）；顺手清了 lint |
| `run_modes.py` | 统一 runner：perception / perception_fewshot / calc / codemode 四模式共用同一套环境步进与记账；append-only JSONL（episode 按 (mode,task,ep) 去重，可断点续跑）；codemode 沙箱复用 nethack-20261028 的 `_run_code`/`CODE_TEMPLATE`（只读 import）；`--brain scripted` 完全离线 |
| `verify_calc_offline.py` + `verify_calc_offline.log` + `results-verify-offline.jsonl` | 离线验证：脚本化假 brain 走 calc 模式跑真实环境，逐步日志落盘 |
| `probe_env.py` / `probe_env.txt` | 可走性符号普查（每方向每符号独立 reset 实测 landed 与否） |
| `probe_nav.py` / `probe_nav.txt` | 纯 BFS agent（无 LLM）在各任务真实布局上的可达性验证 |
| `probe_detail.py` | HideNSeek '#' 走廊 no-land 的逐局诊断工具 |
| `tests/test_nethack_navigation.py` (31 项) | 合成网格单元测试：方向表与 adapter 一致性、BFS 绕障/上限/确定性、Navigator 状态机（found/on_target/explore/no_target、mark_blocked 绕行） |
| `tests/test_nethack_calc_env.py` (4 项) | 真实环境门控测试（缺 minihack 优雅 skip）：Wield/Eat/Corridor/Room 脚本化通关 + per-seed 布局确定性 |

## 可走性表的经验依据（probe_env.txt，8 方向 × 6 reset/方向，逐 probe 独立 reset）

| 判定 | 符号 | 证据 |
|---|---|---|
| 可走 | `.` 地板 | 11 任务全部 100% landed |
| 可走 | `#` 走廊 | HideNSeek 6/10 landed（no-land 疑为隐形怪占格——由运行时 mark_blocked 兜底）；Sink 100% |
| 可走 | `` ` `` 河面 | River-Narrow 4/4 landed |
| 可走 | `>` 楼梯 | Room-Trap / Corridor stepping onto '>' 结束回合 r=+1.00 |
| 不可走 | `-` `|` 墙 | 0/23+ landed（`|` 在所有实测 MiniHack 任务里都是墙，不是开着的门） |
| 不可走 | `+` 关门 | 0/3 landed（需要 'open'——语义层决策） |
| 不可走 | `}` 水、`' '` 未知/实心岩、`0` 巨石、字母=怪 | 0 landed |
| 倾向可走 | 其他标点（家具类） | 恢复不对称：误判可走只损失一步（mark_blocked 学到），误判不可走无法恢复 |

## 新踩的坑（重要，影响所有后续 MiniHack 实验）

1. **gymnasium 的 `env.reset(seed=k)` 不控制 NetHack 引擎的布局 RNG**——同 seed
   两次 reset 布局不同（实测复现）。要钉住布局必须用 MiniHack **构造参数**
   `gym.make(id, seeds=[k])`（每局一建、局间互不影响，断点续跑也一致）。
   此前所有实验（含 20261028 全部 runner）布局序列都依赖 reset 顺序，不可复现单局。
2. **出生格下方的 glyph 被 '@' 遮住**：Room-5x5 出生在 '<'（上行梯）上，走开后
   '<' 才显现。楼梯目标必须只写 '>'，否则 BFS 会把 agent 带回出生点（实测复现）。
3. 每步 obs 的 chars 是**局部视野**（非全图），BFS 目标不可见时需要探索策略。

## 导航模块设计（对一次性 hardcalc 的泛化）

原 hardcalc 每步"算 dx/dy → 文字方位 + fallback 方向"，只在单房任务上手工成立。
navigation.py 在此基础上加了三件确定性的事：

- **地图记忆**：MiniHack 布局局内静态，已见格子按 glyph 记忆（' ' 邻接格=实心岩，
  其余 ' '=未观测；字母=怪不记忆）；
- **边界探索**：目标不可见/不可达时走向最近的已知可走且邻接未观测区的格子；
  无边界可走时走向 '+' 门邻格（把开门交给语义层）；
- **失败格标记**：某步未落地（隐形怪占格等）→ mark_blocked → 下一步 BFS 绕行。

## 离线验证（无 LLM，verify_calc_offline.log 可逐步复核）

脚本化 brain（按消息行做语义决策，同原 7 步局中模型的决策角色）× calc 模式 × 真实环境：

| 任务 | 局数 | 结果 | 步数 | 语义链 |
|---|---|---|---|---|
| Wield-Fixed | 3 局（seed 1000-1002） | **3/3 WIN** | 5 步 | nav,nav,pickup,w,slot-letter |
| Eat-v0 | 2 局 | **2/2 WIN** | 5 步 | nav×3,eat,y（与 REPORT 手动 5 步一致） |
| Corridor-R2 | 2 局 | **2/2 WIN** | 3 步 | 纯导航 |
| Room-5x5 | 2 局 | **2/2 WIN** | 4 步 | 纯导航 |
| MazeWalk-Mapped-9x9 | 2 局 | **2/2 WIN** | 7/3 步 | 纯导航 |
| MazeWalk-9x9（暗迷宫） | 2 局 | **2/2 WIN** | 28/6 步 | 纯导航（边界探索） |

13/13 全胜。Wield 语义链与原 7 步局一致（pickup→读到槽位→w→答槽位字母），
导航部分比原局更优（原局步 1-3 是模型的次优移动）。**一次性结果已变成
`$PY verify_calc_offline.py` 一条命令可复现的证据链。**

## 纯导航可达性普查（probe_nav.txt，每任务 8 布局，无 LLM）

| 任务 | 可达 | 平均步数 | 说明 |
|---|---|---|---|
| Wield / Eat / Room-5x5 / Room-Trap-5x5 / MazeWalk-Mapped | 8/8 | 2.0-5.8 | 目标在视野内，BFS 直达 |
| MazeWalk-9x9（暗迷宫） | 8/8 | 19.5 | 边界探索打通（普查 perception 模式 FAIL → 空间计算外包后可解） |
| Corridor-R2 | 5/8 | 6.8 | 3 局探索后仍未见 '>'（布局相关，calc+模型需补探索决策） |
| ClosedDoor / KeyRoom / River / Sink | 0/8 | - | 卡在语义门槛（开门/取钥匙/渡河/水槽交互）——正是 calc 模式里模型该接手的部分 |

解读：纯代码导航已把 **7/11 实测任务**的空间分量解决；剩余族的翻转依赖
calc 模式的语义决策（B 阶段实测对象）。

## 与旧结论的关系

- REPORT.md（2026-10-31）"harness 承担符号/空间计算，模型承担语义决策"——
  本阶段把该原则落实为可复用模块，并在 4 个任务族离线证明可行。
- "45% 解析失败是输出格式纪律问题，few-shot 预计可解"——perception_fewshot
  模式已实现（FEWSHOT_BLOCK），**预测本身留给 B 阶段验证**。

## B 阶段计划（待编排者批准）

见最终报告 D 节（对照矩阵 + 17 族普查 + 预算）。此目录的 runner/配置
已就绪：`--brain llm --modes perception perception_fewshot calc --tasks ...`。

## 局限（照实记录）

- calc 模式的导航不处理多阶段任务（KeyRoom 需先取钥匙后开门，当前 config
  单目标符号）；B 阶段如需 KeyRoom 翻转要加相位序列配置。
- `|` 被判为墙基于 3 个任务的实测；若某任务用 `|` 画开着的门，BFS 会绕行
  （mark_blocked 不适用——'|' 本来就不在可走集，表现为探索绕路而非卡死）。
- ExploreMaze/LavaCrossing/MultiRoom/Boxoban 未纳入 probe（gym 报错或地图
  需下载），census 的"不可用 3+"维持原状。
