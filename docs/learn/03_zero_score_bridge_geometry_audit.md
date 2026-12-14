# 03 — 全战役 0 分关与动态裂地 275 坠落的纯几何根因审计报告（v4.11）

> **关联版本**：v4.11（基于 `fcea6f3` 之后的 5 轮实机假设-修复-验证闭环）
> **关联 Bug**：`B46`–`B53`（[05_HISTORY_AND_EVOLUTION.md](../05_HISTORY_AND_EVOLUTION.md)）
> **实机验收**：`a100` 隔离沙箱同一最终版 `OC2StateBridge.dll`，**12/12 全通过**（全部 9 个 0 分关 + 3 个非回归关）；本地 `dotnet build` **0 警告 / 0 错误**，`pytest oc2_rl/tests` **37/37 通过**。
> **最后更新**：2026-12-15

---

## 0. TL;DR

在 `u1250`–`u3586`（22M 步）旧版全战役训练中，我们观察到两类最严重的异常：

1. **`s_dynamic_stage_02` 单局高达 275 次坠落**，且 `u1250` 后整体进步放缓；
2. **9 个高难关长期保持 0 出餐**：`s_wizard_school_3_4`、`s_space_6_2`、`s_sushi_5_1`、`s_balloon_6_4`、`s_balloon_2_2`、`MovingPlatform2`、`MovingPlatform3`、`MovingPlatform4`、`MovingPlatform5`。

通过逐关进入真实 headless Linux Unity 引擎执行物理探针与端到端轨迹审计，我们剥离出 **13 处纯几何 / 纯物理 / 控制论层面的真 Bug**（分属 `s_dynamic_stage_02` R1–R5/F1–F3 与 0 分关 4 轮迭代修复），**100% 遵循 *The Bitter Lesson***（零关卡名硬编码、零菜谱启发式）：

- **动态裂地防坠**：`s_dynamic_stage_02` 180 步随机合法策略由基线 **275 坠落/局**降至 **`falls = 0, incap = 0.00%`**；
- **全量 0 分关物理通道打通**：9 个 0 分关 + 3 个非回归关（`s_wizard_3_3`、`s_wizard_5_5`、`s_dynamic_stage_02`）全部 **12/12 实机 PASS**；
- **清晰划定剩余瓶颈**：Bridge 物理/几何障碍已清零；剩余 `MovingPlatform2`（无站点摆渡船空手登船）与 `MovingPlatform3`（9–10 步绕外圈 U 型驾驶）明确归类为纯 RL 长视野稀疏探索难题，而非物理 Bug。

---

## 1. 现象

旧版训练（pre-`fcea6f3` DLL，跑至 `upd 3586 / 22M` 步）在监控面板中暴露出两条明显信号：

1. **`s_dynamic_stage_02` 坠落风暴**：单局坠落高达 `275` 次，尽管全局已启用 `IsPointOpenChasm` 零半径悬崖护栏与动量刹车。
2. **9 个 0 分关占用大量 PLR 采样率**：
   - `MovingPlatform2/3/4/5`（合计 `13.3%` 采样）均停留在 `score = -150, del = 0.00, succ = 0%`；
   - `s_wizard_school_3_4`（`3.9%` 采样）`score = -149, del = 0.00, succ = 1%`；
   - `s_balloon_6_4`、`s_space_6_2`、`s_sushi_5_1`、`s_balloon_2_2` 均 `del = 0.00, succ = 0%`。

---

## 2. 复现与根因剖析

### 2.1 `s_dynamic_stage_02` 275 坠落（R1–R5 & F1–F3）

进入真实 Unity 追踪逐帧坐标、碰撞体与刚体速度后，定位出 5 个叠加物理根因：

| 编号 | 物理根因 | 实机机理 |
| :--- | :--- | :--- |
| **R1** | **窄缝桥接过宽（`0.90m`）放过 `0.61–0.65m` 真河缝** | Overcooked! 2 厨师胶囊半径 `0.40m`（直径 `0.80m`）；在 `0.61–0.65m` 宽河缝中，半球底端下沉 `≥ 0.16m` 撞上 `53°` 陡唇滑入浅层 `KillPlaneWater`（`y = -0.35m`），原 `0.90m` 桥接阈值误判为可安全跨越的拼接缝。 |
| **R2** | **移动浮筏缺少伽利略相对运动前瞻** | `s_dynamic_stage_02` 含多块高速滑动的独立 `GridManager`（`±3 m/s`）；静止快照下探针看到"当前有地板"，但 0.16–0.26s 后落脚点已被浮筏拖走，厨师一脚踏空落水。 |
| **R3** | **斜向贴墙滑行（Wall-Slide）甩出悬崖角** | 圆形胶囊以斜角撞上近悬崖的栏杆/柜台时，PhysX 将法向分量投影成切向滑行速度 `slide = dir - (dir·n)n`，原直线探针在墙壁处截断后未校验切向滑出轨迹。 |
| **R4** | **缝中反推刹车 + 重生隐形态假恢复** | 跨窄拼接缝中段时 `!hasExactHere` 触发反推刹车将胶囊悬停在浅层杀伤水面上方；同时 `ClientPlayerRespawnBehaviour.DeactivateAndMove()` 将隐形厨师传回 `y=0` 时仍保留大向下速度，未查 `m_bRespawning / IsRespawning` 导致假恢复、重复计坠落与假 `is_piloting`。 |
| **R5** | **动量刹车未扣除自身移动平台的牵连速度** | 静止站在移动浮筏上时世界速度 `WorldVelXZ ≈ 3 m/s` 被误当成厨师自身冲刺速度，触发误刹车甚至把厨师推下浮筏。 |

### 2.2 9 个 0 分关深挖与 4 轮实机回归抓出的隐藏 Bug

在部署 `fcea6f3` + R1–R5/F1–F3 后，逐一对全部 9 个 0 分关做实机端到端操作验证，暴露出 8 个独立物理/寻路/控制论根因（其中 5 个是在“修复 → 复测”闭环中被实机回归抓出的次生或隐藏问题）：

| 编号 | 暴露关卡 | 现象 | 根本原因 |
| :--- | :--- | :--- | :--- |
| **Z1** | `s_wizard_school_3_4` | 去二楼面粉箱在西侧楼梯 20 步无限折返死循环 | `PlanLocalAStar` 到达 `±5.95m` 窗口边界截断（`clippedAtWindow`）后强行置 `PathReachedGoal = true`，屏蔽了全局可达图 `TryPlanReachPath`，导致贪心欧氏直线反复冲向错侧楼梯死胡同。 |
| **Z2** | `s_wizard_school_3_4` | 3 个传送门标为合法（`p_int != 0`），选中即 0.08s 卡死 | 3 个传送门均位于实心高墙后方（`ego_grid fl=34`，且背后是虚空 `fl=8`）；可达性泛洪与掩码仅检查距离未检查 `DistanceToSolidBarrier` 门口直通性。 |
| **Z3** | `s_wizard_school_3_4` 等陡楼梯关 | 爬坡顶触发 `Dash` 直接抛飞腾空 | `IsSafeDashPath` 未检查沿程高度梯度，允许在陡峭楼梯顶以 `18 m/s` 冲刺起飞。 |
| **Z4** | `s_space_6_2` *(复测暴露)* | 移除 `clippedAtWindow` 后，过 22.15m 消失桥时贴东侧悬崖边缘乒乓弹墙（`[23.38,12.54] ↔ [23.24,12.08]`） | 原 `TryPlanReachPath` 无权 BFS 紧贴悬崖边一格走最短路，触发 `CliffGuard` 侧肩保护反向弹回。 |
| **Z5** | `MovingPlatform3` *(复测暴露)* | 隔 1.5m 开放鸿沟的 `Cheese`（`z=-3.65`）仍报 `p_int != 0`，破坏不变量 #21 | `IsReachableFor` 调用 `CellsNearSigned` 时未开启 `checkChasm = true`（`!IsGoalAcrossOpenChasm`），掩码放行但执行器拒斥。 |
| **Z6** | `s_wizard_3_3` *(复测暴露)* | 传送跨过 `max_dt=1.0s` 边界后，落地新楼层被当成未完成任务重新走回传送门 | 单步内 `t.PrevPos` 在新宏步重置，跨越宏步边界的传送瞬间位移未被记录。 |
| **Z7** | `s_wizard_school_3_4` & `s_wizard_5_5` *(复测暴露)* | 2m 宽双侧悬崖楼梯上出现 `±6 m/s`（`0.48m`）25Hz 左右极限环剧烈震荡；下楼偶发拐角卡死 | **控制论根因**：Unity 地面输入是速度给定（2 帧即达 `±6 m/s`）；`TryApplyMomentumBrake` 在窄楼梯输出 `-1.0` 全力反推直接把厨师加速到 `-6 m/s` 冲向对侧悬崖，形成无限往复极限环。此外零半径中心射线检测不到 `0.40m` 胶囊斜撞栏杆角。 |
| **Z8** | `s_wizard_5_5` *(复测暴露)* | 厨师健康冲上楼梯（`y: 0.41 → 2.63 → 2.0`）并完成传送，却在楼梯顶报 1 帧假 `ss=falling` | 陡楼梯上行垂直分速度（`vy = +4.59 m/s`）把厨师自然抛起 `0.6–1.3m`，落回 `y=2.0` 实心地面瞬间 `vy < -3.5 m/s` 且 `!grounded`，原零半径 `TrySnapToFloor(<=1.25m)` 漏检引发假坠落误判。 |

---

## 3. 物理 / 几何与控制论修复方案

所有改动严格限于 `mod/OC2StateBridge/src/{StateExtractor,SkillExecutor}/` 下 9 个 C# 文件，**零关卡名、零配方特判**：

1. **精确窄缝与伽利略动态地板防坠** — [StateExtractor.PhysicsProbes.cs](../../mod/OC2StateBridge/src/StateExtractor/StateExtractor.PhysicsProbes.cs)、[SkillExecutor.CliffGuard.cs](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.CliffGuard.cs)
   - `IsBridgedNarrowSeam` 改为 `0.10m` 细步扫描，最大桥接间隙收紧至 **`≤ 0.52m`**（胶囊半径 `0.40m` 下静态下沉 `≤ 0.09m`），安全跨过所有对接浮桥/摆渡缝（`0.25–0.44m`），同时 100% 拦住 `0.61–0.65m` 真河缝；
   - 新增动态 `GridManager` 速度追踪（`UpdateDynamicGridMotion` / `GetChefFloorMotion`）与 `IsPointOpenChasmMoving` 伽利略相对位移前瞻，并在 `TryApplyMomentumBrake` 中使用相对速度 `WorldVelXZ - selfFVel` 消除站稳移动平台时的误刹车；
   - `IsSafeStepDirection` 新增 2D 墙壁切向滑行守卫（`slide = dir - (dir·n)n`），阻止斜撞墙角滑下悬崖；
   - 跨窄拼接缝中段且前方有实心地面时跳过反推刹车；`IsChefIncapacitated` 接入引擎权威 `m_bRespawning / IsRespawning`。
2. **全局居中裕度 Dijkstra + 取消窗口截断抢占** — [SkillExecutor.Navigation.cs](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.Navigation.cs)、[StateExtractor.Reachability.cs](../../mod/OC2StateBridge/src/StateExtractor/StateExtractor.Reachability.cs)
   - 本地 `15×15` A\* 未真正抵达目标时一律优先走全局 `TryPlanReachPath`，`localClipped` 仅作全局无路时的最后兜底；
   - 删除重复无权 BFS，统一为单次零 PhysX Dijkstra，对邻接缺失地板/墙体的边界格施加纯几何居中裕度代价（`+0.85 * miss4 + 0.20 * missDiag`），路径自动贴近桥面/楼梯中轴线。
3. **传送门实墙直通校验、跨沟掩码同源与跨步传送追踪** — [StateExtractor.Reachability.cs](../../mod/OC2StateBridge/src/StateExtractor/StateExtractor.Reachability.cs)、[StateExtractor.ActionMasks.cs](../../mod/OC2StateBridge/src/StateExtractor/StateExtractor.ActionMasks.cs)、[SkillExecutor.StepChef.cs](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.StepChef.cs)
   - `HasClearPortalEntryFromCell` / `FindWalkablePortalEntryCell` / `IsPlayerPortalReachableFor` 作为唯一真源，要求 `1.35m` 内存在且 `DistanceToSolidBarrier` 无实心墙阻隔的走入格；
   - `IsReachableFor` 统一开启 `checkChasm = true`（`!IsGoalAcrossOpenChasm`），保证动作掩码与执行器严格一致；
   - `SkillExecutor` 跨宏步维护 `_wasTeleporting[2]` 与 `_teleportStartPos[2]`，确保跨 `max_dt` 传送落地即正确报 `done`。
4. **阻尼动量刹车、陡坡禁 Dash、胶囊拐角滑行与楼梯腾空守卫** — [SkillExecutor.CliffGuard.cs](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.CliffGuard.cs)、[SkillExecutor.Navigation.cs](../../mod/OC2StateBridge/src/SkillExecutor/SkillExecutor.Navigation.cs)、[StateExtractor.PhysicsProbes.cs](../../mod/OC2StateBridge/src/StateExtractor/StateExtractor.PhysicsProbes.cs)
   - `TryApplyMomentumBrake` 在非紧急临边或双侧悬崖（`!immDanger || revFarChasm`）时改为精确零速停稳 `(0, 0)`，在高速传送带上改为精确抵消带速 `-tv / runSpd`，仅在 `0.65m` 紧急临崖或 `> 6.8 m/s` 冲刺且后方安全时施加 `0.60–0.85` 适度反推，彻底根除 `±6 m/s` 极限环震荡；
   - `IsSafeDashPath` 限制沿程高差 `|fy - prevY| <= 0.22m && |fy - baseY| <= 0.35m`；
   - `NavigateToward` 在 `StallTimer >= 0.18s` 时沿墙切向或 `±0.30m` 胶囊肩宽无遮挡且悬崖安全的偏转角滑行脱困；
   - `HasSafeFloorBeneath`（`0.18m` 球扫向下 `2.25m`，排除下沉板与 `RespawnCollider`）消除陡楼梯冲顶自然腾空的假 `ss=falling`。

---

## 4. 最终版 DLL 12/12 全量实机验收矩阵

使用同一份最终版 `OC2StateBridge.dll`（本地 `dotnet build -c Release` 0 警告 0 错误，`pytest` 37/37 通过）在 `a100` 隔离沙箱端到端实机验证：

| # | 类别 | 关卡 | 最终版 DLL 实机观测 | 结果 |
| :-: | :--- | :--- | :--- | :-: |
| 1 | 0 分关 | `s_wizard_school_3_4` | 3 墙后传送门全 `p_int=0`；3 步上楼拿 `Flour` → 下楼进碗与 `Egg` 混合（`mix_prog=0.92`），**0 坠落 0 卡顿** | **PASS** |
| 2 | 0 分关 | `s_space_6_2` | 6 步居中直穿 22.15m 消失桥拿到 `Carrot`（`ss=done`），**0 坠落** | **PASS** |
| 3 | 0 分关 | `MovingPlatform3` | 隔沟 `Cheese` `p_int=0` 拒斥；`+Z` 齐平停靠后 1 步（0.96s）拿 `Bun`，`erc=[18,18]→[20,20]`，**0 坠落** | **PASS** |
| 4 | 0 分关 | `MovingPlatform2` | P0 登船 + P1 操盘 SE 终端 `-Z` 渡至西南岛，拿取原料，`erc=[10,0]→[14,0]`，**0 坠落** | **PASS** |
| 5 | 0 分关 | `MovingPlatform4` | 操盘靠岸后拿取 `SushiRice`，`erc=[10,1]→[18,1]`，**0 坠落** | **PASS** |
| 6 | 0 分关 | `MovingPlatform5` | 操盘靠岸后拿取 `Mushroom`，`erc=[1,1]→[5,5]`，**0 坠落** | **PASS** |
| 7 | 0 分关 | `s_sushi_5_1` | 4 方向传送带观测齐备；北开关 `done`；移动带取 `Flour+Egg` 混合成功（`ent[58]=0.5`，2 烤盘 2 烤箱） | **PASS** |
| 8 | 0 分关 | `s_balloon_6_4` | 跨层/动平台取 `Flour+Egg` 混合成功（`mix_prog=0.88`），**0 坠落** | **PASS** |
| 9 | 0 分关 | `s_balloon_2_2` | 双向摆渡台传递全通（`p0_placed=True, p1_placed=True, p1_picked_plate=True`） | **PASS** |
| 10 | 非回归 | `s_wizard_3_3` | 传送至二楼 `[14.4, 2.02, -4.1]`，`ss=done`，零折返，**0 坠落** | **PASS** |
| 11 | 非回归 | `s_wizard_5_5` | 爬楼梯零震荡、零假 `falling`，顺利传送至 `[28.8, 2.0, -2.9]`（`ss=done`），**0 坠落** | **PASS** |
| 12 | 非回归 | `s_dynamic_stage_02` | 180 步随机合法策略：**`falls = 0`，`incap_pct = 0.00%`**（旧版基线 275 坠落/局） | **PASS** |

---

## 5. Bitter Lesson 边界审计与残留风险

- **严格符合 *The Bitter Lesson***：所有 13 处修复全部基于通用几何碰撞（胶囊半径 `0.40m`、射线与球扫）、刚体相对运动学（伽利略变换）与经典控制阻尼（避免速度给定环极限振荡），未向策略或环境注入任何关卡特判、菜谱顺序或人工经验。
- **残留的纯 RL 长视野探索难点**（后续观察新从零训练曲线，再决定是否做纯通用能力增强）：
  1. **`MovingPlatform2`**：空渡船甲板上无交互站点，空手厨师需连续 `OP_RAW_MOVE` 绕过 `[7.2, 6.0]` 柜台登船后 `WAIT` 等队友开船；若从零重训后仍卡在 0 分，可评估通用的 `platform` 指针走入（无需关卡特判）。
  2. **`MovingPlatform3`**：后排原料箱需连续 9–10 步绕外圈 U 型驾驶（`(-X)×3 → (-Z)×4 → (+X)×3 → (+Z)×1`），前 8 步 `ever_reach_core` 全程持平，对 PPO 探索仍是硬骨头。
  3. **跨全战役从零训练的吞吐与稳定性监控**：72 路并发（18 OS 分片）在 `128 GiB` 容器上稳态内存约 `60–80 GiB`，需配合每小时自动巡检盯紧 `rss`、活跃 Unity 进程数、Gate C 指标与 `rc=-11` 重置率。
