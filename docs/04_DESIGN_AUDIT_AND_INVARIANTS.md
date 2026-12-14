# 04 — 全 44 关机制覆盖、架构不变量与发版门禁

> **当前门禁基准**：v4.11（基于 `data/levels/*` 全部 44 关导出数据、Bridge 模块化重构与 12/12 真机全量闭环验收）
> **更新日期**：2026-12-15
> **相关文档**：[01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) · [02_RL_ALGORITHM_AND_CURRICULUM.md](./02_RL_ALGORITHM_AND_CURRICULUM.md) · [03_UNITY_BRIDGE_AND_INFRA.md](./03_UNITY_BRIDGE_AND_INFRA.md) · [learn/03_zero_score_bridge_geometry_audit.md](./learn/03_zero_score_bridge_geometry_audit.md)
> **历史档案**：代际缺陷复盘与历史 Bug 根因库（`B01`–`B53`）已独立归档至 [05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)。

---

## 1. 全 44 关核心机制覆盖矩阵

基于 `data/levels/` 下全部 **44 个真实导出关卡**的静态体检与真机验证，当前 v4.3 架构对全部 10 类极限关卡机制的覆盖保障如下：

| # | 机制类别 | 涉及真实关卡（数量） | 极端样本特征 | 当前架构实现保障 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **深渊与连续操盘移动平台** | `MovingPlatform2~5`（4 关） | `MP2` 含 4 个 `Terminal` 遥控对岸 2 块浮桥；`MP3` 含 8 食材 + 3 `GridManager` | `SkillExecutor` 全域零半径悬崖护栏（覆盖 A\* 与非操盘 `RAW_MOVE`，无路径即 `stalled`，动量急停 + `6.6m×2.2m` 冲刺包络）；`StateExtractor` 导出 `platforms[]` 与 `Terminal.exit_pos`；独立 `platform` Token + 操盘模式单出口掩码 + `curiosity[46..47]` `1.0m / 30°` D4 不变位姿变化 |
| **2** | **超多空台面 & 锅离灶台** | `s_sushi_1_4`, `s_city_h1`, `s_mine_2_5`, `MovingPlatform5` 等 | `1-4` 含 45 个普通台面、`h1` 含 39 个、`2-5` 含 37 个 | C# 导出精确 `host_id / host_kind / on_cooker` 与 `p_int / p_wrk / p_thr`；一格一动作去重；Tier 3 空台面按 3D 距离裁剪至 `K = 6`（持可抛物加 `≤ 2` 个仅抛掷远端台面）；未加热死锅好奇心严格为 `0`，已开煮半熟料离火/换锅保持不变性 |
| **3** | **超大规模传送带 & 方向开关** | `s_sushi_4_5`, `s_sushi_5_1`, `s_city_h8`, `s_rapids_4_2A`, `s_space_6_5_GTG` 等（7 关） | `4-5` 含 114 站（83 格传送带）；`5-1` 含 94 站（52 格传送带） | Tier 1B 仅放核心功能站（全 44 关最多 26 个），空传送带归 Tier 3 裁剪至 `K = 4`（占物传送带由 Tier 2 物品代表），全 44 关总 Token 恒 `≤ 68 < 96`；`ShouldUseButtonForInteract` 优先判 `SwitchStation / ClientSessionInteractable` 按 `USE` 键 |
| **4** | **玩家/物品双向传送门** | `s_wizard_3_3`, `s_wizard_5_5`, `s_wizard_school_3_4`（3 关） | `3-3` 含 4 门；`3-4` 含 3 门（跨高度差 `y = -0.76 ↔ +1.36`） | `TeleportalPlayerSender` 导航至 `m_teleportPoint` 中心走入，单帧水平位移 `> 2.5m` 立即早停报 `done`；`TeleportalAttachmentSender` 仅持物可放/可抛；无出口传送门由 C# 掩码直接屏蔽 |
| **5** | **内置烤炉 & 可烹饪容器箱（`prep_crate`）** | `s_wizard_3_1`, `3_2`, `s_mine_2_4~2_6`, `MovingPlatform3~5` 等（15 关） | `3-1` 开局无独立锅具，披萨生面团需先切再组装进内置 `Oven` | 精确去重仅在 `has_item == True` 且顶层物品已入 Tier 2 时屏蔽底层灶台，空烤炉直走 C# `CanHandlePlacement`（或离线仅接受厨具/`cookable_prep`）；好奇心先判 `is_workable` 再判 `is_utensil` 确保生面团正常计切菜；已装料 `PreparationContainer` 严格禁止 `THROW_AT` |
| **6** | **两阶段复合厨具（`Mixer → Oven/Steamer/Pan`）** | `s_balloon_6_4`, `s_space_6_2`, `s_sushi_5_1`, `s_wizard_school_3_4`, `s_city_h1~h8`（12 关） | `utensil_mixer_01` 同时具备 `mix_time` 与 `cook_time` | `StateExtractor` 精确区分 `mixing_station` 与各 `CookingStation` 类型，严格比对 `m_stationType == GetRequiredStationType()`；订单 Token `[44..51]` 用负号无损编码两阶段工序；`curiosity[33..34]` 分别按 `0.25` 步长量化并封顶 `1.0` |
| **7** | **动态地震裂地形关** | `s_dynamic_Stage_01/02/03`（3 关） | 回合中途街道裂开、台面移动、`02` 含 5 个 `GridManager` | 零静态网格架构：实时 `9×9 ego_grid` + 动态 `stations[]` + 零半径悬崖探针，原生无补丁兼容 |
| **8** | **传送带自动刷料机（`auto_spawners`）** | `s_sushi_4_1`, `s_sushi_5_1`, `s_city_h8`（3 关） | `h8` 无传统料箱，5 个 `TriggerAttachedSpawn` 在传送带刷料 | 所有活体生料作为 Tier 2 动态物品优先装入（不受 Tier 3 空传送带裁剪影响），完整可见、可抓取 |
| **9** | **薄墙阻断 & 多高度层** | `s_space_6_5_GTG`（12 处薄墙）, `s_city_h3`（8 处）, `s_wizard_school_3_4`（5 处）等（8 关） | 高低台与窄栏杆挡人但可隔空抛 | `ProbeCellFast`（半径 `0.24m`，v4.6）按真实 PhysX 障碍物探测 + `dy` 高度通道；`HasClearThrowLOS` 使用 Unity `Attachments` 层遮挡掩码（越过低台面与栏杆，忽略只挡玩家的隐形围栏）；Python 全程使用 `_dist3 = hypot(dx, dz) + 3|dy|` 避免跨楼层误排序 |
| **10** | **出餐口对齐、火灾与洗碗闭环** | 全部 44 关（37 关含洗碗，全 44 关可着火） | 2 格宽出餐口斜向接近易误放；失控火场可达 20+ 火点 | `ClientPlateStation` 禁用 `fallbackClose` 且持物严格匹配原生 `m_iHandlePlacement`；火点 Token 限流 `MAX_FIRES = 8` 且由 Tier-0 `fire` 独占 `OP_WORK` 灭火（燃烧站/物品掩码全禁）；脏盘入水槽才触发 `curiosity[40]`，火势不计好奇心 |

---

## 2. 不可违背的架构不变量

任何代码修改、重构或超参调整都**绝对禁止破坏以下任意一条不变量**：

### 2.1 Unity 真机与物理控制不变量

1. **真实 2P 本地合作**：必须通过 `SETUP_2P` 保证 `user_count >= 2`（严禁退回 1P 的 5× 切菜惩罚）。
2. **零冻结开局 & 零延迟输入钩子**：`round_active = flow.InRound && !TimeManager.IsPaused(Main)` 配合 `TickIntroSkip`；场景切换瞬间零延迟 `ForceRehook` 重挂 `ControlSchemeData`。
3. **切关零 PhysX 轮询**：场景卸载/加载等待期仅允许调用零 PhysX 的 `GET_STATUS`，严禁触发射线查询。
4. **物理时钟、结算宽限与服务端零滞后同步**：`SkillExecutor` 每帧同步推进 `ClientTime.m_fLocalRunningTime` 匹配游戏 `dt`，已触发交互的 `Phase 1/2` 享有 `+0.35s` 结算宽限且不被队友早停截断（固定 `2` settle 帧 = `0.16s` 再采样）；状态提取与掩码统一优先查 `ServerAttachStation` / `ServerInteractable` / `ServerPlayerAttachmentCarrier` 并配合 `_knownItemIds` 即时重扫，杜绝 Client 1 帧滞后与 0.3s 新生食材盲窗。
5. **全域纯几何防坠护栏（单一真值源，v4.11 升级）**：`SkillExecutor/SkillExecutor.CliffGuard.cs` 统一向 `NavigateToward`、近距伺服与非操盘 `OP_RAW_MOVE` 提供 `0.52m` 精确窄缝探地 + 2D 墙壁切向滑行守卫 + 伽利略移动地板前瞻 `IsPointOpenChasmMoving`、精确油门缩放的传送带前馈（`ComputeTravelatorCompensatedMove` + 合速度 `resDir` 校验）、伽利略相对速度**阻尼动量刹车**（双侧悬崖/非紧急态输出零速停稳，根除窄楼梯 `±6 m/s` 极限环震荡）、带坡度守卫的 `6.6m×2.2m` 真朝向冲刺包络与下沉地板逃逸，禁止 `wp = goalPos` 跨深渊盲走回退。*（注：`ApplyIdleSurvivalOrStop` 属于纯几何低层运动稳定反射，不含任何菜谱或关卡策略经验。）*
6. **原生高亮交互对齐**：持物仅匹配 `m_iHandlePlacement`，`ClientPlateStation` 与冲突高亮禁用 `fallbackClose`，高速（`> 1.8 m/s`）交互前先刹车 1 帧；`SwitchStation / ClientSessionInteractable` 优先按 `USE`；`TeleportalPlayerSender` 走入中心点。

### 2.2 观测与动作掩码不变量

7. **零静态网格 & 零食材哈希碰撞**：关卡内食材按确定性匿名槽 `IngSlot 0..7` 分配（全 44 关 0 碰撞）。
8. **4 级装填零截断 & 3D 距离排序**：核心功能站与活跃平台 100% 保留；火点上限 `MAX_FIRES = 8`；Tier-2 物品在构建 `item_host_ids` 之前完成预算截断，杜绝幽灵去重；所有距离排序使用 Floor-aware `_dist3`；承诺目标 `pinned_id` 永不被驱逐。
9. **服务端精确掩码与严格去重**：在线直采 Unity 服务端 `p_int / p_wrk / p_thr`（并过滤幽灵/预留/堆内子盘）；占物站点由顶层物品独占动作（带 fail-safe）；火场由 Tier-0 `fire` 独占 `OP_WORK`；操盘模式仅暴露 1 个规范化退出控制台 + 9 兜底动作。
10. **严格 On-Policy 逐厨师承诺**：忙碌厨师锁定 1-hot `(op, tid)` 掩码直至完成/卡死/超预算（`moving → working` 重置预算，同 ID 多槽遍历匹配合法槽）；推理与训练仅在全空行回退 `WAIT`，绝不破坏 1-hot 掩码；PPO 策略梯度/熵/KL 仅在真实决策步（`dec_mask`）上平均。

### 2.3 好奇心与 RL 数学不变量

11. **纯外部得分 & 零人工烹饪启发式（*The Bitter Lesson* 边界声明）**：外部奖励严格等于 $\Delta\text{score} / 20.0$，零菜谱掩码、零关卡名分支、零奖励塑形、零脚本专家。明确区分允许的**通用物理/表征基础层**（纯几何 Semi-MDP 技能与防坠护栏、服务端物理合法性掩码、传感器完备性修复）与需诚实标明的**探索归纳偏置**（48 维 `curiosity_state` 里程碑投影仅用于驱动零分期 RND/NGU 探索并随出餐 EMA 自动衰减，绝不编码最优菜谱或策略规则）。
12. **纯里程碑好奇心（零 Noisy-TV & 零翻转位）**：`curiosity_state` 严格 100% D4 不变、不含厨师坐标/时钟/得分/订单数；`[0..5]` 与 `[42]` 恒为 `0.0`；`cook_prog / mix_prog` 封顶 `1.0` 且剔除一切烧焦/着火厨具；未加热死锅为 `0`，已开煮半熟料倒锅保持不变；仅水槽内脏盘触发 `[40]`；`[46..47]` 采用 C# 导出的回合内严格单调纯几何可达高水位 `ever_reach_core / 20.0`（覆盖电梯、浮桥、传送门与裂地，免疫可逆微抖 Noisy-TV）。
13. **离散里程碑门控 & 零回访 NGU**：仅当 `||z_term - z_cur|| > 1e-3` 时计内在分、写入 NGU 记忆与训练 RND；`EpisodicNoveltyTracker` 通过无界每回合 `_seen` 集合保证同回合任何重访恒返回精确 `0.0`；所有内在打分在 reset 之前的 `term_curiosity_state` 上计算。
14. **连续时间 Semi-MDP GAE & 终局截断分离**：
    - 折扣与迹衰减都按游戏秒计：$\gamma_t = \gamma^{\text{clip}(\Delta t, 0.04, 2.0)/0.65}$，$\lambda_t = \lambda^{\text{clip}(\Delta t, 0.04, 2.0)/0.65}$；安全上限 `max_steps = 2500`。
    - 外在流：`terminated` 严禁 bootstrap，`truncated` 必须用 pre-reset `final_obs` bootstrap。
    - 内在流不在回合边界截断（非回合式）。
    - 异步路径在 GAE 前用当前 learner critic 重估 $V$。
15. **零 Dropout 独立双塔 & FP32 关键路径**：Actor 与 Critic 完全独立且全网 `dropout = 0.0`；注意力/动作 `-1e9` 掩码、`softmax`、`Categorical`、`log_prob`、`entropy`、KL 与 PopArt 损失严格在 FP32 执行。
16. **成功率熵守卫 & 可学习性 PLR**：
    - `ent_coef` 的退火进度取 `min(progress, 前沿层成功率)`。
    - PLR 优先级为 `0.3 + 4p(1-p)`；只有 ≥ 80% 前沿关破冰（出餐 EMA ≥ 1）才解锁下一层。
    - **PLR 概率必须真实下发到 Actor 分片**（可变容器，禁止在闭包里重新绑定）。
17. **单次优势标准化 & Decoupled PPO**：
    - 优势为 $A^{\text{ext}}/\sigma_{\text{ext}} + \beta A^{\text{int}}/\sigma_{\text{int}}$，只做一次批级标准化；禁止清零无奖励片段，禁止逐轨迹 RMS 放大。
    - 异步 PPO 的信赖域以 $\pi_{\text{prox}}$ 为中心，并乘以 $\min(1, \pi_{\text{prox}}/\pi_{\text{behav}})$。
    - PopArt 统计每批都更新。

### 2.4 基础设施与沙箱不变量

17. **Seccomp: 2 全链路免疫**：`GC_DONT_GC=1` + 回合间隙 RSS 换血（`max_rss_mb = 1150`）、C# 后台线程 45s 看门狗 + 动态端口池（`8810..9600`）、每 worker 独立目录/wapi/`RLIMIT_CORE=0`、`liboc2_cpucap.so`（`OC2_FAKE_NPROCS=2`）+ `pin_cores=false`、`/tmp` 文件映射 `mmap` 环形池、双卡独立 CUDA 上下文与 Stream。
18. **不可行动厨师不得破坏队友宏步**：
    - 坠落/重生中的厨师（`incap`）在 C# 中是不早停的被动 WAIT，在 Python 中掩码锁成只能 WAIT。
    - 执行器报 `stalled` 的目标进入冷却掩码（3s 或移动 3m 后解除；INTERACT/WORK 共用可达性，THROW 单独计）。
    - A\* 避让队友失败时必须不避让重规划一次。
19. **同步指令一问一答**：每条同步指令使用独立的 `SyncRequest`；超时请求标记 `Abandoned`，不得执行；客户端不得把错误回复当作状态解析。
20. **物理可达性是合法性的一部分（v4.5，v4.6/v4.11 校准）**：
    - `p_int / p_wrk` 要求目标 **1.95m** 内有该厨师可达且不跨开放鸿沟（`!IsGoalAcrossOpenChasm`）的站位格（执行器近场闭环 `1.85m`）；玩家传送门额外要求 `1.35m` 内存在且 `DistanceToSolidBarrier` 无实心墙阻隔的走入格（`FindWalkablePortalEntryCell` 单一真源）；`p_thr` 要求目标 **1.2–7.6m** 内有可达站位格，并优先 `≤ 5.8m` 的可靠落点。
    - **单一真值源（v4.6/v4.11）**：可达性探针（`ProbeCellFast`，半径 `0.24m`）与防坠崖探针（`IsPointOpenChasm`，零半径 + `0.52m` 精确窄缝桥接）对同一地板结论一致；窄缝判据为"双侧共面、总跨 `≤ 0.52m`、`|Δy| ≤ 0.65m`"，确保安全跨越停靠拼接缝同时 100% 拒绝 `0.61–0.65m` 浅水河缝。
    - 本地 `15×15` A\* 未真正直达目标时，必须优先回退到 `TryPlanReachPath` 统一零 PhysX **居中裕度 + 传送带感知全局 Dijkstra**（严禁由 `clippedAtWindow` 贪心抢占；最长 32 个路径点），并配合 `StallTimer >= 0.18s` 的 `±0.30m` 胶囊肩宽拐角滑行脱困。
    - `RAW_MOVE` 按 C# 导出的 `raw_ok` 8 方向安全位做掩码，并做 D4 反解映射；操盘时不屏蔽，WAIT 永远合法。
    - 坠落失能判定（`IsChefIncapacitated`）接入引擎权威 `m_bRespawning / IsRespawning` 与 `HasSafeFloorBeneath`（`0.18m` 球扫向下 `2.25m`），杜绝重生隐形假恢复与陡楼梯冲顶腾空假 `falling`。
    - stall 冷却只作为残余兜底（处理移动中的目标、队友碰撞），不得承担主要的合法性判定。
21. **执行器与掩码同源（v4.6）**：`mask(a) = true` 必须蕴含执行器在有限时间内成功；若执行器判定不可达，必须立即返回 `invalid`，而不是先跑 `0.42s` 再报 `stalled`。任何"掩码放行但执行器 stall"的组合都视为回归缺陷，必须由真机回放测试拦截，不得靠调常数掩盖。
22. **网络增益有界（v4.6）**：Actor 的 297 维动作 logit 必须经 `15.0 * tanh(x / 15.0)` 封顶；attention / 全局池化 / 指针头的 QK 路径必须使用无仿射 LayerNorm 与有界缩放（`clamp` 区间内）；GRU 必须正交初始化、带后置 LayerNorm，且 `W_hh` 受 weight decay 约束。任何改动导致 `logit_absmax > 15`、`W_hh` 谱范数 `> 2` 或单步 `approx_kl > 0.05` 均视为回归（原理详见 [learn/01](./learn/01_lipschitz_kl_explosion.md)）。

---

## 3. 发版前三级门禁

任何 C# Mod、观测/掩码或 RL 训练循环改动，发版或启动长跑前必须依次通过以下 3 道门禁：

### Gate A：离线全 44 关单元回归门禁（`python -m pytest oc2_rl/tests -q`）

当前回归套件（[test_native_real.py](../oc2_rl/tests/test_native_real.py)，37 项测试）覆盖全部核心不变量：

1. **D4 精确等变与全 44 关零冲突/零截断**：验证 8 种 D4 变换向量与 `ego_grid`（含传送带速度）精确等变；遍历 `data/levels/*` 全 44 关断言 0 食材槽碰撞、0 核心功能站截断、`entity_mask.sum() <= 96`、空台面与空传送带严格受限。
2. **精确物理掩码审计**：验证 25 火点限流至 `MAX_FIRES = 8` 且 Tier-0 火焰独占 `OP_WORK`；验证 C# `p_int / p_wrk / p_thr` 直通；验证空盘不可上菜/不可丢垃圾桶、空灶拒收非厨具、地板鱼不触发切菜、已装料 `PreparationContainer` 不可抛掷、脏盘堆不置位 `g[30]`、操盘模式仅保留 1 退出控制台 + 9 兜底、3D 跨楼层排序、承诺目标 `pinned_id` 防驱逐与远端空台面 `throw_only`。
3. **好奇心反作弊与零回访 NGU**：验证坐标/得分/倒计时/新订单/拿放物品/灭火器/生料乱丢/操盘微抖/火势蔓延/过煮 `100%→195%`/烧焦锅均产生精确 `0` 变化；验证生面团正常计切菜、半熟倒锅产生 `0` 变化而未加热死锅严格为 `0`、回盘口脏盘为 `0` 而装入水槽触发 `[40]`、平台 `1.0m+` 位移严格 D4 不变；验证 `EpisodicNoveltyTracker` 在 `A ↔ B` 循环与环表回绕后仍严格返回 `0.0`。
4. **逐厨师承诺与网络/RL 数学**：验证 1-hot 承诺锁定（含同 ID 多槽匹配）与精确 `logp == 0`；验证零 Dropout、Critic 对 Actor 零梯度泄漏、Chunked BPTT 与逐步推理等价、AMP `bfloat16` 下精确 FP32 `logp`；验证 `terminated` vs `truncated` 精确 GAE、连续时间 Semi-MDP 无时间膨胀套利、零出餐熵守卫、分场景门控探索、轨迹均衡与真 PLR 算力聚焦、SHM / 异步环形池 8 字节对齐零重叠。
5. **v4.6 可达性、投掷与长跑数值稳定性契约**：验证 `mate_thr` 门控的队友 `THROW_AT`（`INTERACT / WORK` 恒假、Token 携带真实 Unity `id`）、动态摆渡台面在 8 个更近的静态台面下仍被保留、跨岛仅抛掷台面（`p_thr = 1, p_int = 0`，`d = 9m`）进入 Token 且只开放 `THROW_AT`、空台面总数严格 `≤ MAX_EMPTY_COUNTERS + MAX_THROW_COUNTERS`；验证无仿射 QK-Norm + GRU 后置 LN + `15.0 * tanh` logit soft-cap 在 50× 极端输入/权重下严格有界且单步 `AdamW` 更新 `approx_kl < 0.05`，且 `PopArt` 头不施加权重衰减。

### Gate B：A100 真机高风险与全 0 分关机械验收（每次重编 `OC2StateBridge.dll` 后必测；v4.11 已 12/12 PASS）

1. **`MovingPlatform2`（深渊防跳崖 + 浮桥渡船）**：P0 登船 + P1 操盘 SE 终端 `-Z` 渡至西南岛成功拿料，`erc=[10,0]→[14,0]`，**0 坠落**。
2. **`MovingPlatform3 / 4 / 5`（隔沟拒斥 + 齐平停靠取料）**：`MP3` 隔 1.5m 鸿沟 `Cheese` 必须 `p_int=0`，`+Z` 齐平停靠后 1 步拿起 `Bun`；`MP4` 拿 `SushiRice`、`MP5` 拿 `Mushroom`，均 **0 坠落**。
3. **`s_wizard_school_3_4`（墙后传送门屏蔽 + 双层楼梯往返混合）**：3 个墙后传送门全 `p_int=0`；3 步上楼拿 `Flour` → 下楼进搅拌碗与 `Egg` 混合（`mix_prog > 0.8`），**0 坠落 0 卡顿**。
4. **`s_space_6_2`（22m 消失桥居中过桥）**：5–6 步居中直穿消失桥拿到 `Carrot`，**0 坠落**。
5. **`s_sushi_5_1`（4 方向传送带 + 方向开关 + 移动带混合）**：4 方向传送带可观测，北开关 `done`，从传送带拾取 `Flour+Egg` 完成混合（`ent[58]=0.5`）。
6. **`s_balloon_6_4` & `s_balloon_2_2`（两阶段 `Mixer → Oven` & 双向摆渡台传递）**：`6_4` 搅拌碗正常混合且 `on_cooker` 精准；`2_2` P0 放盘 → 自动摆渡 → P1 取盘全通。
7. **`s_wizard_3_3` & `s_wizard_5_5`（真传送门跨步完成 & 陡楼梯零误报）**：`3_3` 跨 `max_dt` 落地二楼 `[14.4, 2.02, -4.1]` 报 `done` 零折返；`5_5` 爬陡楼梯零震荡零假 `falling` 并完成传送。
8. **`s_dynamic_stage_02`（动态裂地防坠回归）**：180 步随机合法策略 `falls <= 4` 且 `incap_pct <= 8%`（v4.11 实测 **`falls = 0, incap_pct = 0.00%`**）。
9. **`s_sushi_1_4` & `s_rapids_2_1`（长链煮饭合盘 & 跨河双向投掷）**：`1_4` 端到端出餐 `score >= 60`；`2_1` 双筏跨河抛掷（`≤ 7.6m`）与 `THROW_AT(teammate)` 命中无 `stalled`。

### Gate C：开训早检跳闸红线（对照 `[Scene Audit]` 日志）

每 `save_every_updates`（默认 20 updates）输出的分场景审计包含 `samp% / ema / del / hobPot% / ckd% / cPl% / pl2% / pl3% / plat% / stl% / fall / dt / b_int`。开训约 15 万步（`upd 75`）内如触及以下任一红线，**立即停训排查**：

- 非操盘场景 `op[M]`（`RAW_MOVE` 占比）持续 `> 25%` → 检查 Semi-MDP 折扣或技能卡死（扁平 Softmax 熵套利机制详见 [learn/02](./learn/02_raw_move_entropy_arbitrage.md)）；
- 任意关卡 `stl% > 40%` 或 `fall > 0`（深渊坠落）→ 检查 `SkillExecutor` 悬崖探针与 A\*；
- `s_sushi_1_4` 在 15 万步后 `hobPot% == 0%` 或 `ckd% == 0%` → 检查锅/灶掩码与承诺链路；
- 零出餐阶段 `ent_coef` 异常下降或策略熵 `ent` 提前坍缩 → 检查零出餐熵守卫；
- 多关训练中已掌握高分关（`EMA > 200`）采样占比 `samp% > 20%` → 检查异步分片 PLR 概率广播；
- v4.4 `diag` 行：`kl_lag > 0.05` 持续 → 策略滞后过大（下调 `max_policy_lag`）；`incap > 0.1` 或单关 `incap% > 15%` → 检查悬崖护栏/动态地面；`stl > 0.25` 持续 → 检查 A\* 与可达性；`intDead > 16/32` → 检查 NGU 调制；`clip > 0.3` → 学习率偏高；
- 容器 `rss_gb` 持续逼近或超过 `105 GiB / 128 GiB`（或旧 `64 GiB` 容器逼近 `42 GiB`）→ 下调 `max_rss_mb`。
