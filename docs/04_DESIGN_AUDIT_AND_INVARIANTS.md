# 04 — 机制审视、Bug 根因库与发版门禁

> **文档目的**：这是项目最重要的工程防线文档。每次改动 C# Mod、观测编码或 RL 训练循环之前，都必须先用本文档逐项审视全部 44 关的边界条件与历史问题，**把 Bug 消灭在开训前 3 分钟的自动化门禁里，而不是消耗数小时 GPU 训练后再逐项排查**。
> **更新日期**：2026-12-10（基于全量 44 关导出数据 `data/levels/*` 与 `a100` 真机实测审计）

---

## 1. 全 44 关机制审视

对 `data/levels/` 下全部 **44 个真实导出关卡**做了全量脚本体检（站点数、厨具种类、菜谱工序树、传送门、移动平台、自动生成台、薄墙与多 `GridManager`），逐类审计 v4.1 设计是否存在隐藏死角：

| # | 机制类别 | 涉及真实关卡（数量） | 极端样本实测数据 | v4.0 中的隐藏死角 / 实测故障 | v4.1 架构级根治方案 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **深渊与连续操盘移动平台** | `MovingPlatform2~5`（4 关） | `MP2`：4 个 `Terminal` 遥控对岸 2 块无台面的 `MovingSection`；`MP3`：8 种食材 + 3 个 `GridManager` | **① 致命**：A\* 走不到对岸时退化为 `wp = goalPos` 直接跳崖，跌至 `y = -1143m`；<br>**② 致命**：浮桥无站点，故完全不在 `entities` 中，也超出 9×9 `ego_grid`，且 `curiosity_state` 为 0 反馈 | ① `SkillExecutor` 删回退 + 零半径 `IsPointOpenChasm`（`0.50~1.50m` 行走 / `1.15m` 动量刹车 / `6.6m×2.2m` 真朝向冲刺包络），跨渊目标立即报 `stalled`；<br>② `StateExtractor` 导出 `platforms[]` 与 `Terminal.m_pilotableObject` 进 `exit_pos` + 独立 `platform` Token + `curiosity_state[46..47]` 的 D4 不变位移量 |
| **2** | **超多空普通台面 & 锅离灶台** | `s_sushi_1_4`、`s_city_h1`、`s_mine_2_5`、`MovingPlatform5` 等 | `1-4` 含 **45 个普通台面**、`h1` 含 39 个、`2-5` 含 37 个 | **① 致命**：锅具无 `on_cooker` 位，且与 `cooker_station` 重叠生成 2 套动作，导致开局 14 步取走 3 口锅，放米到死锅还误触发 `n_in_pots` 好奇心；<br>**② 严重**：45 个空台面占 75% 动作空间 + `max_skill_dt = 1.0s` 导致 27/30 步中途换目标 | ① C# 导出每件物品的精确 `host_kind` / `on_cooker`，一格一动作去重，48 维好奇心严格只对 `on_cooker = True` 计烹饪新颖度；<br>② 空普通台面裁剪至最近 `K = 6`（持可抛物时加 `2` 个远端）；`max_skill_dt` 升至 `1.8s` |
| **3** | **超大规模传送带回路 & 方向开关** | `s_sushi_4_5`、`s_sushi_5_1`、`s_city_h8`、`s_rapids_4_2A`、`s_space_6_5_GTG` 等（7 关） | **`s_sushi_4_5` 含 114 站（83 格传送带！）**；`s_sushi_5_1` 含 94 站（52 格传送带！） | **① 致命**：83 格传送带在 `func_st` 中直接**挤爆 `MAX_ENT = 112`，把料箱/出餐口静默截断**；<br>**② 致命**：`SwitchStation` 同时挂载 `ClientAttachStation`，[SkillExecutor.cs:853](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/SkillExecutor.cs#L853) 先判 `ClientAttachStation` 返回 `false`，导致点开关时按了 `PICKUP` 而非 `USE`，**开关 100% 失效** | ① Tier 1 仅保留核心功能站（全 44 关最多 26 个），空传送带划入 Tier 3 仅保留最近 `K = 4`（有物品的传送带由 Tier 2 `item` 代表），总 Token 恒 `≤ 68 < 96`；<br>② `ShouldUseButtonForInteract` 优先判 `SwitchStation` / `ClientSessionInteractable` |
| **4** | **玩家/物品双向传送门** | `s_wizard_3_3`、`s_wizard_5_5`、`s_wizard_school_3_4`（3 关） | `3-3` 含 4 门、`3-4` 含 3 门（跨高度差 `y = -0.76 ↔ +1.36`） | **致命**：[SkillExecutor.cs:514](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/SkillExecutor.cs#L514) 停在 `distXZ <= 1.48m` 按 `PICKUP`，**从未真正走进 `TeleportalPlayerSender` 触发传送** | `SkillExecutor` 对 `TeleportalPlayerSender` 导航至传送点中心（`distXZ < 0.35m`），检测到单帧瞬移 `> 2.5m` 立即早停并报 `done`；`TeleportalAttachmentSender` 则正常相邻放置/投掷 |
| **5** | **内置烤炉 & 可烹饪容器箱（`prep_crate`）** | `s_wizard_3_1`、`3_2`、`s_mine_2_4~2_6`、`MovingPlatform3~5` 等（15 关） | `3-1` 开局 `cookers = []`（披萨面皮从 `prep_crate` 取出组装后直接塞进内置 `Oven`） | 潜在风险：若去重规则粗暴屏蔽 `cooker_station` 交互，空内置烤炉将无法塞入披萨 | 精确去重规则：仅当 `cooker_station.has_item == True` **且**匹配到顶层 `item` Token 时才由顶层 `item` 承接动作；空烤炉（`has_item == False`）保持 `can_int = self_holding`；有物未匹配时安全回退 `can_int = True` |
| **6** | **两阶段复合厨具流水线（`Mixer → Oven/Steamer/Pan`）** | `s_balloon_6_4`、`s_space_6_2`、`s_sushi_5_1`、`s_wizard_school_3_4`、全部 8 个凯文关 `s_city_h1~h8`（12 关） | `utensil_mixer_01` 同时具备 `mix_time` 与 `cook_time`（`OvenCakeTin`）；凯文关需用 `Mixer` 搅完再倒进 `Steamer` | 若仅用单一 `cook_step` 或无 `host_kind`，网络无法区分搅拌碗当前是在搅拌机上（在搅）、在烤炉上（在烤）还是在普通台面上（停滞） | `StateExtractor` 导出精确 `host_kind`（`mixing_station` vs `cooker_oven` vs `cooker_hob` vs `counter`），`on_cooker = True` 覆盖一切真加热/真搅拌站点，订单 Token `[44..51]` 用负号无损区分两阶段工序 |
| **7** | **动态地震裂地形关** | `s_dynamic_Stage_01/02/03`（3 关） | 回合中途街道裂开、台面随地块移动、`02` 含 5 个 `GridManager` | v4.0 已在 `01` 破冰至 `-24.5`，但裂开后点对岸偶发冲进裂缝 | 实时的 9×9 `ego_grid` + 动态 `stations[]` + 新增悬崖地板探针，天然零补丁兼容 |
| **8** | **传送带自动刷料机（`auto_spawners`）** | `s_sushi_4_1`、`s_sushi_5_1`、`s_city_h8`（3 关） | `h8` 无传统料箱，5 个 `AttachingFoodSpawner` 直接在传送带上生成生肉/面粉等 | 生料作为动态 `item` 沿传送带移动，若被 83 格传送带挤出 Token 列表会看不见原料 | Tier 2 全量保留所有活体 `item`（不受 Tier 3 传送带裁剪影响），天然完全可见、可抓取 |
| **9** | **薄墙阻断（`blocked_edges`）& 多高度层** | `s_space_6_5_GTG`（12 处薄墙）、`s_city_h3`（8 处）、`s_wizard_school_3_4`（5 处）等（8 关） | 高低台、窄栏杆挡人但可隔空抛 | `ProbeCellFast` 已按 PhysX 真实的 `OverlapSphere(0.58m)` 探测障碍 + `dy` 高度差；`HasClearThrowLOS` 按 `1.45m` 抛物线射线探测 | 需在 Gate B / 评估中确认薄墙栏杆高度不会误触发 `solid_high` 阻挡 `THROW_AT`（`1.45m` 射线本身越过低台面与栏杆） |
| **10** | **2 格宽出餐口斜向丢盘 & 火灾/洗碗闭环** | 全部 44 关（37 关含洗碗，全 44 关可着火） | 实测 `s_sushi_1_4` 出餐口 `[15.0, -12.0]` 宽 2 格，斜角接近 `x = 14.05` 时 `fallbackClose` 偶发丢盘在地上 | 斜向靠近 2 格站中心时 `distXZ = 1.45m` 但未对准 `m_iHandlePlacement`，按 `PICKUP` 把满盘寿司丢在地上得 0 分 | 对 `ClientPlateStation` 严禁 `fallbackClose` 盲放，必须严格等待 Unity 原生 `IsTargetHighlighted` 对齐后再触发 `PICKUP` |

---

## 2. 历史 Bug 根因库

> 任何后续重构或调参，**绝对禁止打破以下任意一条不变量**：

| 编号 | 历史代际 | 曾引发的灾难现象 | 根本原因 | 永久性防线（不变量） |
| :-: | :-: | :--- | :--- | :--- |
| **B01** | v3 | 84 万步切菜率 0.0% | 单人 1P 模式 `SingleplayerChopTimeMultiplier = 5`（35 刀 7 秒）+ `ent = 0.03` 僵化于均匀随机 | 必须 `SETUP_2P`（`user_count = 2`）+ `ent_coef ∈ [0.003, 0.012]` + 合成优势再标准化 |
| **B02** | v3 | 每局前 100 步全员冻结 | `in_round` 误写为 `flow != null`，未跳过 15s 教学弹窗与 Ready/Go | `round_active = flow.InRound && !TimeManager.IsPaused(Main)` + `TickIntroSkip` |
| **B03** | v3 | 切关后前 5~10 步输入被吞 | `InputInjector` 用 `Time.time + 2f` 节流重挂 | 场景名变化瞬间零延迟重挂 `ControlSchemeData` |
| **B04** | v3 | 拾取/放下滞后 1 步 | 5Hz 单帧步进，`ChefEventMessage` 到下一帧才在 Server 生效 | `12.5Hz Update / 50Hz PhysX` + `2` 帧（`0.16s`）settle 后采样 |
| **B05** | v3 | 切菜前 5 步 0 反馈 | `GetProgress()` 忽略 `m_subProgress` | 反射读取 `(m_progress * m_chopsPerSlice + m_subProgress) / (m_chopsPerSlice * (m_stages - 1))` |
| **B06** | v3 | 乱冲刺刷好奇心 + 海苔误算已切 | `curiosity_state` 混入厨师 `(x, z)`、得分、订单数；未判 `is_workable` | `curiosity_state` 严禁含坐标/时钟/得分/订单数；严格区分 `choppable_ings` |
| **B07** | v3 | 11 关食材特征碰撞 | 全局 `idx % 16` 哈希（`Dough == Tomato`） | 关卡内确定性匿名 `IngSlot 0..7`（全 44 关最多 8 食材，0 碰撞） |
| **B08** | v3 | `V_int` 破坏 Actor 特征 | Actor/Critic 共享 Transformer + GRU | 双塔完全独立 Backbone + 双独立 PopArt + SmoothL1 |
| **B09** | v3 | 跨回合价值泄漏 & 重置好奇心假峰 | 混用 `terminated/truncated`；在 reset 后新状态上计算 `r_int` | 严格分离 `terminated/truncated` + pre-reset `final_obs` & `terminal_curiosity_state` |
| **B10** | v3 | 切关高频 `SIGSEGV (rc = -11)` | 加载期间轮询 `GET_FRESH` 触发 PhysX 射线碰到半销毁的 Collider | 切关轮询严格仅用零 PhysX 的 `GET_STATUS` |
| **B11** | v3 | 单 Worker 僵死拖垮 32 路 | 看门狗锁在 Unity 主线程 + 固定端口重拉 | 独立后台心跳看门狗线程（45s 强退）+ 动态端口池（`8810..9600`） |
| **B12** | v4.0 | 15× 倍速下拾取冷却变 7.5s | `ClientTime.m_fLocalRunningTime` 读真实墙钟而非游戏时间 | `SkillExecutor` 每帧同步推进 `m_fLocalRunningTime` 对齐游戏 `dt` |
| **B13** | v4.0 | 异步池启动瞬间 `SIGBUS` 崩溃 | 容器 `/dev/shm` 硬限 `64 MB`，SHM 缓冲需 `185 MB` | 轨迹环形缓冲一律使用 `/tmp` 文件映射 `float16 mmap` |
| **B14** | v4.0/v4.1 | `RAW_MOVE` / `0.16s OP_INTERACT` 刷步截断躲超时 | 人为 `max_steps = 360 / 600` 截断导致 $N \cdot \overline{\Delta t} < 180\text{s}$，绕开后半程 `-10` 订单超时扣分 | 连续时间 Semi-MDP 折扣 $\gamma_t = \gamma^{\Delta t_t / 0.65}$ + **`max_steps = 2500`**（全回合 100% 按 Unity 真实 180s 倒计时自然结束，彻底消灭一切截断套利） |
| **B15** | v4.0 | `MovingPlatform2` 厨师跳崖至 `-1143m` | `SkillExecutor` A\* 无路径时回退 `wp = goalPos` 且无地板探针 | **v4.1**：删回退 + 零半径 `IsPointOpenChasm` + `1.50m/1.15m` 动量刹车 + `6.6m×2.2m` 真朝向冲刺保护 |
| **B16** | v4.0 | 操盘对岸浮桥 100% 盲 + 0 好奇心 | `StateExtractor` 未导出 `PilotMovement` 及 `Terminal.m_pilotableObject` | **v4.1**：导出 `platforms[]` + `exit_pos` + 平台 Token + `curiosity[46..47]` 位移 |
| **B17** | v4.0 | `1-4` 开局 14 步取走 3 口锅且死锅误触发好奇心 | 锅无 `on_cooker` 位 + 灶/锅双重复动作 + 死锅照计 `n_in_pots` | **v4.1**：导出 `host_kind` / `on_cooker` + 一格一动作去重 + 仅真火上锅计烹饪好奇心 |
| **B18** | v4.0 | `1-4` 45 个空台面稀释 + `4-5` 83 格传送带挤爆 Token | 空普通台面与空传送带未分级裁剪 | **v4.1**：4 级优先级装填（空台面 `K = 6`、空传送带 `K = 4`），全 44 关恒 `≤ 68 < 96` |
| **B19** | v4.0 | `4-5` / `5-1` 开关失效 & `3-3` 传送门进不去 | `SwitchStation` 被 `ClientAttachStation` 抢先返回 `false`；传送门停在 1.48m 外 | **v4.1**：`ShouldUseButton` 先判开关；`TeleportalPlayerSender` 导航至中心走入 |
| **B20** | v4.0 | `1-1` 的 912 分压制 `1-4` / `MP2` 且 PLR 退化均分 | 全局 `int_coef` 提前衰减 + 全局 `adv_ext` 覆盖 + `staleness` 系数过大 | **v4.1**：分场景 EMA 门控 `int_coef` + 轨迹 RMS 均衡 + 解耦有界陈旧度真 PLR（>80% 算力投向瓶颈关） |

---

## 3. 发版前三级门禁

为从机制上杜绝"跑了两小时才发现底层有 Bug"，v4.1 编码完成后必须按顺序通过以下 **3 道自动化门禁**：

### Gate A：离线全 44 关单元回归门禁（本地 `< 5s`，`pytest oc2_rl/tests/test_native_real.py`）

1. **全 44 关零溢出校验**：遍历 `data/levels/*` 全部 44 关（含 `s_sushi_4_5` 114 站、`s_sushi_5_1` 94 站、`s_sushi_1_4` 45 个空台面），断言 `entities` 有效数恒 `<= 96`、**全部 `crate / serving / chopping_board / cooker_station / washing / switch_portal` 100% 保留、无一截断**、空台面 `<= 8`、空传送带 `<= 4`。
2. **一格一动作去重 & `on_cooker` 校验**：验证灶台上的锅仅由 `item(pot)` 开放交互、`on_cooker == 1.0`；移至普通台面后 `on_cooker == 0.0`，且向死锅放米时 `curiosity_state[14..21]` 与 `curiosity_state[32..33]` **严格等于 0**。
3. **移动平台可观测性与 D4 不变性校验**：在全部 8 种 D4 对称变换下，验证 `platform` Token 与控制台 `exit_pos` 精确等变、`curiosity_state[46..47]`（平台位移）**严格 D4 不变**（误差 `< 1e-6`）。
4. **多关 RL 数学校验**：验证连续时间 Semi-MDP GAE 消除短动作套利；验证分场景门控 `int_coef`（`EMA = -150 → 0.35`，`EMA = 500 → 0.04`）；验证真 PLR 在 `1-1 = 500, dyn = -25, 1-4 = -150, MP2 = -150` 下给 `1-1` 分配 `< 12%`、给未破冰关分配 `> 85%`；验证全网 `dropout == 0.0`。

### Gate B：A100 真机 5 大高风险关卡机械验收（改 Mod 后实机验证）

**每次重编 `OC2StateBridge.dll` 后在真机确认以下 5 项核心物理链路 5/5 正常：**

1. **`MovingPlatform2`（深渊防跳崖 + 浮桥可观测）**：
   - P0 / P1 连续 5 次点击对岸中线台面 → 必须全部返回 `stalled` 且 **`min(y) > -0.5m`**（0 跳崖）；
   - P0 进左控制台 + `RAW_MOVE` 滑动浮桥 → `state["platforms"]` 位移 `> 1.5m`，且 `curiosity_state[46..47]` 显著非零变化。
2. **`s_sushi_1_4`（长链煮饭装盘 + 上菜对齐 + `on_cooker`）**：
   - 端到端 2P 煮米 + 切鱼 + 海苔 + 合盘 + 斜向/正向接近出餐口 → 稳定拿到 **`score >= 60, deliveries == 1`**；
   - 校验火锅上 `on_cooker == True`、端下普通台面后 `on_cooker == False`。
3. **`s_sushi_4_5`（83 格传送带零溢出 + 方向开关 `SwitchStation`）**：
   - `OP_INTERACT(SwitchStation)` 成功用 `USE` 键翻转传送带流向；
   - 观测 `entity_mask.sum() <= 96` 且核心功能站 100% 完整。
4. **`s_wizard_3_3`（玩家传送门走入）**：
   - `OP_INTERACT(Teleportal)` 引导厨师走入传送点，单步瞬间位移 `> 3.0m` 且返回 `done`。
5. **`s_balloon_6_4`（两阶段 `Mixer → Oven`）**：
   - 校验 `utensil_mixer_01` 在搅拌机上导出 `host_kind = "mixing_station"`, `on_cooker = True`；搬到普通台面后 `on_cooker = False`；搬进烤炉后 `host_kind = "cooker_oven"`, `on_cooker = True`。

### Gate C：开训后 10 分钟早检跳闸指标（约 15 万步 / `upd 75`）

只要出现以下任意 1 条红线，**立即停训排查，绝不等到 100 万步**：

- `op[M]`（`RAW_MOVE` 占比）在非操盘状态下持续 `> 25%` → 检查 Semi-MDP 折扣；
- 任意关卡 `stalled` 占比 `> 40%`，或 Unity 崩溃重启率异常 → 检查 A\* 地板探针阈值；
- `s_sushi_1_4` 在 15 万步后 `pot_on_cooker_filled` 仍 `= 0%` 或 `max_cook = 0.00` → 检查锅/灶交互链路；
- `PLR` 实际访问分布中已破冰高分关（`EMA > 200`）仍占 `> 20%` → 检查异步分片概率广播是否生效；
- 容器 `Anon` 内存超过 `42 GiB / 64 GiB` → 下调 `max_rss_mb`。
