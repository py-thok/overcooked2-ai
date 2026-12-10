# 01 — 系统架构与观测/动作设计

> **文档状态**：v4.1 架构设计定稿（编码前架构冻结基准）
> **更新日期**：2026-12-10
> **文档导航**：
> - **本文**：全局架构、架构演进、观测/动作空间与双塔网络
> - [02_RL_ALGORITHM_AND_CURRICULUM.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/02_RL_ALGORITHM_AND_CURRICULUM.md)：Semi-MDP GAE、多关均衡、48 维好奇心、真 PLR 与 43 关课程
> - [03_UNITY_BRIDGE_AND_INFRA.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/03_UNITY_BRIDGE_AND_INFRA.md)：C# Mod 契约、Linux A100 部署与吞吐工程
> - [04_DESIGN_AUDIT_AND_INVARIANTS.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/04_DESIGN_AUDIT_AND_INVARIANTS.md)：全 44 关机制审视、历史 Bug 根因库与发版门禁

---

## 1. 项目目标与设计原则

### 1.1 目标

在原生真机 Overcooked! 2（2P 本地合作模式）上训练通用双厨师协作智能体，同时满足两个条件：

- **0% Sim-to-Real Gap**：训练与评测全部运行于原生 Unity 物理，不使用任何 Python 克隆模拟器；
- **完全遵循 *The Bitter Lesson***：不注入人工烹饪经验，依靠通用算法与算力获得能力。

智能体最终需泛化到全部 **43 个真实战役关卡**，覆盖移动平台、动态地震、传送门、83 格传送带、两阶段搅拌/烘烤/蒸煮、火灾与洗碗等机制。

### 1.2 设计原则

1. **物理与机制完全运行于原生 Unity 真机**：不写 Python 克隆模拟器，从根本避免动态地形、刚体物理、抛物线投掷、火灾蔓延、多 `GridManager` 以及 44 关长尾机关带来的 Sim-to-Real 差距。
2. **严格使用 2P 本地合作模式**：必须通过 `SETUP_2P`（`user_count = 2`）建立真实双人会话。1P 模式会施加 `SingleplayerChopTimeMultiplier = 5` 的惩罚（切一条鱼需 35 刀、约 7.0 s），2P 下恢复为 7 刀、约 1.4 s。
3. **完全遵循 *The Bitter Lesson*（零人工烹饪经验）**：
   - 不使用基于菜谱匹配的人工掩码，不使用人工状态机或策略规则，不使用脚本专家示范，也不做奖励塑形；外部奖励仅取真实游戏得分差分 $r_t^{\text{ext}} = \Delta\text{score} / 20$；全网不使用 `nn.Dropout`。
   - 只投入三类与领域无关的基础能力：**① 真机高吞吐与物理保真；② 完整、无盲区的客观物理观测；③ 纯几何/纯物理的通用低层技能，以及与任务无关的 RL 算法**。
4. **先审计、再编码、过门禁、后开训**：任何机制改动都必须先通过全 44 关边界审计与真机机械冒烟门禁（见文档 04），避免"边训练边修 Bug"的低效模式。

### 1.3 架构演进

| 代际 | 核心范式 | 已验证的结论 | 暴露的本质缺陷 |
| :--- | :--- | :--- | :--- |
| **v1** | Python 克隆仿真 + 静态网格宏技能 + PBRS 塑形 + 专家行为克隆 | 通用 Transformer 底座可在静态关高分泛化（`1-4` 达 `797.6`） | 含 6 处人工启发式；手写模拟器与真机物理不一致 |
| **v2** | Python 克隆仿真 + Procgen + 零专家/零塑形 + RND×NGU + 真 PLR | 纯自探索 Transformer 可零样本通关 `s_sushi_1_4` | 导出 44 关后发现 15 个多 `GridManager`、4 个移动平台、3 个动态地震、3 个传送门、8 个薄墙——Python 模拟器无法覆盖全战役 |
| **v3** | 原生 Linux 无头真机（1P）+ 16 原生微动作 + 零网格 Transformer + 离线 Stage-2 | 完成 88% 资产瘦身（`1.02 GB`）与 `32×` 并发真机基础设施 | 1P 5× 切菜惩罚 + 开局 100 步冻结 + `ent = 0.03` 使策略僵化于均匀随机 + 84 万步 0 切菜 0 出餐 + 离线 Stage-2 空转过拟合 |
| **v4.0** | 真 2P 真机 + C# 12.5Hz/50Hz-PhysX 纯几何技能 + 9×9 Ego 地形 + 独立双塔 + 异步双卡 | 吞吐达 `288 mstep/s`（`180×` 实时）；1 小时内 `s_sushi_1_1` 升至 `912` 分、`s_dynamic_Stage_01` 破冰至 `-24.5`；Semi-MDP GAE 根治了 `RAW_MOVE` 的时间膨胀套利 | 从 v2 迁移时遗漏 5 项纯物理/RL 设计，另有 C# 寻路隐患：**① 跨深渊无悬崖保护，跳崖至 `-1143m`；② `PilotMovement` 平台不可见、好奇心为 0；③ 锅具无 `on_cooker` 位且与灶台重复生成动作（开局 14 步取走 3 口锅）；④ 45 个空台面与 83 格传送带稀释、挤爆动作空间；⑤ `1-1` 的 900 分压制未破冰关，PLR 退化为均匀 25% 采样** |
| **v4.1（本设计）** | 完整物理可观测性 + 全 44 关无死角纯几何技能 + 48 维细粒度好奇心 + 分场景门控均衡与真 PLR | 一次性闭合 v4.0 在 44 关全量审计中暴露的全部 10 类物理与 RL 边界缺口 | 编码前已逐项通过 44 关静态体检与真机门禁设计（见文档 04） |

---

## 2. 端到端数据流

```mermaid
flowchart TD
    subgraph ACTORS["1. 零屏障异步真机采集层（8 个 OS 分片 × 4 个独立 Unity 线程 = 32 路 2P 真机）"]
        U["32× Overcooked2.x86_64（Linux 无头 · 1.02 GB 瘦身资产）<br/>独立 wapi/HOME/Save · liboc2_cpucap（2 核）· max_rss=1150MB 换血"]
        MOD["OC2StateBridge.dll v4.1（C# / net35）<br/>SETUP_2P · 零冻结 IntroSkip · 零 PhysX GET_STATUS<br/>12.5Hz Update / 50Hz PhysX · 悬崖保护 A* · 传送门/开关全支持<br/>每步输出：live stations + items（含 host_kind/on_cooker）+ platforms[] + 9×9 ego_grid"]
        OBS["NativeObsBuilderV4（native_obs.py）<br/>Ego (10,9,9) · Entities (96,64) 分层裁剪零溢出 · 去重物理掩码 (297,)<br/>Globals+RL² (32,) · 48 维细粒度无 Noisy-TV 好奇心 · 精确 8× D4 对称"]
        U <--> MOD
        MOD <-->|TCP NoDelay 0.1ms| OBS
    end

    subgraph INFER["2. 独立 GPU 推理服务（cuda:1 · 约 45 MiB VRAM）"]
        SRV["合并微批推理服务（max_wait=1.5ms）<br/>动态合批 32 路独立 Actor 请求 · 原子热更新权重 · 策略滞后 lag ≤ 4"]
    end

    subgraph SHM["3. 零拷贝轨迹环形池（/tmp mmap float16 · 约 170 MB · 绕开 64MB /dev/shm 限制）"]
        RING["80 槽位 × 64 步轨迹块（含 pre-reset final_obs & terminal_curiosity & dt_used & scene_id）"]
    end

    subgraph LEARN["4. 异步在线学习器（cuda:0 · bf16 · 约 8.5 GiB VRAM）"]
        NET["双塔独立架构（dropout=0.0）<br/>Actor：EgoResNet + 4L Pre-LN Transformer + RL² GRU + Pointer(96×3) + Escape(9)<br/>Critic：独立 EgoResNet + 2L Transformer + 双 PopArt（V_ext, V_int）"]
        ALGO["学习引擎（train_native_real.py）<br/>连续时间 Semi-MDP 双头 GAE（gamma^(dt/dt_ref)）<br/>48d RND × Episodic NGU · 分场景 EMA 门控 int_coef · 场景均衡优势<br/>Chunked BPTT（chunk=16）+ Schulman KL 早停"]
        PLR["真 Learning-Potential PLR（real_plr.py）<br/>75~85% 聚焦未破冰前沿关 · 10~15% 防遗忘复习 · 43 关 4 层自动解锁"]
        RING --> ALGO
        ALGO <--> NET
        ALGO --> PLR
    end

    OBS <-->|单步推理请求/动作| SRV
    OBS -->|满 64 步异步写入| RING
    NET -.->|每轮更新原子同步| SRV
    PLR -.->|广播采样概率| ACTORS
```

---

## 3. 观测空间设计

v4.1 保留 v4.0 的"零静态网格"底座，并针对 44 关全量审计暴露的 4 处缺陷做了重构：**① 引入 `host_kind / on_cooker` 物理宿主标志；② 将 `PilotMovement / PilotRotation` 移动平台提升为一等实体；③ 强制一格一动作去重；④ 采用严格的三级实体优先级裁剪（保证 114 站点极端关 `s_sushi_4_5` 零溢出，同时消除 45 个空台面带来的动作噪音）**。

### 3.1 Ego 地形栅格

以当前厨师世界坐标 `(sx, sz)` 为中心、步长 `1.2m`（覆盖 `±4.8m` 局部视野），由 Unity C# 侧 `ProbeCellFast`（带按场景缓存的 Collider 角色表）实时射线探测，再经 `apply_d4_grid(sym_id)` 旋转对齐，得到 `ego_grid (10, 9, 9)`：

| 通道 | 物理含义 | 说明 |
| :---: | :--- | :--- |
| `0` | `walkable` | 有合法地板、无深渊/毒障、无障碍物 |
| `1` | `solid_high` | 高墙/不可越过阻挡（`max.y > floor + 1.25m`） |
| `2` | `counter_low` | 低矮台面（阻挡行走，但可隔空抛掷 `THROW_AT`） |
| `3` | `hazard / chasm` | `RespawnCollider` 或无地板悬崖区域 |
| `4` | `dy / 20.0` | 相对地板高度差（兼容多层/斜坡/阶梯关） |
| `5..6` | `trav_vx, trav_vz` | 实时传送带地板（`Travelator`）速度向量（随 D4 精确旋转） |
| `7` | `teammate` | 队友所在的局部格 |
| `8` | `station_overlay` | 局部站点覆盖（空台面 `0.5`，功能站/占物台面 `1.0`） |
| `9` | `fire_intensity` | 局部火势强度 |

### 3.2 实体 Token 序列

#### 3.2.1 装填优先级

对全战役 44 关实测：最极端关卡 `s_sushi_4_5` 含 114 个站点（其中 **83 个为传送带格子**），`s_sushi_1_4` 含 **45 个普通台面**；去除普通台面与传送带后，各关**核心功能站最多 24 个**。因此 v4.1 按以下 4 级顺序装填进 `MAX_ENT = 96`：

| 优先级 | 包含实体 | 数量上限（全 44 关实测） | 装填策略 |
| :---: | :--- | :---: | :--- |
| **Tier 0** | `self`、`teammate`、活跃 `orders`（最多 6）、活 `fires` | `2 + 6 + ≤6` | 100% 必装 |
| **Tier 1** | **核心功能站 + 移动平台**：`crate`, `serving`, `chopping_board`, `cooker_station`（Hob/Oven/Mixer/Fryer/Steamer）, `washing`, `plate_slot`, `bin`, `switch_portal`（Terminal/Switch/Teleportal）, **`platform`（`PilotMovement`/`PilotRotation`）** | 最大 `26` | 100% 必装，永不被挤掉 |
| **Tier 2** | **全部活体动态物品**：`plate`, `utensil`, `ingredient`, `extinguisher`（无论在台面、灶台、传送带还是地面） | 通常 `8..22`（上限 `36`） | 按距自身欧氏距离排序，全部装入 |
| **Tier 3** | **空普通台面 & 空传送带（纯空间最近-K 裁剪）**：仅装入**当前无物品**的格子 | **空台面最多 `K=6`（持可抛物时额外保留最多 `2` 个 `2.0..4.6m` 远端空台面，用于隔岸抛接）+ 空传送带最多 `K=4`** | 消除 `1-4` 的 45 个空台面（动作空间噪音从 `75%` 降至 `14%`）与 `4-5` 的 83 格传送带 Token 溢出；全部关卡实测 Token 总数不超过 `68`，低于 `MAX_ENT = 96` |

#### 3.2.2 实体特征布局

`entities` 为 `(96, 64)` 张量。v4.1 将实体类别 one-hot 扩展为 16 类，并按 `16 + 6 + 6 + 8 + 8 + 8 + 12 = 64` 精确划分各维段（旧 checkpoint 不兼容，需从零验证）：

| 维段 | 维度 | 内容 | 关键改动 |
| :---: | :---: | :--- | :--- |
| `0..15` | 16 | 实体类别 one-hot：`self, teammate, crate, chopping_board, cooker_station, serving, washing, plate_slot, bin, conveyor, switch_portal, counter, item, fire, order, platform` | 新增 `platform` 独立类别，覆盖 `PilotMovement/PilotRotation` |
| `16..21` | 6 | 经 D4 变换的自车相对坐标 `(dx, dz)/10`、相对高度 `dy/3`、距离 `dist/10`、次级向量 `(vx, vz)`（厨师朝向 / 传送带流向 / 传送门出口位移 / **控制台所绑移动平台位移 `m_pilotableObject.pos - terminal.pos`**） | 修复 `MovingPlatform2~5` 操盘盲区：站在左岸控制台时，控制台 Token 的次级向量与独立 `platform` Token 实时报告对岸浮桥坐标 |
| `22..27` | 6 | 6 类标准厨具工序 one-hot：`Pot, FryingPan, Oven`（含 `OvenTray/OvenCakeTin`）、`DeepFatFryer, Steamer, Mixer` | 覆盖全部 44 关的 7 种原始工序名，零遗漏 |
| `28..35` | 8 | 匿名关卡内食材槽 `IngSlot 0..7`（按本关所有菜谱 + 料箱的字典序确定性分配） | 全 44 关最多 8 种食材（`MovingPlatform3`），全战役 0 哈希冲突 |
| `36..43` | 8 | 逐 `IngSlot` 状态位 A：订单中表示"需切"，物品中表示"已切/已熟" | — |
| `44..51` | 8 | 逐 `IngSlot` 状态位 B：订单中编码精确工序（两阶段如 `Mixer→Oven/Steamer` 用负号标记），物品中表示"已搅拌" | 精确表达蛋糕/松饼/凯文点心的两阶段流水线 |
| `52..63` | 12 | 客观物理状态位：`[52]` 物体身份（盘 `+1` / 厨具 `+0.5` / 灭火器 `-1`）、`[53]` 脏/焦/易燃、`[54]` `is_workable`、`[55]` `work_progress`（含 `m_subProgress` 连续值）或洗碗进度、`[56]` `cook_progress / cook_time`、`[57]` `mix_progress / mix_time`、`[58]` `is_cooked / is_mixed / chopped_ready`、`[59]` 火势/订单剩余紧迫度、`[60]` **`on_cooker`（锅具当前是否真正在灶/烤炉/搅拌机/油锅/蒸笼上，纯物理 `AttachStation` 检测）**、`[61]` 叠盘数/订单序号、`[62]` 本人持有/正在交互/操盘、`[63]` 队友持有/可交互标志 | 消除 v4.0 的"锅在火上不可见"盲区：锅在灶台上 `ent[60] = 1.0`，取到普通台面或地面后立即变为 `0.0` |

### 3.3 全局与 RL² 向量

`globals_vec (32,)` 为 32 维 RL² 反馈，包括：剩余时间比、当前分、连击、倍率、交付数、订单数、着火数、厨师槽位、D4 自车速度、`is_interacting`、`is_piloting`、上一步的 `prev_reward` / `prev_score_delta` / `prev_changed` / `prev_op` 五维 one-hot、显式卡死指示位，以及自持 `IngSlot[0..7]` 与手持身份 3 维。

---

## 4. 动作空间与去重掩码

### 4.1 动作空间

`MAX_ACTIONS = 96 × 3 + 9 = 297`：

- **实体指针技能 `0 .. 287`**：对 96 个动态实体 Token 各提供 3 种纯几何操作：
  - `0 = INTERACT(entity_id)`：导航对齐并执行原生交互（拾取/放下/倒料/合盘/上菜/开开关/进入操盘台/走入传送门）；
  - `1 = WORK(entity_id)`：导航对齐并持续按住 `USE`（切菜/洗碗/灭火器喷射，完成瞬间早停）；
  - `2 = THROW_AT(entity_id)`：导航到无遮挡的抛掷位、转向对齐、蓄力抛掷可抛食材（天然支持跨河/隔台抛接）。
- **底层兜底动作 `288 .. 296`**：
  - `288 = WAIT`（原地等待约 `0.24s`）；
  - `289..296 = RAW_MOVE`（8 个方向的原始移动，各约 `0.40s`），用于在 `is_piloting == True` 时**精确驾驶 `PilotMovement / PilotRotation` 移动平台**，或在极端窄缝中脱困。

### 4.2 动作去重规则

v4.0 中，放在灶台上的锅、砧板上的鱼、台面上的盘子会在**同一个 `(x, z)` 位置生成两个可点击目标（`item` + 底层 `station`）**，既稀释动作概率，又引发"空手误点 `cooker_station` 取走空锅"与"切到一半的鱼在 `item` 上屏蔽 `can_int`、却在 `chopping_board` 上漏放 `can_int = True`"两类冲突。

v4.1 实施**严格的物理所有者原则（Zero Cooking Heuristics，100% 物理一对一）**：

1. 若某可放置站点（`cooker_station`, `chopping_board`, `counter`, `conveyor`, `crate`, `plate_slot`）当前 `has_item == True`，且在其 `0.65m` 范围内存在对应的活体 `item` Token：
   - **该格子的 `INTERACT` 与 `WORK` 合法性统一归属顶层 `item` Token**；底层站点 Token 仍保留在 `entities` 中供注意力空间感知，但其 `can_int = False, can_wrk = False`（`can_thr` 仅允许对目标 `item` 或空站点投掷）。
   - **安全回退（Fail-Safe）**：若站点 `has_item == True` 却未匹配到对应 `item` Token（如某些内置组件未导出独立物理附件），自动保留站点 `can_int = True`，避免死锁。
2. 例外站点的纯物理规则：
   - **`washing`（水槽）**：脏盘以内部整数 `plate_count` 存在（不是独立的地上 `item`），故 `can_int = self_holding_dirty`、`can_wrk = (not self_holding) and (sink_dirty > 0)`，始终归属 `washing` 站点。
   - **`serving`（出餐口）**：`can_int = self_holding_plate and (not self_holding_dirty)`。
   - **`bin`（垃圾桶）**：`can_int = self_holding`。
   - **`switch_portal`**：操盘台（`Terminal`）与开关（`SwitchStation`）`can_int = (not self_holding)`（按 `USE` 进入/退出操盘或切方向）、`can_wrk = False`（修复 v4.0 中同时打开 `can_wrk` 导致同一按钮两个重复技能）；玩家传送门（`TeleportalPlayerSender`）`can_int = True`；物品传送门（`TeleportalAttachmentSender`）`can_int = self_holding`、`can_thr = self_holding_throwable`。
   - **`platform`（移动浮桥本体）**：仅作空间观测 Token（`can_int = can_wrk = can_thr = False`），不可直接点击，需通过控制台 + `RAW_MOVE` 驾驶。
   - **正在操盘（`is_piloting == True`）**：合法动作包括 8 方向 `RAW_MOVE`（驾驶平台）、`WAIT`，以及点击任意目标后自动退出操盘并执行。

---

## 5. 网络架构

采用在 `s_sushi_1_1`（`912` 分）与 `s_dynamic_Stage_01` 上已验证成功的**完全独立双塔设计**（`NativeRealMAPPOAgent`），全网强制 `dropout = 0.0`，确保 PPO 的 `train/eval` log-prob 精确一致。

### 5.1 Actor

`NativeV4PointerActor`：

1. **`EgoTerrainResNet`**：输入 `10ch 9×9`，经 `Conv → GroupNorm → 2×ResBlock` 与一次步长为 2 的下采样，再经 `AdaptiveAvgPool(3×3)`，输出 `d_model = 192`；
2. **实体投影 + 4 层 Pre-LN Transformer**（`d = 192, h = 6, ffn = 384, dropout = 0.0`）：处理 `(96, 64)` 实体序列，并使用 `key_padding_mask`；
3. **全局条件注意力池化**：拼接 `[ego_feat, pooled_ent, self_ent, glob_feat]`，经 `LayerNorm → GELU → GRU(256)`（支持按 `resets` 精确截断的 Chunked BPTT `forward_seq`）；
4. **Pointer Skill Head**：由 GRU 隐态投影出 3 个 Skill Query，与 96 个实体 Key 做缩放点积并叠加实体偏置，输出 `96 × 3 = 288` 个指针 logits；再叠加 9 维冗余兜底头，共 `297` 维；非法动作填 `-1e9`。

### 5.2 Critic

`NativeV4IndependentDualCritic`：

- 拥有完全独立的 `EgoTerrainResNet` 与独立的 2 层 Pre-LN Transformer（`critic_d_model = 160`）；拼接双厨的全局上下文与实体特征，经两套完全独立的 **`PopArtValueHead`** 分别输出 `V_ext`（真实得分回报）与 `V_int`（内在探索回报）。
- 彻底避免非平稳的 `V_int` 梯度反向污染 Actor 特征。
