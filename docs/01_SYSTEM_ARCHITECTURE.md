# 01 — v4.1 端到端系统架构与感知/动作设计

> **文档状态**：v4.1 设计定稿（编码前架构冻结基准）  
> **更新日期**：2026-12-10  
> **文档导航**：
> - **本文**（[01_SYSTEM_ARCHITECTURE.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/01_SYSTEM_ARCHITECTURE.md)）：全局架构、演进复盘、v4.1 观测/动作空间与双塔网络
> - [02_RL_ALGORITHM_AND_CURRICULUM.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/02_RL_ALGORITHM_AND_CURRICULUM.md)：Semi-MDP GAE、多关均衡、48 维好奇心、真 PLR 与 43 关课程
> - [03_UNITY_BRIDGE_AND_INFRA.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/03_UNITY_BRIDGE_AND_INFRA.md)：Unity C# Mod v4.1 契约、Linux A100 部署铁律与吞吐工程
> - [04_DESIGN_AUDIT_AND_INVARIANTS.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/04_DESIGN_AUDIT_AND_INVARIANTS.md)：全 44 关极限审视、历史 20 个 Bug 根因库与发版前硬门禁

---

## 1. 第一性原理与四代架构演进

本项目终极目标是在**原生真机 Overcooked! 2（2P 本地合作模式）**上，以 **0% Sim-to-Real Gap** 且 **100% 遵守 *The Bitter Lesson*** 的范式，训练出能泛化至全部 **43 个真实战役关卡**（含移动平台、动态地震、传送门、83 格传送带、2 阶段搅拌/烘烤/蒸煮、火灾与洗碗）的通用双厨协作智能体。

### 1.1 四条不可违背的设计红线

1. **物理与机制 100% 跑原生真机 Unity**：永不手写 Python 克隆模拟器，消除动态地形、刚体物理、抛物线投掷、火灾蔓延、多 `GridManager` 与 44 关长尾机关的 Sim-to-Real 鸿沟。
2. **严格 2P 本地合作模式**：必须用 `SETUP_2P`（`user_count=2`）建立真实双厨会话，根除 1P 模式下 `SingleplayerChopTimeMultiplier = 5`（切一条鱼 35 刀 7.0s → 恢复正常 7 刀 1.4s）。
3. **100% *The Bitter Lesson*（零人工烹饪经验）**：
   - 零菜谱匹配保姆掩码、零人工状态机/策略规则、零脚本专家示范、零奖励塑形（纯真实游戏得分 $r_t^{\text{ext}} = \Delta\text{score}/20$）、全网零 `nn.Dropout`。
   - 允许且**必须**投入工程力量的只有三类领域无关基础能力：**① 真机高吞吐与物理保真；② 完整无盲区的客观物理观测；③ 纯几何/纯物理的通用低层技能与任务无关 RL 算法**。
4. **先审计、再编码、过门禁、后开训**：任何一处新机制改动必须先通过全 44 关边界审计与真机机械冒烟门禁（见 [04_DESIGN_AUDIT_AND_INVARIANTS.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/04_DESIGN_AUDIT_AND_INVARIANTS.md)），杜绝“边跑数小时边打地鼠修 Bug”。

### 1.2 从 v1 到 v4.1 的演进复盘（为什么必须到 v4.1）

| 代际 | 核心范式 | 证明了什么 | 暴露的本质缺陷 |
| :--- | :--- | :--- | :--- |
| **v1** | Python 克隆仿真 + 静态网格宏技能 + PBRS 塑形 + 专家 BC | 通用 Transformer 底座可在静态关上高分泛化（`1-4` 达 `797.6`） | 6 处人工启发式；手写模拟器与真机物理割裂 |
| **v2** | Python 克隆仿真 + Procgen + 零专家/零塑形 + RND×NGU + 真 PLR | **纯自探索 Transformer 可 Zero-Shot 通关 `s_sushi_1_4`** | 导出 44 关实测发现 15 个多 `GridManager`、4 个移动平台、3 个动态地震、3 个传送门、8 个薄墙——Python 模拟器无法覆盖全战役 |
| **v3** | 原生 Linux 无头真机（1P）+ 16 原生微动作 + 零网格 Transformer + 离线 Stage-2 | 打通 88% 资产瘦身（`1.02 GB`）与 `32×` 并发真机基础设施 | 1P 5× 切菜惩罚 + 开局 100 步冻结 + `ent=0.03` 死锁在均匀随机 + 84 万步 0 切菜 0 出餐 + 离线 Stage-2 空转过拟合 |
| **v4.0** | **真 2P 真机 + C# 12.5Hz/50Hz-PhysX 纯几何技能 + 9×9 Ego 地形 + 独立双塔 + 异步双卡** | 吞吐冲到 **`288 mstep/s (180× RT)`**；1 小时内 **`s_sushi_1_1` 飙至 `912` 分**、动态地震关 **`s_dynamic_Stage_01` 破冰至 `-24.5`**；Semi-MDP GAE 根治了 `RAW_MOVE` 时间膨胀刷分 | 迁移 v2 时漏掉 5 项纯物理/RL 设计 + C# 寻路隐患：**① 跨深渊无悬崖保护跳崖到 `-1143m`；② `PilotMovement` 平台 100% 不可见/0 好奇心；③ 锅具无 `on_cooker` 位且与灶台重复生成动作（开局 14 步端走 3 口锅）；④ 45 空台面 / 83 传送带稀释/挤爆动作空间；⑤ `1-1` 900 分压死未破冰关 + PLR 退化为均匀 25% 采样** |
| **v4.1（本设计）** | **完整物理可观测性 + 全 44 关无死角纯几何技能 + 48 维细粒度好奇心 + 分场景门控均衡与真 PLR** | 一次性闭合 v4.0 在 44 关全量审计中暴露的全部 10 类物理与 RL 边界缺口 | 编码前已逐项通过 44 关静态体检与真机门禁设计（见文档 04） |

---

## 2. 端到端系统数据流（v4.1 异步双卡架构）

```mermaid
flowchart TD
    subgraph ACTORS["1. 零屏障异步真机采集层 (8 OS 分片 x 4 独立 Unity 线程 = 32 路 2P 真机)"]
        U["32x Overcooked2.x86_64 (Linux 无头 · 1.02 GB 瘦身资产)<br/>独立 wapi/HOME/Save · liboc2_cpucap (2核) · max_rss=1150MB 换血"]
        MOD["OC2StateBridge.dll v4.1 (C# / net35)<br/>SETUP_2P · 零冻结 IntroSkip · 零 PhysX GET_STATUS<br/>12.5Hz Update / 50Hz PhysX · 悬崖保护 A* · 传送门/开关全支持<br/>每步输出: live stations + items(含 host_kind/on_cooker) + platforms[] + 9x9 ego_grid"]
        OBS["NativeObsBuilderV4 (native_obs.py, v4.1)<br/>Ego (10,9,9) · Entities (96,64) 分层裁剪零溢出 · 去重物理掩码 (297,)<br/>Globals+RL² (32,) · 48 维细粒度无 Noisy-TV 好奇心 · 精确 8x D4 对称"]
        U <--> MOD
        MOD <-->|TCP NoDelay 0.1ms| OBS
    end

    subgraph INFER["2. 独立 GPU 推理服务 (cuda:1 · ~45 MiB VRAM)"]
        SRV["Coalesced Micro-Batch Inference Server (max_wait=1.5ms)<br/>动态合批 32 路独立 Actor 请求 · 原子热更新权重 · 策略滞后 lag <= 4"]
    end

    subgraph SHM["3. 零拷贝轨迹环形池 (/tmp mmap float16 · ~170 MB · 绕开 64MB /dev/shm 限制)"]
        RING["80 槽位 x 64 步轨迹块 (含 pre-reset final_obs & terminal_curiosity & dt_used & scene_id)"]
    end

    subgraph LEARN["4. 异步在线学习器 (cuda:0 · bf16 · ~8.5 GiB VRAM)"]
        NET["双塔独立架构 (dropout=0.0)<br/>Actor: EgoResNet + 4L Pre-LN Transformer + RL² GRU + Pointer(96x3) + Escape(9)<br/>Critic: 独立 EgoResNet + 2L Transformer + 双 PopArt (V_ext, V_int)"]
        ALGO["v4.1 学习引擎 (train_native_real.py)<br/>连续时间 Semi-MDP 双头 GAE (gamma^(dt/dt_ref))<br/>48d RND x Episodic NGU · 分场景 EMA 门控 int_coef · 场景均衡优势<br/>Chunked BPTT (chunk=16) + Schulman KL 早停"]
        PLR["真 Learning-Potential PLR (real_plr.py)<br/>75~85% 激光聚焦未破冰前沿关 · 10~15% 防遗忘复习 · 43 关 4 层自动解锁"]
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

## 3. v4.1 观测空间设计（完全物理可观测，零人工经验）

v4.1 保留 v4.0 的“零静态网格”底座，但针对 44 关全量审计暴露的 4 处缺陷做了彻底重构：**① 引入 `host_kind / on_cooker` 物理宿主标志；② 引入 `PilotMovement / PilotRotation` 移动平台一等实体；③ 强制一格一动作去重；④ 严格的 3 级实体优先级裁剪（保证 114 站点极端关 `s_sushi_4_5` 零溢出，同时消灭 45 空台面噪音）**。

### 3.1 实时 PhysX Ego 地形栅格：`ego_grid (10, 9, 9)`

以当前厨师世界坐标 `(sx, sz)` 为中心、步长 `1.2m`（覆盖 `±4.8m` 局部视野），由 Unity C# `ProbeCellFast`（带按场景缓存的 Collider 角色表）实时射线探得，经 `apply_d4_grid(sym_id)` 旋转对齐：

| 通道 | 物理含义 | 说明 |
| :---: | :--- | :--- |
| `0` | `walkable` | 有合法地板、无深渊/毒障、无障碍物 |
| `1` | `solid_high` | 高墙/不可越过阻挡（`max.y > floor + 1.25m`） |
| `2` | `counter_low` | 低矮台面（阻挡行走但可隔空抛掷 `THROW_AT`） |
| `3` | `hazard / chasm` | `RespawnCollider` 或无地板悬崖区域 |
| `4` | `dy / 20.0` | 相对地板高度差（兼容多层/斜坡/阶梯关） |
| `5..6` | `trav_vx, trav_vz` | 实时传送带地板（`Travelator`）速度向量（随 D4 精确旋转） |
| `7` | `teammate` | 队友所在局部格 |
| `8` | `station_overlay` | 局部站点覆盖（空台面 `0.5`，功能站/占物台面 `1.0`） |
| `9` | `fire_intensity` | 局部火势强度 |

### 3.2 动态实体 Token 序列：`entities (MAX_ENT=96, D_ENT=64)`

#### 3.2.1 严格的 4 级 Token 装填优先级（彻底消灭 `s_sushi_4_5` 溢出与 `s_sushi_1_4` 稀释）

全战役 44 关实测统计：最极端关卡 `s_sushi_4_5` 含 114 个站点（其中 **83 个是传送带格子**），`s_sushi_1_4` 含 **45 个普通台面**，所有关卡去除普通台面与传送带后的**核心功能站总数最多仅 24 个**。因此 v4.1 强制按以下 4 级装填进 `MAX_ENT = 96`：

| 优先级 | 包含实体 | 数量上限（全 44 关实测） | 装填策略 |
| :---: | :--- | :---: | :--- |
| **Tier 0** | `self`、`teammate`、活跃 `orders`（最多 6）、活 `fires` | `2 + 6 + ≤6` | 100% 必装 |
| **Tier 1** | **核心功能站 + 移动平台**：`crate`, `serving`, `chopping_board`, `cooker_station` (Hob/Oven/Mixer/Fryer/Steamer), `washing`, `plate_slot`, `bin`, `switch_portal` (Terminal/Switch/Teleportal), **`platform` (`PilotMovement`/`PilotRotation`)** | 全 44 关最大 `26` | 100% 必装，永不被挤掉 |
| **Tier 2** | **全部活体动态物品**：`plate`, `utensil`, `ingredient`, `extinguisher`（无论放在台面、灶台、传送带还是地面） | 通常 `8..22`（上限 `36`） | 按距自身欧氏距离排序全部装入 |
| **Tier 3** | **空普通台面 & 空传送带（纯空间最近-K 裁剪）**：仅装入**当前无物品**的普通台面与传送带格子 | **空台面最多 `K=6`（若持可抛物，额外保留最多 `2` 个 `2.0..4.6m` 远端空台面供隔岸抛接）+ 空传送带最多 `K=4`** | 彻底终结 `1-4` 45 空台面（动作空间噪音 `75% → 14%`）与 `4-5` 83 传送带 Token 溢出（总 Token 恒 `≤ 68 < 96`） |

#### 3.2.2 64 维实体特征布局（v4.1 精确对齐表）

| 维段 | 维度 | 内容 | v4.1 关键升级 |
| :---: | :---: | :--- | :--- |
| `0..14` | 15 | 实体类别 one-hot：`self, teammate, crate, chopping_board, cooker_station, serving, washing, plate_slot, bin, conveyor, switch_portal, item, fire, order, counter` | 新增 **`platform` 复用于 `switch_portal` 类别 + `ent[62]=1.0`**，或将 `ent[14]` 拆清（见注：我们保持 `D_ENT=64` 不变，把 `ENT_KINDS` 扩为 15 类中的 `platform` 单独占 `ent[14]`、`counter` 占 `ent[13]`? 为保持维度整洁：**直接分配 `0..15` 共 16 类 one-hot，`16..21` 空间几何，`22..27` 工序，`28..35` IngSlot，`36..43` 切/熟，`44..51` 混/工序，`52..63` 物理态**——`16+6+6+8+8+8+12 = 64` 严丝合缝！旧 checkpoint 不兼容直接从零验证更干净**） |
| `16..21` | 6 | 经 D4 变换的自车相对坐标 `(dx, dz)/10`、相对高度 `dy/3`、距离 `dist/10`、次级向量 `(vx, vz)`（厨师朝向 / 传送带流向 / 传送门出口位移 / **控制台所绑移动平台位移 `m_pilotableObject.pos - terminal.pos`**） | **修复 `MovingPlatform2~5` 操盘盲区**：站在左岸控制台时，控制台 Token 的次级向量 + 独立 `platform` Token 实时报告对岸浮桥坐标！ |
| `22..27` | 6 | 6 类标准厨具工序 one-hot：`Pot, FryingPan, Oven (含 OvenTray/OvenCakeTin), DeepFatFryer, Steamer, Mixer` | 覆盖全部 44 关 7 种原始工序名，零遗漏 |
| `28..35` | 8 | 匿名关卡内食材槽 `IngSlot 0..7`（按本关所有菜谱+料箱字典序确定性分配） | 全 44 关最多 8 种食材（`MovingPlatform3`），**全战役 0 哈希冲突** |
| `36..43` | 8 | 逐 `IngSlot` 状态位 A：订单中表示“需切”，物品中表示“已切/已熟” | — |
| `44..51` | 8 | 逐 `IngSlot` 状态位 B：订单中编码精确工序（2 阶段如 `Mixer→Oven/Steamer` 用负号标记），物品中表示“已搅拌” | 精确表达蛋糕/松饼/凯文点心 2 阶段流水线 |
| `52..63` | 12 | 客观物理状态位：`[52]` 物体身份（盘 `+1` / 厨具 `+0.5` / 灭火器 `-1`）、`[53]` 脏/焦/易燃、`[54]` `is_workable`、`[55]` `work_progress`（含 `m_subProgress` 连续值）或洗碗进度、`[56]` `cook_progress / cook_time`、`[57]` `mix_progress / mix_time`、`[58]` `is_cooked / is_mixed / chopped_ready`、`[59]` 火势/订单剩余紧迫度、`[60]` **`on_cooker`（锅具当前是否真正在灶/烤炉/搅拌机/油锅/蒸笼上，纯物理 `AttachStation` 检测！）**、`[61]` 叠盘数/订单序号、`[62]` 本人持有 / 正在交互 / 操盘、`[63]` 队友持有 / 可交互标志 | **根治 v4.0 锅在火上盲区**：锅在灶台上 `ent[60]=1.0`，被端到普通台面或地面立刻变 `0.0`！ |

### 3.3 全局与 RL² 反馈向量：`globals_vec (32,)`

保留 v4.0 已验证有效的 32 维 RL² 设计（剩余时间比、当前分、连击、倍率、交付数、订单数、着火数、厨师槽位、D4 自车速度、`is_interacting`、`is_piloting`、上步 `prev_reward` / `prev_score_delta` / `prev_changed` / `prev_op` 5 维 one-hot / 显式卡死指示位、自持 `IngSlot[0..7]`、手持身份 3 维）。

---

## 4. v4.1 动作空间与“一格一动作”纯物理去重掩码

### 4.1 动作空间：`MAX_ACTIONS = 96 × 3 + 9 = 297`

- **实体指针技能 `0 .. 287`**：对 96 个动态实体 Token 各自提供 3 种纯几何操作：
  - `0 = INTERACT(entity_id)`：导航对齐并执行原生交互（拾取/放下/倒料/合盘/上菜/开开关/进操盘台/走入传送门）；
  - `1 = WORK(entity_id)`：导航对齐并持续按住 `USE`（切菜/洗碗/灭火器喷射，完成瞬间早停）；
  - `2 = THROW_AT(entity_id)`：导航到无遮挡抛掷位、转向对齐、蓄力抛掷可抛食材（天然支持跨河/隔台抛接）。
- **底层逃生舱 `288 .. 296`**：
  - `288 = WAIT`（原地等待约 `0.24s`）；
  - `289..296 = RAW_MOVE`（8 方向原始移动 `~0.40s`，用于在 `is_piloting == True` 时**精确驾驶 `PilotMovement / PilotRotation` 移动平台**，或在极端窄缝脱困）。

### 4.2 一格一动作去重规则（彻底消除 v4.0 的灶台/锅具/砧板重复冲突动作）

在 v4.0 中，放在灶台上的锅、放在砧板上的鱼、放在台面上的盘子，会在**同一个 `(x, z)` 位置生成两个可点击目标（`item` + 底层 `station`）**，既导致动作概率被无意义撕裂，又引发了诸如“空手误点 `cooker_station` 把空锅端走”和“切到一半的鱼在 `item` 屏蔽 `can_int`、却在 `chopping_board` 漏放 `can_int=True`”等冲突。

v4.1 实施**严格的物理所有者原则（Zero Cooking Heuristics，100% 物理一对一）**：

1. 若某可放置站点（`cooker_station`, `chopping_board`, `counter`, `conveyor`, `crate`, `plate_slot`）当前 `has_item == True`，且在其 `0.65m` 范围内存在对应的活体 `item` Token：
   - **该格的 `INTERACT` 与 `WORK` 合法性统一归属顶层的 `item` Token**；底层站点 Token 仍保留在 `entities` 供注意力空间感知，但其 `can_int = False, can_wrk = False`（`can_thr` 仅允许对目标 `item` 或空站点投掷）。
   - **安全回退（Fail-Safe）**：若站点 `has_item == True` 却未匹配到对应 `item` Token（例如某些内置组件未导出独立物理附件），自动保留站点 `can_int = True`，绝不死锁。
2. 例外站点的纯物理规则：
   - **`washing`（水槽）**：脏盘以内部整数 `plate_count` 存在（非独立地上 `item`），故 `can_int = self_holding_dirty`、`can_wrk = (not self_holding) and (sink_dirty > 0)` 始终归属 `washing` 站点。
   - **`serving`（出餐口）**：`can_int = self_holding_plate and (not self_holding_dirty)`。
   - **`bin`（垃圾桶）**：`can_int = self_holding`。
   - **`switch_portal`**：
     - 操盘台（`Terminal`）与开关（`SwitchStation`）：`can_int = (not self_holding)`（按 `USE` 进入/退出操盘或切方向），`can_wrk = False`（修复 v4.0 把 `can_wrk` 也打开导致同一按钮两个重复技能）；
     - 玩家传送门（`TeleportalPlayerSender`）：`can_int = True`（无论是否持物均可走入传送）；
     - 物品传送门（`TeleportalAttachmentSender`）：`can_int = self_holding`、`can_thr = self_holding_throwable`。
   - **`platform`（移动浮桥本体）**：仅作为空间观测 Token（`can_int = can_wrk = can_thr = False`），不可直接点击，需通过控制台 + `RAW_MOVE` 驾驶。
   - **正在操盘状态（`is_piloting == True`）**：合法动作包括 `8 方向 RAW_MOVE`（驾驶平台）、`WAIT`、以及点击任意目标自动退出操盘并去执行。

---

## 5. 双塔零 Dropout 神经网络架构（`NativeRealMAPPOAgent`）

保持 v4.0 已在 `s_sushi_1_1` (`912` 分) 与 `s_dynamic_Stage_01` 上验证成功的**完全独立双塔设计**（全网强制 `dropout = 0.0`，确保 PPO `train/eval` log-prob 精确一致）：

- **共享权重 Ego-Centric Actor（`NativeV4PointerActor`）**：
  1. `EgoTerrainResNet`：`10ch 9×9 → GroupNorm + 2×ResBlock → AdaptiveAvgPool(3×3) → d_model=192`；
  2. `Entity Projection + 4L Pre-LN Transformer`（`d=192, h=6, ffn=384, dropout=0.0`）处理 `(96, 64)` 实体与 `key_padding_mask`；
  3. 全局条件注意力池化 + 拼接 `[ego_feat, pooled_ent, self_ent, glob_feat]` → `LayerNorm → GELU → GRU(256)`（支持按 `resets` 精确截断的 Chunked BPTT `forward_seq`）；
  4. **Pointer Skill Head**：GRU 隐态投影出 3 个 Skill Query 与 96 个实体 Key 做缩放点积 + 实体偏置，输出 `96×3 = 288` 个指针 logits；叠加 9 维 Escape Head，共 `297` 维；非法动作填 `-1e9`。
- **完全独立 Backbone 的 CTDE 双头 Critic（`NativeV4IndependentDualCritic`）**：
  - 拥有完全独立的 `EgoTerrainResNet` + 独立 2 层 Pre-LN Transformer（`critic_d_model=160`），拼接双厨全局上下文与实体特征，经两套完全独立的 **`PopArtValueHead`** 分别输出 `V_ext`（真实得分回报）与 `V_int`（内在探索回报）。
  - 彻底杜绝 0 分期非平稳 `V_int` 梯度反向污染 Actor 特征。
