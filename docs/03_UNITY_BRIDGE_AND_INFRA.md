# 03 — C# Mod 协议、Linux A100 部署与运维

> **当前基础设施版本**：v4.6（实时对齐当前生产代码）
> **更新日期**：2026-12-13
> **相关文档**：[01_SYSTEM_ARCHITECTURE.md](./01_SYSTEM_ARCHITECTURE.md) · [04_DESIGN_AUDIT_AND_INVARIANTS.md](./04_DESIGN_AUDIT_AND_INVARIANTS.md) · **历史演进**：[05_HISTORY_AND_EVOLUTION.md](./05_HISTORY_AND_EVOLUTION.md)

---

## 1. Unity C# Mod 架构与协议契约

- **源码目录**：`mod/OC2StateBridge/src/`（共 8 个零外部依赖 C# 模块）
- **编译目标**：`net35`（Unity 2017.4 Mono），Release 编译必须 0 警告 0 错误
- **插件加载器**：BepInEx 5.4.23 + Doorstop **4.3.0**
- **渲染裁剪**：无头模式下静音全部渲染、粒子、灯光、UI 与音频（`NullGfxDevice` + `NoSound` + `StripVisualsAndAudio`），同时 **100% 保留 `Mesh` / `Collider` / `Animator` / `PhysX`**，物理行为与官方客户端逐 tick 一致；本地评测/录屏时支持切换有窗模式（`HEADLESS 0`）。

### 1.1 模块职责表

| 文件 | 核心职责 |
| :--- | :--- |
| [Plugin.cs](../mod/OC2StateBridge/src/Plugin.cs) | BepInEx 入口（`com.oc2.statebridge`）、环境参数解析（`OC2BRIDGE_PORT / SLIM / MAX_IDLE_SEC / WATCHDOG_SEC`）、**独立后台心跳线程看门狗**（主线程停顿 `> 45s` 或无指令超时即强制 `Environment.Exit(0)`）、TCP 指令分发、以及有窗评测录屏/截图协程（`REC_* / SCREENSHOT`） |
| [StateServer.cs](../mod/OC2StateBridge/src/StateServer.cs) | 回环 TCP 文本协议服务：`TCP_NODELAY`、单次 syscall `WriteLineFast`、复用 `ManualResetEvent`（零分配低延迟，实测 RTT `~0.1 ms`）、记录原子指令活跃时间戳供后台看门狗检测 |
| [EnvControl.cs](../mod/OC2StateBridge/src/EnvControl.cs) | `SETUP_2P` 真实双人本地会话（`ServerUserSystem.SplitUser` / `SplitPadGuest` + `UsersChanged` + `BuildGameInputConfig`）；`IsRoundActive` 真回合判定；`TickIntroSkip` 自动跳过教学弹窗与 Ready/Go（含 `_introTargetScene` / `_introSawUnload` 状态机）；`SkipFirstOrderTimerFreeze` 在开局释放 `ServerCampaignMode` 的 `recipes_before_timer_starts` Suppressor（否则首单前倒计时与订单超时永久冻结，形成“不出餐 = 0 分优于出餐 = -30/单”的奖励倒挂，且单局硬跑满 `max_steps`）；`captureFramerate = 25, SkillTimeScale = 2.0` → **`12.5Hz Update`（`dt = 0.08s`）+ `50Hz 精确 PhysX`（`fixedDeltaTime = 0.02s`）** |
| [InputInjector.cs](../mod/OC2StateBridge/src/InputInjector.cs) | 零盲区输入钩子（切关或 scheme 失配瞬间自动 `ForceRehook`）；`ApplyWorldMove` 自动适配各关 `XAxisAllignment / YAxisAllignment` 相机轴反转，在操盘状态（`!pc.enabled`）下直通 `(wx, -wz)` 适配 `ServerPilotMovement` 原生坐标系 |
| [StateExtractor.cs](../mod/OC2StateBridge/src/StateExtractor.cs) | 1. 零 PhysX / 零全场景扫描的 `GET_STATUS`（切关轮询安全）与 `GET_LEVELINFO_FRESH`；<br>2. `CollectStepV4()` 输出动态 `stations[]`、`items[]`、`platforms[]`（`PilotMovement / PilotRotation` 含 `init_pos / init_rot_y`）、`fires[]`（含 `id / intensity / spread_radius`）与 `9×9 ego_grids`；<br>3. **原生服务端精确动作掩码**（`ComputeStationMasks` / `ComputeItemMasks` 直查 `IHandlePickup` / `IHandlePlacement` / `ClientInteractable` / `IHandleCatch` / `CanHandleThrow`，输出逐厨师位掩码 `p_int / p_wrk / p_thr`）；<br>4. **精确物理宿主与火源传播**：导出每件物品的 `host_id`、`host_kind`、`on_cooker`（严格校验 `m_stationType == GetRequiredStationType()` 或 `IsMixingStation`）、`on_fire`、`host_on_fire`、`is_flying`、`is_throwable`、`work_progress`（含 `m_subProgress`）及丰富手持物品元数据；<br>5. **幽灵/堆叠物品过滤**（`IsGhostOrStackedItem` 剔除 `IsReserved` 盘、盘堆内部子盘、垃圾桶/传送门转交态，并透出 `CleanPlateStack` 顶盘 `contents`）；<br>6. 零 GC 角色缓存探针 `ProbeCellFast`（半径 `0.24m`，v4.6）与零半径悬崖探针 `IsPointOpenChasm`（v4.6 窄缝桥接：双侧共面地板、总跨 `≤ 0.90m`、`|Δy| ≤ 0.65m` 判为可走缝）；<br>7. **v4.6 逐厨师物理可达性**：每快照从各厨师出发做 `0.6m` 网格 PhysX 泛洪（`p_int / p_wrk ≤ 1.85m`、`p_thr 1.2–7.6m`，跟随传送门），导出 `mate_thr`（向队友投掷）、站点 `is_dyn`（移动 / 副 `GridManager` 台面）与 `GetThrowObstacleMask()`（Unity `Attachments` 层碰撞矩阵，忽略仅玩家可见的筏/深渊/台面围栏）；并提供 `TryPlanReachPath` 全局 BFS 兜底（`s_balloon_1_5` `9.6m` 长吧台） |
| [SkillExecutor.cs](../mod/OC2StateBridge/src/SkillExecutor.cs) | 单 RTT 双厨并发纯几何技能执行器（`WAIT / INTERACT / WORK / THROW_AT / RAW_MOVE`）：<br>1. 每帧同步 `ClientTime.m_fLocalRunningTime` 保证加速下拾取冷却时间精确；<br>2. 零 GC `15×15`（`0.85m` 格距、上限 140 扩展）动态 PhysX A\* + Pure-Pursuit `0.65m` 路径点推进 + 传送带地板速度前馈（**v4.6** 本地窗口失败时回退到 `TryPlanReachPath` 全局 BFS，最长 32 个路径点）；<br>3. **全域纯几何防坠护栏**（同时覆盖 A\* 导航与非操盘 `OP_RAW_MOVE`）：无路径直接 `stalled`、A\* 距悬崖 `≥ 0.25m` 净空、行走多点零半径探地（`0.50~1.50m` + `±0.32m` 侧肩）、动量超 `2.0 m/s` 急停刹车、`6.6m × 2.2m` 真朝向冲刺包络；<br>4. 完整特殊机制交互：`SwitchStation / ClientSessionInteractable` 优先按 `USE`、`TeleportalPlayerSender` 走入传送点（瞬移 `> 2.5m` 早停）、`OP_THROW_AT` 查 `CanHandleThrow` + 真实抛物线射程（`1.1–6.2m` 直接松手；`6.2–7.6m` 仅在已站上可达抛掷位/岸边时松手）+ `HasClearThrowLOS` 使用 Unity `Attachments` 层遮挡掩码（v4.6）、`OP_WORK` 远程喷射灭火（`≤ 2.3m`，含父节点 `ServerFlammable` 查找）与完成早停；<br>5. 严格对齐交互：持物仅匹配原生 `m_iHandlePlacement`、出餐口与冲突高亮禁用 `fallbackClose`、高速（`> 1.8 m/s`）先刹车 1 帧、`2` 帧（`0.16s`）settle 后采样；近场对齐阈值统一为 `1.85m`（v4.6，含 `dGoal / PathReachedGoal`） |
| [JsonParser.cs](../mod/OC2StateBridge/src/JsonParser.cs) / [JsonWriter.cs](../mod/OC2StateBridge/src/JsonWriter.cs) | 零第三方依赖、低分配轻量 JSON 编解码（配合预分配 `StringBuilder`） |

### 1.2 TCP 协议指令集

> **v4.4 Bridge 修复要点**（详见 [05](./05_HISTORY_AND_EVOLUTION.md) B31–B33）：
> - **坠落/重生被动化**：`StateExtractor.IsChefIncapacitated` 的判定条件是"无 `GroundCast` 地面接触且 `vy < -3 m/s`"，或者"低于场景最低台面 2.5m"。快照导出 `players[i].incap`；`SkillExecutor` 把这样的厨师处理成状态 `falling` 的被动 WAIT，**不触发早停**。
> - **A\* 队友回退**：避开队友的规划失败时，先不避让队友重规划，再交给物理与 `CheckStall` 裁决。
> - **同步指令防错位**：每条同步指令新建 `SyncRequest`；15s 超时后标记 `Abandoned`，主线程跳过不执行。Python `step_skill_2p` 收到 `{"error"}` 会抛异常，由 env 层按截断恢复。

> **v4.6 Bridge 修复要点**（详见 [05](./05_HISTORY_AND_EVOLUTION.md) B39–B42）：
> - **空气墙**：v4.5 的可达性掩码用 `1.45m / 4.4m`，且 `ProbeCellFast` 半径 `0.16m`，与零半径 `IsPointOpenChasm` 在 `s_balloon_1_5` `x≈15.8` 的地板拼接缝上互相矛盾（前者判通、后者判悬崖）。v4.6 改为 `1.85m / 7.6m`、探针半径 `0.24m`，并给 `IsPointOpenChasm` 增加窄缝桥接（双侧共面、总跨 `≤ 0.90m`、`|Δy| ≤ 0.65m`）。
> - **长吧台绕行**：本地 `15×15` A\* 够不到 `s_balloon_1_5` 的 `9.6m` 中央长台，新增从可达格图出发的全局 BFS（`TryPlanReachPath`）。
> - **投掷射程**：真实抛物线约 `6.8m`（台面）/ `7.4m`（地板），v4.5 的 `4.4m` 截断导致 `s_rapids_2_1` 双筏之间无法传递；v4.6 放开到 `7.6m`，并优先 `≤ 5.8m` 的可靠落点。`HasClearThrowLOS` 改用 `Attachments` 层掩码，不再被只挡玩家的隐形围栏误挡。
> - **队友投掷**：`teammate` Token 带真实 `id`，由 `mate_thr` 门控 `THROW_AT(teammate)`（`INTERACT / WORK` 永远屏蔽）。
> - **动态台面**：站点导出 `is_dyn`（移动 / 副 `GridManager`，或相对初始位姿位移 `> 0.2m`），Tier 3 预留 2 个槽位，摆渡台面不再被静态台面挤出。

| 类别 | 指令 | 返回 | 说明 |
| :--- | :--- | :--- | :--- |
| **连通与计时** | `PING` / `TIMING` | `PONG` / JSON | 存活检测与单步耗时统计 |
| **会话与关卡** | `ENGAGE` / `SETUP_2P` / `LOADLEVEL <scene>` / `RESET` | `OK` | 跳过标题、建立 2P 本地合作、切关/重开并自动启动 IntroSkip |
| **环境配置** | `PAUSE 0\|1` / `HEADLESS 0\|1` / `MODE drive\|sniff` / `TIMESCALE <f>` / `CONFIG <k>=<v>` | `OK` | 锁步暂停、无头/有窗切换、输入模式与 `skill_timescale` 配置 |
| **轻量查询** | `GET_STATUS` / `GET_LEVELINFO_FRESH` | JSON | 零 PhysX 状态探针（切关轮询专用）与配方树提取 |
| **快照与步进** | `GET_V4` / `STEP_SKILL_2P <op0> <tid0> <dx0> <dz0> <op1> <tid1> <dx1> <dz1> <max_dt>` | JSON | 全量动态实体/平台/Ego 地形快照与单 RTT 双厨并发技能执行 |
| **录屏与退出** | `REC_START <path>` / `REC_FRAME` / `REC_STOP` / `SCREENSHOT <path>` / `QUIT` | `OK` | 有窗模式帧采集；`QUIT` 主动触发 `Application.Quit()` + `200ms` 后 `Environment.Exit(0)` |

---

## 2. Linux A100 部署与 Seccomp 沙箱约束

### 2.1 硬件规格与资产部署

- **训练主机（`ssh a100`）**：`64` 核 CPU 配额（Xeon Platinum 8358P）、**`64.0 GiB` 容器内存上限**、`2× NVIDIA A100-SXM4-80GB`、`3.6 TB` NVMe、`/dev/shm` **硬限 `64 MB`**。
- **游戏部署目录**：`~/oc2_linux`。全 44 关资产经 AssetBundle 依赖闭包裁剪 + 纹理降采 + 音频清空压缩至 **`1.02 GB`**，单进程常驻 RSS `480–750 MB`，切关耗时约 `2.3s`。
- **ELF 与离线环境**：
  - `Overcooked2.x86_64` 已修补 ELF `e_entry` 指向 glibc `_start`（`0x46d1e0`），绕过原版 `.bind` stub；
  - `Overcooked2_Data/Plugins/x86_64/libsteam_api.so` 使用 Goldberg v0.2.5 + `steam_settings/{steam_appid.txt=728880, disable_networking.txt=1, offline.txt=1}`；
  - Doorstop 固定为 **4.3.0**。

### 2.2 Seccomp 沙箱六条运行约束

容器启用 `Seccomp: 2`，**内核禁止一切 `kill` / `pthread_kill` 信号投递**。全链路在 [native_env.py](../oc2_rl/real_native/native_env.py) 与 [async_env.py](../oc2_rl/real_native/async_env.py) 中强制执行以下六条约束：

1. **`GC_DONT_GC=1` + 回合间隙 `max_rss_mb = 1150` 主动换血**：Boehm GC 依赖 `pthread_kill` 执行 stop-the-world，在沙箱内必崩；关闭 GC 后于回合间隙巡检 `/proc/<pid>/status` `VmRSS`，超阈值即发 TCP `QUIT` 主动退出并在当前槽位独立拉起新实例（各槽位阈值按 `0.86..1.10×` 错峰防雪崩）。
2. **后台线程看门狗 + 动态端口轮换池（`8810..9600`）**：Unity 主线程僵死超过 `45s` 或指令空闲超时由 C# 后台线程自毁退出；若偶发僵死占住端口，`DynamicPortPool` 自动跳过已占端口并轮换新端口，确保单槽位故障零扩散。
3. **每 Worker 严格目录与 `.wapi` 隔离**：每个端口在 `~/.oc2_workers/w_<port>/` 下硬链接可执行文件与 `libsteam_api.so`、软链接大资产，独立分配 `MONO_DISABLE_SHM=1`、`MONO_SHARED_DIR`、`HOME`、`XDG_*`、`BepInEx/config` 与 `local_save.txt`，并设 `RLIMIT_CORE = (0, 0)` 禁止写出核心转储。
4. **`liboc2_cpucap.so` 限核 + `pin_cores = false`**：通过 `LD_PRELOAD = libdoorstop.so:liboc2_cpucap.so`（`OC2_FAKE_NPROCS = 2, GC_NPROCS = 1`，源码见 [liboc2_cpucap.c](../oc2_rl/real_native/liboc2_cpucap.c)）拦截 `sysconf / get_nprocs / sched_getaffinity`，将单 Unity 进程线程数由 `~313` 压至 `~31`，大幅消除 futex 争抢；不做单核 `taskset` 绑定。
5. **零拷贝 `/tmp` `mmap` 环形轨迹池**：`AsyncNativeV4Pool` 将 `80 × 64` 步环形缓冲（大观测张量存 `float16`，标量/奖励/logp/好奇心/GRU 隐态存 `float32`，共约 `170–182 MB`）映射在 `/tmp` NVMe 文件上，完全绕开 `64 MB` `/dev/shm` 上限（避免 `SIGBUS`）。
6. **双卡独立上下文初始化**：推理服务线程（`cuda:1`）启动后先在线程内显式执行 `torch.cuda.set_device(infer_device)` 再创建独立 `torch.cuda.Stream`，与主线程训练上下文（`cuda:0`）完全隔离。

---

## 3. 异步双卡系统配置与资源画像

当前 32 路标准生产架构（`8 OS 分片 × 4 独立 Unity 线程`，`T = 64`，`n_slots = 2E + 16 = 80`，`max_skill_dt = 1.8s`）：

| 维度 | 当前标准规格 / 稳态区间 |
| :--- | :--- |
| **并发拓扑** | `num_envs = 32`、`num_proc_shards = 8`（每进程 4 个完全无屏障独立 env 线程，零跨 env reset/crash 阻塞） |
| **GPU 分工** | `cuda:0`（Learner，bf16 前向 + FP32 关键损失，约 `8–9 GiB VRAM`）+ `cuda:1`（合并微批推理服务，`max_batch_wait_ms = 1.5`，满 8/16 即刷，约 `< 100 MiB VRAM`） |
| **策略滞后控制** | `max_policy_lag = 4`（超限陈旧轨迹仅记录回合分与 PLR、同步重置 NGU 记忆后丢弃，不污染 PPO 更新） |
| **内存稳态** | 32 路总容器匿名内存稳定在 `~28–32 GiB / 64 GiB`（预留 `> 30 GiB` 安全余量） |
| **CPU 稳态** | 约 `26 / 64` 核（零 cgroup 限流） |
| **有效吞吐与视界** | `~230–270 macro/s`（等效 `~200–240× RT`），单次 `T = 64` 轨迹有效决策视界 `55–80s` 游戏时间，单轮 PPO 更新耗时 `~1.1–1.3s` |

---

## 4. 构建、测试、训练与评测命令速查

### 4.1 本地开发（Windows）

```powershell
# 1. Release 编译 C# Mod（必须 0 警告 0 错误）
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release

# 2. 部署 Mod 至 A100 无头目录
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll

# 3. 执行离线全 44 关单测回归
python -m pytest oc2_rl/tests -q

# 4. 本地有窗可视化评测 / 录屏（720p 窗口，不启用 headless）
python -m oc2_rl.real_native.eval_native_real `
  --ckpt checkpoints/best.pt `
  --game-dir "C:\Path\To\Overcooked! 2" `
  --scenes s_sushi_1_4 `
  --windowed --skill-timescale 1.0 --max-steps 2500
```

### 4.2 A100 训练与运维（Linux）

```bash
# 1. 启动训练（按需选择 1_4_proof / mvp / all43 配置）
cd ~/overcooked-agent
nohup setsid .venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_native_v4_1_4_proof.yaml \
  > logs/native_v43_1_4_proof.log 2>&1 < /dev/null &

# 2. 断点续训（v4.4：all43 配置的 reset_unlocked_on_resume=true 会把 v4.3 检查点重新锁回 Tier 0）
nohup setsid .venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_native_v4_all43.yaml \
  --resume runs/<run_dir>/final.pt > logs/native_v44_all43.log 2>&1 < /dev/null &

# 3. 真机确定性无头评测
.venv_a100/bin/python -u -m oc2_rl.real_native.eval_native_real \
  --ckpt runs/<run_dir>/best.pt \
  --game-dir ~/oc2_linux \
  --scenes s_sushi_1_1 s_sushi_1_4 s_dynamic_Stage_01 MovingPlatform2 \
  --max-steps 2500

# 4. 优雅停训（保存 final.pt 并向全部 32 路 Unity 发送 TCP QUIT）
touch ~/overcooked-agent/runs/<run_dir>/STOP
```
