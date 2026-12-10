# 03 — Unity C# Mod v4.1 协议、Linux A100 部署与性能工程

> **文档状态**：v4.1 引擎与基础设施规范定稿  
> **更新日期**：2026-12-10  
> **相关文档**：[01_SYSTEM_ARCHITECTURE.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/01_SYSTEM_ARCHITECTURE.md) · [04_DESIGN_AUDIT_AND_INVARIANTS.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/04_DESIGN_AUDIT_AND_INVARIANTS.md)

---

## 1. C# 真机桥接 Mod v4.1 全模块契约（`mod/OC2StateBridge/src/`）

编译目标：`net35`（Unity 2017.4 Mono），加载器：BepInEx 5.4.23（Doorstop 4.3.0）。所有运行时渲染/粒子/灯光/音频已静音（`NullGfxDevice` + `NoSound`），同时 **100% 保留 `Mesh` / `Collider` / `Animator` / `PhysX`**，确保物理与官方版本逐 tick 一致。

### 1.1 六大核心模块职责与 v4.1 升级项

| 文件 | 核心职责 | v4.1 新增 / 必改契约 |
| :--- | :--- | :--- |
| [Plugin.cs](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/Plugin.cs) | BepInEx 入口、视觉/音频静音、**独立后台心跳线程看门狗**（主线程卡死 `>45s` 或无指令超时强制 `Environment.Exit(0)`，彻底杜绝 Seccomp 僵尸端口） | 保持独立后台线程看门狗不变 |
| [StateServer.cs](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/StateServer.cs) | `TCP_NODELAY` 长连接、单次 syscall `WriteLineFast`、复用 `ManualResetEvent`；命令集：`PING`、`GET_STATUS`、`GET_V4`、`LEVELINFO`、`SETUP_2P`、`LOADLEVEL`、`RESET`、`STEP_SKILL_2P`、`QUIT` | 保持零分配低延迟协议不变（实测 RTT `0.096 ms`） |
| [EnvControl.cs](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/EnvControl.cs) | `SETUP_2P` 真实双人本地会话（`SplitUser` + `UsersChanged` + `PlayerCount==2`）；`TickIntroSkip` 自动跳过 15s 教学弹窗与 Ready/Go（含 `_introTargetScene` / `_introSawUnload` 防场景切换锁死）；`captureFramerate=25, skill_timescale=2.0` → **`12.5Hz Update`（`dt=0.08s/frame`）+ `50Hz 精确 PhysX`（`fixedDeltaTime=0.02s`）** | 保持不变；严禁在切关卸载期间修改 `captureFramerate` 之外的 PhysX 查询 |
| [InputInjector.cs](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/InputInjector.cs) | 零盲区输入钩子（场景切换瞬间立即重挂 `ControlSchemeData`）；`ApplyWorldMove` 自动适配各关相机轴符号 `move_sign`，在 `is_piloting` (`!pc.enabled`) 时按 `ServerPilotMovement` 原生坐标系直通 `(wx, -wz)` | 保持不变（已通过 `MovingPlatform2` 实机验证可正常驱动对岸浮桥） |
| [StateExtractor.cs](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/StateExtractor.cs) | 轻量零 PhysX `GET_STATUS`（切关轮询绝不碰射线，根治 `rc=-11`）；`CollectStepV4()` 输出 `round_active`、含 `m_subProgress` 完整切菜进度、按场景缓存的 Collider 角色表 `ProbeCellFast` + `9×9 ego_grid`、实时动态 `stations[]` 与 `items[]` | **v4.1 必须新增 3 项客观物理字段**：<br>1. **导出 `platforms[]`**：扫描所有 `PilotMovement` / `PilotRotation`，输出 `{id, name, pos, rot_y, init_pos, init_rot_y}`；<br>2. **关联控制台目标位置**：对含 `Terminal` 组件的 `switch_portal`，把 `terminal.m_pilotableObject.transform.position` 写入 `exit_pos`；<br>3. **每个 `item` 导出精确宿主站点 `host_kind` 与 `on_cooker`**：查 `ClientAttachStation` 反向映射，标明该物品当前是否真正在 `cooker_hob / cooker_oven / cooker_mixer / cooker_fryer / cooker_steamer / chopping_board / conveyor / counter / floor / held`！ |
| [SkillExecutor.cs](file:///C:/Users/13313/Desktop/proj/overcooked-agent/mod/OC2StateBridge/src/SkillExecutor.cs) | 1-RTT 闭环纯几何技能执行器（`WAIT` / `INTERACT` / `WORK` / `THROW_AT` / `RAW_MOVE`）；内置 `ClientTime.m_fLocalRunningTime` 快进同步（修复 `m_pickupDelay=0.5s` 在倍速下变成 7.5s 锁死）；`0.40s` 局部动态 PhysX A\*；`2` 帧 (`0.16s`) settle 消零 1 步交互延迟 | **v4.1 必须修复 4 项纯几何 Bug**：<br>1. **彻底根治跨深渊跳崖（P0）**：删除 `Vector3 wp = goalPos;` 盲走回退！当 A\* 无路径（`WaypointCount == 0`）或已走到崖边最近点且距目标仍 `> 1.55m` 时，**立刻刹车报 `stalled` 退出**；行走前加 `0.65m` 前方地板探针，**无地板禁止迈步**；`doDash` 前沿路径 `0.8m / 1.6m / 2.4m` 三点探针，**任一点无地板禁止冲刺**；<br>2. **修复 `SwitchStation` 按错键（P0）**：`ShouldUseButtonForInteract` 必须先检 `SwitchStation` / `ClientSessionInteractable` 再检 `ClientAttachStation`（修复 `s_sushi_4_5`、`s_sushi_5_1` 开关失效）；<br>3. **补齐 `TeleportalPlayerSender` 走入逻辑（P1）**：目标为玩家传送门时，`OP_INTERACT` 导航**直达传送点中心**（`distXZ < 0.35m`），检测到单帧位移 `> 2.5m` 立即早停报 `done`（修复 `s_wizard_3_3 / 5_5 / 3_4`）；<br>4. **收紧 `serving` 多格站点对齐（P1）**：持有盘子交互 `ClientPlateStation` 时禁止 `fallbackClose` 盲按，必须等 Unity 原生 `IsTargetHighlighted` 为真再触发 `PICKUP`（杜绝斜向接近在地上丢盘）；同时将默认 `max_skill_dt` 从 `1.0s → 1.8s`（到达/完成仍瞬间早停）。 |

---

## 2. Linux A100 部署、资产瘦身与沙箱硬约束（权威唯一出处）

> 本节整合并替代已删除的旧版 `docs/LINUX_DEPLOYMENT_A100.md`，所有条目均已在 `ssh a100` 真机验证固化。

### 2.1 硬件规格与瘦身资产

- **主机规格（`ssh a100`）**：`64` 核 CPU 配额（`cpu.max = 6400000 100000`，Xeon Platinum 8358P）、**`64.0 GiB` 容器内存上限**、`2× NVIDIA A100-SXM4-80GB`、`3.6 TB` 可用 NVMe、`/dev/shm` **硬限 `64 MB`**。
- **游戏部署目录**：`~/oc2_linux`（已通过离线 AssetBundle 依赖闭包裁剪 + `UnityPy` 纹理 4×4 替换 + 音频清空，将全 44 关资产从 **`8.6 GB → 1.02 GB`（`-88.1%`）**，单进程常驻 RSS 压至 `480–750 MB`，切关 `~2.3s`）。
- **DRM 与 Steamworks 绕过（已固化于 `~/oc2_linux/Overcooked2.x86_64`）**：
  - 原版 Linux ELF 入口指向 `.bind` DRM stub（`0x25ae1a0`）；8 字节补丁将 ELF `e_entry` 重定向至明文 glibc `_start`（`0x46d1e0`），零性能损失；
  - `Overcooked2_Data/Plugins/x86_64/libsteam_api.so` 已替换为 Goldberg v0.2.5 + `steam_settings/{steam_appid.txt=728880, disable_networking.txt=1, offline.txt=1}`；
  - Doorstop 必须固定 **4.3.0**（4.22 会秒段错误）。

### 2.2 Coder 沙箱 `Seccomp: 2` 六条生存铁律（绝不可违背）

容器内核开启 `Seccomp: 2`，**禁止一切 `kill` / `pthread_kill` 信号投递（包括对自己子进程发 `SIGKILL` 也返回 `EPERM`）**。因此全链路强制固化以下 6 条铁律（已全部封装于 [native_env.py](file:///C:/Users/13313/Desktop/proj/overcooked-agent/oc2_rl/real_native/native_env.py) 与 [async_env.py](file:///C:/Users/13313/Desktop/proj/overcooked-agent/oc2_rl/real_native/async_env.py)）：

1. **`GC_DONT_GC=1` + 回合间隙 `max_rss_mb=1150` 自愿换血**：老 Boehm GC 靠 `pthread_kill` 触发 stop-the-world，在沙箱内必崩；关闭 GC 后内存随局缓增，每局结束检 RSS，超 `1150 MB` 自动发 TCP `QUIT`（`Application.Quit()` + 250ms `Environment.Exit(0)`）并在独立线程无阻塞重启新实例，**32 路总容器匿名内存稳锁 `29–34 / 64 GiB`**。
2. **后台线程心跳看门狗 + 动态端口轮换池（`8810..9600`）**：任何主线程僵死进程 >45s 自动自杀；即使偶发僵死占端口，动态端口池立即跳过占死端口拉起新 worker，单槽故障永不拖死主进程。*(注：遗留的旧 v3 僵尸进程 PID 124427 占着端口 `8806`，正式池起始端口保持 `base_port: 8810` 完全避开。)*
3. **每 worker 严格目录与 Mono `.wapi` 隔离**：每个端口在 `~/.oc2_workers/w_<port>/` 下硬链接可执行文件与 `libsteam_api.so`、软链接大资产，分配独立 `MONO_DISABLE_SHM=1`、`MONO_SHARED_DIR`、`HOME`、`XDG_*`、`BepInEx/config`、`local_save.txt`，并设 `RLIMIT_CORE=(0, 0)` 防止崩溃写出 35 GB core dump。
4. **`liboc2_cpucap.so` 限核 + `pin_cores=false`**：通过 `LD_PRELOAD=libdoorstop.so:liboc2_cpucap.so`（`OC2_FAKE_NPROCS=2, GC_NPROCS=1`）把每 Unity 进程内部线程数从 `313 → 31`、内核 futex `sys` 占用从 `49% → 5%`，且绝不单核绑核。
5. **零拷贝 `/tmp` `mmap` 环形池（绕开 `/dev/shm` 64 MB 陷阱）**：`AsyncNativeV4Pool` 的 `80×64` 步观测环形缓冲（`float16` 约 `170 MB`）强制落在 `/tmp`（3.6 TB NVMe 文件映射），绝不用 `multiprocessing.shared_memory`（落 `/dev/shm` 会立即触发 `SIGBUS`）。
6. **多卡独立上下文初始化**：推理服务线程（`cuda:1`）必须在线程内部显式调用 `torch.cuda.set_device(infer_device)` 再建 `torch.cuda.Stream`，严禁跨线程共享主进程 `cuda:0` 默认上下文。

---

## 3. 异步双卡吞吐、资源占用与决策视界实测基准

v4.0 已在 `a100` 上实测验证 32 路零屏障异步双卡架构（`8 OS 分片 × 4 独立 Unity 线程`），v4.1 因 `MAX_ENT` 从 `112 → 96` 且 `max_skill_dt` 从 `1.0s → 1.8s`，吞吐与有效实时倍速还将进一步提升：

| 指标 | v3（32 路同步微动作） | v4.0 实测（32 路异步，1.0s） | **v4.1 预期（32 路异步，1.8s + 96 ent）** |
| :--- | :---: | :---: | :---: |
| **聚合步速** | `~65–165 micro/s` | **`267–288 macro/s`** | **`230–270 macro/s`** |
| **等效实时倍速（RT）** | `13–33× RT` | **`165–185× RT`** | **`200–240× RT`**（大地图单步走更远、无效换目标锐减） |
| **单轮 PPO 更新耗时** | `~1.8s` | `1.34–1.44s`（`cuda:0` bf16） | **`~1.15s`**（`MAX_ENT 112→96` 注意力计算降 ~25%） |
| **容器总内存（Anon/RSS）** | `32–42 GiB` | `28.7–31.2 GiB / 64 GiB` | **`~28–31 GiB / 64 GiB`**（`+33 GiB` 安全余量） |
| **CPU / GPU 利用率** | `40/64 核`, 单卡 | `~26/64 核`（0 限流）, `cuda:0` 训 + `cuda:1` 推 | `~26/64 核`（0 限流）, 双卡无争抢 |
| **有效决策视界（`T=64` rollout）** | `12.8s`（根本覆盖不了 1 份煮饭寿司） | `42–55s`（覆盖完整备菜→煮饭→出餐） | **`55–80s`**（覆盖完整 2 阶段蛋糕/点心全链路！） |

---

## 4. 编译、部署与运维命令速查

```powershell
# 1. 本地 Windows 编译 C# Mod（必须 0 警告 0 错误）
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release

# 2. 部署 DLL 与 Python 代码至 a100
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll
```

```bash
# 3. 本地执行 Gate A 离线全 44 关单测
python -m pytest oc2_rl/tests/test_native_real.py -q

# 4. A100 执行 Gate B 5 关真机机械冒烟门禁（每次改 Mod/Obs 后、正式开训前必跑！）
cd ~/overcooked-agent
.venv_a100/bin/python -u oc2_rl/real_native/smoke_verify_v41.py

# 5. A100 启动训练（MVP 4 关 或 全 43 关）
nohup setsid .venv_a100/bin/python -u oc2_rl/real_native/train_native_real.py \
  --config oc2_rl/configs/a100_native_v4_mvp.yaml \
  > logs/native_v41_mvp.log 2>&1 < /dev/null &

# 6. 优雅停训（写入 STOP 文件，保存 final.pt 并 TCP QUIT 退出全部 32 路 Unity）
touch ~/overcooked-agent/runs/<run_dir>/STOP
```
