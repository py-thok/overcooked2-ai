# OC2StateBridge — BepInEx 游戏内原生状态桥与技能执行器（v4）

直接运行在 Overcooked! 2（Unity 2017.4 / Mono）进程内的 BepInEx 插件，提供零静态网格的动态实体采集、9×9 自我中心物理地形网格与 25Hz 纯几何技能执行，支持 Linux 无头多实例并发训练。

## 模块结构（`mod/OC2StateBridge/src/`）

| 文件 | 职责 |
| :--- | :--- |
| `Plugin.cs` | BepInEx 入口、TCP 指令分发与独立后台死锁/空闲看门狗（主线程卡死 >45s 强制 `Environment.Exit(0)`） |
| `StateServer.cs` | 回环 TCP 文本协议服务（`GET_STATUS` / `GET_V4` / `STEP_SKILL_2P` / `SETUP_2P` / `LOADLEVEL` / `QUIT`） |
| `EnvControl.cs` | 2P 本地合作初始化（`SETUP_2P`）、零冻结开场跳过（IntroSkip）、锁步推进与 headless 控制 |
| `StateExtractor.cs` | 实时场景/厨具/物体（含 `on_cooker` 与 `m_subProgress`）/移动平台采集、零 PhysX 轻量状态探针、9×9 Ego 地形网格 |
| `SkillExecutor.cs` | 25Hz 纯几何寻路、Pure-Pursuit 导航、悬崖防坠保护（含 `OP_RAW_MOVE`）与严格高亮目标交互 |
| `InputInjector.cs` | 替换 `PlayerControls.ControlScheme` 输入槽位，切关即刻重挂 |
| `JsonParser.cs` / `JsonWriter.cs` | 零外部依赖轻量 JSON 编解码 |

## 核心协议指令

- `PING` → `PONG`
- `SETUP_2P` → `OK`（启用真实 2P 本地合作，消除 1P 的 5× 切菜惩罚）
- `LOADLEVEL <scene>` / `RESET` → `OK`
- `GET_STATUS` → 零 PhysX 轻量状态 JSON（切关轮询专用，规避卸载期段错误）
- `GET_LEVELINFO_FRESH` → 关卡配方树与基础信息 JSON
- `GET_V4` → 全量动态实体 + 平台 + 9×9 Ego 地形快照
- `STEP_SKILL_2P <op0> <tid0> <dx0> <dz0> <op1> <tid1> <dx1> <dz1> <max_dt>` → 单次 RTT 双厨并发技能推进并返回 `v4` 快照
- `QUIT` → 优雅退出当前实例

## 构建与部署

```powershell
# 本地 Release 编译（必须 0 警告 0 错误）
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release

# 部署至 A100 Linux 无头游戏目录
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll
```
