# CLAUDE.md — Overcooked! 2 RL 项目运行与架构总览（v4 生产主线）

> **最后更新**：2026-12-11（全仓已精简为纯 v4 原生真机架构；所有历史模拟器、窗口桥接与旧版 UTD/脚本代码均已移除）

---

## 1. 权威文档索引（先读文档，再动代码）

项目文档拆分为 **4 份高内聚模块化权威文档**，严格按分层查阅：

1. **[docs/01_SYSTEM_ARCHITECTURE.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/01_SYSTEM_ARCHITECTURE.md)** — v4 端到端系统架构、演进复盘、完整观测/动作规范（4 级裁剪、一格一动作去重、`on_cooker`、`PilotMovement` 平台）与独立双塔网络。
2. **[docs/02_RL_ALGORITHM_AND_CURRICULUM.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/02_RL_ALGORITHM_AND_CURRICULUM.md)** — 连续时间 Semi-MDP 双头 GAE、逐厨师技能承诺、分场景 EMA 门控探索与优势均衡、48 维无 Noisy-TV 好奇心、真 Learning-Potential PLR 与 43 关自动课程。
3. **[docs/03_UNITY_BRIDGE_AND_INFRA.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/03_UNITY_BRIDGE_AND_INFRA.md)** — Unity C# Mod 模块契约、Linux A100 部署、Seccomp 沙箱六条铁律与 32 路异步双卡性能模型。
4. **[docs/04_DESIGN_AUDIT_AND_INVARIANTS.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/04_DESIGN_AUDIT_AND_INVARIANTS.md)** — 全 44 关 10 大极限机制审视、历史 Bug 根因库与发版前硬不变量。

*(本地 `docs/hands-on-modern-rl/` 与 `work/decomp/` 为离线参考书与反编译参考目录，已在 `.gitignore` 忽略不入库。)*

---

## 2. 不可违背的四条红线

1. **0% Sim-to-Real Gap**：物理与关卡 100% 跑原生 Linux 无头真机 Unity（`~/oc2_linux`, 44 关瘦身资产 `1.02 GB`），永不写 Python 克隆模拟器。
2. **严格 2P 本地合作**：必须走 `SETUP_2P`（`user_count=2`），绝不退回 1P（`5×` 切菜惩罚）。
3. **100% *The Bitter Lesson***：零菜谱保姆掩码、零人工烹饪规则、零脚本专家示范、零奖励塑形（纯真实游戏得分 `d_score / 20.0`）、全网 `dropout = 0.0`。
4. **先测再训**：每次改完 C# Mod 或 `oc2_rl/real_native/`，必须先 100% 通过 `pytest oc2_rl/tests -q`（含全 44 关离线回归单测），C# 编译必须 0 警告 0 错误。

---

## 3. 活跃代码模块地图

| 层级 | 核心文件 | 职责 |
| :--- | :--- | :--- |
| **C# 真机桥接 Mod** (`net35`) | `mod/OC2StateBridge/src/{Plugin,StateServer,EnvControl,InputInjector,StateExtractor,SkillExecutor,JsonParser,JsonWriter}.cs` | 后台心跳看门狗、2P 会话与零冻结 IntroSkip、零 PhysX `GET_STATUS`、实时 `stations/items(on_cooker)/platforms/ego_grid`、25Hz 悬崖保护纯几何技能执行 |
| **v4 观测、环境与异步池** | `oc2_rl/bridge/client.py`<br>`oc2_rl/real_native/{native_obs,native_env,async_env}.py` | TCP 客户端、4 级裁剪去重观测与 48 维好奇心、动态端口池/RSS 换血/逐厨师承诺掩码、8 分片 32 路零屏障异步池 + `/tmp mmap` + `cuda:1` 推理服务 |
| **双塔网络与训练引擎** | `oc2_rl/real_native/{native_model,train_native_real,real_plr,eval_native_real,bench_linux_a100}.py`<br>`oc2_rl/algo/curiosity.py` | 零 Dropout 独立双塔 Actor/Critic、连续时间 Semi-MDP GAE、分场景门控探索与均衡、真 PLR 43 关课程、真机确定性评测与压测 |
| **配置与回归单测** | `oc2_rl/configs/a100_native_v4_{mvp,all43,1_4_proof}.yaml`<br>`oc2_rl/tests/test_native_real.py`<br>`data/levels/*` | MVP 4 关 / 全战役 43 关 / `1-4` 单关配置、全 44 关离线回归单测与导出元数据 |

---

## 4. 常用构建、部署与运维命令

```powershell
# 本地编译 C# Mod（必须 0 警告 0 错误）并部署到 a100
dotnet build mod\OC2StateBridge\OC2StateBridge.csproj -c Release
scp mod\OC2StateBridge\bin\Release\net35\OC2StateBridge.dll a100:~/oc2_linux/BepInEx/plugins/OC2StateBridge.dll

# 本地运行回归单测
python -m pytest oc2_rl/tests -q
```

```bash
# A100 启动 / 优雅停机
cd ~/overcooked-agent
.venv_a100/bin/python -u -m oc2_rl.real_native.train_native_real \
  --config oc2_rl/configs/a100_native_v4_mvp.yaml
touch ~/overcooked-agent/runs/<run_dir>/STOP
```

---

## 5. Commit 规范

英文、尽量短，结尾附加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。
