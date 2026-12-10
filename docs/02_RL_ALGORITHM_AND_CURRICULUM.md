# 02 — v4.1 RL 算法数学、探索引擎与全 43 关课程设计

> **文档状态**：v4.1 算法设计定稿  
> **更新日期**：2026-12-10  
> **前置阅读**：[01_SYSTEM_ARCHITECTURE.md](file:///C:/Users/13313/Desktop/proj/overcooked-agent/docs/01_SYSTEM_ARCHITECTURE.md)

---

## 1. 外在奖励与连续时间 Semi-MDP 双头 GAE

### 1.1 纯真实游戏得分（100% 零塑形）

$$r_t^{\text{ext}} = \frac{\text{score}_{t+1} - \text{score}_t}{20.0}$$

- 不写任何切菜/放米/煮熟/装盘/挪桥/救火的人工加分，彻底杜绝 Goodhart 刷分漏洞。
- 订单超时扣分（通常 `-30`，对应 $r_t^{\text{ext}} = -1.5$）原样保留，但在 0 出餐阶段通过方差保护防止单步 `-10\sigma` 炸毁内在探索梯度。

### 1.2 精确 `terminated` vs `truncated` + 连续时间 Semi-MDP 折扣

v4.0 早期线上实测暴露过一个极其经典的隐蔽漏洞：**`RAW_MOVE` 时间膨胀作弊**——单步 `RAW_MOVE` 只消耗 `0.40s` 游戏时间，而普通技能平均消耗 `0.72~1.04s`。在定步折扣 $\gamma$ + `max_steps=360` 截断下，策略迅速学会狂按 `RAW_MOVE`（占比飙到 `55%`）来把整局总时间拖短、提前截断以躲避后期订单超时扣分！

v4.1 强制执行**连续时间 Semi-MDP 精确 GAE**（参考 *Hands-on Modern RL* Ch 4.3 & Ch 8.5）：

1. **连续时间步长折扣**：
   $$\gamma_t = \gamma^{\,\text{clip}(\Delta t_t,\, 0.04,\, 2.4) / \Delta t_{\text{ref}}}, \qquad \Delta t_{\text{ref}} = 0.65\text{s}$$
   无论一步技能耗时 `0.24s`（`WAIT`）、`0.40s`（`RAW_MOVE`）还是 `1.80s`（长距走位），单位游戏时间的折扣率恒为常数 $\gamma^{1/\Delta t_{\text{ref}}}$，从数学上彻底消灭“拆碎动作躲避未来惩罚或刷内在分”的套利空间。
2. **终局与截断严格分离**：
   - `terminated = True`（游戏倒计时真正归零）：$V_{\text{next}} = 0$，不 bootstrap；
   - `truncated = True`（达到 `max_steps=600` 或环境故障重启）：使用 reset **之前**同一关卡终态的 `final_obs` 评估 $V_{\text{final}}$ 做 bootstrap，绝不跨回合拿下一局新关卡的 step 0 价值污染本局；
   - 配合 `max_steps = 600`（足以覆盖完整 `210s` 回合，即使全程短动作也不会靠截断躲掉超时）。
3. **双路独立 GAE + 双 PopArt + SmoothL1**：
   - 外在流（$\gamma_{\text{ext}} = 0.995, \lambda = 0.95$）与内在流（$\gamma_{\text{int}} = 0.99, \lambda = 0.95$）分别计算 $(A_t^{\text{ext}}, R_t^{\text{ext}})$ 与 $(A_t^{\text{int}}, R_t^{\text{int}})$；
   - 两套独立 `PopArtValueHead` 各自在线维护 $(\mu, \sigma)$ 并做保输出重参数化，Critic 损失采用归一化空间下的 `F.smooth_l1_loss(beta=1.0)`。

---

## 2. 解决多关梯度压制：分场景门控探索与轨迹均衡（v4.1 核心升级）

### 2.1 v4.0 失败复盘：为什么 `1-1` 的 912 分会杀掉 `1-4` 与 `MP2`？

在 v4.0 的 4 关混合 batch（32 条轨迹）中，存在两重结构性压制：
1. **全局 `int_coef` 过早衰减**：`int_coef` 随全局总步数线性从 `0.35 → 0.04`。当总步数走到 63% 时，`1-1` 已拿到 900 分不再需要探索，但 `1-4` 和 `MP2` 还是 0 出餐——全局衰减把未破冰关的探索引擎提前掐断了！
2. **全局 `adv_ext` 标准化淹没未破冰关**：同一 batch 内，`1-1` 频繁出餐产生 $\pm 4\sigma$ 级巨幅外在优势，而 `1-4` / `MP2` 0 出餐、$A^{\text{ext}} \approx 0$。全局标准化后，未破冰关轨迹的总梯度幅值不到 `1-1` 的 $1/5$，共享 Actor 被完全拽向 `1-1` 的“无锅秒切秒盘”短链反射！

### 2.2 v4.1 纯任务无关解法（零塑形，仅按各关真实 EMA 门控）

异步采样池在每条轨迹的元数据里附带 `scene_name`（零额外开销）。Learner 侧按每条轨迹所属关卡的当前真实得分 `ema = plr.ema_score[scene]` 动态计算该轨迹的探索权重与优势均衡：

1. **分场景门控探索系数 $\beta_b$（Per-Scene Frontier Curiosity Gating）**：
   $$\beta_b = \begin{cases} \beta_{\text{start}} \ (= 0.35), & \text{if } \text{EMA}(s_b) \le 0 \quad \text{(未破冰前沿关：探索引擎全开，永不提前衰减!)} \\ \text{lerp}\!\left(\beta_{\text{start}},\, \beta_{\text{end}},\, \text{clip}\!\left(\frac{\text{EMA}(s_b)}{150},\, 0,\, 1\right)\right), & \text{if } \text{EMA}(s_b) > 0 \quad \text{(已出餐关：分数越高越纯粹追外在分!)} \end{cases}$$
   - **效果**：`s_sushi_1_1`（`EMA = 500+`）自动切到纯外在冲分（$\beta = 0.04$），而 `s_sushi_1_4` / `MovingPlatform2`（`EMA = -150`）只要一天没破冰，就一天保持满额探索权重 $\beta = 0.35$；一旦破冰拿正分，自动丝滑衰减！
2. **分轨迹组外在优势均衡（Preventing Easy-Level Gradient Hijack）**：
   - 将当前 batch 的 `B=32` 条轨迹自然分为两组：**正分轨迹（本轨迹或同场景本批有正得分 $r^{\text{ext}} > 0$）** 与 **零出餐轨迹（本批同场景无正得分）**；
   - 对零出餐轨迹，其外在优势沿用负超时方差保护 `clip((adv_ext - mean) / max(std, 0.35), -2.0, 2.0)`，避免随机撞上订单超时砸下 $-10\sigma$ 噪音；
   - 对每条轨迹合成 $A^{\text{raw}}_{t,b} = \hat{A}^{\text{ext}}_{t,b} + \beta_b \hat{A}^{\text{int}}_{t,b}$ 后，**按轨迹做 RMS 软均衡（`rms_b = sqrt(mean(A_raw[:, b]^2))` 裁剪到 `[0.4, 2.5]` 再全局标准化）**——保证 `1-1` 的高分爆发不会把未破冰关的策略梯度压到趋近于零，同时不破坏同一轨迹内时间步之间的相对优势符号！
3. **健康熵正则退火**：`ent_coef` 仅按当前前沿层进度从 `0.012 → 0.003`（不再跌到过低导致策略僵化在 `1-1` 反射上，也不高到像 v3 `0.03` 那样死锁在均匀随机）。

---

## 3. v4.1 48 维无 Noisy-TV 细粒度好奇心（RND × Episodic NGU）

对照 v2（[obs_builder.py:564-657](file:///C:/Users/13313/Desktop/proj/overcooked-agent/oc2_rl/core/obs_builder.py#L564-L657)）与 v4.0 的成败教训，v4.1 将 `curiosity_state` 升级为 **48 维纯 D4 不变、零时钟、零坐标、零死锅欺骗的物理状态变换指纹**：

| 维段 | 维度 | 物理含义 | 相比 v4.0 修复的漏洞 |
| :---: | :---: | :--- | :--- |
| `0..5` | 6 | 双厨手持摘要（各 3 维：是否持物、盘/厨具/灭火器身份、容器内料数 + 交互/操盘态） | 严格不含厨师 `(x, z)` 坐标（杜绝乱跑刷空间新颖度） |
| `6..13` | 8 | **按 `IngSlot 0..7` 分桶的“已切完食材数”**（严格仅计可切食材切完态，绝不把生海苔/生米误计为已切） | 恢复 v2 细粒度，切黄瓜与切鱼互相正交 |
| `14..21` | 8 | **按 `IngSlot 0..7` 分桶的“正在真灶台/烤炉/搅拌机上烹饪或已熟的食材数”**（严格要求 **`on_cooker == True` 或 `is_cooked/is_mixed == True`**！） | **彻底杀死 v4.0 死锅刷分漏洞**：把锅端下火扔普通台面再倒米，此 8 维恒为 `0`！只有在火上煮才会触发新颖度！ |
| `22..29` | 8 | **按 `IngSlot 0..7` 分桶的“已装入干净盘子的食材数”** | 恢复 v2 细粒度，盘中凑齐海苔+鱼+熟米每加一味都触发独立新颖度 |
| `30..31` | 2 | 生可切料在砧板数、单调切菜总进度（含 `m_subProgress`） | 按住切菜第 1 步即有连续微增量反馈 |
| `32..35` | 4 | **`on_cooker` 锅内料数**、`cook_prog_sum`（仅 `on_cooker` 或已熟）、`mix_prog_sum`、`pots_cooked_or_mixed` 计数 | 精准区分“锅在火上煮”vs“锅离开火” |
| `36..39` | 4 | 盘内总料数、`plates_1` 计数、`plates_2`（≥2 料合盘）计数、`plates_3p`（≥3 料满盘）计数 | 清晰刻画 `1-4` 三料寿司与多料披萨/蛋糕装配阶梯 |
| `40..43` | 4 | 脏盘+水槽脏盘数、洗碗进度、活跃火数+烧焦数、已出餐交付数+连击（严格不含 `score` 与 `len(orders)` 时钟 Noisy-TV） | 覆盖洗碗与灭火闭环 |
| `44..45` | 2 | 地面/台面活体物品总数归一、多料锅数（`len(contents) >= 2`，支持汤锅/披萨炉/蛋糕搅拌机） | 覆盖多料合煮关卡 |
| `46..47` | 2 | **移动平台 D4 不变位移量**（各 `PilotMovement` / `PilotRotation` 距开局初始位姿的量化欧氏位移 / 角度差，步长量化至 `0.4m` 防止物理抖动产生 Noisy-TV！） | **修复 `MovingPlatform2~5` 挪桥 0 好奇心**：把浮桥往任何新格位滑动都会触发强烈正交新颖度，同时因按初始位姿取欧氏位移而 **100% D4 不变**！ |

计算公式保持双时间尺度乘积（并严格在 `reset` 前的 `terminal_curiosity_state` 上打分，杜绝跨局重置假峰）：
$$r_t^{\text{int}} = \text{clip}\!\left(r_{\text{ep}}(z_t) \cdot r_{\text{RND}}(z_t),\; 0,\; 5.0\right)$$
其中 RND 使用无中心 RMS 归一化（`min_rms = 0.25`）防方差塌缩爆炸，预测器每步随机 25% 子集更新；Episodic NGU 维护每环境独立的容量 `128` 环形表、`k = 5` 近邻核距离，回合结束瞬间重置。

---

## 4. 真 Learning-Potential PLR 与全 43 关 4 层自动课程

### 4.1 修复 v4.0 退化的 PLR 公式

v4.0 中 `w(s) = 0.35 * sqrt(staleness) + 0.65 / (1 + max(EMA, 0)/80)` 导致 `1-1`（912 分）与 `1-4`（-150 分）实际采样比几乎还是 **25% : 25%**，因为跳过 5 局后 `0.35 * sqrt(staleness)` 就彻底淹没了 `frontier_bonus`。

v4.1 直接对齐 v2 已验证的 **双分量解耦分布（Score-Priority + Bounded Staleness）**：

对于已解锁前沿池内的每个关卡 $s$：
1. **未掌握优先度（Frontier Need）**：
   - 将关卡分为**前沿未掌握**（`EMA(s) < target_ema`，默认 `target_ema = 120`）与**已掌握复习**（`EMA(s) >= target_ema`）；
   - 未掌握关权重 $u(s) = 1.0 + \text{clip}((0 - \text{EMA}(s)) / 150,\, 0,\, 1) + 0.5 \cdot \text{LP}(s)$（其中 $\text{LP}(s)$ 为该关最近观测到的 Critic TD-error / 学习潜力 EMA）；
   - 已掌握关权重按 v2 风格指数压低：$u(s) = \max\!\left(0.08,\; \exp\!\left(-\frac{\text{EMA}(s) - 60}{150}\right)\right)$。
2. **有界陈旧度混合（防遗忘，绝不反客为主）**：
   $$P(s) = (1 - \rho_{\text{stale}})\,\frac{u(s)}{\sum_{s'} u(s')} + \rho_{\text{stale}}\,\frac{\text{stale}(s)}{\sum_{s'} \text{stale}(s')}, \qquad \rho_{\text{stale}} = 0.12$$
   - **数值验算**（4 关场景：`1-1` EMA=+500、`dyn_01` EMA=-25、`1-4` EMA=-150、`MP2` EMA=-150）：
     - v4.0 实际采样：`1-1 ≈ 25%`，`1-4 ≈ 25%`，`MP2 ≈ 25%`；
     - v4.1 实际采样：**`1-1 ≈ 6~10%`（纯防遗忘），`1-4 ≈ 35%`，`MP2 ≈ 35%`，`dyn_01 ≈ 20%`**——把 **>85% 真机算力直接打在瓶颈关上**！

### 4.2 验证阶梯与 43 关自动解锁路线

| 阶段 | 关卡集合 | 为什么这样分阶 | 自动晋级条件 |
| :--- | :--- | :--- | :--- |
| **验证门禁（MVP-5 或 MVP-4）** | 建议先跑 **MVP-4**（`s_sushi_1_1`, `s_sushi_1_4`, `s_dynamic_Stage_01`, `MovingPlatform2`）直面之前卡死的两座大山；验证双双破冰后立刻扩到 Tier 0→All43 | 同台对照验证 v4.1 修复是否 100% 根治了 v4.0 失败用例 | `1-4` 与 `MP2` 均稳定正出餐（`deliv > 1`, `EMA > 0`） |
| **Tier 0（6 关，自然课程）** | `s_sushi_1_1`, `1_2`, `1_3`, `1_4`, `s_dynamic_Stage_01`, `s_balloon_1_5` | **`1-2` / `1-3` 是原生自带的小图单锅煮饭过渡关**，自然铺平到 `1-4` 与 `1-5`（双厨具）的阶梯 | Tier 0 均分 `EMA >= 40` 且无 0 出餐关 |
| **Tier 1（8 关）** | `s_rapids_2_1`, `s_balloon_2_3`, `2_2`, `s_mine_2_4`, `2_5`, `2_6`, `5_3`, `s_rapids_3_5` | 引入油炸篮、先切后炒、卷饼 `prep_crate`、漂流筏与矿车 | Tier 1 均分 `EMA >= 40` |
| **Tier 2（10 关）** | `s_wizard_3_1`, `3_2`, `3_3`, `5_5`, `s_dynamic_stage_02`, `s_sushi_4_1`, `s_rapids_4_2A`, `s_mine_4_3`, `s_sushi_4_5`, `s_mine_4_6` | 引入内置披萨烤炉、传送门、83 格开关传送带、自动生成台与中阶地震 | Tier 2 均分 `EMA >= 40` |
| **Tier 3（19 关）** | `MovingPlatform2~5`, `s_balloon_5_2`, `s_wizard_school_3_4`, `s_dynamic_stage_03`, `s_balloon_6_4`, `s_space_6_2`, `s_sushi_5_1`, `s_space_6_5_GTG`, 8 个凯文关 `s_city_h1~h8` | 引入连续操盘移动平台、2 阶段 `Mixer→Oven/Steamer` 蛋糕与点心、12 处薄墙与全 8 凯文关 | 全 43 关高分泛化 |

*(注：44 关中仅排除含强制剧情教学的 `s_tutorial_01`；层间按 75% 前沿层 + 25% 已解锁历史层采样防遗忘。)*

### 4.3 Stage-2 高 UTD Off-Policy 回放的严格准入门槛

v3 血泪教训证明：在 Stage-1 还没产出高质量多关出餐轨迹前，开离线高 UTD 只会对 0 分噪声空转过拟合。**v4.1 明确规定**：
- 在 Tier 0 + `MovingPlatform2` 尚未跑出稳定正分之前，**`cuda:1` 专职服务异步 GPU 推理服务器（0 抢占、极低延迟 `mean_ib ≈ 7`）**，不开启独立离线 Stage-2；
- 当 Stage-1 在线策略在全部目标关都稳定出餐且归档轨迹湖累积足量高分/多模态样本后，再视瓶颈决定是否引入**闭环**离线精调（并修复 v3 Stage-2 的 Q_ext 熵膨胀与无权重回流问题）。
