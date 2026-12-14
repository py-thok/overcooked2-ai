# 01 — 网络 Lipschitz 常数爆炸与 KL 假阳性早停

> **关联 Bug**：[B43](../05_HISTORY_AND_EVOLUTION.md)
> **涉及代码**：[native_model.py](../../oc2_rl/real_native/native_model.py) · [train_native_real.py](../../oc2_rl/real_native/train_native_real.py)
> **最后更新**：2026-12-13

---

## 0. TL;DR

`u2000+` 之后训练进入平台期，表面上像"收敛了"，实际上是**策略变尖**：

- 参数只动 `1e-4`，单个样本的 logit 却跳 `43.4`、`Δlogp = 22.14`；
- PPO 的 k3 KL 估计器被这一个样本主导，`approx_kl` 飙到 **199,165**；
- 早停立刻触发，**77.6% 的更新跑不完 4 个 epoch**；
- 有效步长趋零，策略不再更新，于是保持尖锐——形成"高敏感、零学习"的伪停滞闭环。

根因是三级**乘性**放大：

```
注意力 1-hot 悬崖  ×  GRU 混沌翻转  ×  无界指针头
   (Δ=8.83)            (Δ=1.75)         (×19 → Δ=33.69)
```

叠加两个放大器：

- **k3 KL 估计器重尾**（`clamp(±20)` 在 log 空间等于没裁）；
- **无 weight decay 的 Adam**（权重范数单调增长，5000 步涨 850 倍）。

---

## 1. 现象：监控上看到什么

| 指标 | 正常区间 | 故障期 |
| :--- | :--- | :--- |
| `approx_kl` | `0.01–0.03` | 峰值 **199,165**（复现时 236,937） |
| `clip_frac` | `≥ 0.10` | `0.136 → 0.041` 持续萎缩 |
| `grad_norm` | `~1–2` | 膨胀 `4.3×`，长期被 `0.5` 重裁剪 |
| 早停比例 | `< 20%` | **77.6%** 的更新跑不完 4 个 epoch |
| `ent` | `1.2–1.7` | 单调下降（策略变确定） |
| 出餐 / 得分 | 缓慢上升 | 横盘 |

关键矛盾：**`grad_norm` 很大，但参数实际只动了 `1e-4`**。这说明问题不在"步长太大"，而在"**曲率太大**"。

---

## 2. 复现：把"玄学"变成可测的数

用 `ckpt_upd_05000.pt` + 真实归档切片，做**单步 FP32 Adam 更新**（`lr = 1e-4`，排除 bf16 误差与非法动作）：

| 测量 | 数值 |
| :--- | ---: |
| 所有参数最大改动 | `1.0e-4` |
| 单样本 `\|Δlogit\|` | **43.4** |
| 单样本 `Δlogp` | **22.14** |
| 单步 `approx_kl` | **236,937** |

于是可以反推网络的局部敏感度：

$$
L \;=\; \left\|\frac{\partial\, \text{logits}}{\partial \theta}\right\| \;\approx\; \frac{|\Delta \text{logit}|}{\eta \|g\|} \;\approx\; \frac{43.4}{10^{-4}} \;\approx\; 4.3\times 10^{5}
$$

正常训练的 $L$ 在 $10^2 \sim 10^3$，这里高了 **2–3 个数量级**。

---

## 3. 数学框架：为什么"参数动一点"会"logit 动很多"

一次梯度更新 $\theta' = \theta - \eta g$，输出变化的一阶近似是：

$$
|\Delta z| \;\le\; L \cdot \eta \|g\|
$$

$L$ 是**各层雅可比范数的乘积**：

$$
L \;\approx\; L_{\text{attn}} \times L_{\text{GRU}} \times L_{\text{pointer}}
$$

所以只要每一层都"稍微"敏感一点，乘积就会爆炸。下面逐层拆。

---

## 4. 三级级联放大

### 4.1 第 1 级：注意力 QK 悬崖

**修复前的代码**（`nn.MultiheadAttention`，无 QK-Norm）：

```python
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
w = torch.softmax(scores_f, dim=-1)
```

- `pool_q / pool_k` 是 `Linear(192, 192)`，被 `_ortho_init(gain=√2)` 初始化 → 权重范数 $\approx \sqrt{2 \times 192} \approx 19.6$。
- 4 层 Pre-LN 残差流 `absmax` 一路堆到 **59.4**，`pool_scores` 达到 **44.9**。
- 在 44.9 的 logit 差上做 softmax，分布已经是**数值上的 1-hot**（$e^{44.9} \approx 3\times10^{19}$）。
- softmax 的雅可比在饱和区趋 0，**但在 argmax 翻转点附近是 O(1) 的陡壁**。参数动 `1e-4` 就足以让"关注实体 A"变成"关注实体 B"，下游表征跳变 **Δ = 8.83**。

> 这不是"训练不稳"，是**策略把注意力压成了硬选择**。越确定，越脆。

### 4.2 第 2 级：GRU 门控混沌

**修复前的代码**（默认初始化、无后置 LN、无 weight decay）：

```python
self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
```

- `W_hh` 的谱范数涨到 **19.1**，远大于 1 → 系统处于**混沌区**。
- 16 步序列上，敏感度按 $\|W_{hh}\|^t$ 指数增长（tanh 饱和会压住，但仍是临界放大）。
- 实测：`pre_gru` 只变 **0.11**，第 12 步隐状态从 **+0.87 翻到 −0.88**（$\Delta = 1.75$）——正好穿过 tanh 原点，斜率最大。

三个结构性原因叠加：

1. **没有 weight decay**：`torch.optim.Adam` 默认 `weight_decay=0`；
2. **GRU 没有正交初始化**：`_ortho_init` 只作用于 `Linear/Conv2d`，漏掉了 `nn.GRU`；
3. **GRU 输出没有 LayerNorm**：隐状态无界。

### 4.3 第 3 级：双线性指针头再放大 19 倍

**修复前的代码**（无归一化、无 logit soft-cap）：

```python
sq = self.skill_queries(out_flat).view(M, NUM_ENTITY_SKILLS, self.d_model)
ek = self.ent_keys(h_ent_flat)
ptr = torch.einsum("msd,mkd->mks", sq, ek) / math.sqrt(self.d_model)
```

- `skill_queries` 权重范数从初始 `0.01` 涨到 `3.76 (u200) → 6.30 (u1200) → 8.51 (u5000)`——**850 倍**。
- 双线性形式对输入是**乘性**的：$\Delta \text{ptr} \approx \Delta h_{\text{gru}} \cdot \|e_k\| / \sqrt{d}$，而 $\|e_k\| \approx 19$。
- 于是 $\Delta h = 1.75$ → **$\Delta \text{ptr} = 33.69$**（放大 19 倍）。
- 合法 logit 幅度膨胀到 `absmax = 71.24`（`min_legal_logp = -73.56`）。

---

## 5. 为什么 KL 会到 199,165：k3 估计器的长尾

PPO 的 KL 监控（[train_native_real.py:1367-1370](../../oc2_rl/real_native/train_native_real.py#L1367-L1370)）：

```python
log_ratio = new_lp - mb_prox_lp
ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
approx_kl = (((ratio - 1.0) - log_ratio) * dec_mask).sum() / dec_denom
```

这是 Schulman 的 **k3 估计器** $\hat{\text{KL}} = \mathbb{E}[r - 1 - \log r]$。它的问题不是无偏性，而是**重尾**：

- `clamp(-20, 20)` 是在 **log 空间**裁剪，等价于 $r \in [e^{-20}, e^{20}] = [2\times10^{-9}, 4.85\times10^{8}]$——**等于没裁**。
- 一个样本 `log_ratio = 22.14` → $r = 4.85\times10^{8}$ → 对均值的贡献 $\frac{4.85\times10^8}{2436} \approx 199{,}165$。
- 但**真实 KL** 呢？这个状态的概率约为 $1/2436$，它对 KL 的贡献是 $\frac{22.14}{2436} \approx 0.009$，**远低于 `target_kl = 0.025`**（早停阈值 `1.5× = 0.0375`）。

> 结论：**早停是被估计器方差触发的，不是真实的信赖域被破坏。** k3 在期望上无偏，但在策略变尖时方差爆炸；k1 估计器（$\mathbb{E}[-\log r]$）方差小得多，不会这样。

同样的重尾也污染了梯度（`surr1 = ratio * adv` 用的是 $e^{20}$ 量级）。如果 `adv < 0`，`pg_loss` 会变成一个巨大的负数。但 **`grad_norm` 裁剪到 `0.5`** 把它压住了——这就是"**参数只动 1e-4**"的原因，也是"**极度敏感但有效步长趋零**"的来源。

---

## 6. 伪停滞闭环：为什么是"后期"才爆

| 阶段 | 现象 |
| :--- | :--- |
| u0–2000 | 看起来正常，`kl ≈ 0.02`，注意力还比较软 |
| u2000–5000 | 权重范数单调增长（无 decay），注意力 1-hot 化，熵 `1.7 → 1.2 → 更低` |
| u5000+ | $L$ 越过临界点，单个样本就能触发早停 |

这是一个**正反馈闭环**：

```
策略变尖 → L 变大 → 单个样本 KL 爆表 → 早停 → 有效步长变小 → 策略不再变化 → 保持尖锐
```

所以后期 `clip_frac` 从 `0.136` 萎缩到 `0.041`——**不是收敛，是冻结**。

---

## 7. 为什么常规护栏一个都没拦住

| 护栏 | 为什么失效 |
| :--- | :--- |
| `grad_norm` clip `0.5` | 全局范数裁剪只限总步长，不改变**方向上的条件数**；$L$ 大时方向本身就是噪声 |
| PPO ratio clip `±0.2` | 只作用于 `surr2`，`surr1` 和 KL 仍用未裁剪的 $r$ |
| `log_ratio.clamp(-20, 20)` | 在 log 空间，等价于 $r$ 最大 $10^8$，**形同虚设** |
| lr 退火 | 降低步长，但 $L$ 也在涨；且早停让有效步长更小 |
| KL 早停 | 用 k3 估计器 → 被单样本主导 → **假阳性** |
| 熵守卫 | 只控 `ent_coef`，不控 logit 尺度 |

---

## 8. 修复：把"增益"从源头关掉

### 8.1 无仿射 QK-Norm（Actor + Critic 共用）

[native_model.py:132-180](../../oc2_rl/real_native/native_model.py#L132-L180) 把 `nn.MultiheadAttention` 拆成显式 `q_proj / k_proj / v_proj / out_proj`，并在 q/k 上做**无仿射 LayerNorm**（`elementwise_affine=False`）+ 有界可学习缩放：

```python
self.q_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
self.k_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
self.attn_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.5))

q = self.q_norm(self.q_proj(h).view(...)).transpose(1, 2)
k = self.k_norm(self.k_proj(h).view(...)).transpose(1, 2)
scale = self.attn_scale.clamp(0.5, 3.0) / math.sqrt(self.head_dim)
scores = torch.matmul(q, k.transpose(-2, -1)) * scale
```

**作用**：attention logit 只取决于 q/k 的**方向**，不再随权重范数增长。权重再涨，softmax 也不会自动 1-hot 化。

### 8.2 全局池化与指针头也接 QK-Norm

```python
self.pool_q_norm = nn.LayerNorm(d_model, elementwise_affine=False)
self.pool_k_norm = nn.LayerNorm(d_model, elementwise_affine=False)
self.pool_scale = nn.Parameter(torch.tensor(1.5))

self.sq_norm = nn.LayerNorm(d_model, elementwise_affine=False)
self.ek_norm = nn.LayerNorm(d_model, elementwise_affine=False)
self.ptr_scale = nn.Parameter(torch.tensor(0.25))
```

- `pool_scale.clamp(0.5, 3.0) / sqrt(d_model)`；
- `ptr_scale.clamp(0.1, 3.0) / sqrt(d_model)`。

**作用**：最后一级的乘性放大被拆掉——`Δgru` 不再能通过 `‖ek‖` 放大 19 倍。

### 8.3 残差出口 `1/√(2L)` 缩放

```python
self._resid_scale = 1.0 / math.sqrt(2.0 * max(int(n_layers), 1))

def init_residual_projections(self) -> None:
    _ortho_init(self.out_proj, gain=self._resid_scale)
    _ortho_init(self.ffn[2], gain=self._resid_scale)
```

**作用**：残差流范数从"随深度增长"变成 O(1)，`absmax` 不再堆到 59.4。

### 8.4 GRU 稳定性

```python
elif isinstance(m, nn.GRU):
    for name, param in m.named_parameters():
        if "weight_ih" in name:
            nn.init.orthogonal_(param, gain=1.0)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param, gain=1.0)
        elif "bias" in name:
            nn.init.zeros_(param)
```

- `weight_ih / weight_hh` 正交初始化（谱范数 = 1，脱离混沌区）；
- GRU 输出后新增 `post_gru_ln = nn.LayerNorm(hidden_dim)`；
- 配合 AdamW 的 weight decay，`W_hh` 范数不再单调增长。

### 8.5 Logit Soft-Cap

Actor 的 297 维动作 logits（[native_model.py:318-322](../../oc2_rl/real_native/native_model.py#L318-L322)）与 Critic 的注意力池化打分统一封顶：

```python
if self.logit_softcap > 0.0:
    cap = self.logit_softcap          # 15.0
    raw_logits = cap * torch.tanh(raw_logits / cap)

# Critic 池化
w = 15.0 * torch.tanh(w / 15.0)
```

**作用**：数学上封死 `|logit| < 15`，任何单步扰动都不可能再产生 `Δlogp = 22`。

### 8.6 解耦 AdamW

[train_native_real.py:157-200](../../oc2_rl/real_native/train_native_real.py#L157-L200)：

```python
def build_ppo_optimizer(agent, lr_actor, lr_critic, weight_decay=1e-4):
    # 4 组：actor/critic × decay/non-decay
    # 仅 2D+ 权重衰减；bias、LayerNorm/GroupNorm、缩放标量、PopArt 头全部 0.0
    ...
    return torch.optim.AdamW(groups, eps=1e-5)

def set_ppo_lr(opt, lr_actor, lr_critic, lr_scale):
    for pg in opt.param_groups:
        base = lr_actor if pg.get("role") == "actor" else lr_critic
        pg["lr"] = base * lr_scale
```

- 退火：`lr_scale = 1.0 - 0.70 * progress`，**下限 0.30×**（原来 0.25× 且只更新前两组）；
- `set_ppo_lr` 现在更新全部 4 组，不会出现"退火只退了一半参数"的问题。

### 8.7 配置

| 配置 | 值 | 说明 |
| :--- | :--- | :--- |
| `logit_softcap` | `15.0` | 动作 logit 封顶 |
| `weight_decay` | `1e-4` | 仅 2D+ 权重 |
| `rollout_steps` | `96` | 视界 `64 → 96`（B44） |
| `int_coef_start` | `0.25` | 内在牵引 `0.35 → 0.25`（B44） |
| `target_kl` | `0.025` | 早停阈值 `1.5× = 0.0375` |

---

## 9. 修复后的数学保证

| 量 | 修复前 | 修复后 |
| :--- | :--- | :--- |
| 动作 logit 上界 | `absmax = 71.24` | **`< 15`**（`15·tanh`） |
| attention logit | 随权重范数无界增长（`pool_scores = 44.9`） | 只依赖 q/k 方向，缩放 `clamp(0.5, 3.0)` 有界 |
| 指针 logit | 乘性放大 19× | `LN + clamp(0.1, 3.0)` 解耦 |
| `W_hh` 谱范数 | `19.1` 且单调增长 | 正交初始化 `≈ 1` + weight decay |
| 残差流 `absmax` | `59.4` | O(1)（`1/√(2L)` 缩放） |
| 单步 `\|Δlogp\|` | `22.14` | 受 `softcap` 与 LN 双重约束 |

> 注意：这些是**上界**。实际值取决于训练轨迹，但"参数微调 → logit 跳 20"的通道已经被物理封死。

---

## 10. 验收：怎么证明修好了

### 10.1 单步复现（最快）

对同一个 `ckpt_upd_05000.pt` + 同一批归档切片，重跑 FP32 单步：

- 断言 `|Δlogit| < 15`（softcap 上界）；
- 断言 `approx_kl < 0.05`；
- 断言 `log_ratio.abs().max() < 15`。

### 10.2 回归测试

[`test_v46_lipschitz_stability_softcap_and_adamw_param_groups`](../../oc2_rl/tests/test_native_real.py#L1252) 已覆盖：

1. **logit 有界性**：把 `skill_queries / ent_keys / escape_head` 权重乘 50、输入放大 20–50 倍，断言 `|logit| ≤ 15 + 1e-5`；
2. **AdamW 分组**：4 组、`role ∈ {actor, critic}`、`weight_decay ∈ {1e-4, 0}`，且 PopArt 头不在 decay 组；
3. **`set_ppo_lr` 全组更新**：`lr_scale = 0.5` 时 actor/critic 分别退火到 `1.25e-4 / 2.0e-4`；
4. **单步 KL 界**：真实 `forward_seq` + `clip_grad_norm_(0.5)` + 一次 `opt.step()` 后，断言 `approx_kl < 0.05`。

建议后续补：GRU 谱范数上界、QK-Norm 尺度不变性（权重乘 10 输出不变）。

### 10.3 真机监控（Gate C）

开训后盯这 4 个数：

| 指标 | 健康区间 |
| :--- | :--- |
| `kl` | `0.005–0.03` |
| `clip_frac` | `≥ 0.10` |
| 早停比例 | `< 20%` |
| `logit_absmax`（建议新增） | `≤ 15` |

如果 `clip_frac` 继续萎缩、`kl` 仍出现 `> 1` 的毛刺，说明还有未封住的放大通道（优先查 `ent_skill_bias` 与 `escape_head` 的输入尺度）。

---

## 11. 兼容性：旧 checkpoint 不能直接加载

这次改动**改变了参数结构**：

- `nn.MultiheadAttention` 的 `in_proj_weight / in_proj_bias` 被 `q_proj / k_proj / v_proj / out_proj` 取代；
- 新增 `q_norm / k_norm / pool_q_norm / pool_k_norm / sq_norm / ek_norm / post_gru_ln`；
- 新增可学习标量 `attn_scale / pool_scale / ptr_scale`。

旧 `.pt` 直接 `load_state_dict` 会报 `missing_keys` / `unexpected_keys`。两种处理方式：

1. **从零重训**（推荐，当前 v4.6 计划）；
2. **写 key 重映射**：`in_proj_weight` 按 `[q; k; v]` 拆分到三个 `Linear`，其余新增参数用默认初始化，`attn_scale / pool_scale / ptr_scale` 用初值。

---

## 12. 残留风险

1. **`clamp` 饱和**：`attn_scale ∈ [0.5, 3.0]`、`ptr_scale ∈ [0.1, 3.0]` 是硬裁剪。如果训练把标量推到边界，梯度会变成 0。建议在 dashboard 上监控这两个标量的值，长期贴边就放宽区间。
2. **softcap 的副作用**：`15·tanh(x/15)` 会压缩概率比的上限（最大 logit 差 30）。如果策略需要非常尖锐的分布（例如精确对齐），可能会牺牲一点最优性，需要观察出餐率是否受影响。
3. **QK-Norm 改变注意力语义**：无仿射 LN 让 attention 只依赖方向，可能降低对"实体幅度"信息的利用。需要在 Gate B 的 7 个高风险关卡上重新验收（尤其是`薄墙`与`多高度层`两关）。
4. **KL 估计器本身没改**：本次只压低了 logit 尺度，`approx_kl` 仍是 k3。如果未来出现新的重尾来源（例如 `ent_skill_bias` 爆炸），仍会假阳性。**建议后续把早停条件换成 k1 或 Huber**。

---

## 13. 与项目红线的关系

这些修复都是**数值/优化稳定性**手段（归一化、初始化、优化器、logit 封顶），不是奖励塑形、不是专家规则、不是菜谱掩码——**不违反 Bitter Lesson 红线**。

反而应该用这些通用手段替代"调 lr / 调 clip"这类补丁：**结构问题用结构解决**。

---

## 14. 一句话总结

> 平台期的本质不是"学不动了"，而是"**网络增益太高，任何学习信号都会先炸 KL，再被早停掐死**"。修复的关键不是调小学习率，而是把"参数 → logit"的放大通道从三级（注意力 × GRU × 指针头）逐层封死，最后用 soft-cap 兜底。
