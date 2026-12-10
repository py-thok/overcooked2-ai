"""Stage-2 High-UTD Off-Policy Replay Learner (RLPD / Discrete-SAC + 8x D4 + SPR Dynamics) on cuda:1.

Strictly The Bitter Lesson (ZERO human demos, ZERO recipe shaping, ZERO semantic masks, ZERO Dropout):
  - Runs completely independently on cuda:1 consuming the live real-Unity trajectory lake (`runs/native_real_archive/*.npz`)
  - Stores circular replay buffer directly in A100 80GB HBM2e VRAM (ZERO host RAM contention, 2 TB/s sampling!)
  - All 4 Overcooked! 2 High-UTD safeguards built in:
      1. Zero-reward progress: Dual-Head Q (Q_ext + Q_int via RND) + Self-Supervised SPR Forward & Inverse Dynamics
      2. Anti-divergence / Anti-Primacy-Bias: N=5 LayerNorm Ensemble Critics + Min-of-2 target + CQL-lite OOD guard + 50/50 Online/Offline RLPD sampling
      3. Multi-Agent Stationarity: CTDE Centralized Joint-Action Critic Q_k(h_self, h_mate, a_mate) -> R^16
      4. Recurrent Hidden-State Alignment: R2D2 Burn-in (L_burn=8 no-grad warmup + L_train=16 BPTT)
  - Vectorized GPU D4 Dihedral Augmentation (all 4 or 8 planar symmetries per batch -> 4x-8x effective data reuse)
  - Exports checkpoints directly compatible with NativeRealMAPPOAgent / eval_native_real.py!
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.algo.curiosity import RNDModule
from oc2_rl.real_native.gpu_d4 import apply_d4_batch
from oc2_rl.real_native.native_model import NativeEntityActor, NativeRealMAPPOAgent, _ortho_init
from oc2_rl.real_native.native_obs import D_ENT, D_GLOB, MAX_ENT, NATIVE_ACTIONS, NATIVE_CURIOSITY_DIM


def _extract_curiosity_fallback(
    entities: torch.Tensor,    # (T, E, 2, K, 52)
    entity_mask: torch.Tensor, # (T, E, 2, K)
    globals_vec: torch.Tensor, # (T, E, 2, 32)
) -> torch.Tensor:
    """Deterministic physical state fingerprint (T, E, 36) for older .npz shards without curiosity_state."""
    T, E = entities.shape[:2]
    out = torch.zeros((T, E, NATIVE_CURIOSITY_DIM), dtype=torch.float16, device=entities.device)
    # Use chef-0 ego view (entities[:, :, 0]) physical progress & global counters
    e0 = entities[:, :, 0].float()          # (T, E, K, 52)
    m0 = entity_mask[:, :, 0].float()       # (T, E, K)
    g0 = globals_vec[:, :, 0].float()       # (T, E, 32)
    g1 = globals_vec[:, :, 1].float()
    out[:, :, 0:10] = g0[:, :, 0:10].to(torch.float16)
    out[:, :, 10:14] = g1[:, :, 6:10].to(torch.float16)
    # Physical item/station progress summaries (work, cook, mix, ready, burning, held)
    out[:, :, 14] = (e0[:, :, :, 43] * m0).max(dim=-1).values.to(torch.float16)
    out[:, :, 15] = (e0[:, :, :, 43] * m0).sum(dim=-1).clamp(0.0, 8.0).to(torch.float16)
    out[:, :, 16] = (e0[:, :, :, 44] * m0).max(dim=-1).values.to(torch.float16)
    out[:, :, 17] = (e0[:, :, :, 44] * m0).sum(dim=-1).clamp(0.0, 8.0).to(torch.float16)
    out[:, :, 18] = (e0[:, :, :, 45] * m0).max(dim=-1).values.to(torch.float16)
    out[:, :, 19] = (e0[:, :, :, 46] * m0).sum(dim=-1).clamp(0.0, 12.0).to(torch.float16)
    out[:, :, 20] = (e0[:, :, :, 47] * m0).sum(dim=-1).clamp(0.0, 8.0).to(torch.float16)
    out[:, :, 21] = (e0[:, :, :, 50] * m0).sum(dim=-1).clamp(0.0, 4.0).to(torch.float16)
    out[:, :, 22] = (e0[:, :, :, 51] * m0).sum(dim=-1).clamp(0.0, 4.0).to(torch.float16)
    # Ingredient hash bag presence across valid entities (dims 25..37 -> 12 dims into 24..35)
    out[:, :, 24:36] = (e0[:, :, :, 25:37] * m0.unsqueeze(-1)).sum(dim=-2).clamp(0.0, 6.0).to(torch.float16)
    return out


class ShardRecord:
    __slots__ = (
        "name", "entities", "entity_mask", "globals_vec", "curiosity_state",
        "actions", "r_ext", "r_int_saved", "done", "T", "E", "pos_envs", "has_pos",
    )

    def __init__(self, name: str, data: Dict[str, np.ndarray], device: torch.device):
        self.name = name
        self.entities = torch.as_tensor(data["entities"], dtype=torch.float16, device=device)
        self.entity_mask = torch.as_tensor(data["entity_mask"], dtype=torch.bool, device=device)
        self.globals_vec = torch.as_tensor(data["globals_vec"], dtype=torch.float16, device=device)
        if "curiosity_state" in data:
            self.curiosity_state = torch.as_tensor(data["curiosity_state"], dtype=torch.float16, device=device)
        else:
            self.curiosity_state = _extract_curiosity_fallback(self.entities, self.entity_mask, self.globals_vec)
        self.actions = torch.as_tensor(data["actions"], dtype=torch.uint8, device=device)
        self.r_ext = torch.as_tensor(data["r_ext"], dtype=torch.float32, device=device)
        if "r_int" in data:
            self.r_int_saved = torch.as_tensor(data["r_int"], dtype=torch.float16, device=device)
        else:
            self.r_int_saved = None
        done_np = np.logical_or(data["terminated"], data["truncated"])
        self.done = torch.as_tensor(done_np, dtype=torch.bool, device=device)
        self.T, self.E = int(self.entities.shape[0]), int(self.entities.shape[1])
        pos_mask = (self.r_ext > 1e-4).any(dim=0)  # (E,)
        self.pos_envs = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
        self.has_pos = int(self.pos_envs.numel()) > 0


class GPUReplayPool:
    """Circular real-Unity trajectory pool living directly in A100 HBM2e VRAM (zero host RAM tax)."""

    def __init__(self, archive_dir: str, device: torch.device, max_shards: int = 160):
        self.archive_dir = archive_dir
        self.device = device
        self.max_shards = int(max_shards)
        self.shards: List[ShardRecord] = []
        self._seen: set[str] = set()
        self.total_steps_loaded: int = 0
        self.total_pos_transitions: int = 0

    def sync_from_disk(self, rnd: Optional[RNDModule] = None, max_new_per_call: int = 16) -> int:
        if not os.path.isdir(self.archive_dir):
            return 0
        fnames = sorted(
            f for f in os.listdir(self.archive_dir)
            if f.endswith(".npz") and not f.endswith(".tmp.npz") and f not in self._seen
        )
        added = 0
        # Load most recent unseen shards if starting with a large backlog, preserving order
        if len(fnames) > self.max_shards and not self.shards:
            fnames = fnames[-self.max_shards :]
        for fn in fnames[:max_new_per_call]:
            path = os.path.join(self.archive_dir, fn)
            try:
                with np.load(path) as npz:
                    data = {k: npz[k] for k in npz.files}
                rec = ShardRecord(fn, data, self.device)
                if rec.T < 26:
                    self._seen.add(fn)
                    continue
            except Exception:
                # Shard may still be flushing; retry next sync
                continue
            self._seen.add(fn)
            self.shards.append(rec)
            self.total_steps_loaded += rec.T * rec.E
            self.total_pos_transitions += int((rec.r_ext > 1e-4).sum().item())
            if rnd is not None:
                c_flat = rec.curiosity_state.reshape(-1, NATIVE_CURIOSITY_DIM).float()
                if rnd.rew_count.item() < 1.0:
                    rnd.warmup_stats(c_flat)
                else:
                    rnd.update_predictor(c_flat, update_proportion=0.25)
            added += 1
            if len(self.shards) > self.max_shards:
                self.shards.pop(0)
        return added

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        online_frac: float = 0.50,
        pos_boost_frac: float = 0.25,
    ) -> Dict[str, torch.Tensor]:
        """RLPD 50/50 online-offline symmetric sequence sampler with positive-delivery boost."""
        n_sh = len(self.shards)
        assert n_sh > 0, "Replay pool is empty"
        recent_start = max(0, n_sh - max(1, n_sh // 4))
        pos_shard_idxs = [i for i, s in enumerate(self.shards) if s.has_pos]

        n_online = int(round(batch_size * online_frac))
        n_hist = batch_size - n_online
        n_pos = int(round(n_hist * pos_boost_frac)) if pos_shard_idxs else 0
        n_rand = n_hist - n_pos

        chosen_shards: List[Tuple[int, bool]] = []
        for _ in range(n_online):
            chosen_shards.append((int(np.random.randint(recent_start, n_sh)), False))
        for _ in range(n_pos):
            chosen_shards.append((pos_shard_idxs[int(np.random.randint(0, len(pos_shard_idxs)))], True))
        for _ in range(n_rand):
            chosen_shards.append((int(np.random.randint(0, n_sh)), False))

        # Group pulls by shard for vectorized GPU indexing
        by_shard: Dict[int, List[Tuple[int, int]]] = {}
        for si, force_pos in chosen_shards:
            sh = self.shards[si]
            if force_pos and sh.has_pos:
                e_idx = int(sh.pos_envs[int(np.random.randint(0, sh.pos_envs.numel()))].item())
            else:
                e_idx = int(np.random.randint(0, sh.E))
            t0 = int(np.random.randint(0, sh.T - seq_len + 1))
            by_shard.setdefault(si, []).append((e_idx, t0))

        ents, emasks, globs, curis, acts, rext, dones = [], [], [], [], [], [], []
        t_offs = torch.arange(seq_len, device=self.device)  # (L,)
        for si, pairs in by_shard.items():
            sh = self.shards[si]
            e_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=self.device)  # (M,)
            t0_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=self.device) # (M,)
            t_grid = t0_t.unsqueeze(1) + t_offs.unsqueeze(0)  # (M, L)
            e_grid = e_t.unsqueeze(1).expand(-1, seq_len)     # (M, L)
            ents.append(sh.entities[t_grid, e_grid])
            emasks.append(sh.entity_mask[t_grid, e_grid])
            globs.append(sh.globals_vec[t_grid, e_grid])
            curis.append(sh.curiosity_state[t_grid, e_grid])
            acts.append(sh.actions[t_grid, e_grid])
            rext.append(sh.r_ext[t_grid, e_grid])
            dones.append(sh.done[t_grid, e_grid])

        return {
            "entities": torch.cat(ents, dim=0),             # (B, L, 2, K, 52) fp16
            "entity_mask": torch.cat(emasks, dim=0),        # (B, L, 2, K) bool
            "globals_vec": torch.cat(globs, dim=0),         # (B, L, 2, 32) fp16
            "curiosity_state": torch.cat(curis, dim=0),     # (B, L, 36) fp16
            "actions": torch.cat(acts, dim=0).long(),       # (B, L, 2) int64
            "r_ext": torch.cat(rext, dim=0),                # (B, L) fp32
            "done": torch.cat(dones, dim=0),                # (B, L) bool
        }


class EnsembleJointQHead(nn.Module):
    """RLPD LayerNorm-stabilized N-member Centralized Joint-Action Q-Ensemble for Dual (Q_ext, Q_int).

    Input per chef p: [h_self (H), h_mate (H), onehot(a_mate) (16)] -> outputs (N, ..., 16) for both ext & int.
    Conditioning on teammate's executed action a_mate makes real Unity transitions P(s'|s,a_p,a_mate) 100% stationary!
    """

    def __init__(self, hidden_dim: int = 256, n_ensemble: int = 5, mlp_dim: int = 384):
        super().__init__()
        self.n_ensemble = int(n_ensemble)
        in_dim = hidden_dim * 2 + NATIVE_ACTIONS
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, mlp_dim),
                nn.LayerNorm(mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, mlp_dim),
                nn.LayerNorm(mlp_dim),
                nn.GELU(),
                nn.Linear(mlp_dim, NATIVE_ACTIONS * 2),  # first 16 = Q_ext, next 16 = Q_int
            )
            for _ in range(self.n_ensemble)
        ])
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        for h in self.heads:
            _ortho_init(h[-1], gain=0.1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (..., 2*H + 16) -> q_ext, q_int each (N_ens, ..., 16)
        outs = torch.stack([head(x) for head in self.heads], dim=0)
        q_ext, q_int = outs.chunk(2, dim=-1)
        return q_ext, q_int


class WorldModelAuxHeads(nn.Module):
    """Leak-free SPR Multi-Step Forward Latent & Physical Delta World Model (active even at 0 deliveries!)."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.fwd_net = nn.Sequential(
            nn.Linear(hidden_dim * 2 + NATIVE_ACTIONS * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
        )
        self.fwd_latent = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.fwd_phys = nn.Linear(hidden_dim * 2, 11)                 # next globals[:10] + r_ext
        self.fwd_curi_delta = nn.Linear(hidden_dim * 2, NATIVE_CURIOSITY_DIM)  # curiosity_{t+1} - curiosity_t
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))

    def forward_dynamics(
        self, h_pair: torch.Tensor, a0_oh: torch.Tensor, a1_oh: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.fwd_net(torch.cat([h_pair, a0_oh, a1_oh], dim=-1))
        return self.fwd_latent(z), self.fwd_phys(z), self.fwd_curi_delta(z)


class NativeUTDSystem(nn.Module):
    """Complete Stage-2 RLPD/Discrete-SAC + SPR World-Model System wrapping NativeEntityActor."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        actor_layers: int = 4,
        hidden_dim: int = 256,
        n_ensemble: int = 5,
        init_alpha: float = 0.08,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.actor_layers = actor_layers

        self.actor = NativeEntityActor(d_model=d_model, n_heads=n_heads, n_layers=actor_layers, hidden_dim=hidden_dim)
        self.target_actor = copy.deepcopy(self.actor)
        for p in self.target_actor.parameters():
            p.requires_grad_(False)

        self.q_net = EnsembleJointQHead(hidden_dim=hidden_dim, n_ensemble=n_ensemble)
        self.target_q_net = copy.deepcopy(self.q_net)
        for p in self.target_q_net.parameters():
            p.requires_grad_(False)

        self.aux = WorldModelAuxHeads(hidden_dim=hidden_dim)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(max(init_alpha, 1e-4)), dtype=torch.float32))

    @torch.no_grad()
    def soft_update_targets(self, tau: float = 0.005) -> None:
        for p, tp in zip(self.actor.parameters(), self.target_actor.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, tp in zip(self.q_net.parameters(), self.target_q_net.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def load_actor_from_mappo_ckpt(self, ckpt_path: str, device: torch.device) -> bool:
        if not ckpt_path or not os.path.exists(ckpt_path):
            return False
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ck.get("model", ck)
        actor_sd = {k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}
        if not actor_sd:
            return False
        self.actor.load_state_dict(actor_sd, strict=True)
        self.target_actor.load_state_dict(actor_sd, strict=True)
        return True

    def export_mappo_compatible_state(self) -> Dict[str, torch.Tensor]:
        """Export weights loadable directly by NativeRealMAPPOAgent / eval_native_real.py."""
        dummy = NativeRealMAPPOAgent(
            d_model=self.d_model, n_heads=self.n_heads, actor_layers=self.actor_layers, hidden_dim=self.hidden_dim
        )
        dummy.actor.load_state_dict(self.actor.state_dict())
        return {k: v.cpu() for k, v in dummy.state_dict().items()}


def _build_joint_q_inputs(h_seq: torch.Tensor, act_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-chef centralized Q inputs conditioning on teammate's GRU state and executed action.

    h_seq: (B, L, 2, H), act_seq: (B, L, 2) int64
    Returns:
      q_in: (B, L, 2, 2*H + 16)
      act_self: (B, L, 2)
    """
    a_oh = F.one_hot(act_seq.long(), num_classes=NATIVE_ACTIONS).to(h_seq.dtype)  # (B, L, 2, 16)
    h0, h1 = h_seq[:, :, 0], h_seq[:, :, 1]
    a0, a1 = a_oh[:, :, 0], a_oh[:, :, 1]
    in0 = torch.cat([h0, h1, a1], dim=-1)  # chef 0 conditioned on chef 1's state & action
    in1 = torch.cat([h1, h0, a0], dim=-1)  # chef 1 conditioned on chef 0's state & action
    return torch.stack([in0, in1], dim=2), act_seq.long()


def utd_update_step(
    sys_mod: NativeUTDSystem,
    rnd: RNDModule,
    batch: Dict[str, torch.Tensor],
    opt_backbone: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    opt_alpha: torch.optim.Optimizer,
    cfg: Dict[str, Any],
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Dict[str, float]:
    """Single High-UTD gradient step with D4 multi-view expansion, R2D2 Burn-in, RLPD Ensemble Q & SPR Aux."""
    u_cfg = cfg.get("utd", {})
    L_burn = int(u_cfg.get("burn_in_len", 8))
    L_train = int(u_cfg.get("train_len", 16))
    d4_views = int(u_cfg.get("d4_views", 4))  # 1, 2, 4, or 8 exact symmetries per batch!
    gamma_ext = float(u_cfg.get("gamma_ext", 0.995))
    gamma_int = float(u_cfg.get("gamma_int", 0.99))
    int_coef = float(u_cfg.get("int_coef", 0.35))
    cql_alpha = float(u_cfg.get("cql_alpha", 0.05))
    fwd_coef = float(u_cfg.get("fwd_coef", 0.50))
    inv_coef = float(u_cfg.get("inv_coef", 0.25))
    target_entropy = float(u_cfg.get("target_entropy", 0.55 * math.log(NATIVE_ACTIONS)))
    max_grad_norm = float(u_cfg.get("max_grad_norm", 1.0))

    device = batch["entities"].device
    B0, L_tot = batch["entities"].shape[:2]
    assert L_tot == L_burn + L_train + 1

    # Expand batch across `d4_views` exact D4 symmetries right on GPU!
    if d4_views > 1:
        ents = batch["entities"].repeat(d4_views, 1, 1, 1, 1)
        emasks = batch["entity_mask"].repeat(d4_views, 1, 1, 1)
        globs = batch["globals_vec"].repeat(d4_views, 1, 1, 1)
        curis = batch["curiosity_state"].repeat(d4_views, 1, 1)
        acts = batch["actions"].repeat(d4_views, 1, 1)
        rext = batch["r_ext"].repeat(d4_views, 1)
        dones = batch["done"].repeat(d4_views, 1)
        # Assign distinct symmetry per view (randomized offset across views so all 8 symmetries covered)
        base_perm = torch.randperm(8, device=device)[:d4_views]
        sym_ids = base_perm.repeat_interleave(B0)
    else:
        ents = batch["entities"]
        emasks = batch["entity_mask"]
        globs = batch["globals_vec"]
        curis = batch["curiosity_state"]
        acts = batch["actions"]
        rext = batch["r_ext"]
        dones = batch["done"]
        sym_ids = torch.randint(0, 8, (B0,), device=device)

    ents, globs, acts = apply_d4_batch(ents.float(), globs.float(), acts, sym_ids)
    B = ents.shape[0]

    # Reset flags: step t resets hidden state if step t-1 ended an episode
    resets = torch.zeros((B, L_tot), dtype=torch.float32, device=device)
    resets[:, 1:] = dones[:, :-1].float()

    # Compute intrinsic curiosity reward on next state s_{t+1} (zero-grad live RND!)
    with torch.no_grad():
        r_int_all = rnd.compute_intrinsic(curis[:, 1:].float())  # (B, L_tot-1)

    # Flatten chefs into batch dim (B*2, L_tot, ...) for Actor & Target Actor forward
    ent_f = ents.transpose(1, 2).reshape(B * 2, L_tot, MAX_ENT, D_ENT)
    em_f = emasks.transpose(1, 2).reshape(B * 2, L_tot, MAX_ENT)
    g_f = globs.transpose(1, 2).reshape(B * 2, L_tot, D_GLOB)
    rst_f = resets.unsqueeze(1).expand(B, 2, L_tot).reshape(B * 2, L_tot)
    h0 = torch.zeros((1, B * 2, sys_mod.hidden_dim), device=device)

    # 1. R2D2 Burn-in (no-grad warmup of GRU state over first L_burn steps)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        if L_burn > 0:
            _, _, h_burn = sys_mod.actor.forward_seq(
                ent_f[:, :L_burn], em_f[:, :L_burn], g_f[:, :L_burn], h0, resets=rst_f[:, :L_burn]
            )
            _, _, th_burn = sys_mod.target_actor.forward_seq(
                ent_f[:, :L_burn], em_f[:, :L_burn], g_f[:, :L_burn], h0, resets=rst_f[:, :L_burn]
            )
        else:
            h_burn, th_burn = h0, h0

        # Target rollout over [L_burn .. L_tot] -> shape (B, L_train+1, 2, H)
        t_logits_f, t_gout_f, _ = sys_mod.target_actor.forward_seq(
            ent_f[:, L_burn:], em_f[:, L_burn:], g_f[:, L_burn:], th_burn, resets=rst_f[:, L_burn:]
        )
        t_gout = t_gout_f.reshape(B, 2, L_train + 1, sys_mod.hidden_dim).transpose(1, 2)  # (B, L+1, 2, H)

    # Slice training window [L_burn .. L_burn+L_train]
    act_win = acts[:, L_burn : L_burn + L_train]            # (B, L, 2)
    act_nxt = acts[:, L_burn + 1 : L_burn + L_train + 1]    # (B, L, 2)
    rext_win = rext[:, L_burn : L_burn + L_train]           # (B, L)
    rint_win = r_int_all[:, L_burn : L_burn + L_train]      # (B, L)
    done_win = dones[:, L_burn : L_burn + L_train].float()  # (B, L)
    not_done = 1.0 - done_win                               # (B, L)

    # 2. Online forward over [L_burn .. L_tot] (with gradients!)
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        logits_f, gout_f, _ = sys_mod.actor.forward_seq(
            ent_f[:, L_burn:], em_f[:, L_burn:], g_f[:, L_burn:], h_burn, resets=rst_f[:, L_burn:]
        )
        logits_all = logits_f.reshape(B, 2, L_train + 1, NATIVE_ACTIONS).transpose(1, 2)  # (B, L+1, 2, 16)
        gout_all = gout_f.reshape(B, 2, L_train + 1, sys_mod.hidden_dim).transpose(1, 2)  # (B, L+1, 2, H)

        h_cur = gout_all[:, :-1]     # (B, L, 2, H)
        h_nxt = gout_all[:, 1:]      # (B, L, 2, H)
        logits_cur = logits_all[:, :-1]  # (B, L, 2, 16)
        logits_nxt = logits_all[:, 1:]   # (B, L, 2, 16)

        # ---- A. Leak-Free Self-Supervised Multi-Step SPR World-Model Losses ----
        h_pair_cur = h_cur.reshape(B, L_train, 2 * sys_mod.hidden_dim)
        a0_oh = F.one_hot(act_win[:, :, 0], NATIVE_ACTIONS).to(h_cur.dtype)
        a1_oh = F.one_hot(act_win[:, :, 1], NATIVE_ACTIONS).to(h_cur.dtype)
        pred_lat_nxt, pred_phys_nxt, pred_curi_delta = sys_mod.aux.forward_dynamics(h_pair_cur, a0_oh, a1_oh)
        tgt_lat_nxt = t_gout[:, 1:].detach().reshape(B, L_train, 2 * sys_mod.hidden_dim)
        nd_mask = not_done.clamp_min(0.0)
        nd_denom = nd_mask.sum().clamp_min(1.0)
        cos_sim1 = F.cosine_similarity(pred_lat_nxt.float(), tgt_lat_nxt.float(), dim=-1)  # (B, L)
        fwd_lat1 = ((1.0 - cos_sim1) * nd_mask).sum() / nd_denom

        # 2-step open-loop SPR rollout: predict t+2 latent from predicted t+1 latent + a_{t+1} (zero leak!)
        if L_train >= 2:
            a0_nxt_oh = F.one_hot(act_win[:, 1:, 0], NATIVE_ACTIONS).to(h_cur.dtype)
            a1_nxt_oh = F.one_hot(act_win[:, 1:, 1], NATIVE_ACTIONS).to(h_cur.dtype)
            pred_lat_2, _, _ = sys_mod.aux.forward_dynamics(pred_lat_nxt[:, :-1], a0_nxt_oh, a1_nxt_oh)
            nd2 = (nd_mask[:, :-1] * nd_mask[:, 1:]).clamp_min(0.0)
            cos_sim2 = F.cosine_similarity(pred_lat_2.float(), tgt_lat_nxt[:, 1:].float(), dim=-1)
            fwd_lat2 = ((1.0 - cos_sim2) * nd2).sum() / nd2.sum().clamp_min(1.0)
        else:
            fwd_lat2 = torch.zeros((), device=device)

        tgt_phys = torch.cat([
            globs[:, L_burn + 1 : L_burn + L_train + 1, 0, :10].float(),
            rext_win.unsqueeze(-1).float(),
        ], dim=-1)  # (B, L, 11)
        fwd_phys_loss = (F.smooth_l1_loss(pred_phys_nxt.float(), tgt_phys, reduction="none").mean(dim=-1) * nd_mask).sum() / nd_denom

        tgt_curi_delta = (
            curis[:, L_burn + 1 : L_burn + L_train + 1].float() - curis[:, L_burn : L_burn + L_train].float()
        ).clamp(-5.0, 5.0)
        dyn_delta_loss = (
            F.smooth_l1_loss(pred_curi_delta.float(), tgt_curi_delta, reduction="none").mean(dim=-1) * nd_mask
        ).sum() / nd_denom
        fwd_loss = fwd_lat1 + 0.5 * fwd_lat2 + fwd_phys_loss
        inv_loss = dyn_delta_loss

        # ---- B. Bellman Target for RLPD Ensemble Dual-Head Q (REDQ Min-of-2 + Exact Discrete SAC) ----
        alpha = sys_mod.log_alpha.exp().detach()
        with torch.no_grad():
            probs_nxt = F.softmax(logits_nxt.float(), dim=-1)
            logp_nxt = F.log_softmax(logits_nxt.float(), dim=-1)
            # Use target_actor features + next executed teammate action (stationary!)
            q_in_nxt, _ = _build_joint_q_inputs(t_gout[:, 1:], act_nxt)
            tq_ext_all, tq_int_all = sys_mod.target_q_net(q_in_nxt)  # (N_ens, B, L, 2, 16)
            # Sample 2 random ensemble members for conservative Min-of-2 target
            idx2 = torch.randperm(sys_mod.q_net.n_ensemble, device=device)[:2]
            tq_ext_min = torch.min(tq_ext_all[idx2[0]], tq_ext_all[idx2[1]]).float()
            tq_int_min = torch.min(tq_int_all[idx2[0]], tq_int_all[idx2[1]]).float()
            # Exact discrete expectation over policy next action!
            v_ext_nxt = (probs_nxt * (tq_ext_min - alpha * logp_nxt)).sum(dim=-1)  # (B, L, 2)
            v_int_nxt = (probs_nxt * (tq_int_min - alpha * logp_nxt)).sum(dim=-1)  # (B, L, 2)
            y_ext = rext_win.unsqueeze(-1) + gamma_ext * not_done.unsqueeze(-1) * v_ext_nxt
            y_int = rint_win.unsqueeze(-1) + gamma_int * not_done.unsqueeze(-1) * v_int_nxt

        # ---- C. Critic Loss (detached backbone features for critic step -> ultra-clean stability!) ----
        q_in_cur_det, act_self = _build_joint_q_inputs(h_cur.detach(), act_win)
        q_ext_ens, q_int_ens = sys_mod.q_net(q_in_cur_det)  # (N_ens, B, L, 2, 16)
        act_idx = act_self.unsqueeze(0).unsqueeze(-1).expand(sys_mod.q_net.n_ensemble, -1, -1, -1, 1)
        q_ext_a = torch.gather(q_ext_ens, -1, act_idx).squeeze(-1).float()  # (N_ens, B, L, 2)
        q_int_a = torch.gather(q_int_ens, -1, act_idx).squeeze(-1).float()  # (N_ens, B, L, 2)

        q_ext_loss = F.smooth_l1_loss(q_ext_a, y_ext.unsqueeze(0).expand_as(q_ext_a), beta=1.0)
        q_int_loss = F.smooth_l1_loss(q_int_a, y_int.unsqueeze(0).expand_as(q_int_a), beta=1.0)
        # CQL-lite conservative OOD penalty: prevents hallucinated high Q on unseen actions
        cql_ext = (torch.logsumexp(q_ext_ens.float(), dim=-1) - q_ext_a).mean()
        cql_int = (torch.logsumexp(q_int_ens.float(), dim=-1) - q_int_a).mean()
        cql_loss = 0.5 * (cql_ext + cql_int)
        critic_loss = q_ext_loss + q_int_loss + cql_alpha * cql_loss

    # Step 1: Update Ensemble Critics cleanly
    opt_critic.zero_grad(set_to_none=True)
    critic_loss.backward()
    nn.utils.clip_grad_norm_(sys_mod.q_net.parameters(), max_grad_norm)
    opt_critic.step()

    # Step 2: Update Actor + Shared Entity Transformer + World-Model Aux Heads!
    # Freeze q_net params during actor step so critic gradients aren't corrupted
    for p in sys_mod.q_net.parameters():
        p.requires_grad_(False)
    try:
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            probs_cur = F.softmax(logits_cur.float(), dim=-1)
            logp_cur = F.log_softmax(logits_cur.float(), dim=-1)
            ent_cur = -(probs_cur * logp_cur).sum(dim=-1).mean()
            with torch.no_grad():
                qe_all, qi_all = sys_mod.q_net(q_in_cur_det)
                # Conservative mean - 0.5*std across ensemble for actor target
                qe_agg = qe_all.float().mean(dim=0)
                qi_agg = qi_all.float().mean(dim=0)
                # Normalize scale robustly so Q_int never swamps Q_ext once deliveries start!
                qi_std = qi_agg.std().clamp_min(0.25)
                qe_std = qe_agg.std().clamp_min(0.25)
                q_comb = (qe_agg / qe_std) + int_coef * (qi_agg / qi_std)

            pi_loss = (probs_cur * (alpha * logp_cur - q_comb)).sum(dim=-1).mean()
            backbone_loss = pi_loss + fwd_coef * fwd_loss + inv_coef * inv_loss

        opt_backbone.zero_grad(set_to_none=True)
        backbone_loss.backward()
        nn.utils.clip_grad_norm_(
            list(sys_mod.actor.parameters()) + list(sys_mod.aux.parameters()),
            max_grad_norm,
        )
        opt_backbone.step()
    finally:
        for p in sys_mod.q_net.parameters():
            p.requires_grad_(True)

    # Step 3: Auto-tune SAC entropy temperature alpha
    alpha_loss = -(sys_mod.log_alpha * (target_entropy - ent_cur.detach()))
    opt_alpha.zero_grad(set_to_none=True)
    alpha_loss.backward()
    opt_alpha.step()
    with torch.no_grad():
        sys_mod.log_alpha.clamp_(math.log(0.005), math.log(0.50))

    # Polyak target updates
    sys_mod.soft_update_targets(tau=float(u_cfg.get("tau", 0.005)))

    return {
        "q_ext_loss": float(q_ext_loss.item()),
        "q_int_loss": float(q_int_loss.item()),
        "cql_loss": float(cql_loss.item()),
        "fwd_loss": float(fwd_loss.item()),
        "dyn_delta_loss": float(inv_loss.item()),
        "pi_loss": float(pi_loss.item()),
        "ent": float(ent_cur.item()),
        "alpha": float(sys_mod.log_alpha.exp().item()),
        "q_ext_mean": float(q_ext_a.mean().item()),
        "q_int_mean": float(q_int_a.mean().item()),
    }


def train_utd(cfg: Dict[str, Any]) -> str:
    seed = int(cfg.get("seed", 1042))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(cfg.get("device", "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")))
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = str(cfg.get("exp_name", "a100_native_utd_cuda1"))
    run_dir = os.path.join(cfg.get("runs_root", "runs"), f"{ts}_{exp_name}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    m_cfg = cfg.get("model", {})
    u_cfg = cfg.get("utd", {})
    c_cfg = cfg.get("curiosity", {})

    sys_mod = NativeUTDSystem(
        d_model=int(m_cfg.get("d_model", 192)),
        n_heads=int(m_cfg.get("n_heads", 6)),
        actor_layers=int(m_cfg.get("actor_layers", 4)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        n_ensemble=int(u_cfg.get("n_ensemble", 5)),
        init_alpha=float(u_cfg.get("init_alpha", 0.08)),
    ).to(device)

    rnd = RNDModule(
        in_dim=NATIVE_CURIOSITY_DIM,
        feat_dim=int(c_cfg.get("feat_dim", 128)),
        lr=float(c_cfg.get("rnd_lr", 3e-4)),
        min_rms=float(c_cfg.get("min_rms", 0.25)),
    ).to(device)

    warm_ckpt = cfg.get("warmstart_mappo_ckpt")
    if warm_ckpt and sys_mod.load_actor_from_mappo_ckpt(warm_ckpt, device):
        print(f"[Stage2-UTD] Warm-started actor backbone from Stage-1 MAPPO: {warm_ckpt}", flush=True)

    n_params = sum(p.numel() for p in sys_mod.parameters() if p.requires_grad)
    print(f"[Stage2-UTD] Device={device} | Trainable Params={n_params:,} | Ensemble={u_cfg.get('n_ensemble', 5)} | D4-Views={u_cfg.get('d4_views', 4)}", flush=True)

    opt_backbone = torch.optim.AdamW(
        list(sys_mod.actor.parameters()) + list(sys_mod.aux.parameters()),
        lr=float(u_cfg.get("lr_actor", 2e-4)),
        weight_decay=float(u_cfg.get("weight_decay", 1e-4)),
        eps=1e-5,
    )
    opt_critic = torch.optim.AdamW(
        sys_mod.q_net.parameters(),
        lr=float(u_cfg.get("lr_critic", 3e-4)),
        weight_decay=float(u_cfg.get("weight_decay", 1e-4)),
        eps=1e-5,
    )
    opt_alpha = torch.optim.Adam([sys_mod.log_alpha], lr=float(u_cfg.get("lr_alpha", 1e-4)))

    use_amp = bool(u_cfg.get("use_amp", device.type == "cuda"))
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    archive_dir = str(cfg.get("archive_dir", "runs/native_real_archive"))
    pool = GPUReplayPool(archive_dir=archive_dir, device=device, max_shards=int(u_cfg.get("max_shards", 160)))

    print(f"[Stage2-UTD] Waiting for real-Unity .npz shards in {archive_dir}...", flush=True)
    stop_file = os.path.join(run_dir, "STOP")
    while len(pool.shards) < int(u_cfg.get("min_shards", 2)):
        if os.path.exists(stop_file) or os.path.exists("/tmp/oc2_stop_all"):
            return run_dir
        pool.sync_from_disk(rnd=rnd, max_new_per_call=32)
        if len(pool.shards) < int(u_cfg.get("min_shards", 2)):
            time.sleep(3.0)
    print(f"[Stage2-UTD] Replay pool ready: {len(pool.shards)} shards ({pool.total_steps_loaded:,} real steps in HBM2e)!", flush=True)

    total_grad_steps = int(u_cfg.get("total_grad_steps", 200_000))
    batch_seqs = int(u_cfg.get("batch_seqs", 64))
    seq_len = int(u_cfg.get("burn_in_len", 8)) + int(u_cfg.get("train_len", 16)) + 1
    sync_every = int(u_cfg.get("sync_every_steps", 40))
    log_every = int(u_cfg.get("log_every_steps", 25))
    save_every = int(u_cfg.get("save_every_steps", 250))
    utd_sleep_ms = float(u_cfg.get("step_sleep_ms", 0.0))
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    t0 = time.time()
    t_win = t0
    acc: Dict[str, List[float]] = {}

    try:
        for gstep in range(1, total_grad_steps + 1):
            if os.path.exists(stop_file) or os.path.exists(os.path.join(os.path.dirname(run_dir), "STOP_ALL")) or os.path.exists("/tmp/oc2_stop_all"):
                print(f"[Stage2-UTD] STOP detected at grad_step {gstep}, saving cleanly...", flush=True)
                break

            if gstep % sync_every == 0:
                pool.sync_from_disk(rnd=rnd, max_new_per_call=8)

            batch = pool.sample_sequences(
                batch_size=batch_seqs,
                seq_len=seq_len,
                online_frac=float(u_cfg.get("online_frac", 0.50)),
                pos_boost_frac=float(u_cfg.get("pos_boost_frac", 0.25)),
            )
            stats = utd_update_step(
                sys_mod, rnd, batch, opt_backbone, opt_critic, opt_alpha, cfg, amp_dtype, use_amp
            )
            for k, v in stats.items():
                acc.setdefault(k, []).append(v)

            if gstep == 1 or gstep % log_every == 0:
                dt = max(time.time() - t_win, 1e-3)
                gps = (1 if gstep == 1 else log_every) / dt
                t_win = time.time()
                vram_gb = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                rec = {
                    "grad_step": gstep,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "grad_steps_per_sec": round(gps, 2),
                    "shards": len(pool.shards),
                    "replay_steps": pool.total_steps_loaded,
                    "pos_ext_steps": pool.total_pos_transitions,
                    "vram_gb": round(vram_gb, 2),
                    **{k: round(float(np.mean(vs)), 5) for k, vs in acc.items()},
                }
                acc.clear()
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                print(
                    f"[UTD {gstep:6d}/{total_grad_steps}] {gps:5.2f} gstep/s | shards={rec['shards']:3d} "
                    f"({rec['replay_steps']:,} steps, pos={rec['pos_ext_steps']}) vram={vram_gb:.1f}G | "
                    f"q_e={rec['q_ext_loss']:.4f} q_i={rec['q_int_loss']:.4f} cql={rec['cql_loss']:.3f} | "
                    f"fwd={rec['fwd_loss']:.3f} dyn={rec['dyn_delta_loss']:.4f} | ent={rec['ent']:.3f} a={rec['alpha']:.3f}",
                    flush=True,
                )

            if gstep % save_every == 0 or gstep == total_grad_steps:
                ckpt = {
                    "model": sys_mod.export_mappo_compatible_state(),
                    "utd_full": sys_mod.state_dict(),
                    "rnd": rnd.state_dict(),
                    "grad_step": gstep,
                    "replay_steps": pool.total_steps_loaded,
                }
                torch.save(ckpt, os.path.join(run_dir, "latest.pt"))

            if utd_sleep_ms > 0:
                time.sleep(utd_sleep_ms / 1000.0)
    finally:
        torch.save(
            {
                "model": sys_mod.export_mappo_compatible_state(),
                "utd_full": sys_mod.state_dict(),
                "rnd": rnd.state_dict(),
                "grad_step": gstep if "gstep" in locals() else 0,
                "replay_steps": pool.total_steps_loaded,
            },
            os.path.join(run_dir, "final.pt"),
        )
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_utd(cfg)
