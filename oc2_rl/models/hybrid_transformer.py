"""Hybrid Local-Ego ResNet + Relational Entity Transformer + Pointer Head + Dual-Head CTDE Critic (v2).

Architecture highlights (strictly aligned with Hands-on Modern RL):
  - ZERO nn.Dropout anywhere (prevents PPO importance-ratio corruption!)
  - Size-invariant 9x9 Local Ego-CNN (GroupNorm + Residual blocks, zero BatchNorm drift)
  - Permutation-equivariant Relational Entity Transformer (d_model=128, 3 layers, 4 heads)
  - Dynamic Pointer Network over variable-length kitchen entities + skill types + Pure Physical Masking
  - True Chunked Recurrent BPTT (`forward_seq`) through GRUCell for RL^2 in-context adaptation (Ch 11.3)
  - Independent Dual-Head CTDE Centralized Critic (`V_ext`, `V_int`) + Dual PopArt normalizers (Ch 12.1)
  - Orthogonal initialization (gain=sqrt(2) hidden, 0.01 policy head, 1.0 critic heads)
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from oc2_rl.core.obs_builder import (
    D_ENT,
    D_GLOB,
    LOCAL_GRID_C,
    MAX_ACTIONS,
    MAX_ENTITIES,
    NUM_ENTITY_SKILLS,
)


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


class PopArtNormalizer(nn.Module):
    """Running mean/std return normalizer (PopArt-style) stored in checkpoint state_dict."""

    def __init__(self, beta: float = 0.005, eps: float = 1e-5):
        super().__init__()
        self.beta = beta
        self.eps = eps
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("var", torch.ones(1))
        self.register_buffer("count", torch.zeros(1))

    @torch.no_grad()
    def update(self, returns: torch.Tensor) -> None:
        flat = returns.detach().reshape(-1).float()
        if flat.numel() == 0:
            return
        b_mean = flat.mean()
        b_var = flat.var(unbiased=False)
        if self.count.item() < 1.0:
            self.mean.copy_(b_mean.view(1))
            self.var.copy_(b_var.clamp_min(1e-2).view(1))
            self.count.fill_(float(flat.numel()))
        else:
            self.mean.mul_(1.0 - self.beta).add_(b_mean * self.beta)
            self.var.mul_(1.0 - self.beta).add_(b_var.clamp_min(1e-4) * self.beta)
            self.count.add_(float(flat.numel()))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        return (x - self.mean) / std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        return x * std + self.mean


class ResBlock2D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = _ortho_init(nn.Conv2d(ch, ch, kernel_size=3, padding=1))
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = _ortho_init(nn.Conv2d(ch, ch, kernel_size=3, padding=1))
        self.gn2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class LocalEgoResNet(nn.Module):
    """Compact Impala-style ResNet over (B, 12, 9, 9) local ego-centric spatial crop."""

    def __init__(self, in_ch: int = LOCAL_GRID_C, out_dim: int = 128):
        super().__init__()
        self.stem = _ortho_init(nn.Conv2d(in_ch, 32, kernel_size=3, padding=1))
        self.gn0 = nn.GroupNorm(8, 32)
        self.block1 = ResBlock2D(32)
        self.down = _ortho_init(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1))  # 9x9 -> 5x5
        self.gn1 = nn.GroupNorm(8, 64)
        self.block2 = ResBlock2D(64)
        self.pool = nn.AdaptiveAvgPool2d((3, 3))  # 64 * 9 = 576
        self.proj = nn.Sequential(
            _ortho_init(nn.Linear(64 * 9, out_dim)),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn0(self.stem(grid)))
        h = self.block1(h)
        h = F.gelu(self.gn1(self.down(h)))
        h = self.block2(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)


class EntityAttentionPool(nn.Module):
    """Permutation-invariant learned query pooling over variable-length entity tokens."""

    def __init__(self, d_model: int):
        super().__init__()
        self.score = _ortho_init(nn.Linear(d_model, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = self.score(h).squeeze(-1)
        w = w.masked_fill(~mask, -1e9)
        alpha = F.softmax(w, dim=-1).unsqueeze(-1)
        return (h * alpha).sum(dim=1)


class HybridSpatialEntityActor(nn.Module):
    """Layout- & Recipe-Agnostic Actor: Local-Ego ResNet + Entity Transformer + RL^2 GRU + Pointer Head."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        hidden_dim: int = 256,
        use_gru: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.use_gru = use_gru

        self.cnn = LocalEgoResNet(LOCAL_GRID_C, out_dim=d_model)
        self.ent_in = nn.Sequential(
            _ortho_init(nn.Linear(D_ENT, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # ZERO dropout strictly enforced!
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ent_pool = EntityAttentionPool(d_model)

        fused_in = d_model * 3 + D_GLOB  # cnn + self_tok + pooled_ent + globals
        self.fuse = nn.Sequential(
            _ortho_init(nn.Linear(fused_in, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        if self.use_gru:
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
            for name, p in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(p)
                elif "bias" in name:
                    nn.init.zeros_(p)

        # Pointer Network heads: 3 skill-conditioned queries (INTERACT, WORK, THROW_AT) + 1 WAIT scalar
        self.skill_queries = _ortho_init(nn.Linear(hidden_dim, NUM_ENTITY_SKILLS * d_model), gain=0.01)
        self.ent_keys = _ortho_init(nn.Linear(d_model, d_model), gain=1.0)
        self.ent_skill_bias = _ortho_init(nn.Linear(d_model, NUM_ENTITY_SKILLS), gain=0.01)
        self.wait_head = _ortho_init(nn.Linear(hidden_dim, 1), gain=0.01)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def _encode_trunk(
        self,
        local_grid: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        globals_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run CNN + Relational Entity Transformer in parallel -> (fused: (M, H), h_ent: (M, N, D))."""
        cnn_feat = self.cnn(local_grid)
        e_emb = self.ent_in(entities)
        h_ent = self.transformer(e_emb, src_key_padding_mask=~entity_mask)
        self_tok = h_ent[:, 0, :]
        pooled = self.ent_pool(h_ent, entity_mask)
        fused = self.fuse(torch.cat([cnn_feat, self_tok, pooled, globals_vec], dim=-1))
        return fused, h_ent

    def _pointer_logits(
        self,
        h_out: torch.Tensor,
        h_ent: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked pointer logits (M, MAX_ACTIONS) from GRU output & entity tokens."""
        M, N, _ = h_ent.shape
        q = self.skill_queries(h_out).view(M, NUM_ENTITY_SKILLS, self.d_model)
        k = self.ent_keys(h_ent)
        ptr_logits = torch.einsum("msd,mnd->mns", q, k) / math.sqrt(self.d_model)
        ptr_logits = ptr_logits + self.ent_skill_bias(h_ent)
        ptr_logits = ptr_logits.reshape(M, N * NUM_ENTITY_SKILLS)

        wait_logit = self.wait_head(h_out)
        logits = torch.cat([ptr_logits, wait_logit], dim=-1)

        # Strict Action Masking: guarantee at least WAIT is unmasked
        safe_mask = action_mask.clone()
        safe_mask[:, -1] = True
        return logits.masked_fill(~safe_mask, -1e9)

    def forward(
        self,
        local_grid: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        h_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-step forward: returns (masked_logits: (B, MAX_ACTIONS), h_out: (B, hidden_dim))."""
        B = entities.shape[0]
        fused, h_ent = self._encode_trunk(local_grid, entities, entity_mask, globals_vec)
        if self.use_gru:
            if h_in is None:
                h_in = self.init_hidden(B, fused.device)
            h_out = self.gru(fused, h_in)
        else:
            h_out = fused
        logits = self._pointer_logits(h_out, h_ent, action_mask)
        return logits, h_out

    def forward_seq(
        self,
        local_grid: torch.Tensor,   # (B, L, C, H, W)
        entities: torch.Tensor,     # (B, L, N, D_ENT)
        entity_mask: torch.Tensor,  # (B, L, N)
        globals_vec: torch.Tensor,  # (B, L, D_GLOB)
        action_mask: torch.Tensor,  # (B, L, MAX_ACTIONS)
        h_init: Optional[torch.Tensor] = None,  # (B, hidden_dim)
        dones: Optional[torch.Tensor] = None,   # (B, L) bool — True if episode ended AFTER step t
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chunked Recurrent BPTT forward over sequences (B, L, ...) for RL^2 meta-learning.

        CNN + Transformer run fully batched over (B*L, ...); GRUCell unrolls across t=0..L-1
        with exact episode-boundary hidden state resets matching rollout!
        Returns: (masked_logits: (B, L, MAX_ACTIONS), h_last: (B, hidden_dim)).
        """
        B, L, N, _ = entities.shape
        M = B * L
        fused_flat, h_ent_flat = self._encode_trunk(
            local_grid.reshape(M, *local_grid.shape[2:]),
            entities.reshape(M, N, -1),
            entity_mask.reshape(M, N),
            globals_vec.reshape(M, -1),
        )
        fused_seq = fused_flat.view(B, L, self.hidden_dim)

        if self.use_gru:
            h = self.init_hidden(B, fused_seq.device) if h_init is None else h_init
            outs = []
            for t in range(L):
                if t > 0 and dones is not None:
                    keep = (~dones[:, t - 1]).to(h.dtype).unsqueeze(-1)
                    h = h * keep
                h = self.gru(fused_seq[:, t], h)
                outs.append(h)
            h_out_seq = torch.stack(outs, dim=1)  # (B, L, hidden_dim)
            h_last = h
        else:
            h_out_seq = fused_seq
            h_last = fused_seq[:, -1]

        logits_flat = self._pointer_logits(
            h_out_seq.reshape(M, self.hidden_dim),
            h_ent_flat,
            action_mask.reshape(M, -1),
        )
        return logits_flat.view(B, L, MAX_ACTIONS), h_last


class CTDECentralizedCritic(nn.Module):
    """Independent Dual-Head Centralized Critic Transformer (CTDE) for V_ext and V_int (Ch 12.1)."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.ent_in = nn.Sequential(
            _ortho_init(nn.Linear(D_ENT, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.pool1 = EntityAttentionPool(d_model)
        self.pool2 = EntityAttentionPool(d_model)
        in_dim = d_model * 4 + D_GLOB * 2
        self.trunk = nn.Sequential(
            _ortho_init(nn.Linear(in_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head_ext = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)
        self.head_int = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        globals_p0: torch.Tensor,
        globals_p1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (V_ext_norm(s), V_int_norm(s)), each shape (B,)."""
        e_emb = self.ent_in(entities)
        h_ent = self.transformer(e_emb, src_key_padding_mask=~entity_mask)
        p0_tok = h_ent[:, 0, :]
        p1_tok = h_ent[:, 1, :]
        g1 = self.pool1(h_ent, entity_mask)
        g2 = self.pool2(h_ent, entity_mask)
        feat = self.trunk(torch.cat([p0_tok, p1_tok, g1, g2, globals_p0, globals_p1], dim=-1))
        return self.head_ext(feat).squeeze(-1), self.head_int(feat).squeeze(-1)


class HybridMAPPOAgent(nn.Module):
    """Full v2 CTDE Actor-Critic wrapper with Dual PopArt normalization, RL^2 BPTT, and zero Dropout."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        actor_layers: int = 3,
        critic_layers: int = 2,
        hidden_dim: int = 256,
        use_gru: bool = True,
    ):
        super().__init__()
        self.actor = HybridSpatialEntityActor(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=actor_layers,
            hidden_dim=hidden_dim,
            use_gru=use_gru,
        )
        self.critic = CTDECentralizedCritic(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=critic_layers,
            hidden_dim=hidden_dim,
        )
        self.popart_ext = PopArtNormalizer(beta=0.005)
        self.popart_int = PopArtNormalizer(beta=0.025)

    @property
    def popart(self) -> PopArtNormalizer:
        """Backward-compatible alias to extrinsic PopArt normalizer."""
        return self.popart_ext

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.actor.init_hidden(batch_size, device)

    def act(
        self,
        local_grid: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        h_in: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) actions for a batch of agent observations."""
        logits, h_out = self.actor(local_grid, entities, entity_mask, globals_vec, action_mask, h_in)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), h_out

    def evaluate_actions(
        self,
        local_grid: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        h_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, _ = self.actor(local_grid, entities, entity_mask, globals_vec, action_mask, h_in)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), logits

    def evaluate_actions_seq(
        self,
        local_grid: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        h_init: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chunked BPTT evaluation over (B, L, ...) -> (logp: (B, L), entropy: (B, L), logits: (B, L, A))."""
        logits, _ = self.actor.forward_seq(
            local_grid, entities, entity_mask, globals_vec, action_mask, h_init=h_init, dones=dones
        )
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), logits

    def value_both(
        self,
        entities_p0: torch.Tensor,
        entity_mask_p0: torch.Tensor,
        globals_p0: torch.Tensor,
        globals_p1: torch.Tensor,
        denormalize: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_ext_n, v_int_n = self.critic(entities_p0, entity_mask_p0, globals_p0, globals_p1)
        if denormalize:
            return self.popart_ext.denormalize(v_ext_n), self.popart_int.denormalize(v_int_n)
        return v_ext_n, v_int_n

    def value(
        self,
        entities_p0: torch.Tensor,
        entity_mask_p0: torch.Tensor,
        globals_p0: torch.Tensor,
        globals_p1: torch.Tensor,
        denormalize: bool = True,
    ) -> torch.Tensor:
        v_ext, _ = self.value_both(entities_p0, entity_mask_p0, globals_p0, globals_p1, denormalize=denormalize)
        return v_ext
