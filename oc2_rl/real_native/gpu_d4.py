"""Exact Vectorized GPU D4 (8x Dihedral Symmetry) Augmentation for Native Real-Unity Tensors.

Applies any of the 8 exact planar symmetries (4 rotations x 2 reflections) directly on GPU batches:
  - Entities spatial pairs: (14, 15) relative pos, (17, 18) facing/conveyor/portal dir
  - Globals spatial pair: (8, 9) chef velocity
  - Globals RL^2 prev_action one-hot: dims [12..27] permuted by exact inverse D4 action map
  - Executed discrete actions (0..15): mapped by exact forward D4 action map

All other entity/global channels (distances, ingredient hashes, cook/work progress, flags, timers)
are strictly D4-invariant!
"""
from __future__ import annotations

from typing import Tuple

import torch

from oc2_rl.real_native.native_obs import ACTION_TABLE, NATIVE_ACTIONS, apply_d4_vec


def _build_d4_action_tables() -> Tuple[torch.Tensor, torch.Tensor]:
    fwd = torch.zeros((8, NATIVE_ACTIONS), dtype=torch.long)
    inv = torch.zeros((8, NATIVE_ACTIONS), dtype=torch.long)
    for sym in range(8):
        for a in range(NATIVE_ACTIONS):
            wx, wz, p, u, d = ACTION_TABLE[a]
            wx2, wz2 = apply_d4_vec(wx, wz, sym)
            matched = -1
            for b in range(NATIVE_ACTIONS):
                bx, bz, bp, bu, bd = ACTION_TABLE[b]
                if bp == p and bu == u and bd == d and abs(bx - wx2) < 1e-4 and abs(bz - wz2) < 1e-4:
                    matched = b
                    break
            assert matched >= 0, f"D4 action match failed for sym={sym}, act={a}"
            fwd[sym, a] = matched
            inv[sym, matched] = a
    return fwd, inv


# Precomputed CPU lookup tables; moved lazily to target device
_D4_FWD_CPU, _D4_INV_CPU = _build_d4_action_tables()

# 2x2 planar linear transform matrices M[sym] such that [x', z'] = [x, z] @ M[sym]^T
# Matching apply_d4_vec(vx, vz, sym) exactly:
def _build_d4_mats() -> torch.Tensor:
    mats = torch.zeros((8, 2, 2), dtype=torch.float32)
    for sym in range(8):
        ex_x, ex_z = apply_d4_vec(1.0, 0.0, sym)
        ez_x, ez_z = apply_d4_vec(0.0, 1.0, sym)
        # row 0 = output x weights on (vx, vz), row 1 = output z weights on (vx, vz)
        mats[sym, 0, 0] = ex_x
        mats[sym, 0, 1] = ez_x
        mats[sym, 1, 0] = ex_z
        mats[sym, 1, 1] = ez_z
    return mats


_D4_MATS_CPU = _build_d4_mats()


def apply_d4_batch(
    entities: torch.Tensor,     # (B, ..., K, 52)
    globals_vec: torch.Tensor,  # (B, ..., 32)
    actions: torch.Tensor,      # (B, ...) int64
    sym_ids: torch.Tensor,      # (B,) int64 in 0..7
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply per-batch-element D4 symmetry sym_ids[b] cleanly on GPU/CPU with zero Python loops."""
    device = entities.device
    dtype = entities.dtype
    B = sym_ids.shape[0]

    mats = _D4_MATS_CPU.to(device=device, dtype=dtype)[sym_ids]  # (B, 2, 2)
    fwd = _D4_FWD_CPU.to(device=device)[sym_ids]                # (B, 16)
    inv = _D4_INV_CPU.to(device=device)[sym_ids]                # (B, 16)

    ent_out = entities.clone()
    g_out = globals_vec.clone()

    # Reshape broadcast matrix for entities (B, 1, ..., 1, 2, 2)
    ent_extra = entities.ndim - 2  # dims between B and feature dim (52)
    m_ent = mats.view(B, *([1] * (ent_extra - 1)), 2, 2)
    # Transform (14, 15) and (17, 18)
    xy_pos = ent_out[..., 14:16]  # (B, ..., K, 2)
    ent_out[..., 14:16] = torch.matmul(xy_pos, m_ent.transpose(-1, -2))
    xy_dir = ent_out[..., 17:19]  # (B, ..., K, 2)
    ent_out[..., 17:19] = torch.matmul(xy_dir, m_ent.transpose(-1, -2))

    # Transform globals velocity (8, 9)
    g_extra = globals_vec.ndim - 2
    m_g = mats.view(B, *([1] * max(g_extra - 1, 0)), 2, 2)
    if g_extra == 0:
        # globals_vec is (B, 32)
        g_out[:, 8:10] = torch.bmm(g_out[:, 8:10].unsqueeze(1), mats.transpose(-1, -2)).squeeze(1)
        g_out[:, 12:28] = torch.gather(g_out[:, 12:28], -1, inv)
    else:
        # e.g. (B, L, 2, 32)
        m_g_full = mats.view(B, *([1] * (g_extra - 1)), 2, 2)
        g_out[..., 8:10] = torch.matmul(g_out[..., 8:10], m_g_full.transpose(-1, -2))
        inv_exp = inv.view(B, *([1] * g_extra), NATIVE_ACTIONS).expand(*g_out.shape[:-1], NATIVE_ACTIONS)
        g_out[..., 12:28] = torch.gather(g_out[..., 12:28], -1, inv_exp)

    # Remap discrete actions
    act_flat = actions.reshape(B, -1).long()
    act_out = torch.gather(fwd, 1, act_flat).reshape(actions.shape)
    return ent_out, g_out, act_out
