"""Gate 3 Test 1: Guarantee ZERO nn.Dropout anywhere in HybridMAPPOAgent and exact ratio==1.0."""
from __future__ import annotations

import torch
import torch.nn as nn

from oc2_rl.core.obs_builder import D_ENT, D_GLOB, LOCAL_GRID_C, LOCAL_GRID_SIZE, MAX_ACTIONS, MAX_ENTITIES
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent


def test_zero_dropout_layers():
    agent = HybridMAPPOAgent()
    for name, mod in agent.named_modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            assert mod.p == 0.0, f"Found active Dropout layer {name}: {mod}"
        if isinstance(mod, nn.MultiheadAttention):
            assert mod.dropout == 0.0, f"MHA {name} has non-zero dropout={mod.dropout}"


def test_deterministic_logp_ratio_is_exact_one_in_train_mode():
    """PPO requires exp(logp_new - logp_old) == 1.000000 in train() mode before any grad step."""
    agent = HybridMAPPOAgent()
    agent.train()
    B = 8
    lg = torch.randn(B, LOCAL_GRID_C, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE)
    ent = torch.randn(B, MAX_ENTITIES, D_ENT)
    emask = torch.zeros(B, MAX_ENTITIES, dtype=torch.bool)
    emask[:, :15] = True
    gvec = torch.randn(B, D_GLOB)
    amask = torch.zeros(B, MAX_ACTIONS, dtype=torch.bool)
    amask[:, :20] = True
    amask[:, -1] = True
    h = agent.init_hidden(B, torch.device("cpu"))

    actions, logp_old, _, _ = agent.act(lg, ent, emask, gvec, amask, h_in=h)
    logp_new, _, _ = agent.evaluate_actions(lg, ent, emask, gvec, amask, actions, h_in=h)
    ratio = torch.exp(logp_new - logp_old)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6), f"Ratio drift detected: {ratio}"
