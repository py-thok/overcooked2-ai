"""Gate 3 Test 4: Verify Layout/Recipe-Agnostic Generalization, Ego-Symmetry, and Zero NaNs."""
from __future__ import annotations

import copy
import os
import numpy as np
import torch

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.core.obs_builder import RelationalObsBuilder
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.ecs_env import ECSFastSim
from oc2_rl.sim.procgen import generate_procedural_level


def test_ego_centric_symmetry_on_player_swap():
    """Swapping Player 0 and Player 1 in StateSnapshot MUST produce identical swapped AgentObs!"""
    lvl = load_level_spec("data/levels/s_sushi_1_4")
    sim = ECSFastSim(lvl, dt=0.2, seed=42)
    s = sim.reset(seed=42)
    ob = RelationalObsBuilder(lvl)
    obs_orig = ob.build_both(s)

    # Swap players 0 and 1 in state
    s_swap = copy.deepcopy(s)
    s_swap.players[0], s_swap.players[1] = s_swap.players[1], s_swap.players[0]
    s_swap.players[0].idx = 0
    s_swap.players[1].idx = 1
    obs_swap = ob.build_both(s_swap)

    assert np.allclose(obs_orig[0].local_grid, obs_swap[1].local_grid, atol=1e-5)
    assert np.allclose(obs_orig[0].globals_vec, obs_swap[1].globals_vec, atol=1e-5)
    assert np.allclose(obs_orig[1].local_grid, obs_swap[0].local_grid, atol=1e-5)
    assert np.allclose(obs_orig[1].globals_vec, obs_swap[0].globals_vec, atol=1e-5)


def test_single_model_runs_across_all_real_and_procgen_levels_without_nan():
    """One single HybridMAPPOAgent instance must run seamlessly across diverse map sizes & recipes."""
    agent = HybridMAPPOAgent()
    agent.eval()

    levels = []
    for sc in ("s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_3", "s_sushi_1_4", "s_mine_2_4"):
        p = os.path.join("data/levels", sc)
        if os.path.exists(p):
            levels.append(load_level_spec(p))
    for seed in (101, 202, 303, 404):
        levels.append(generate_procedural_level(seed=seed))

    for lvl in levels:
        sim = ECSFastSim(lvl, dt=0.2, seed=0)
        st = sim.reset(seed=0)
        ob = RelationalObsBuilder(lvl)
        obs_both = ob.build_both(st)
        h = agent.init_hidden(2, torch.device("cpu"))

        lg = torch.as_tensor(np.stack([o.local_grid for o in obs_both]))
        ent = torch.as_tensor(np.stack([o.entities for o in obs_both]))
        em = torch.as_tensor(np.stack([o.entity_mask for o in obs_both]))
        gv = torch.as_tensor(np.stack([o.globals_vec for o in obs_both]))
        am = torch.as_tensor(np.stack([o.action_mask for o in obs_both]))

        with torch.no_grad():
            acts, logp, ent_val, h_out = agent.act(lg, ent, em, gv, am, h_in=h)
            v = agent.value(ent[:1], em[:1], gv[:1], gv[1:2])

        assert not torch.isnan(logp).any(), f"NaN logp on {lvl.scene}"
        assert not torch.isnan(ent_val).any(), f"NaN entropy on {lvl.scene}"
        assert not torch.isnan(v).any(), f"NaN value on {lvl.scene}"
        # Every sampled action MUST be legal under action_mask!
        for i in range(2):
            assert bool(am[i, acts[i].item()]), f"Illegal masked action sampled on {lvl.scene}!"
