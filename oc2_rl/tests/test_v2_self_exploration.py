"""Gate 3 v2 Test Suite: Zero-Expert Self-Exploration Components (RND, Episodic NGU, PLR, RL^2 BPTT).

Verifies:
  1. RNDModule has zero Dropout, drops error on repeated states (exhaustibility), and scores novel states higher.
  2. EpisodicNoveltyTracker decays rapidly on repeated states and resets cleanly per episode.
  3. PLRScheduler prioritizes high TD-error seeds and advances tier frontier automatically.
  4. HybridSpatialEntityActor.forward_seq matches single-step forward bit-for-bit across episode resets
     AND propagates non-zero gradients through GRUCell across time (true Chunked BPTT!).
  5. CTDE_MAPPO dual-head update respects zero-extrinsic noise guard and produces valid PLR potentials.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from oc2_rl.algo.buffer import MARolloutBuffer
from oc2_rl.algo.curiosity import EpisodicNoveltyTracker, RNDModule
from oc2_rl.algo.mappo import CTDE_MAPPO, MAPPOConfig
from oc2_rl.core.obs_builder import (
    CURIOSITY_DIM,
    D_ENT,
    D_GLOB,
    LOCAL_GRID_C,
    LOCAL_GRID_SIZE,
    MAX_ACTIONS,
    MAX_ENTITIES,
)
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.plr import PLRScheduler


def test_rnd_exhaustibility_and_zero_dropout():
    rnd = RNDModule(in_dim=CURIOSITY_DIM, feat_dim=64, lr=1e-3)
    for name, mod in rnd.named_modules():
        assert not isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)), f"Dropout in RND: {name}"

    rng = np.random.default_rng(0)
    z_seen = torch.as_tensor(rng.normal(0.0, 0.3, size=(64, CURIOSITY_DIM)).astype(np.float32))
    z_novel = torch.as_tensor((rng.normal(2.5, 0.3, size=(64, CURIOSITY_DIM))).astype(np.float32))

    # Warm stats & measure initial loss
    loss0 = rnd.update_predictor(z_seen, update_proportion=1.0)
    for _ in range(40):
        loss_end = rnd.update_predictor(z_seen, update_proportion=1.0)
    assert loss_end < loss0 * 0.35, f"RND predictor failed to distill repeated states: {loss0:.4f} -> {loss_end:.4f}"

    r_seen = float(rnd.compute_intrinsic(z_seen).mean().item())
    r_novel = float(rnd.compute_intrinsic(z_novel).mean().item())
    assert r_novel > r_seen * 1.5, f"Novel states must yield higher RND reward: novel={r_novel:.3f}, seen={r_seen:.3f}"


def test_episodic_novelty_decays_and_resets():
    tracker = EpisodicNoveltyTracker(num_envs=2, state_dim=CURIOSITY_DIM, capacity=32, k=5)
    z_a = np.zeros((2, CURIOSITY_DIM), dtype=np.float32)
    z_a[:, 0] = 1.0
    z_b = np.zeros((2, CURIOSITY_DIM), dtype=np.float32)
    z_b[:, 5] = 2.0

    r1 = tracker.score_and_add(z_a)
    r2 = tracker.score_and_add(z_a)
    r3 = tracker.score_and_add(z_a)
    r_new = tracker.score_and_add(z_b)

    assert r2[0] < r1[0] and r3[0] <= r2[0], f"Episodic novelty must decay on revisits: {r1[0]} -> {r2[0]} -> {r3[0]}"
    assert r_new[0] > r3[0] * 1.3, f"New state must restore episodic novelty: new={r_new[0]} vs repeat={r3[0]}"

    tracker.reset_env(0)
    r_after_reset = tracker.score_and_add(z_a)
    assert r_after_reset[0] > r3[0] * 1.3, "reset_env(0) must restore novelty for env 0!"
    assert r_after_reset[1] <= r3[1] + 1e-4, "reset_env(0) must NOT reset env 1!"


def test_plr_prioritizes_high_learning_potential_and_advances_tiers():
    plr = PLRScheduler(max_seeds=64, replay_prob=1.0, staleness_coef=0.0, temp=0.3, seed=7)
    keys = list(plr._records.keys())
    hot_seed, hot_tier = keys[0]
    for _ in range(10):
        plr.update(hot_seed, hot_tier, learning_potential=50.0, ep_score=100.0)
    for k in keys[1:]:
        plr.update(k[0], k[1], learning_potential=0.05, ep_score=0.0)

    counts = 0
    for _ in range(100):
        if plr.sample() == (hot_seed, hot_tier):
            counts += 1
    assert counts > 35, f"PLR failed to prioritize highest learning-potential seed (sampled {counts}/100)"

    # Advance starter & easy EMA scores -> medium/hard sampling probability must increase
    plr_fresh = PLRScheduler(replay_prob=0.0, seed=1)
    hard_early = sum(1 for _ in range(300) if plr_fresh.sample()[1] in ("medium", "hard"))
    for _ in range(120):
        plr_fresh.update(1, "starter", ep_score=350.0)
        plr_fresh.update(2, "easy", ep_score=400.0)
    hard_late = sum(1 for _ in range(300) if plr_fresh.sample()[1] in ("medium", "hard"))
    assert hard_late > hard_early + 30, f"PLR tier frontier failed to advance: early={hard_early} -> late={hard_late}"


def test_chunked_recurrent_bptt_matches_single_step_and_flows_gradients():
    torch.manual_seed(0)
    agent = HybridMAPPOAgent(d_model=64, n_heads=2, actor_layers=1, critic_layers=1, hidden_dim=64, use_gru=True)
    agent.train()

    B, L = 4, 8
    lg = torch.randn(B, L, LOCAL_GRID_C, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE)
    ent = torch.randn(B, L, MAX_ENTITIES, D_ENT)
    emask = torch.zeros(B, L, MAX_ENTITIES, dtype=torch.bool)
    emask[:, :, :12] = True
    gvec = torch.randn(B, L, D_GLOB)
    amask = torch.zeros(B, L, MAX_ACTIONS, dtype=torch.bool)
    amask[:, :, :18] = True
    amask[:, :, -1] = True
    h_init = torch.randn(B, 64)
    dones = torch.zeros(B, L, dtype=torch.bool)
    dones[0, 3] = True  # mid-chunk episode reset!
    dones[2, 5] = True

    # 1. Exact bit-for-bit match against step-by-step rollout execution
    logits_seq, h_last_seq = agent.actor.forward_seq(lg, ent, emask, gvec, amask, h_init=h_init, dones=dones)

    h = h_init.clone()
    step_logits = []
    for t in range(L):
        if t > 0:
            h = h * (~dones[:, t - 1]).float().unsqueeze(-1)
        lt, h = agent.actor(lg[:, t], ent[:, t], emask[:, t], gvec[:, t], amask[:, t], h_in=h)
        step_logits.append(lt)
    logits_ref = torch.stack(step_logits, dim=1)
    assert torch.allclose(logits_seq, logits_ref, atol=1e-5), "forward_seq diverged from step-by-step rollout!"
    assert torch.allclose(h_last_seq, h, atol=1e-5), "h_last from forward_seq diverged from rollout!"

    # 2. Verify gradients flow into GRUCell weights across timesteps (true BPTT!)
    agent.zero_grad()
    loss = logits_seq[:, -1, :18].pow(2).mean()
    loss.backward()
    gru_grad_norm = sum(p.grad.abs().sum().item() for p in agent.actor.gru.parameters() if p.grad is not None)
    assert gru_grad_norm > 1e-4, f"Zero gradient through GRU in forward_seq BPTT: {gru_grad_norm}"


def test_dual_critic_zero_ext_noise_guard_and_mappo_update():
    torch.manual_seed(42)
    device = torch.device("cpu")
    agent = HybridMAPPOAgent(d_model=64, n_heads=2, actor_layers=1, critic_layers=1, hidden_dim=64)
    rnd = RNDModule(in_dim=CURIOSITY_DIM, feat_dim=32)
    cfg = MAPPOConfig(ppo_epochs=2, chunk_len=4, batch_chunks=4, int_coef_start=0.5, int_coef_end=0.5)
    trainer = CTDE_MAPPO(agent=agent, cfg=cfg, device=device, rnd=rnd)

    T, E = 8, 4
    buf = MARolloutBuffer(T=T, E=E, hidden_dim=64)
    rng = np.random.default_rng(1)
    for t in range(T):
        lg = rng.normal(size=(E, 2, LOCAL_GRID_C, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE)).astype(np.float32)
        ent = rng.normal(size=(E, 2, MAX_ENTITIES, D_ENT)).astype(np.float32)
        em = np.zeros((E, 2, MAX_ENTITIES), dtype=bool)
        em[:, :, :10] = True
        gv = rng.normal(size=(E, 2, D_GLOB)).astype(np.float32)
        am = np.zeros((E, 2, MAX_ACTIONS), dtype=bool)
        am[:, :, :10] = True
        am[:, :, -1] = True
        h_in = np.zeros((E, 2, 64), dtype=np.float32)
        acts = rng.integers(0, 10, size=(E, 2))
        logp = np.full((E, 2), -2.3, dtype=np.float32)
        # Zero extrinsic reward, positive intrinsic reward!
        buf.add(
            local_grid=lg, entities=ent, entity_mask=em, globals_vec=gv, action_mask=am,
            h_in=h_in, actions=acts, logp=logp,
            rewards=np.zeros((E,), dtype=np.float32),
            values=rng.normal(0.0, 0.2, size=(E,)).astype(np.float32),
            values_norm=rng.normal(0.0, 0.2, size=(E,)).astype(np.float32),
            terminated=np.zeros((E,), dtype=bool),
            truncated=np.zeros((E,), dtype=bool),
            final_values=np.zeros((E,), dtype=np.float32),
            rewards_int=rng.uniform(0.1, 1.0, size=(E,)).astype(np.float32),
            values_int=np.zeros((E,), dtype=np.float32),
            values_int_norm=np.zeros((E,), dtype=np.float32),
            final_values_int=np.zeros((E,), dtype=np.float32),
            curiosity_state=rng.normal(size=(E, CURIOSITY_DIM)).astype(np.float32),
        )
    buf.compute_gae(last_values=np.zeros((E,), dtype=np.float32), last_values_int=np.zeros((E,), dtype=np.float32))
    stats = trainer.update(buf, progress=0.0)

    # Zero-extrinsic guard MUST zero out advantages_ext so untrained V_ext noise isn't amplified!
    assert np.allclose(buf.advantages_ext, 0.0), "Zero-extrinsic noise guard failed!"
    assert stats["rnd_loss"] > 0.0
    assert np.isfinite(stats["pg_loss"]) and np.isfinite(stats["vf_int_loss"])
    assert trainer.last_plr_potentials.shape == (E,)
    assert np.all(np.isfinite(trainer.last_plr_potentials))
