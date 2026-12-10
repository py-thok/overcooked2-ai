"""Clean Deterministic Universal Generalization Evaluator v2 (Zero Shaping, Zero Scaffolds).

Supports:
  1. Universal Multi-Mechanic FastSim Eval across ALL exported real campaign levels
     (1-1, 1-2, 1-3, 1-4, 2-4, 3-1, 3-2, 4-1) + ALL 4 unseen Procgen v2 tiers
     (starter, easy, medium, hard) with a Crafter-style breadth-weighted `universal_score` (Ch 8.5).
  2. Real-Game Clean Eval on live `OC2RealEnv` (lockstep STEP_SYNC, janitor=0, clean_interact=1).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional
import numpy as np
import torch

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.core.schema import LevelSpec
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.macro_env import OC2MacroEnv
from oc2_rl.sim.procgen import generate_procedural_level


def _obs_to_tensors(obs_list, device: torch.device):
    return (
        torch.as_tensor(np.stack([o.local_grid for o in obs_list], axis=0), device=device),
        torch.as_tensor(np.stack([o.entities for o in obs_list], axis=0), device=device),
        torch.as_tensor(np.stack([o.entity_mask for o in obs_list], axis=0), device=device),
        torch.as_tensor(np.stack([o.globals_vec for o in obs_list], axis=0), device=device),
        torch.as_tensor(np.stack([o.action_mask for o in obs_list], axis=0), device=device),
    )


@torch.no_grad()
def evaluate_policy_on_level(
    agent: HybridMAPPOAgent,
    level: LevelSpec,
    device: torch.device,
    n_episodes: int = 3,
    macro_ticks: int = 5,
    deterministic: bool = True,
    seed_base: int = 9000,
) -> Dict[str, float]:
    """Run clean zero-shaping deterministic evaluation on one LevelSpec."""
    was_training = agent.training
    agent.eval()
    env = OC2MacroEnv(levels=[level], macro_ticks=macro_ticks, shaping_weight=0.0, seed=seed_base)

    scores, delivs, steps_list = [], [], []
    for ep in range(n_episodes):
        obs_list = env.reset(seed=seed_base + ep * 31)
        h = agent.init_hidden(len(obs_list), device)
        done = False
        ep_steps = 0
        while not done:
            lg, ent, emask, gvec, amask = _obs_to_tensors(obs_list, device)
            acts, _, _, h = agent.act(lg, ent, emask, gvec, amask, h_in=h, deterministic=deterministic)
            obs_list, _, term, trunc, info = env.step([int(acts[0].item()), int(acts[1].item())])
            done = term or trunc
            ep_steps += 1
        scores.append(float(info["score"]))
        delivs.append(float(info["deliveries"]))
        steps_list.append(float(ep_steps))

    if was_training:
        agent.train()
    return {
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
        "mean_delivs": float(np.mean(delivs)),
        "mean_steps": float(np.mean(steps_list)),
    }


@torch.no_grad()
def _evaluate_envs_batched(
    agent: HybridMAPPOAgent,
    env_specs: List[tuple],  # List[(tag, LevelSpec, ep_seed)]
    device: torch.device,
    macro_ticks: int = 5,
    deterministic: bool = True,
) -> Dict[str, List[float]]:
    """Run many eval episodes in lockstep with ONE batched GPU forward pass per step (10x faster!)."""
    if not env_specs:
        return {}
    was_training = agent.training
    agent.eval()

    envs = []
    tags = []
    obs_lists = []
    for tag, lvl, ep_seed in env_specs:
        env = OC2MacroEnv(levels=[lvl], macro_ticks=macro_ticks, shaping_weight=0.0, seed=ep_seed)
        obs_lists.append(env.reset(seed=ep_seed))
        envs.append(env)
        tags.append(tag)

    K = len(envs)
    active = list(range(K))
    h_all = agent.init_hidden(K * 2, device)
    scores_by_tag: Dict[str, List[float]] = {}

    while active:
        # Pack ONLY still-active environments into one batched GPU forward pass
        batch_obs = [obs_lists[idx][p] for idx in active for p in range(2)]
        h_idx = [idx * 2 + p for idx in active for p in range(2)]
        h_idx_t = torch.as_tensor(h_idx, dtype=torch.long, device=device)

        lg, ent, emask, gvec, amask = _obs_to_tensors(batch_obs, device)
        acts, _, _, h_next = agent.act(lg, ent, emask, gvec, amask, h_in=h_all[h_idx_t], deterministic=deterministic)
        h_all[h_idx_t] = h_next
        acts_np = acts.cpu().numpy().reshape(len(active), 2)

        next_active = []
        for pos, idx in enumerate(active):
            obs_next, _, term, trunc, info = envs[idx].step([int(acts_np[pos, 0]), int(acts_np[pos, 1])])
            obs_lists[idx] = obs_next
            if term or trunc:
                scores_by_tag.setdefault(tags[idx], []).append(float(info["score"]))
            else:
                next_active.append(idx)
        active = next_active

    if was_training:
        agent.train()
    return scores_by_tag


@torch.no_grad()
def evaluate_universal_suite(
    agent: HybridMAPPOAgent,
    unseen_real_dirs: List[str],
    seen_real_dirs: Optional[List[str]] = None,
    device: Optional[torch.device] = None,
    n_episodes_real: int = 2,
    n_procgen_per_tier: int = 2,
    macro_ticks: int = 5,
) -> Dict[str, float]:
    """Batched evaluation across diverse unseen real campaign levels + seen real levels + all 4 Procgen v2 tiers."""
    assert device is not None
    env_specs: List[tuple] = []
    unseen_scenes: List[str] = []
    seen_scenes: List[str] = []

    for d in unseen_real_dirs:
        if not os.path.exists(d):
            continue
        lvl = load_level_spec(d)
        unseen_scenes.append(lvl.scene)
        for ep in range(n_episodes_real):
            env_specs.append((f"real_{lvl.scene}", lvl, 60000 + ep * 31))

    for d in (seen_real_dirs or []):
        if not os.path.exists(d):
            continue
        lvl = load_level_spec(d)
        seen_scenes.append(lvl.scene)
        for ep in range(n_episodes_real):
            env_specs.append((f"seen_{lvl.scene}", lvl, 50000 + ep * 31))

    tiers = ("starter", "easy", "medium", "hard")
    for ti, tier in enumerate(tiers):
        for k in range(n_procgen_per_tier):
            lvl = generate_procedural_level(seed=777000 + ti * 100 + k, difficulty=tier, time_limit=180.0)
            env_specs.append((f"procgen_{tier}", lvl, 70000 + ti * 10 + k))

    scores_by_tag = _evaluate_envs_batched(agent, env_specs, device=device, macro_ticks=macro_ticks, deterministic=True)

    out: Dict[str, float] = {}
    unseen_real_scores: List[float] = []
    unseen_solved = 0
    for sc in unseen_scenes:
        m = float(np.mean(scores_by_tag.get(f"real_{sc}", [0.0])))
        out[f"real_{sc}"] = m
        unseen_real_scores.append(m)
        if m > 0.0:
            unseen_solved += 1

    seen_real_scores: List[float] = []
    for sc in seen_scenes:
        m = float(np.mean(scores_by_tag.get(f"seen_{sc}", [0.0])))
        out[f"seen_{sc}"] = m
        seen_real_scores.append(m)

    tier_means: List[float] = []
    for tier in tiers:
        tm = float(np.mean(scores_by_tag.get(f"procgen_{tier}", [0.0])))
        out[f"procgen_{tier}"] = tm
        tier_means.append(tm)

    out["unseen_real_mean"] = float(np.mean(unseen_real_scores)) if unseen_real_scores else 0.0
    out["unseen_real_solved"] = float(unseen_solved)
    out["unseen_real_total"] = float(len(unseen_real_scores))
    if seen_real_scores:
        out["seen_real_mean"] = float(np.mean(seen_real_scores))
    out["unseen_procgen_mean"] = float(np.mean(tier_means)) if tier_means else 0.0

    # Crafter-style breadth-weighted universal selection score (Ch 8.5)
    unseen_components = unseen_real_scores + tier_means
    if unseen_components:
        capped = [min(max(s, -100.0), 500.0) for s in unseen_components]
        out["universal_score"] = float(0.70 * np.mean(capped) + 0.30 * np.mean(unseen_components))
    else:
        out["universal_score"] = out["unseen_procgen_mean"]
    return out


@torch.no_grad()
def evaluate_generalization_suite(
    agent: HybridMAPPOAgent,
    target_level_dir: str,
    heldout_level_dirs: List[str],
    device: torch.device,
    n_episodes_target: int = 4,
    n_episodes_heldout: int = 2,
    n_procgen_unseen: int = 4,
    macro_ticks: int = 5,
) -> Dict[str, float]:
    """Legacy wrapper kept for compatibility with earlier configs/scripts."""
    out: Dict[str, float] = {}
    tgt = load_level_spec(target_level_dir)
    t_res = evaluate_policy_on_level(agent, tgt, device, n_episodes=n_episodes_target, macro_ticks=macro_ticks, seed_base=50000)
    out["target_score"] = t_res["mean_score"]
    out["target_max"] = t_res["max_score"]
    out["target_delivs"] = t_res["mean_delivs"]

    ho_scores = []
    for d in heldout_level_dirs:
        lvl = load_level_spec(d)
        r = evaluate_policy_on_level(agent, lvl, device, n_episodes=n_episodes_heldout, macro_ticks=macro_ticks, seed_base=60000)
        out[f"heldout_{lvl.scene}_score"] = r["mean_score"]
        ho_scores.append(r["mean_score"])
    if ho_scores:
        out["heldout_real_mean"] = float(np.mean(ho_scores))

    pg_scores = []
    for i in range(n_procgen_unseen):
        lvl = generate_procedural_level(seed=777000 + i, difficulty="medium", time_limit=180.0)
        r = evaluate_policy_on_level(agent, lvl, device, n_episodes=1, macro_ticks=macro_ticks, seed_base=70000 + i)
        pg_scores.append(r["mean_score"])
    if pg_scores:
        out["unseen_procgen_mean"] = float(np.mean(pg_scores))
    return out


@torch.no_grad()
def evaluate_policy_on_real_game(
    agent: HybridMAPPOAgent,
    level_dir: str,
    device: torch.device,
    port: int = 8765,
    n_episodes: int = 3,
    timescale: float = 4.0,
    headless: bool = False,
    macro_ticks: int = 5,
    deterministic: bool = True,
) -> Dict[str, object]:
    """Zero-scaffold Clean Eval on LIVE real Overcooked! 2 game (STEP_SYNC, janitor=0, clean_interact=1)."""
    from oc2_rl.bridge.real_env import OC2RealEnv

    was_training = agent.training
    agent.eval()
    real_env = OC2RealEnv(level_dir=level_dir, port=port, dt=0.2, timescale=timescale, headless=headless)
    macro_env = OC2MacroEnv(real_env=real_env, macro_ticks=macro_ticks, shaping_weight=0.0)

    scores, delivs = [], []
    for ep in range(n_episodes):
        obs_list = macro_env.reset()
        h = agent.init_hidden(len(obs_list), device)
        done = False
        while not done:
            lg, ent, emask, gvec, amask = _obs_to_tensors(obs_list, device)
            acts, _, _, h = agent.act(lg, ent, emask, gvec, amask, h_in=h, deterministic=deterministic)
            obs_list, _, term, trunc, info = macro_env.step([int(acts[0].item()), int(acts[1].item())])
            done = term or trunc
        scores.append(int(info["score"]))
        delivs.append(int(info["deliveries"]))
        print(f"  [REAL CLEAN EVAL ep={ep+1}/{n_episodes}] score={info['score']} deliveries={info['deliveries']}")

    real_env.close()
    if was_training:
        agent.train()
    return {
        "scores": scores,
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "deliveries": delivs,
        "mean_delivs": float(np.mean(delivs)),
    }
