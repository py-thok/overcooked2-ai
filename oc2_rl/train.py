"""Universal Self-Exploration Training Pipeline v2 (Zero-Expert, Zero-Heuristic, PLR + RND x NGU + RL^2 BPTT).

Strictly follows Hands-on Modern RL:
  - ZERO scripted-expert BC/DAgger warmstart, ZERO KL-to-expert anchor
  - ZERO hand-crafted recipe reward shaping (`shaping_weight = 0.0`, pure real game score!)
  - ZERO semantic babysitter action masks (pure physical legality + objective order tokens)
  - Task-Agnostic Dual-Timescale Curiosity: RND x Episodic NGU (`r_int = r_ep * r_rnd`)
  - Independent Dual-Head CTDE Critic (`V_ext`, `V_int`) + Dual PopArt normalization
  - True Chunked Recurrent BPTT (`chunk_len=16`) + RL^2 in-context feedback
  - Prioritized Level Replay (PLR) automatic curriculum across Procgen v2 ("starter" -> "hard")
  - Periodic Multi-Mechanic Universal Zero-Shot Evaluation across real campaign levels & unseen Procgen tiers
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oc2_rl.algo.buffer import MARolloutBuffer
from oc2_rl.algo.curiosity import EpisodicNoveltyTracker, RNDModule
from oc2_rl.algo.mappo import CTDE_MAPPO, MAPPOConfig
from oc2_rl.core.obs_builder import CURIOSITY_DIM
from oc2_rl.eval.evaluator import evaluate_universal_suite
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.plr import PLRScheduler
from oc2_rl.sim.vec_env import SubprocMacroVecEnv


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: Dict[str, Any]) -> str:
    seed = int(cfg.get("seed", 42))
    _set_seed(seed)

    dev_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str if (dev_str == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[Train v2] Device={device}, seed={seed}, exp={cfg.get('exp_name', 'generalize_v2')}")

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.get("runs_root", "runs"), f"{ts}_{cfg.get('exp_name', 'generalize_v2')}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(os.path.join(run_dir, "git_commit.txt"), "w", encoding="utf-8") as f:
        f.write(_git_commit() + "\n")
    writer = SummaryWriter(log_dir=os.path.join(run_dir, "tb"))
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    # 1. Build v2 Hybrid Spatial-Entity Transformer + Dual-Head CTDE Critic (ZERO Dropout!)
    m_cfg = cfg.get("model", {})
    agent = HybridMAPPOAgent(
        d_model=int(m_cfg.get("d_model", 128)),
        n_heads=int(m_cfg.get("n_heads", 4)),
        actor_layers=int(m_cfg.get("actor_layers", 3)),
        critic_layers=int(m_cfg.get("critic_layers", 2)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        use_gru=bool(m_cfg.get("use_gru", True)),
    ).to(device)
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"[Train v2] HybridMAPPOAgent params: {n_params:,} (ZERO Dropout, Dual-Head Critic, RL^2 BPTT)")

    # 2. Task-Agnostic Curiosity (RND x Episodic NGU)
    cur_cfg = cfg.get("curiosity", {})
    curiosity_enabled = bool(cur_cfg.get("enabled", True))
    rnd: Optional[RNDModule] = None
    if curiosity_enabled:
        rnd = RNDModule(
            in_dim=CURIOSITY_DIM,
            feat_dim=int(cur_cfg.get("feat_dim", 128)),
            lr=float(cur_cfg.get("rnd_lr", 3e-4)),
            min_rms=float(cur_cfg.get("min_rms", 0.25)),
        ).to(device)
        print(f"[Train v2] Curiosity ENABLED: RND(in={CURIOSITY_DIM}, min_rms={rnd.min_rms}) x Episodic NGU(cap={cur_cfg.get('ep_capacity', 128)})")

    resume_path = cfg.get("resume_ckpt")
    resumed_rnd = False
    resumed_plr_state = None
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["model"])
        if rnd is not None and "rnd" in ckpt and bool(cfg.get("resume_load_rnd", True)):
            rnd.load_state_dict(ckpt["rnd"])
            resumed_rnd = True
        if isinstance(ckpt.get("extra"), dict) and "plr_state" in ckpt["extra"]:
            resumed_plr_state = ckpt["extra"]["plr_state"]
        print(f"[Train v2] Resumed weights from {resume_path} (rnd={resumed_rnd}, plr={resumed_plr_state is not None})")

    # 3. Vectorized Environment + PLR Automatic Curriculum
    e_cfg = cfg["env"]
    p_cfg = cfg["ppo"]
    plr_cfg = cfg.get("plr", {})
    plr_enabled = bool(plr_cfg.get("enabled", True)) and float(e_cfg.get("procgen_prob", 1.0)) > 0.0

    train_levels = list(e_cfg.get("train_levels", []))
    vec_env = SubprocMacroVecEnv(
        level_dirs=train_levels,
        num_workers=int(e_cfg.get("num_workers", 7)),
        envs_per_worker=int(e_cfg.get("envs_per_worker", 8)),
        procgen_prob=float(e_cfg.get("procgen_prob", 1.0)),
        procgen_difficulty=str(e_cfg.get("procgen_difficulty", "starter")),
        dt=float(e_cfg.get("dt", 0.2)),
        macro_ticks=int(e_cfg.get("macro_ticks", 5)),
        gamma=float(p_cfg.get("gamma", 0.995)),
        shaping_weight=float(e_cfg.get("shaping_start", 0.0)),
        dr_enabled=bool(e_cfg.get("domain_rand", True)),
        seed=seed,
    )
    E = vec_env.num_envs
    print(f"[Train v2] Spawned {E} parallel kitchens ({vec_env.num_workers}w x {vec_env.envs_per_worker}e) | "
          f"procgen_prob={e_cfg.get('procgen_prob', 1.0)} | train_real={len(train_levels)} | shaping={e_cfg.get('shaping_start', 0.0)}")

    ep_novelty: Optional[EpisodicNoveltyTracker] = None
    if curiosity_enabled:
        ep_novelty = EpisodicNoveltyTracker(
            num_envs=E,
            state_dim=CURIOSITY_DIM,
            capacity=int(cur_cfg.get("ep_capacity", 128)),
            k=int(cur_cfg.get("ep_k", 5)),
        )

    plr: Optional[PLRScheduler] = None
    next_plr_specs: Optional[List[Optional[Tuple[int, str]]]] = None
    if plr_enabled:
        plr = PLRScheduler(
            max_seeds=int(plr_cfg.get("max_seeds", 2048)),
            replay_prob=float(plr_cfg.get("replay_prob", 0.55)),
            staleness_coef=float(plr_cfg.get("staleness_coef", 0.25)),
            temp=float(plr_cfg.get("temp", 0.5)),
            seed=seed,
            init_tier_emas=plr_cfg.get("init_tier_emas"),
        )
        if resumed_plr_state is not None:
            plr.load_state_dict(resumed_plr_state)
        init_specs = [plr.sample() for _ in range(E)]
        next_plr_specs = [plr.sample() for _ in range(E)]
        print(f"[Train v2] PLR Curriculum ENABLED (max_seeds={plr.max_seeds}, replay_prob={plr.replay_prob}, init_emas={plr._tier_ema_score})")
    else:
        init_specs = None

    # 4. MAPPO v2 Trainer (Chunked BPTT + Dual-Head Critic + RND)
    mappo_cfg = MAPPOConfig(
        lr_actor=float(p_cfg.get("lr_actor", 3e-4)),
        lr_critic=float(p_cfg.get("lr_critic", 5e-4)),
        gamma=float(p_cfg.get("gamma", 0.995)),
        gamma_int=float(p_cfg.get("gamma_int", 0.99)),
        gae_lambda=float(p_cfg.get("gae_lambda", 0.95)),
        clip_eps=float(p_cfg.get("clip_eps", 0.2)),
        vf_clip_eps=float(p_cfg.get("vf_clip_eps", 0.2)),
        vf_coef=float(p_cfg.get("vf_coef", 0.5)),
        vf_int_coef=float(p_cfg.get("vf_int_coef", 0.5)),
        ent_coef_start=float(p_cfg.get("ent_coef_start", 0.025)),
        ent_coef_end=float(p_cfg.get("ent_coef_end", 0.005)),
        int_coef_start=float(cur_cfg.get("int_coef_start", 0.45)),
        int_coef_end=float(cur_cfg.get("int_coef_end", 0.08)),
        max_grad_norm=float(p_cfg.get("max_grad_norm", 0.5)),
        ppo_epochs=int(p_cfg.get("ppo_epochs", 4)),
        minibatch_size=int(p_cfg.get("minibatch_size", 512)),
        chunk_len=int(p_cfg.get("chunk_len", 16)),
        batch_chunks=int(p_cfg.get("batch_chunks", 32)),
        target_kl=float(p_cfg.get("target_kl", 0.025)),
        critic_warmup_updates=int(p_cfg.get("critic_warmup_updates", 0)),
        kl_ref_coef=float(p_cfg.get("kl_ref_coef", 0.0)),
        rnd_update_proportion=float(cur_cfg.get("rnd_update_proportion", 0.25)),
        use_amp=bool(p_cfg.get("use_amp", device.type == "cuda")),
    )
    trainer = CTDE_MAPPO(agent=agent, cfg=mappo_cfg, device=device, rnd=rnd)

    rollout_steps = int(p_cfg.get("rollout_steps", 64))
    total_env_steps = int(cfg.get("total_macro_steps", 4000000))
    eval_every_updates = int(cfg.get("eval_every_updates", 15))
    shaping_start = float(e_cfg.get("shaping_start", 0.0))
    shaping_end = float(e_cfg.get("shaping_end", 0.0))
    shaping_anneal_frac = float(e_cfg.get("shaping_anneal_frac", 0.5))

    buf = MARolloutBuffer(T=rollout_steps, E=E, hidden_dim=agent.actor.hidden_dim)
    obs = vec_env.reset(plr_specs=init_specs)
    if rnd is not None and not resumed_rnd:
        rnd.warmup_stats(torch.as_tensor(obs["curiosity_state"], device=device))
    if ep_novelty is not None:
        ep_novelty.score_and_add(obs["curiosity_state"])  # seed initial states into episodic memory
    h = agent.init_hidden(E * 2, device)

    global_macro_steps = 0
    best_universal = -1e9
    recent_ep_scores: List[float] = []
    recent_ep_delivs: List[float] = []
    t_start = time.time()

    num_updates = max(1, total_env_steps // (rollout_steps * E))
    stop_file = os.path.join(run_dir, "STOP")
    print(f"[Train v2] Starting {num_updates} ZERO-EXPERT updates ({rollout_steps * E} macro steps/upd -> {total_env_steps:,} total)...")
    print(f"[Train v2] Graceful stop file: {stop_file}")

    try:
        for upd in range(1, num_updates + 1):
            if os.path.exists(stop_file) or os.path.exists(os.path.join(os.path.dirname(run_dir), "STOP_ALL")):
                print(f"[Train v2] Graceful STOP file detected at upd {upd}, saving checkpoint and exiting cleanly...", flush=True)
                break
            progress = min(1.0, (upd - 1) / max(num_updates - 1, 1))
            trainer.set_lr_scale(1.0 - 0.75 * progress)

            if shaping_start != shaping_end:
                sh_prog = min(1.0, progress / max(shaping_anneal_frac, 1e-3))
                cur_shaping = shaping_start + (shaping_end - shaping_start) * sh_prog
                vec_env.set_shaping_weight(cur_shaping)
            else:
                cur_shaping = shaping_start

            buf.reset()
            agent.eval()
            t_roll0 = time.time()
            r_int_accum: List[float] = []

            for _step in range(rollout_steps):
                lg_np = obs["local_grid"]
                ent_np = obs["entities"]
                em_np = obs["entity_mask"]
                g_np = obs["globals_vec"]
                am_np = obs["action_mask"]
                cs_np = obs["curiosity_state"]
                h_in_np = h.detach().cpu().numpy().reshape(E, 2, -1)

                with torch.no_grad():
                    lg_t = torch.as_tensor(lg_np.reshape(E * 2, *lg_np.shape[2:]), device=device)
                    ent_t = torch.as_tensor(ent_np.reshape(E * 2, *ent_np.shape[2:]), device=device)
                    em_t = torch.as_tensor(em_np.reshape(E * 2, *em_np.shape[2:]), device=device)
                    g_t = torch.as_tensor(g_np.reshape(E * 2, *g_np.shape[2:]), device=device)
                    am_t = torch.as_tensor(am_np.reshape(E * 2, *am_np.shape[2:]), device=device)

                    acts_t, logp_t, _, h_next = agent.act(lg_t, ent_t, em_t, g_t, am_t, h_in=h, deterministic=False)

                    ent0_t = torch.as_tensor(ent_np[:, 0], device=device)
                    em0_t = torch.as_tensor(em_np[:, 0], device=device)
                    g0_t = torch.as_tensor(g_np[:, 0], device=device)
                    g1_t = torch.as_tensor(g_np[:, 1], device=device)
                    ve_n_t, vi_n_t = agent.critic(ent0_t, em0_t, g0_t, g1_t)
                    ve_raw_t = agent.popart_ext.denormalize(ve_n_t)
                    vi_raw_t = agent.popart_int.denormalize(vi_n_t)

                acts_np = acts_t.cpu().numpy().reshape(E, 2)
                logp_np = logp_t.cpu().numpy().reshape(E, 2)
                ve_raw_np = ve_raw_t.cpu().numpy()
                vi_raw_np = vi_raw_t.cpu().numpy()
                ve_n_np = ve_n_t.cpu().numpy()
                vi_n_np = vi_n_t.cpu().numpy()

                next_obs, rew_ext, term, trunc, ep_infos = vec_env.step(acts_np, plr_specs=next_plr_specs)
                done = term | trunc

                # Compute task-agnostic intrinsic curiosity reward on s_{t+1} (RND x Episodic NGU)
                cs_next_np = next_obs["curiosity_state"]
                rew_int = np.zeros((E,), dtype=np.float32)
                if rnd is not None and ep_novelty is not None:
                    with torch.no_grad():
                        r_rnd = rnd.compute_intrinsic(torch.as_tensor(cs_next_np, device=device)).cpu().numpy()
                    r_ep = ep_novelty.score_and_add(cs_next_np)
                    rew_int = (r_ep * r_rnd).astype(np.float32)
                    if done.any():
                        rew_int[done] = 0.0  # avoid cross-episode reset state leakage
                        for e_idx in np.where(done)[0]:
                            ep_novelty.reset_env(int(e_idx))
                            ep_novelty.score_and_add(cs_next_np[int(e_idx) : int(e_idx) + 1])
                    r_int_accum.append(float(rew_int.mean()))

                # Track completed episodes & replenish PLR specs
                for ei in ep_infos:
                    recent_ep_scores.append(float(ei["score"]))
                    recent_ep_delivs.append(float(ei["deliveries"]))
                    if plr is not None:
                        if ei["procgen_seed"] >= 0 and ei["procgen_tier"]:
                            plr.update(ei["procgen_seed"], ei["procgen_tier"], ep_score=float(ei["score"]))
                        if ei.get("used_plr", False) and next_plr_specs is not None:
                            next_plr_specs[int(ei["env_idx"])] = plr.sample()

                if len(recent_ep_scores) > 250:
                    recent_ep_scores = recent_ep_scores[-250:]
                    recent_ep_delivs = recent_ep_delivs[-250:]

                final_ve = np.zeros((E,), dtype=np.float32)
                final_vi = np.zeros((E,), dtype=np.float32)
                if trunc.any():
                    with torch.no_grad():
                        fve, fvi = agent.value_both(
                            torch.as_tensor(next_obs["entities"][:, 0], device=device),
                            torch.as_tensor(next_obs["entity_mask"][:, 0], device=device),
                            torch.as_tensor(next_obs["globals_vec"][:, 0], device=device),
                            torch.as_tensor(next_obs["globals_vec"][:, 1], device=device),
                            denormalize=True,
                        )
                        final_ve = fve.cpu().numpy()
                        final_vi = fvi.cpu().numpy()

                buf.add(
                    local_grid=lg_np,
                    entities=ent_np,
                    entity_mask=em_np,
                    globals_vec=g_np,
                    action_mask=am_np,
                    h_in=h_in_np,
                    actions=acts_np,
                    logp=logp_np,
                    rewards=rew_ext,
                    values=ve_raw_np,
                    values_norm=ve_n_np,
                    terminated=term,
                    truncated=trunc,
                    final_values=final_ve,
                    rewards_int=rew_int,
                    values_int=vi_raw_np,
                    values_int_norm=vi_n_np,
                    final_values_int=final_vi,
                    curiosity_state=cs_next_np,
                )

                obs = next_obs
                h = h_next
                if done.any():
                    done_mask = torch.as_tensor(np.repeat(done, 2), device=device).unsqueeze(-1)
                    h = h.masked_fill(done_mask, 0.0)
                global_macro_steps += E

            # Bootstrap last dual values & compute Dual GAE
            with torch.no_grad():
                last_ve, last_vi = agent.value_both(
                    torch.as_tensor(obs["entities"][:, 0], device=device),
                    torch.as_tensor(obs["entity_mask"][:, 0], device=device),
                    torch.as_tensor(obs["globals_vec"][:, 0], device=device),
                    torch.as_tensor(obs["globals_vec"][:, 1], device=device),
                    denormalize=True,
                )
            buf.compute_gae(
                last_values=last_ve.cpu().numpy(),
                gamma=mappo_cfg.gamma,
                gae_lambda=mappo_cfg.gae_lambda,
                last_values_int=last_vi.cpu().numpy(),
                gamma_int=mappo_cfg.gamma_int,
            )
            t_roll = time.time() - t_roll0

            t_upd0 = time.time()
            stats = trainer.update(buf, progress=progress)
            t_upd = time.time() - t_upd0

            # Feed per-env TD learning potential back to PLR Scheduler
            if plr is not None and len(trainer.last_plr_potentials) == E:
                for e_idx, (p_seed, p_tier) in enumerate(vec_env.active_specs):
                    if p_seed >= 0 and p_tier:
                        plr.update(p_seed, p_tier, learning_potential=float(trainer.last_plr_potentials[e_idx]))

            macro_sps = (rollout_steps * E * 2) / max(t_roll + t_upd, 1e-6)
            est_micro_sps = macro_sps * float(e_cfg.get("macro_ticks", 5))
            train_score = float(np.mean(recent_ep_scores[-50:])) if recent_ep_scores else 0.0
            train_deliv = float(np.mean(recent_ep_delivs[-50:])) if recent_ep_delivs else 0.0
            r_int_mean = float(np.mean(r_int_accum)) if r_int_accum else 0.0

            log_row: Dict[str, Any] = {
                "update": upd,
                "global_macro_steps": global_macro_steps,
                "elapsed_sec": round(time.time() - t_start, 1),
                "macro_tps": round(macro_sps, 1),
                "est_micro_tps": round(est_micro_sps, 1),
                "train_score_50": round(train_score, 1),
                "train_deliv_50": round(train_deliv, 2),
                "r_int_mean": round(r_int_mean, 4),
                "shaping_w": round(cur_shaping, 3),
                **{k: round(v, 5) for k, v in stats.items()},
            }
            if plr is not None:
                log_row.update(plr.stats())

            for k, v in log_row.items():
                if isinstance(v, (int, float)) and k != "update":
                    writer.add_scalar(f"train/{k}", v, global_macro_steps)

            # Periodic Universal Zero-Shot Evaluation across ALL real levels & Procgen tiers
            if upd == 1 or upd % eval_every_updates == 0 or upd == num_updates:
                ev_cfg = cfg["eval"]
                ev_res = evaluate_universal_suite(
                    agent=agent,
                    unseen_real_dirs=list(ev_cfg.get("unseen_real_levels", [])),
                    seen_real_dirs=list(ev_cfg.get("seen_real_levels", [])),
                    device=device,
                    n_episodes_real=int(ev_cfg.get("n_episodes_real", 2)),
                    n_procgen_per_tier=int(ev_cfg.get("n_procgen_per_tier", 2)),
                    macro_ticks=int(e_cfg.get("macro_ticks", 5)),
                )
                for k, v in ev_res.items():
                    writer.add_scalar(f"eval/{k}", v, global_macro_steps)
                    log_row[f"eval_{k}"] = round(v, 1)

                sel_metric = float(ev_res["universal_score"])
                extra_save = dict(ev_res)
                if plr is not None:
                    extra_save["plr_state"] = plr.state_dict()
                if sel_metric > best_universal:
                    best_universal = sel_metric
                    trainer.save_checkpoint(os.path.join(run_dir, "best_eval.pt"), global_macro_steps, extra=extra_save)
                trainer.save_checkpoint(os.path.join(run_dir, "last.pt"), global_macro_steps, extra=extra_save)

                plr_str = ""
                if plr is not None:
                    ps = plr.stats()
                    plr_str = f" | PLR[{ps['plr_ema_starter']:.0f}/{ps['plr_ema_easy']:.0f}/{ps['plr_ema_medium']:.0f}/{ps['plr_ema_hard']:.0f}]"
                print(
                    f"[upd {upd:4d}/{num_updates} step={global_macro_steps:7d} {est_micro_sps:6.0f} u-tps] "
                    f"tr={train_score:5.1f}({train_deliv:.1f}d) | UNIV={sel_metric:5.1f} | "
                    f"UNSEEN_REAL={ev_res['unseen_real_mean']:5.1f} ({int(ev_res['unseen_real_solved'])}/{int(ev_res['unseen_real_total'])}) | "
                    f"PG[S={ev_res['procgen_starter']:.0f},E={ev_res['procgen_easy']:.0f},M={ev_res['procgen_medium']:.0f},H={ev_res['procgen_hard']:.0f}]"
                    f"{plr_str} | r_int={r_int_mean:.3f} rnd={stats['rnd_loss']:.4f} ev={stats['explained_var']:.2f} kl={stats['approx_kl']:.4f}"
                )
            elif upd % max(1, eval_every_updates // 3) == 0:
                plr_str = ""
                if plr is not None:
                    ps = plr.stats()
                    plr_str = f" PLR[{ps['plr_ema_starter']:.0f}/{ps['plr_ema_easy']:.0f}/{ps['plr_ema_medium']:.0f}/{ps['plr_ema_hard']:.0f}]"
                print(
                    f"[upd {upd:4d}/{num_updates} step={global_macro_steps:7d} {est_micro_sps:6.0f} u-tps] "
                    f"tr={train_score:5.1f}({train_deliv:.1f}d){plr_str} | r_int={r_int_mean:.3f} rnd={stats['rnd_loss']:.4f} "
                    f"ev={stats['explained_var']:.2f}/{stats['explained_var_int']:.2f} kl={stats['approx_kl']:.4f} ent={stats['entropy']:.2f}"
                )

            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(log_row) + "\n")

    finally:
        trainer.save_checkpoint(os.path.join(run_dir, "last.pt"), global_macro_steps)
        vec_env.close()
        writer.close()

    print(f"[Train v2] Complete! Artifacts saved to {run_dir}")
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train(cfg)


if __name__ == "__main__":
    main()
