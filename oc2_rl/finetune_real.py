"""Safe Sim-to-Real Evaluation & Fine-Tuning Pipeline v2 on Live Overcooked! 2 (OC2RealEnv).

Implements ALL 4 Sim-to-Real Safety Locks from Hands-on Modern RL:
  1. Mandatory Zero-Shot Clean Eval Gate before ANY gradient update (records baseline real score).
  2. Critic Warmup (freezes Actor for initial real-game updates until Critic adapts to Unity physics).
  3. KL-to-Sim Reference Anchor (frozen copy of Sim policy + low LR 2e-5 + target_kl stop).
  4. Automatic Clean Eval rollback & circuit breaker if real-game score drops for 2 consecutive evals.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oc2_rl.algo.buffer import MARolloutBuffer
from oc2_rl.algo.mappo import CTDE_MAPPO, MAPPOConfig
from oc2_rl.bridge.real_env import OC2RealEnv
from oc2_rl.eval.evaluator import evaluate_policy_on_real_game
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.macro_env import OC2MacroEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Sim-trained v2 checkpoint (.pt)")
    parser.add_argument("--level-dir", type=str, default="data/levels/s_sushi_1_4")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--timescale", type=float, default=4.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--finetune-updates", type=int, default=15)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--critic-warmup", type=int, default=3)
    parser.add_argument("--kl-ref-coef", type=float, default=0.10)
    parser.add_argument("--lr-actor", type=float, default=2e-5)
    parser.add_argument("--lr-critic", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=str, default="runs/sim2real")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    agent = HybridMAPPOAgent().to(device)
    agent.load_state_dict(ckpt["model"])
    print(f"[Sim2Real v2] Loaded {args.ckpt} onto {device}")

    # Safety Lock 1: Mandatory Zero-Shot Clean Eval BEFORE any real-game gradient update
    print(f"[Sim2Real v2] Running Zero-Shot Clean Eval ({args.eval_episodes} eps, zero scaffolds, janitor=0, clean_interact=1)...")
    zs_res = evaluate_policy_on_real_game(
        agent=agent,
        level_dir=args.level_dir,
        device=device,
        port=args.port,
        n_episodes=args.eval_episodes,
        timescale=args.timescale,
        headless=args.headless,
        deterministic=True,
    )
    print("[Sim2Real v2] ZERO-SHOT REAL RESULT:", json.dumps(zs_res))
    with open(os.path.join(args.out_dir, "zero_shot_eval.json"), "w", encoding="utf-8") as f:
        json.dump(zs_res, f, indent=2)

    if args.eval_only:
        return

    best_score = float(zs_res["mean_score"])
    best_ckpt_path = os.path.join(args.out_dir, "best_real.pt")
    ref_agent = copy.deepcopy(agent).to(device)

    mappo_cfg = MAPPOConfig(
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        ppo_epochs=3,
        chunk_len=16,
        batch_chunks=4,
        target_kl=0.015,
        critic_warmup_updates=args.critic_warmup,
        kl_ref_coef=args.kl_ref_coef,
        ent_coef_start=0.005,
        ent_coef_end=0.002,
        int_coef_start=0.0,
        int_coef_end=0.0,
    )
    trainer = CTDE_MAPPO(agent=agent, cfg=mappo_cfg, device=device, ref_agent=ref_agent, rnd=None)
    trainer.save_checkpoint(best_ckpt_path, global_step=0, extra=zs_res)

    real_env = OC2RealEnv(
        level_dir=args.level_dir,
        port=args.port,
        dt=0.2,
        timescale=args.timescale,
        headless=args.headless,
    )
    macro_env = OC2MacroEnv(real_env=real_env, macro_ticks=5, shaping_weight=0.0)
    buf = MARolloutBuffer(T=args.rollout_steps, E=1, hidden_dim=agent.actor.hidden_dim)

    obs_list = macro_env.reset()
    h = agent.init_hidden(2, device)
    drops = 0
    total_steps = 0

    try:
        for upd in range(1, args.finetune_updates + 1):
            buf.reset()
            agent.eval()
            for _ in range(args.rollout_steps):
                lg = np.stack([o.local_grid for o in obs_list], axis=0)[None]
                ent = np.stack([o.entities for o in obs_list], axis=0)[None]
                em = np.stack([o.entity_mask for o in obs_list], axis=0)[None]
                gv = np.stack([o.globals_vec for o in obs_list], axis=0)[None]
                am = np.stack([o.action_mask for o in obs_list], axis=0)[None]
                h_in_np = h.detach().cpu().numpy()[None]

                with torch.no_grad():
                    acts_t, logp_t, _, h_next = agent.act(
                        torch.as_tensor(lg[0], device=device),
                        torch.as_tensor(ent[0], device=device),
                        torch.as_tensor(em[0], device=device),
                        torch.as_tensor(gv[0], device=device),
                        torch.as_tensor(am[0], device=device),
                        h_in=h,
                        deterministic=False,
                    )
                    ve_n_t, vi_n_t = agent.critic(
                        torch.as_tensor(ent[:, 0], device=device),
                        torch.as_tensor(em[:, 0], device=device),
                        torch.as_tensor(gv[:, 0], device=device),
                        torch.as_tensor(gv[:, 1], device=device),
                    )
                    ve_raw_t = agent.popart_ext.denormalize(ve_n_t)

                acts_np = acts_t.cpu().numpy()[None]
                logp_np = logp_t.cpu().numpy()[None]
                next_obs_list, rew, term, trunc, info = macro_env.step([int(acts_np[0, 0]), int(acts_np[0, 1])])
                final_v = np.zeros((1,), dtype=np.float32)
                if trunc:
                    with torch.no_grad():
                        final_v = agent.value(
                            torch.as_tensor(next_obs_list[0].entities[None], device=device),
                            torch.as_tensor(next_obs_list[0].entity_mask[None], device=device),
                            torch.as_tensor(next_obs_list[0].globals_vec[None], device=device),
                            torch.as_tensor(next_obs_list[1].globals_vec[None], device=device),
                            denormalize=True,
                        ).cpu().numpy()

                buf.add(
                    local_grid=lg, entities=ent, entity_mask=em, globals_vec=gv, action_mask=am,
                    h_in=h_in_np, actions=acts_np, logp=logp_np,
                    rewards=np.array([rew], dtype=np.float32),
                    values=ve_raw_t.cpu().numpy(),
                    values_norm=ve_n_t.cpu().numpy(),
                    terminated=np.array([term], dtype=bool),
                    truncated=np.array([trunc], dtype=bool),
                    final_values=final_v,
                )
                total_steps += 1
                if term or trunc:
                    print(f"  [Real rollout ep done] score={info['score']} deliv={info['deliveries']}")
                    obs_list = macro_env.reset()
                    h = agent.init_hidden(2, device)
                else:
                    obs_list = next_obs_list
                    h = h_next

            with torch.no_grad():
                last_v = agent.value(
                    torch.as_tensor(obs_list[0].entities[None], device=device),
                    torch.as_tensor(obs_list[0].entity_mask[None], device=device),
                    torch.as_tensor(obs_list[0].globals_vec[None], device=device),
                    torch.as_tensor(obs_list[1].globals_vec[None], device=device),
                    denormalize=True,
                ).cpu().numpy()
            buf.compute_gae(last_v, gamma=mappo_cfg.gamma)
            stats = trainer.update(buf, progress=upd / max(args.finetune_updates, 1))
            print(f"[Sim2Real v2 upd {upd}/{args.finetune_updates}] ev={stats['explained_var']:.2f} kl={stats['approx_kl']:.4f} kl_ref={stats['kl_ref']:.4f} frozen={stats['actor_frozen']:.0f}")

            if upd >= args.critic_warmup and upd % 5 == 0:
                real_env.close()
                ev_res = evaluate_policy_on_real_game(
                    agent=agent, level_dir=args.level_dir, device=device,
                    port=args.port, n_episodes=args.eval_episodes,
                    timescale=args.timescale, headless=args.headless,
                )
                print(f"[Sim2Real v2 EVAL upd {upd}]", json.dumps(ev_res))
                if float(ev_res["mean_score"]) >= best_score:
                    best_score = float(ev_res["mean_score"])
                    drops = 0
                    trainer.save_checkpoint(best_ckpt_path, global_step=total_steps, extra=ev_res)
                else:
                    drops += 1
                    if drops >= 2:
                        print(f"[Sim2Real v2 CIRCUIT BREAKER] 2 consecutive eval drops -> rolling back to {best_ckpt_path} ({best_score:.1f}) and stopping!")
                        trainer.load_checkpoint(best_ckpt_path, load_optimizer=False)
                        break
                obs_list = macro_env.reset()
                h = agent.init_hidden(2, device)
    finally:
        real_env.close()


if __name__ == "__main__":
    main()
