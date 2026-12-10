"""Industrial-Grade CTDE MAPPO v2 Updater with Chunked Recurrent BPTT & Dual-Head Curiosity.

Strictly aligned with Hands-on Modern RL (Ch 8.2-8.3, Ch 11.3 RL^2, Ch 12.1 RND+NGU, Appendix A.1):
  - True Chunked Recurrent BPTT (`chunk_len=16`) through GRUCell with exact episode-done resets
  - Independent Dual-Head Value Critics (`V_ext` + `V_int`) with Dual PopArt normalization & Value Clipping
  - Independent normalization of Extrinsic vs Intrinsic advantages (zero noise amplification when r_ext == 0!)
  - Task-Agnostic RND predictor distillation on clock-free physical kitchen states
  - Per-environment Positive Value-Loss / TD Learning Potential exported for PLR automatic curriculum
  - Schulman unbiased KL estimator + Target-KL early stopping + Critic Warmup + bf16 AMP
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from oc2_rl.algo.buffer import MARolloutBuffer
from oc2_rl.algo.curiosity import RNDModule
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent


@dataclass
class MAPPOConfig:
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    gamma: float = 0.995
    gamma_int: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    vf_int_coef: float = 0.5
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.005
    int_coef_start: float = 0.30
    int_coef_end: float = 0.05
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 512
    chunk_len: int = 16
    batch_chunks: int = 32
    target_kl: float = 0.025
    critic_warmup_updates: int = 0
    kl_ref_coef: float = 0.0
    rnd_update_proportion: float = 0.25
    use_amp: bool = False  # bf16 autocast on A100


class CTDE_MAPPO:
    def __init__(
        self,
        agent: HybridMAPPOAgent,
        cfg: MAPPOConfig,
        device: torch.device,
        ref_agent: Optional[HybridMAPPOAgent] = None,
        rnd: Optional[RNDModule] = None,
    ):
        self.agent = agent.to(device)
        self.cfg = cfg
        self.device = device
        self.ref_agent = ref_agent.to(device) if ref_agent is not None else None
        if self.ref_agent is not None:
            self.ref_agent.eval()
            for p in self.ref_agent.parameters():
                p.requires_grad_(False)
        self.rnd = rnd.to(device) if rnd is not None else None

        self.optimizer = torch.optim.Adam(
            [
                {"params": list(self.agent.actor.parameters()), "lr": cfg.lr_actor, "eps": 1e-5},
                {"params": list(self.agent.critic.parameters()), "lr": cfg.lr_critic, "eps": 1e-5},
            ]
        )
        self.update_count = 0
        self.rng = np.random.default_rng(0)
        self.last_plr_potentials: np.ndarray = np.zeros((1,), dtype=np.float32)

    def set_lr_scale(self, scale: float) -> None:
        s = max(0.05, float(scale))
        self.optimizer.param_groups[0]["lr"] = self.cfg.lr_actor * s
        self.optimizer.param_groups[1]["lr"] = self.cfg.lr_critic * s

    def update(
        self,
        buf: MARolloutBuffer,
        progress: float = 0.0,
        int_coef_override: Optional[float] = None,
    ) -> Dict[str, float]:
        """Run Chunked Recurrent BPTT PPO epochs + RND update on a filled MARolloutBuffer."""
        self.agent.train()
        self.update_count += 1
        actor_frozen = self.update_count <= self.cfg.critic_warmup_updates

        # 1. Per-environment PLR Learning Potential (Positive Value Loss, Jiang et al. 2021)
        pos_adv_ext = np.mean(np.maximum(buf.advantages_ext, 0.0), axis=0)
        abs_adv_ext = np.mean(np.abs(buf.advantages_ext), axis=0)
        abs_adv_int = np.mean(np.abs(buf.advantages_int), axis=0)
        self.last_plr_potentials = (pos_adv_ext + 0.25 * abs_adv_ext + 0.15 * abs_adv_int).astype(np.float32)

        # 2. Update Dual PopArt normalizers (Extrinsic & Intrinsic separately!)
        ret_ext_all = torch.as_tensor(buf.returns_ext, device=self.device)
        val_ext_all = torch.as_tensor(buf.values_ext, device=self.device)
        ret_int_all = torch.as_tensor(buf.returns_int, device=self.device)
        val_int_all = torch.as_tensor(buf.values_int, device=self.device)

        has_real_ext_rew = float(np.max(np.abs(buf.rewards_ext))) > 1e-7
        if has_real_ext_rew:
            self.agent.popart_ext.update(ret_ext_all)
        use_int = self.rnd is not None or bool(buf.rewards_int.max() > 1e-8)
        if use_int:
            self.agent.popart_int.update(ret_int_all)

        y_var_ext = ret_ext_all.var().item()
        explained_var_ext = 1.0 - (ret_ext_all - val_ext_all).var().item() / max(y_var_ext, 1e-8) if (has_real_ext_rew and y_var_ext > 1e-8) else 0.0
        y_var_int = ret_int_all.var().item()
        explained_var_int = 1.0 - (ret_int_all - val_int_all).var().item() / max(y_var_int, 1e-8) if y_var_int > 1e-8 else 0.0

        # 3. Independent advantage normalization
        # CRITICAL (Ch 12.1): If literally zero extrinsic reward event occurred in the rollout,
        # advantages_ext is 100% untrained critic initialization noise -> zero it for actor PG
        # so task-agnostic curiosity isn't drowned out before the first delivery!
        ext_std = float(buf.advantages_ext.std())
        if has_real_ext_rew and ext_std > 1e-6:
            buf.advantages_ext = ((buf.advantages_ext - float(buf.advantages_ext.mean())) / (ext_std + 1e-8)).astype(np.float32)
        else:
            buf.advantages_ext = np.zeros_like(buf.advantages_ext)

        int_std = float(buf.advantages_int.std())
        if use_int and int_std > 1e-6:
            buf.advantages_int = ((buf.advantages_int - float(buf.advantages_int.mean())) / (int_std + 1e-8)).astype(np.float32)
        else:
            buf.advantages_int = np.zeros_like(buf.advantages_int)

        # 4. Schedules for entropy and intrinsic curiosity weight
        prog = float(np.clip(progress, 0.0, 1.0))
        ent_coef = self.cfg.ent_coef_start + (self.cfg.ent_coef_end - self.cfg.ent_coef_start) * prog
        if not use_int:
            cur_int_coef = 0.0
        elif int_coef_override is not None:
            cur_int_coef = float(int_coef_override)
        else:
            cur_int_coef = self.cfg.int_coef_start + (self.cfg.int_coef_end - self.cfg.int_coef_start) * prog

        pg_losses, vf_ext_losses, vf_int_losses, ent_vals, kl_vals, clipfracs, kl_refs = [], [], [], [], [], [], []
        early_stopped = False
        amp_dtype = torch.bfloat16 if (self.cfg.use_amp and self.device.type == "cuda") else None

        # Derive chunk batch count from config (or fallback from minibatch_size)
        chunk_len = max(1, min(self.cfg.chunk_len, buf.T))
        batch_chunks = max(1, self.cfg.batch_chunks if self.cfg.batch_chunks > 0 else max(1, self.cfg.minibatch_size // chunk_len))

        for _epoch in range(self.cfg.ppo_epochs):
            if early_stopped:
                break
            for mb in buf.iter_recurrent_chunks(chunk_len, batch_chunks, self.device, self.rng):
                B, L, A = mb["actions"].shape
                BL = B * L
                BA = B * A

                # Actor sequence shapes: (B, L, A, ...) -> (B, A, L, ...) -> (B*A, L, ...)
                lg = mb["local_grid"].permute(0, 2, 1, 3, 4, 5).reshape(BA, L, *mb["local_grid"].shape[3:])
                ent = mb["entities"].permute(0, 2, 1, 3, 4).reshape(BA, L, *mb["entities"].shape[3:])
                emask = mb["entity_mask"].permute(0, 2, 1, 3).reshape(BA, L, *mb["entity_mask"].shape[3:])
                gvec = mb["globals_vec"].permute(0, 2, 1, 3).reshape(BA, L, *mb["globals_vec"].shape[3:])
                amask = mb["action_mask"].permute(0, 2, 1, 3).reshape(BA, L, *mb["action_mask"].shape[3:])
                h_init = mb["h_init"].reshape(BA, -1)
                dones_ba = mb["dones"].unsqueeze(1).expand(B, A, L).reshape(BA, L)
                acts = mb["actions"].permute(0, 2, 1).reshape(BA, L)
                old_logp = mb["old_logp"].permute(0, 2, 1).reshape(BA, L)

                # Combined cooperative advantage: A_ext + beta_int * A_int
                adv_team = mb["adv_ext"] + cur_int_coef * mb["adv_int"]  # (B, L)
                adv = adv_team.unsqueeze(1).expand(B, A, L).reshape(BA, L)

                # Critic flat shapes: (B*L, ...)
                c_ent0 = mb["entities"][:, :, 0].reshape(BL, *mb["entities"].shape[3:])
                c_em0 = mb["entity_mask"][:, :, 0].reshape(BL, *mb["entity_mask"].shape[3:])
                c_g0 = mb["globals_vec"][:, :, 0].reshape(BL, *mb["globals_vec"].shape[3:])
                c_g1 = mb["globals_vec"][:, :, 1].reshape(BL, *mb["globals_vec"].shape[3:])
                ret_ext_flat = mb["ret_ext"].reshape(BL)
                ret_int_flat = mb["ret_int"].reshape(BL)
                old_ve_n = mb["old_val_ext_norm"].reshape(BL)
                old_vi_n = mb["old_val_int_norm"].reshape(BL)

                with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    # --- Dual-Head Centralized Critic (CTDE) ---
                    ve_pred_n, vi_pred_n = self.agent.critic(c_ent0, c_em0, c_g0, c_g1)

                    ret_ext_n = self.agent.popart_ext.normalize(ret_ext_flat)
                    ve_clip = old_ve_n + (ve_pred_n - old_ve_n).clamp(-self.cfg.vf_clip_eps, self.cfg.vf_clip_eps)
                    vf_ext_loss = 0.5 * torch.max((ve_pred_n - ret_ext_n).pow(2), (ve_clip - ret_ext_n).pow(2)).mean()

                    if use_int:
                        ret_int_n = self.agent.popart_int.normalize(ret_int_flat)
                        vi_clip = old_vi_n + (vi_pred_n - old_vi_n).clamp(-self.cfg.vf_clip_eps, self.cfg.vf_clip_eps)
                        vf_int_loss = 0.5 * torch.max((vi_pred_n - ret_int_n).pow(2), (vi_clip - ret_int_n).pow(2)).mean()
                    else:
                        vf_int_loss = torch.zeros((), device=self.device)

                    vf_total = self.cfg.vf_coef * vf_ext_loss + self.cfg.vf_int_coef * vf_int_loss

                    if actor_frozen:
                        pg_loss = torch.zeros((), device=self.device)
                        entropy = torch.zeros((), device=self.device)
                        approx_kl = torch.zeros((), device=self.device)
                        clipfrac = torch.zeros((), device=self.device)
                        kl_ref = torch.zeros((), device=self.device)
                        loss = vf_total
                    else:
                        new_logp, entropy_b, new_logits = self.agent.evaluate_actions_seq(
                            lg, ent, emask, gvec, amask, acts, h_init=h_init, dones=dones_ba
                        )
                        logratio = new_logp - old_logp
                        ratio = torch.exp(logratio.clamp(-20.0, 20.0))

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - logratio).mean()
                            clipfrac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean()

                        pg_loss1 = -adv * ratio
                        pg_loss2 = -adv * torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                        entropy = entropy_b.mean()

                        kl_ref = torch.zeros((), device=self.device)
                        if self.ref_agent is not None and self.cfg.kl_ref_coef > 0.0:
                            with torch.no_grad():
                                ref_logits, _ = self.ref_agent.actor.forward_seq(
                                    lg, ent, emask, gvec, amask, h_init=h_init, dones=dones_ba
                                )
                            log_p_new = F.log_softmax(new_logits, dim=-1)
                            log_p_ref = F.log_softmax(ref_logits, dim=-1)
                            kl_ref = (log_p_new.exp() * (log_p_new - log_p_ref)).sum(dim=-1).mean()

                        loss = pg_loss - ent_coef * entropy + vf_total + self.cfg.kl_ref_coef * kl_ref

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_ext_losses.append(float(vf_ext_loss.item()))
                vf_int_losses.append(float(vf_int_loss.item()))
                ent_vals.append(float(entropy.item()))
                kl_vals.append(float(approx_kl.item()))
                clipfracs.append(float(clipfrac.item()))
                kl_refs.append(float(kl_ref.item()))

                if (not actor_frozen) and self.cfg.target_kl > 0.0 and approx_kl.item() > 1.5 * self.cfg.target_kl:
                    early_stopped = True
                    break

        # 5. Update RND predictor network on fresh clock-free physical kitchen states
        rnd_loss = 0.0
        if self.rnd is not None:
            cs_t = torch.as_tensor(buf.curiosity_state, device=self.device)
            rnd_loss = self.rnd.update_predictor(cs_t, update_proportion=self.cfg.rnd_update_proportion)

        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "vf_loss": float(np.mean(vf_ext_losses)) if vf_ext_losses else 0.0,
            "vf_int_loss": float(np.mean(vf_int_losses)) if vf_int_losses else 0.0,
            "entropy": float(np.mean(ent_vals)) if ent_vals else 0.0,
            "approx_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "kl_ref": float(np.mean(kl_refs)) if kl_refs else 0.0,
            "explained_var": float(explained_var_ext),
            "explained_var_int": float(explained_var_int),
            "ent_coef": float(ent_coef),
            "int_coef": float(cur_int_coef),
            "rnd_loss": float(rnd_loss),
            "early_stopped": 1.0 if early_stopped else 0.0,
            "actor_frozen": 1.0 if actor_frozen else 0.0,
            "popart_mean": float(self.agent.popart_ext.mean.item()),
            "popart_std": float(torch.sqrt(self.agent.popart_ext.var + 1e-5).item()),
        }

    def save_checkpoint(self, path: str, global_step: int, extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "model": self.agent.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "global_step": int(global_step),
            "cfg": self.cfg.__dict__,
            "arch_version": "v2_universal_bptt_dual_critic",
        }
        if self.rnd is not None:
            payload["rnd"] = self.rnd.state_dict()
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    def load_checkpoint(self, path: str, load_optimizer: bool = True) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.agent.load_state_dict(ckpt["model"])
        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.rnd is not None and "rnd" in ckpt:
            self.rnd.load_state_dict(ckpt["rnd"])
        self.update_count = int(ckpt.get("update_count", 0))
        return ckpt
