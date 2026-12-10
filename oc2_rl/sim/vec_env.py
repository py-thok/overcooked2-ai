"""High-Throughput Multiprocessing Vectorized Environment v2 (PLR Dispatch + Curiosity State).

Scales ECSFastSim + Pure-Physics RelationalObsBuilder across multi-core workers while
supporting main-process PLRScheduler `(seed, tier)` dispatch and zero-copy clock-free
`curiosity_state (E, 48)` export for RND x Episodic NGU curiosity.
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.core.obs_builder import AgentObs
from oc2_rl.sim.ecs_env import DomainRandConfig
from oc2_rl.sim.macro_env import OC2MacroEnv


def _pack_obs_list(obs_list: List[AgentObs], curiosity_state: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "local_grid": np.stack([o.local_grid for o in obs_list], axis=0),
        "entities": np.stack([o.entities for o in obs_list], axis=0),
        "entity_mask": np.stack([o.entity_mask for o in obs_list], axis=0),
        "globals_vec": np.stack([o.globals_vec for o in obs_list], axis=0),
        "action_mask": np.stack([o.action_mask for o in obs_list], axis=0),
        "curiosity_state": curiosity_state.copy(),
    }


def _stack_packed(packed: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.stack([p[k] for p in packed], axis=0) for k in packed[0].keys()}


def _worker_loop(
    conn,
    worker_id: int,
    envs_per_worker: int,
    level_dirs: List[str],
    procgen_prob: float,
    procgen_difficulty: str,
    dt: float,
    macro_ticks: int,
    gamma: float,
    shaping_weight: float,
    dr_enabled: bool,
    seed: int,
) -> None:
    levels = [load_level_spec(d) for d in level_dirs] if level_dirs else []
    dr = DomainRandConfig(enabled=dr_enabled)
    envs: List[OC2MacroEnv] = []
    for k in range(envs_per_worker):
        env_seed = seed + worker_id * 1000 + k * 17
        envs.append(
            OC2MacroEnv(
                levels=levels,
                procgen_prob=procgen_prob,
                procgen_difficulty=procgen_difficulty,
                dt=dt,
                macro_ticks=macro_ticks,
                gamma=gamma,
                shaping_weight=shaping_weight,
                domain_rand=dr,
                seed=env_seed,
            )
        )

    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            plr_specs = payload  # Optional List[Tuple[int, str]] of length K
            packed = []
            active_specs: List[Tuple[int, str]] = []
            for k, env in enumerate(envs):
                if plr_specs is not None and plr_specs[k] is not None:
                    p_seed, p_tier = plr_specs[k]
                    obs = env.reset(procgen_seed=int(p_seed), procgen_tier=str(p_tier))
                else:
                    obs = env.reset()
                packed.append(_pack_obs_list(obs, env.last_curiosity_state))
                active_specs.append((env.current_procgen_seed, env.current_procgen_tier))
            conn.send((_stack_packed(packed), active_specs))

        elif cmd == "step":
            actions_arr, plr_specs = payload  # actions: (K, 2), plr_specs: Optional[List[(seed, tier)]]
            packed = []
            rewards = np.zeros((envs_per_worker,), dtype=np.float32)
            terminated = np.zeros((envs_per_worker,), dtype=bool)
            truncated = np.zeros((envs_per_worker,), dtype=bool)
            ep_infos: List[Dict[str, Any]] = []
            active_specs = []
            for k, env in enumerate(envs):
                obs, r, term, trunc, info = env.step([int(actions_arr[k, 0]), int(actions_arr[k, 1])])
                rewards[k] = r
                terminated[k] = term
                truncated[k] = trunc
                if term or trunc:
                    prev_seed = env.current_procgen_seed
                    prev_tier = env.current_procgen_tier
                    used_plr = False
                    if plr_specs is not None and plr_specs[k] is not None:
                        p_seed, p_tier = plr_specs[k]
                        obs = env.reset(procgen_seed=int(p_seed), procgen_tier=str(p_tier))
                        used_plr = (env.current_procgen_seed == int(p_seed) and env.current_procgen_tier == str(p_tier))
                    else:
                        obs = env.reset()
                    ep_infos.append({
                        "env_idx": worker_id * envs_per_worker + k,
                        "scene": info["scene"],
                        "score": info["score"],
                        "deliveries": info["deliveries"],
                        "procgen_seed": prev_seed,
                        "procgen_tier": prev_tier,
                        "used_plr": used_plr,
                        "new_seed": env.current_procgen_seed,
                        "new_tier": env.current_procgen_tier,
                    })
                packed.append(_pack_obs_list(obs, env.last_curiosity_state))
                active_specs.append((env.current_procgen_seed, env.current_procgen_tier))
            conn.send((_stack_packed(packed), rewards, terminated, truncated, ep_infos, active_specs))

        elif cmd == "set_shaping":
            w = float(payload)
            for env in envs:
                env.set_shaping_weight(w)
            conn.send(True)

        elif cmd == "close":
            conn.close()
            break


class SubprocMacroVecEnv:
    """Vectorized multi-worker wrapper managing `num_envs = num_workers * envs_per_worker` kitchens."""

    def __init__(
        self,
        level_dirs: List[str],
        num_workers: int = 7,
        envs_per_worker: int = 8,
        procgen_prob: float = 1.0,
        procgen_difficulty: str = "medium",
        dt: float = 0.2,
        macro_ticks: int = 5,
        gamma: float = 0.995,
        shaping_weight: float = 0.0,
        dr_enabled: bool = False,
        seed: int = 42,
    ):
        self.num_workers = int(num_workers)
        self.envs_per_worker = int(envs_per_worker)
        self.num_envs = self.num_workers * self.envs_per_worker
        self.active_specs: List[Tuple[int, str]] = [(-1, "")] * self.num_envs

        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for w in range(self.num_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    w,
                    self.envs_per_worker,
                    level_dirs,
                    procgen_prob,
                    procgen_difficulty,
                    dt,
                    macro_ticks,
                    gamma,
                    shaping_weight,
                    dr_enabled,
                    seed,
                ),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(p)

    def reset(self, plr_specs: Optional[List[Optional[Tuple[int, str]]]] = None) -> Dict[str, np.ndarray]:
        K = self.envs_per_worker
        for w, c in enumerate(self._conns):
            sub = plr_specs[w * K : (w + 1) * K] if plr_specs is not None else None
            c.send(("reset", sub))
        obs_parts = []
        new_active: List[Tuple[int, str]] = []
        for c in self._conns:
            o, specs = c.recv()
            obs_parts.append(o)
            new_active.extend(specs)
        self.active_specs = new_active
        return {k: np.concatenate([p[k] for p in obs_parts], axis=0) for k in obs_parts[0].keys()}

    def step(
        self,
        actions: np.ndarray,
        plr_specs: Optional[List[Optional[Tuple[int, str]]]] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        K = self.envs_per_worker
        for w, c in enumerate(self._conns):
            sub_specs = plr_specs[w * K : (w + 1) * K] if plr_specs is not None else None
            c.send(("step", (actions[w * K : (w + 1) * K], sub_specs)))
        obs_parts, r_parts, term_parts, trunc_parts, ep_infos = [], [], [], [], []
        new_active: List[Tuple[int, str]] = []
        for c in self._conns:
            o, r, tm, tr, infos, specs = c.recv()
            obs_parts.append(o)
            r_parts.append(r)
            term_parts.append(tm)
            trunc_parts.append(tr)
            ep_infos.extend(infos)
            new_active.extend(specs)
        self.active_specs = new_active
        obs = {k: np.concatenate([p[k] for p in obs_parts], axis=0) for k in obs_parts[0].keys()}
        return (
            obs,
            np.concatenate(r_parts, axis=0),
            np.concatenate(term_parts, axis=0),
            np.concatenate(trunc_parts, axis=0),
            ep_infos,
        )

    def set_shaping_weight(self, weight: float) -> None:
        for c in self._conns:
            c.send(("set_shaping", float(weight)))
        for c in self._conns:
            c.recv()

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
