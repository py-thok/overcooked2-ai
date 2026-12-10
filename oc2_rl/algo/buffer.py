"""Aligned Multi-Agent Dual-Stream RolloutBuffer with Exact GAE & Chunked Recurrent BPTT (v2).

Strictly follows Hands-on Modern RL Appendix A.1, Ch 11.3 (RL^2 BPTT), & Ch 12.1 (Dual-Head RND+NGU):
  - `terminated` (true end of episode): next value bootstrap = 0.0
  - `truncated` (time/step cutoff): next value bootstrap = V(s_final)
  - Separate GAE computation for Extrinsic (`gamma_ext`) and Intrinsic (`gamma_int`) returns
  - Stores clock-free `curiosity_state (T, E, 48)` for RND predictor distillation
  - Yields contiguous `(B, L, ...)` recurrent chunks with exact `h_init` and `dones` masks for true BPTT!
"""
from __future__ import annotations

from typing import Dict, Iterator, Optional, Tuple
import numpy as np
import torch

from oc2_rl.core.obs_builder import (
    CURIOSITY_DIM,
    D_ENT,
    D_GLOB,
    LOCAL_GRID_C,
    LOCAL_GRID_SIZE,
    MAX_ACTIONS,
    MAX_ENTITIES,
)


def compute_gae_numpy(
    rewards: np.ndarray,      # (T, E)
    values: np.ndarray,       # (T, E)
    last_values: np.ndarray,  # (E,)
    terminated: np.ndarray,   # (T, E) bool — true terminal (bootstrap = 0)
    truncated: np.ndarray,    # (T, E) bool — timeout cutoff (bootstrap = final_values)
    final_values: np.ndarray, # (T, E) V(s_final) when truncated[t, e] is True
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GAE(lambda) separating terminated vs truncated boundaries.

    Returns (advantages: (T, E), returns: (T, E)).
    """
    T, E = rewards.shape
    adv = np.zeros((T, E), dtype=np.float32)
    last_gae = np.zeros((E,), dtype=np.float32)

    for t in reversed(range(T)):
        if t == T - 1:
            next_v = last_values
        else:
            next_v = values[t + 1]

        boot_v = np.where(truncated[t], final_values[t], next_v)
        not_term = (~terminated[t]).astype(np.float32)
        not_done = (~(terminated[t] | truncated[t])).astype(np.float32)

        delta = rewards[t] + gamma * boot_v * not_term - values[t]
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        adv[t] = last_gae

    returns = adv + values
    return adv, returns


class MARolloutBuffer:
    """Stores T steps across E parallel environments for N=2 cooperative chefs (Dual-Stream + BPTT)."""

    def __init__(self, T: int, E: int, hidden_dim: int = 256, n_agents: int = 2):
        self.T = T
        self.E = E
        self.A = n_agents
        self.H = hidden_dim

        self.local_grid = np.zeros((T, E, n_agents, LOCAL_GRID_C, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE), dtype=np.float32)
        self.entities = np.zeros((T, E, n_agents, MAX_ENTITIES, D_ENT), dtype=np.float32)
        self.entity_mask = np.zeros((T, E, n_agents, MAX_ENTITIES), dtype=bool)
        self.globals_vec = np.zeros((T, E, n_agents, D_GLOB), dtype=np.float32)
        self.action_mask = np.zeros((T, E, n_agents, MAX_ACTIONS), dtype=bool)
        self.h_in = np.zeros((T, E, n_agents, hidden_dim), dtype=np.float32)
        self.curiosity_state = np.zeros((T, E, CURIOSITY_DIM), dtype=np.float32)

        self.actions = np.zeros((T, E, n_agents), dtype=np.int64)
        self.logp = np.zeros((T, E, n_agents), dtype=np.float32)

        # Dual value/reward streams (Extrinsic + Intrinsic)
        self.rewards_ext = np.zeros((T, E), dtype=np.float32)
        self.rewards_int = np.zeros((T, E), dtype=np.float32)
        self.values_ext = np.zeros((T, E), dtype=np.float32)
        self.values_int = np.zeros((T, E), dtype=np.float32)
        self.values_ext_norm = np.zeros((T, E), dtype=np.float32)
        self.values_int_norm = np.zeros((T, E), dtype=np.float32)
        self.terminated = np.zeros((T, E), dtype=bool)
        self.truncated = np.zeros((T, E), dtype=bool)
        self.final_values_ext = np.zeros((T, E), dtype=np.float32)
        self.final_values_int = np.zeros((T, E), dtype=np.float32)

        self.advantages_ext = np.zeros((T, E), dtype=np.float32)
        self.returns_ext = np.zeros((T, E), dtype=np.float32)
        self.advantages_int = np.zeros((T, E), dtype=np.float32)
        self.returns_int = np.zeros((T, E), dtype=np.float32)
        self.ptr = 0

    # Backward-compatible aliases
    @property
    def rewards(self) -> np.ndarray:
        return self.rewards_ext

    @property
    def values(self) -> np.ndarray:
        return self.values_ext

    @property
    def values_norm(self) -> np.ndarray:
        return self.values_ext_norm

    @property
    def advantages(self) -> np.ndarray:
        return self.advantages_ext

    @advantages.setter
    def advantages(self, v: np.ndarray) -> None:
        self.advantages_ext = v

    @property
    def returns(self) -> np.ndarray:
        return self.returns_ext

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        local_grid: np.ndarray,
        entities: np.ndarray,
        entity_mask: np.ndarray,
        globals_vec: np.ndarray,
        action_mask: np.ndarray,
        h_in: np.ndarray,
        actions: np.ndarray,
        logp: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        values_norm: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        final_values: np.ndarray,
        rewards_int: Optional[np.ndarray] = None,
        values_int: Optional[np.ndarray] = None,
        values_int_norm: Optional[np.ndarray] = None,
        final_values_int: Optional[np.ndarray] = None,
        curiosity_state: Optional[np.ndarray] = None,
    ) -> None:
        t = self.ptr
        self.local_grid[t] = local_grid
        self.entities[t] = entities
        self.entity_mask[t] = entity_mask
        self.globals_vec[t] = globals_vec
        self.action_mask[t] = action_mask
        self.h_in[t] = h_in
        self.actions[t] = actions
        self.logp[t] = logp
        self.rewards_ext[t] = rewards
        self.values_ext[t] = values
        self.values_ext_norm[t] = values_norm
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.final_values_ext[t] = final_values

        if rewards_int is not None:
            self.rewards_int[t] = rewards_int
        else:
            self.rewards_int[t] = 0.0
        if values_int is not None:
            self.values_int[t] = values_int
        else:
            self.values_int[t] = 0.0
        if values_int_norm is not None:
            self.values_int_norm[t] = values_int_norm
        else:
            self.values_int_norm[t] = 0.0
        if final_values_int is not None:
            self.final_values_int[t] = final_values_int
        else:
            self.final_values_int[t] = 0.0
        if curiosity_state is not None:
            self.curiosity_state[t] = curiosity_state
        else:
            self.curiosity_state[t] = 0.0
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        last_values_int: Optional[np.ndarray] = None,
        gamma_int: float = 0.99,
    ) -> None:
        """Compute exact GAE separately for Extrinsic and Intrinsic return streams."""
        assert self.ptr == self.T, f"Buffer incomplete: {self.ptr}/{self.T}"
        self.advantages_ext, self.returns_ext = compute_gae_numpy(
            rewards=self.rewards_ext,
            values=self.values_ext,
            last_values=last_values,
            terminated=self.terminated,
            truncated=self.truncated,
            final_values=self.final_values_ext,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        if last_values_int is None:
            last_values_int = np.zeros_like(last_values)
        self.advantages_int, self.returns_int = compute_gae_numpy(
            rewards=self.rewards_int,
            values=self.values_int,
            last_values=last_values_int,
            terminated=self.terminated,
            truncated=self.truncated,
            final_values=self.final_values_int,
            gamma=gamma_int,
            gae_lambda=gae_lambda,
        )

    def iter_recurrent_chunks(
        self,
        chunk_len: int,
        batch_chunks: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Yield shuffled contiguous recurrent chunks (B, L, ...) for true Chunked BPTT (RL^2)."""
        L = max(1, min(int(chunk_len), self.T))
        n_per_env = self.T // L
        T_use = n_per_env * L
        M = self.E * n_per_env  # total chunks

        # Transpose (T_use, E, ...) -> (E, n_per_env, L, ...) -> (M, L, ...)
        def _chunkify(arr: np.ndarray) -> np.ndarray:
            a = arr[:T_use]
            # move axis 1 (E) to axis 0 -> (E, T_use, ...)
            a = np.swapaxes(a, 0, 1)
            return a.reshape(M, L, *a.shape[2:])

        lg = _chunkify(self.local_grid)
        ent = _chunkify(self.entities)
        emask = _chunkify(self.entity_mask)
        gvec = _chunkify(self.globals_vec)
        amask = _chunkify(self.action_mask)
        h_seq = _chunkify(self.h_in)
        h_init = h_seq[:, 0]  # (M, A, H) initial hidden state at start of each chunk
        dones = _chunkify(self.terminated | self.truncated)  # (M, L)
        acts = _chunkify(self.actions)
        logp = _chunkify(self.logp)
        v_ext_n = _chunkify(self.values_ext_norm)
        v_int_n = _chunkify(self.values_int_norm)
        adv_ext = _chunkify(self.advantages_ext)
        adv_int = _chunkify(self.advantages_int)
        ret_ext = _chunkify(self.returns_ext)
        ret_int = _chunkify(self.returns_int)

        perm = rng.permutation(M)
        step = max(1, int(batch_chunks))
        for start in range(0, M, step):
            mb = perm[start : start + step]
            if len(mb) == 0:
                continue
            yield {
                "local_grid": torch.as_tensor(lg[mb], device=device),
                "entities": torch.as_tensor(ent[mb], device=device),
                "entity_mask": torch.as_tensor(emask[mb], device=device),
                "globals_vec": torch.as_tensor(gvec[mb], device=device),
                "action_mask": torch.as_tensor(amask[mb], device=device),
                "h_init": torch.as_tensor(h_init[mb], device=device),
                "dones": torch.as_tensor(dones[mb], device=device),
                "actions": torch.as_tensor(acts[mb], device=device),
                "old_logp": torch.as_tensor(logp[mb], device=device),
                "old_val_ext_norm": torch.as_tensor(v_ext_n[mb], device=device),
                "old_val_int_norm": torch.as_tensor(v_int_n[mb], device=device),
                "adv_ext": torch.as_tensor(adv_ext[mb], device=device),
                "adv_int": torch.as_tensor(adv_int[mb], device=device),
                "ret_ext": torch.as_tensor(ret_ext[mb], device=device),
                "ret_int": torch.as_tensor(ret_int[mb], device=device),
            }

    def iter_minibatches(
        self, batch_size: int, device: torch.device, rng: np.random.Generator
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Flat single-step minibatch iterator (kept for compatibility with non-recurrent tests)."""
        N = self.T * self.E
        idx = rng.permutation(N)

        lg = self.local_grid.reshape(N, self.A, LOCAL_GRID_C, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE)
        ent = self.entities.reshape(N, self.A, MAX_ENTITIES, D_ENT)
        emask = self.entity_mask.reshape(N, self.A, MAX_ENTITIES)
        gvec = self.globals_vec.reshape(N, self.A, D_GLOB)
        amask = self.action_mask.reshape(N, self.A, MAX_ACTIONS)
        hin = self.h_in.reshape(N, self.A, self.H)
        act = self.actions.reshape(N, self.A)
        logp = self.logp.reshape(N, self.A)
        val_n = self.values_ext_norm.reshape(N)
        adv = self.advantages_ext.reshape(N)
        ret = self.returns_ext.reshape(N)

        for start in range(0, N, batch_size):
            mb = idx[start : start + batch_size]
            if len(mb) < 2:
                continue
            yield {
                "local_grid": torch.as_tensor(lg[mb], device=device),
                "entities": torch.as_tensor(ent[mb], device=device),
                "entity_mask": torch.as_tensor(emask[mb], device=device),
                "globals_vec": torch.as_tensor(gvec[mb], device=device),
                "action_mask": torch.as_tensor(amask[mb], device=device),
                "h_in": torch.as_tensor(hin[mb], device=device),
                "actions": torch.as_tensor(act[mb], device=device),
                "old_logp": torch.as_tensor(logp[mb], device=device),
                "old_val_norm": torch.as_tensor(val_n[mb], device=device),
                "adv": torch.as_tensor(adv[mb], device=device),
                "ret": torch.as_tensor(ret[mb], device=device),
            }
