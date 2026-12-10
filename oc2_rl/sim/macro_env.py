"""Unified Macro-Action Environment Wrapper v2 (Pure-Physics RL^2 + PLR + Curiosity State).

Works identically for BOTH `ECSFastSim` (high-throughput Procgen v2 / multi-level training)
AND `OC2RealEnv` (zero-scaffold lockstep real Overcooked! 2 game).

v2 Zero-Heuristic Upgrades:
  - Default `shaping_weight = 0.0` -> 100% pure real Overcooked! 2 game score extrinsic reward!
  - RL^2 in-context feedback (`prev_r_ext`, `prev_changed`, `prev_ops`) fed into `globals_vec[29..31]`
    so the recurrent GRU immediately detects ineffective actions / live-game interact misses / deadlocks.
  - Exports clock-free `last_curiosity_state` (48 dims) for task-agnostic RND x Episodic NGU curiosity.
  - Supports external PLR `(procgen_seed, procgen_tier)` dispatch on reset.
  - Early-stops `SKILL_WORK` upon chopping, dishwashing, OR fire extinguishing completion!
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from oc2_rl.core.obs_builder import (
    AgentObs,
    CURIOSITY_DIM,
    MAX_ACTIONS,
    MAX_ENTITIES,
    NUM_ENTITY_SKILLS,
    RelationalObsBuilder,
)
from oc2_rl.core.reward import AlignedReward
from oc2_rl.core.schema import LevelSpec, StateSnapshot
from oc2_rl.sim.ecs_env import DomainRandConfig, ECSFastSim
from oc2_rl.sim.procgen import generate_procedural_level
from oc2_rl.skills.macro_exec import (
    SKILL_INTERACT,
    SKILL_THROW_AT,
    SKILL_WAIT,
    SKILL_WORK,
    compute_skill_micro_action,
)


def decode_pointer_action(action_id: int, entity_rcs: np.ndarray) -> Tuple[Tuple[int, int], int]:
    """Decode discrete pointer-skill action into ((target_row, target_col), skill_op)."""
    if action_id < 0 or action_id >= MAX_ENTITIES * NUM_ENTITY_SKILLS:
        return (0, 0), SKILL_WAIT
    ent_idx = action_id // NUM_ENTITY_SKILLS
    skill_op = action_id % NUM_ENTITY_SKILLS
    r = int(entity_rcs[ent_idx, 0])
    c = int(entity_rcs[ent_idx, 1])
    if r < 0 or c < 0:
        return (0, 0), SKILL_WAIT
    return (r, c), skill_op


def _cell_signature(state: StateSnapshot, rc: Tuple[int, int]) -> Tuple[Any, ...]:
    """Objective physical snapshot of a cell (item id/state + fire level) for RL^2 change feedback."""
    fire = round(float(state.fire_cells.get(rc, 0.0)), 2)
    items_here = []
    for it in state.items:
        if not it.is_held and (it.row, it.col) == rc:
            items_here.append(
                (
                    it.item_id,
                    len(it.contents),
                    it.is_chopped,
                    round(it.chop_progress, 2),
                    it.is_cooked,
                    it.is_dirty,
                    it.is_burned,
                    it.plate_count,
                )
            )
    items_here.sort()
    return (int(getattr(state, "topology_mode", 0)), fire, tuple(items_here))


class OC2MacroEnv:
    """Gym-style multi-agent environment over Pointer-Entity Macro Actions (v2 Pure Physics)."""

    def __init__(
        self,
        levels: Optional[List[LevelSpec]] = None,
        real_env: Any = None,
        procgen_prob: float = 0.0,
        procgen_difficulty: str = "medium",
        dt: float = 0.2,
        macro_ticks: int = 5,
        gamma: float = 0.995,
        shaping_weight: float = 0.0,
        domain_rand: Optional[DomainRandConfig] = None,
        seed: int = 0,
        allow_dash: bool = True,
    ):
        self.real_env = real_env
        self.levels = levels or ([] if real_env is None else [real_env.level])
        assert self.real_env is not None or len(self.levels) > 0 or procgen_prob > 0.0
        self.procgen_prob = float(procgen_prob)
        self.procgen_difficulty = procgen_difficulty
        self.dt = float(dt)
        self.macro_ticks = int(macro_ticks)
        self.allow_dash = bool(allow_dash)
        self.rng = np.random.default_rng(seed)
        self._proc_counter = seed * 100000 + 1
        self.current_procgen_seed: int = -1
        self.current_procgen_tier: str = ""

        if self.real_env is not None:
            self.level = self.real_env.level
            self.sim: Optional[ECSFastSim] = None
        else:
            if self.levels:
                self.level = self.levels[0]
            else:
                self.current_procgen_seed = self._proc_counter
                self.current_procgen_tier = self.procgen_difficulty
                self.level = generate_procedural_level(self._proc_counter, difficulty=self.procgen_difficulty)
            self.sim = ECSFastSim(self.level, dt=self.dt, seed=seed, domain_rand=domain_rand)

        self.obs_builder = RelationalObsBuilder(self.level)
        self.reward_fn = AlignedReward(self.level, gamma=gamma, shaping_weight=shaping_weight)
        self.state: Optional[StateSnapshot] = None
        self._last_obs: List[AgentObs] = []
        self.last_curiosity_state: np.ndarray = np.zeros((CURIOSITY_DIM,), dtype=np.float32)

        # RL^2 in-context previous-step feedback
        self._prev_r_ext: float = 0.0
        self._prev_changed: Tuple[float, float] = (1.0, 1.0)
        self._prev_ops: Tuple[int, int] = (SKILL_WAIT, SKILL_WAIT)

    def set_shaping_weight(self, weight: float) -> None:
        self.reward_fn.set_shaping_weight(weight)

    def reset(
        self,
        seed: Optional[int] = None,
        procgen_seed: Optional[int] = None,
        procgen_tier: Optional[str] = None,
    ) -> List[AgentObs]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._prev_r_ext = 0.0
        self._prev_changed = (1.0, 1.0)
        self._prev_ops = (SKILL_WAIT, SKILL_WAIT)

        if self.real_env is not None:
            self.state = self.real_env.reset()
            self.level = self.real_env.level
            self.current_procgen_seed = -1
            self.current_procgen_tier = ""
        else:
            assert self.sim is not None
            use_procgen = False
            if procgen_seed is not None and procgen_tier is not None:
                # If mixing real + procgen (procgen_prob < 1.0), honor procgen_prob!
                if len(self.levels) == 0 or self.rng.random() < self.procgen_prob:
                    use_procgen = True
            elif self.procgen_prob > 0.0 and (len(self.levels) == 0 or self.rng.random() < self.procgen_prob):
                use_procgen = True

            if use_procgen:
                if procgen_seed is not None and procgen_tier is not None:
                    p_seed = int(procgen_seed)
                    p_tier = str(procgen_tier)
                else:
                    self._proc_counter += 1
                    p_seed = self._proc_counter
                    p_tier = self.procgen_difficulty
                self.current_procgen_seed = p_seed
                self.current_procgen_tier = p_tier
                self.level = generate_procedural_level(p_seed, difficulty=p_tier)
            else:
                idx = int(self.rng.integers(0, len(self.levels)))
                self.level = self.levels[idx]
                self.current_procgen_seed = -1
                self.current_procgen_tier = ""

            self.obs_builder.set_level(self.level)
            self.reward_fn.set_level(self.level)
            ep_seed = int(self.rng.integers(0, 2**31 - 1))
            self.state = self.sim.reset(seed=ep_seed, level=self.level)

        self._last_obs = self.obs_builder.build_both(
            self.state,
            prev_r_ext=self._prev_r_ext,
            prev_changed=self._prev_changed,
            prev_ops=self._prev_ops,
        )
        self.last_curiosity_state = self.obs_builder.build_curiosity_state(self.state)
        return self._last_obs

    def step(
        self, actions: List[int]
    ) -> Tuple[List[AgentObs], float, bool, bool, Dict[str, Any]]:
        """Execute chosen pointer-skill macro actions for both chefs."""
        assert self.state is not None and len(self._last_obs) >= 2
        n_players = len(self.state.players)
        goals = [
            decode_pointer_action(int(actions[i]), self._last_obs[i].entity_rcs)
            for i in range(n_players)
        ]

        # Snapshot objective pre-step state for RL^2 feedback
        pre_held = [self.state.players[i].held_item_id for i in range(n_players)]
        pre_pos = [(self.state.players[i].x, self.state.players[i].z) for i in range(n_players)]
        pre_cell = [_cell_signature(self.state, goals[i][0]) for i in range(n_players)]
        fired_by = [False] * n_players

        total_r = 0.0
        total_r_score = 0.0
        total_r_shape = 0.0
        total_score_delta = 0
        terminated = False
        truncated = False
        ticks_used = 0

        init_work_active = {}
        for i, (rc, op) in enumerate(goals):
            if op == SKILL_WORK:
                init_work_active[i] = self._work_still_active(self.state, rc)

        for _tick in range(self.macro_ticks):
            micro_acts = []
            fired_terminal = False
            for i, (rc, op) in enumerate(goals):
                m_act, did_fire = compute_skill_micro_action(
                    self.level, self.state, i, rc, op, allow_dash=self.allow_dash
                )
                micro_acts.append(m_act)
                if did_fire and op != SKILL_WAIT:
                    fired_terminal = True
                    fired_by[i] = True

            prev_state = self.state
            if self.real_env is not None:
                next_state, term, trunc, _raw_info = self.real_env.step_raw(micro_acts)
            else:
                assert self.sim is not None
                next_state, term, trunc, _raw_info = self.sim.step_raw(micro_acts)

            r_t, parts = self.reward_fn.compute(prev_state, next_state, terminated=term)
            total_r += r_t
            total_r_score += parts["r_score"]
            total_r_shape += parts["r_shape"]
            total_score_delta += int(parts["score_delta"])
            self.state = next_state
            ticks_used += 1

            if term or trunc:
                terminated = term
                truncated = trunc
                break

            if fired_terminal:
                break

            # Break early if any chef's WORK (chop/wash/extinguish) just finished!
            work_finished = False
            for i, was_active in init_work_active.items():
                if was_active and not self._work_still_active(self.state, goals[i][0]):
                    work_finished = True
                    break
            if work_finished:
                break

        # Compute objective RL^2 `prev_changed` per chef
        changed_list = []
        for i in range(n_players):
            rc, op = goals[i]
            p_now = self.state.players[i]
            held_changed = p_now.held_item_id != pre_held[i]
            cell_changed = _cell_signature(self.state, rc) != pre_cell[i]
            moved_dist = float(np.hypot(p_now.x - pre_pos[i][0], p_now.z - pre_pos[i][1]))
            if op == SKILL_WAIT:
                changed = 1.0
            elif fired_by[i]:
                # Chef executed its terminal action: did hands, target cell, or score actually change?
                changed = 1.0 if (held_changed or cell_changed or total_score_delta != 0) else 0.0
            else:
                # Still walking / working: did chef make physical progress?
                changed = 1.0 if (held_changed or cell_changed or moved_dist > 0.20) else 0.0
            changed_list.append(changed)

        self._prev_r_ext = float(total_r_score)
        self._prev_changed = (changed_list[0], changed_list[1] if len(changed_list) > 1 else 1.0)
        self._prev_ops = (goals[0][1], goals[1][1] if len(goals) > 1 else SKILL_WAIT)

        self._last_obs = self.obs_builder.build_both(
            self.state,
            prev_r_ext=self._prev_r_ext,
            prev_changed=self._prev_changed,
            prev_ops=self._prev_ops,
        )
        self.last_curiosity_state = self.obs_builder.build_curiosity_state(self.state)
        info = {
            "scene": self.level.scene,
            "score": self.state.score,
            "score_delta": total_score_delta,
            "deliveries": self.state.deliveries,
            "multiplier": self.state.multiplier,
            "time_remaining": self.state.time_remaining,
            "r_score": total_r_score,
            "r_shape": total_r_shape,
            "ticks_used": ticks_used,
            "procgen_seed": self.current_procgen_seed,
            "procgen_tier": self.current_procgen_tier,
        }
        return self._last_obs, float(total_r), terminated, truncated, info

    def _work_still_active(self, state: StateSnapshot, rc: Tuple[int, int]) -> bool:
        if state.fire_cells.get(rc, 0.0) > 0.0:
            return True
        st = self.level.station_by_rc.get(rc)
        if st is None:
            return False
        for it in state.items:
            if not it.is_held and (it.row, it.col) == rc:
                if st.station_type == "chopping_board" and it.kind == "ingredient" and not it.is_chopped:
                    return True
                if st.station_type == "washing" and it.is_dirty:
                    return True
        return False

    def expert_pointer_actions(self, expert) -> List[int]:
        """Map a scripted policy's `(target_rc, skill_op)` to legal pointer action indices (legacy/eval only)."""
        assert self.state is not None and len(self._last_obs) >= 2
        goals = expert.select_macro_goals(self.state)
        out: List[int] = []
        for i, (rc, op) in enumerate(goals):
            obs = self._last_obs[i]
            if op == SKILL_WAIT:
                out.append(MAX_ACTIONS - 1)
                continue
            chosen = MAX_ACTIONS - 1
            for e_idx in range(MAX_ENTITIES):
                if not obs.entity_mask[e_idx]:
                    continue
                if obs.entity_rcs[e_idx, 0] == rc[0] and obs.entity_rcs[e_idx, 1] == rc[1]:
                    cand = e_idx * NUM_ENTITY_SKILLS + op
                    if obs.action_mask[cand]:
                        chosen = cand
                        break
            out.append(chosen)
        return out
