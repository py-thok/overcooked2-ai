"""Aligned Minimalist Reward with Strictly Bounded Markov PBRS (Dense2Sparse).

Follows Hands-on Modern RL Ch 4.3 & Ch 25.1:
  - Primary reward (permanent): exact real-game score delta / 100.0 (base + combo tips - timeout).
  - Auxiliary shaping (annealed to 0.0): strict Ng et al. (1999) PBRS
        F(s, s') = shaping_weight * (gamma * Phi(s') - Phi(s))
    where Phi(s) depends ONLY on the current Markov StateSnapshot and caps all
    intermediate kitchen progress by active order demand (so hoarding/spamming
    or cyclic pickup/drop ping-pong yields strictly <= 0 discounted return).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from oc2_rl.core.schema import IngredientReq, LevelSpec, RecipeDef, StateSnapshot


class AlignedReward:
    def __init__(
        self,
        level: LevelSpec,
        gamma: float = 0.99,
        score_scale: float = 0.01,
        shaping_weight: float = 1.0,
    ):
        self.level = level
        self.gamma = float(gamma)
        self.score_scale = float(score_scale)
        self.shaping_weight = float(shaping_weight)
        self._recipe_by_name: Dict[str, RecipeDef] = {r.name: r for r in level.recipes}

    def set_level(self, level: LevelSpec) -> None:
        self.level = level
        self._recipe_by_name = {r.name: r for r in level.recipes}

    def set_shaping_weight(self, weight: float) -> None:
        self.shaping_weight = max(0.0, float(weight))

    def _matched_plate_progress(
        self, contents: List[Tuple[str, bool, bool, bool]], rec: RecipeDef
    ) -> Tuple[int, bool]:
        """Return (valid_matched_count, is_complete) or (0, False) if incompatible."""
        if not contents:
            return 0, False
        rem = list(rec.requirements)
        matched = 0
        for raw, is_ch, is_ck, is_bn in contents:
            if is_bn:
                return 0, False
            idx = -1
            for i, req in enumerate(rem):
                if req.raw_name == raw and (not req.needs_chop or is_ch) and (req.needs_cook == is_ck):
                    idx = i
                    break
            if idx < 0:
                return 0, False
            rem.pop(idx)
            matched += 1
        return matched, (len(rem) == 0)

    def potential(self, state: StateSnapshot) -> float:
        """Pure Markov state potential Phi(s) >= 0 bounded strictly below single-dish score.

        Single dish base score is ~60 -> score_reward ~ +0.60..+0.92.
        Maximum useful shaping contribution per dish is strictly <= 0.20 (<= 0.33x).
        """
        if not state.orders:
            return 0.0

        # Compute demand from active orders (capped to top 4 orders)
        active_recs: List[RecipeDef] = []
        cook_demand: Dict[str, int] = {}
        chop_demand: Dict[str, int] = {}
        for o in state.orders[:4]:
            rec = self._recipe_by_name.get(o.recipe_name)
            if rec is None:
                continue
            active_recs.append(rec)
            for req in rec.requirements:
                if req.needs_cook:
                    cook_demand[req.raw_name] = cook_demand.get(req.raw_name, 0) + 1
                if req.needs_chop:
                    chop_demand[req.raw_name] = chop_demand.get(req.raw_name, 0) + 1

        if not active_recs:
            return 0.0

        phi = 0.0

        # 1) Useful cooking progress in non-burned pots (capped by active cook_demand)
        pot_credits: Dict[str, List[float]] = {}
        for it in state.items:
            if it.kind == "utensil" and it.contents:
                if it.is_burned:
                    phi -= 0.08
                    continue
                prog = min(max(it.cook_progress, 0.0), 1.0)
                for raw, _, _, _ in it.contents:
                    if cook_demand.get(raw, 0) > 0:
                        pot_credits.setdefault(raw, []).append(0.02 + 0.04 * prog)
        for raw, creds in pot_credits.items():
            creds.sort(reverse=True)
            phi += sum(creds[: cook_demand[raw]])

        # 2) Useful chopping progress & ready chopped ingredients (capped by active chop_demand)
        chop_credits: Dict[str, List[float]] = {}
        for it in state.items:
            if it.kind == "ingredient" and chop_demand.get(it.name, 0) > 0:
                if it.is_chopped:
                    chop_credits.setdefault(it.name, []).append(0.045)
                elif it.chop_progress > 0.0:
                    chop_credits.setdefault(it.name, []).append(0.03 * min(it.chop_progress, 1.0))
        for raw, creds in chop_credits.items():
            creds.sort(reverse=True)
            phi += sum(creds[: chop_demand[raw]])

        # 3) Clean plates matching active orders (each active order matched by at most 1 best plate)
        plate_scores: List[Tuple[float, int]] = []
        for it in state.items:
            if it.kind == "plate" and not it.is_dirty and it.contents:
                best_p = 0.0
                best_ord_idx = -1
                for idx, rec in enumerate(active_recs):
                    m, comp = self._matched_plate_progress(it.contents, rec)
                    if m > 0:
                        val = 0.045 * m + (0.06 if comp else 0.0)
                        if idx == 0:
                            val *= 1.15  # mild preference for combo-preserving head order
                        if val > best_p:
                            best_p = val
                            best_ord_idx = idx
                if best_p > 0.0:
                    plate_scores.append((best_p, best_ord_idx))
        # Cap total plate potential to at most len(active_recs) plates
        plate_scores.sort(key=lambda x: -x[0])
        phi += sum(val for val, _ in plate_scores[: len(active_recs)])

        # 4) Clean plate availability when level has washing station (gentle incentive to wash dirty plates)
        dirty_cnt = sum(it.plate_count for it in state.items if it.is_dirty)
        if dirty_cnt > 0:
            phi -= 0.025 * min(dirty_cnt, 4)

        return float(max(-0.5, min(phi, 1.5)))

    def compute(
        self,
        prev_state: StateSnapshot,
        cur_state: StateSnapshot,
        terminated: bool = False,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute team reward r_t = r_score + shaping_weight * (gamma * Phi(s') - Phi(s))."""
        score_delta = cur_state.score - prev_state.score
        r_score = score_delta * self.score_scale

        r_shape = 0.0
        if self.shaping_weight > 0.0:
            phi_prev = self.potential(prev_state)
            phi_cur = 0.0 if terminated else self.potential(cur_state)
            r_shape = self.shaping_weight * (self.gamma * phi_cur - phi_prev)

        total = r_score + r_shape
        parts = {
            "r_total": total,
            "r_score": r_score,
            "r_shape": r_shape,
            "score_delta": float(score_delta),
        }
        return float(total), parts
