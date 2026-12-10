"""Automatic Learning-Potential Prioritized Level Replay (PLR) Across All 43 Real Campaign Scenes (v4.1).

Purely task-agnostic (ZERO human cooking heuristics):
  - Starts sampling from Tier 0 (simplest real kitchens) and auto-unlocks Tiers 1 -> 2 -> 3
  - Decoupled Priority + Bounded Staleness (`rho_stale = 0.12`, fixing v4.0's `0.35*sqrt(stale)` uniform collapse!):
      * Unsolved / low-EMA frontier scenes receive ~75-85% of training compute
      * Mastered high-EMA scenes exponentially decay to ~8-12% anti-forgetting review
  - Tracks per-scene Learning Potential (observed Critic TD-error magnitude EMA) + EMA real game score
  - Exposes `curiosity_coef(scene, start, end)` for per-scene frontier exploration gating!
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple


REAL_CAMPAIGN_TIERS: List[List[str]] = [
    # Tier 0: World 1 (Sashimi, Salad/Simple Pot transitions 1-2/1-3, Full Sushi 1-4, Earthquake, Balloon)
    ["s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_3", "s_sushi_1_4", "s_dynamic_Stage_01", "s_balloon_1_5"],
    # Tier 1: World 2 (Fryer, Burrito, Pasta, Rafts, Mines)
    ["s_rapids_2_1", "s_balloon_2_3", "s_balloon_2_2", "s_mine_2_4", "s_mine_2_5", "s_mine_2_6", "s_mine_5_3", "s_rapids_3_5"],
    # Tier 2: World 3 & 4 (Pizza Ovens, Portals, Conveyors, Auto-Spawners, Dynamic Earthquakes)
    ["s_wizard_3_1", "s_wizard_3_2", "s_wizard_3_3", "s_wizard_5_5", "s_dynamic_stage_02",
     "s_sushi_4_1", "s_rapids_4_2A", "s_mine_4_3", "s_sushi_4_5", "s_mine_4_6"],
    # Tier 3: World 5 & 6 + Moving Platforms + All 8 Kevin Levels (Mixers, Cakes, Pancakes, DimSum, Multi-Grid)
    ["MovingPlatform2", "MovingPlatform3", "MovingPlatform4", "MovingPlatform5",
     "s_balloon_5_2", "s_wizard_school_3_4", "s_dynamic_stage_03", "s_balloon_6_4",
     "s_space_6_2", "s_sushi_5_1", "s_space_6_5_GTG",
     "s_city_h1", "s_city_h2", "s_city_h3", "s_city_h4",
     "s_city_h5", "s_city_h6", "s_city_h7", "s_city_h8"],
]


class RealCampaignPLR:
    """Automatic difficulty unlocking + Learning-Potential / Frontier-weighted PLR with bounded staleness."""

    def __init__(
        self,
        tiers: Optional[List[List[str]]] = None,
        unlock_threshold: float = 40.0,
        ema_alpha: float = 0.15,
        staleness_coef: float = 0.12,
        mastered_ema: float = 120.0,
        seed: int = 42,
        start_unlocked_tiers: int = 1,
    ):
        self.tiers = tiers or REAL_CAMPAIGN_TIERS
        self.unlock_threshold = float(unlock_threshold)
        self.ema_alpha = float(ema_alpha)
        self.staleness_coef = float(staleness_coef)
        self.mastered_ema = float(mastered_ema)
        self.rng = random.Random(seed)
        self.unlocked_tiers = max(1, min(int(start_unlocked_tiers), len(self.tiers)))
        self.all_scenes: List[str] = [s for t in self.tiers for s in t]
        self.ema_score: Dict[str, float] = {s: 0.0 for s in self.all_scenes}
        self.lp_ema: Dict[str, float] = {s: 1.0 for s in self.all_scenes}
        self.visits: Dict[str, int] = {s: 0 for s in self.all_scenes}
        self.last_visit: Dict[str, int] = {s: 0 for s in self.all_scenes}
        self.total_episodes = 0

    def unlocked_scenes(self) -> List[str]:
        out: List[str] = []
        for ti in range(self.unlocked_tiers):
            out.extend(self.tiers[ti])
        return out

    def tier_mean_ema(self, tier_idx: int) -> float:
        scs = self.tiers[tier_idx]
        return sum(self.ema_score[s] for s in scs) / max(len(scs), 1)

    def curiosity_coef(self, scene: str, coef_start: float, coef_end: float) -> float:
        """Per-scene EMA-gated curiosity weight (keeps unsolved frontier scenes at full exploration!)."""
        if scene not in self.ema_score or self.visits.get(scene, 0) == 0:
            return float(coef_start)
        ema = self.ema_score[scene]
        if ema <= 0.0:
            return float(coef_start)
        frac = min(max(ema / 150.0, 0.0), 1.0)
        return float(coef_start + (coef_end - coef_start) * frac)

    def record_learning_potential(self, scene: str, lp: float) -> None:
        if scene in self.lp_ema and math.isfinite(lp):
            val = max(0.05, min(float(lp), 10.0))
            self.lp_ema[scene] = 0.80 * self.lp_ema[scene] + 0.20 * val

    def record_episode(self, scene: str, score: float) -> None:
        if scene not in self.ema_score:
            return
        self.total_episodes += 1
        self.visits[scene] += 1
        self.last_visit[scene] = self.total_episodes
        if self.visits[scene] == 1:
            self.ema_score[scene] = float(score)
        else:
            self.ema_score[scene] = (1.0 - self.ema_alpha) * self.ema_score[scene] + self.ema_alpha * float(score)

        # Unlock next tier only when current frontier tier mean EMA >= threshold AND no scene is completely dead
        while self.unlocked_tiers < len(self.tiers):
            frontier = self.unlocked_tiers - 1
            scs = self.tiers[frontier]
            all_visited = all(self.visits[s] >= 10 for s in scs)
            if all_visited and self.tier_mean_ema(frontier) >= self.unlock_threshold:
                self.unlocked_tiers += 1
            else:
                break

    def _pool_probs(self, pool: List[str]) -> Dict[str, float]:
        if not pool:
            return {}
        u_raw: Dict[str, float] = {}
        st_raw: Dict[str, float] = {}
        for s in pool:
            ema = self.ema_score[s]
            vis = self.visits[s]
            if vis == 0:
                u = 2.5
            elif ema < self.mastered_ema:
                # Unsolved / developing frontier scene: strong priority boosted by negative EMA & learning potential!
                deficit = min(max(-ema / 150.0, 0.0), 1.0)
                lp_term = min(self.lp_ema.get(s, 1.0), 3.0) * 0.35
                u = 1.0 + deficit + lp_term
            else:
                # Mastered high-score scene: exponentially decay toward anti-forgetting floor!
                u = max(0.08, math.exp(-(ema - 60.0) / 150.0))
            u_raw[s] = u
            st_raw[s] = float(max(1, self.total_episodes - self.last_visit[s] + 1))

        sum_u = sum(u_raw.values()) or 1.0
        sum_st = sum(st_raw.values()) or 1.0
        rho = self.staleness_coef
        out = {s: (1.0 - rho) * (u_raw[s] / sum_u) + rho * (st_raw[s] / sum_st) for s in pool}
        tot = sum(out.values()) or 1.0
        return {s: p / tot for s, p in out.items()}

    def sampling_distribution(self) -> Tuple[List[str], List[float]]:
        """Return exact normalized (scenes, probs) distribution for async actor shards."""
        unlocked = self.unlocked_scenes()
        if not unlocked:
            return [], []
        if self.unlocked_tiers > 1:
            fw = self._pool_probs(self.tiers[self.unlocked_tiers - 1])
            aw = self._pool_probs(unlocked)
            probs = [0.75 * fw.get(s, 0.0) + 0.25 * aw.get(s, 0.0) for s in unlocked]
        else:
            aw = self._pool_probs(unlocked)
            probs = [aw[s] for s in unlocked]
        tot_p = sum(probs) or 1.0
        return unlocked, [p / tot_p for p in probs]

    def sample(self) -> str:
        scenes, probs = self.sampling_distribution()
        return self.rng.choices(scenes, weights=probs, k=1)[0]

    def summary(self) -> Dict[str, float]:
        return {
            "unlocked_tiers": float(self.unlocked_tiers),
            **{f"tier{i}_ema": round(self.tier_mean_ema(i), 1) for i in range(len(self.tiers))},
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "unlocked_tiers": self.unlocked_tiers,
            "ema_score": dict(self.ema_score),
            "lp_ema": dict(self.lp_ema),
            "visits": dict(self.visits),
            "last_visit": dict(self.last_visit),
            "total_episodes": self.total_episodes,
        }

    def load_state_dict(self, st: Dict[str, object]) -> None:
        if not st:
            return
        self.unlocked_tiers = max(1, min(int(st.get("unlocked_tiers", self.unlocked_tiers)), len(self.tiers)))
        self.total_episodes = int(st.get("total_episodes", self.total_episodes))
        for k, v in (st.get("ema_score") or {}).items():
            if k in self.ema_score:
                self.ema_score[k] = float(v)
        for k, v in (st.get("lp_ema") or {}).items():
            if k in self.lp_ema:
                self.lp_ema[k] = float(v)
        for k, v in (st.get("visits") or {}).items():
            if k in self.visits:
                self.visits[k] = int(v)
        for k, v in (st.get("last_visit") or {}).items():
            if k in self.last_visit:
                self.last_visit[k] = int(v)
