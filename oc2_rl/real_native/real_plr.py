"""Automatic Prioritized Level Replay (PLR) Curriculum Across All 44 Real Overcooked! 2 Campaign Scenes.

Purely task-agnostic (ZERO human cooking heuristics):
  - Starts sampling from Tier 0 (simplest real kitchens: Salad/Sushi World 1)
  - Automatically unlocks Tiers 1 -> 2 -> 3 (all 44 real campaign kitchens) as EMA real game score improves
  - Prioritizes scenes by staleness + learning-potential (high score variance / low EMA inside unlocked pool)
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple


REAL_CAMPAIGN_TIERS: List[List[str]] = [
    # Tier 0: World 1 (Salad, Sushi, Simple Soup/Burger)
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
    """Automatic difficulty unlocking + staleness/frontier-weighted sampling across 44 real scenes."""

    def __init__(
        self,
        tiers: Optional[List[List[str]]] = None,
        unlock_threshold: float = 40.0,
        ema_alpha: float = 0.15,
        seed: int = 42,
        start_unlocked_tiers: int = 1,
    ):
        self.tiers = tiers or REAL_CAMPAIGN_TIERS
        self.unlock_threshold = float(unlock_threshold)
        self.ema_alpha = float(ema_alpha)
        self.rng = random.Random(seed)
        self.unlocked_tiers = max(1, min(int(start_unlocked_tiers), len(self.tiers)))
        self.all_scenes: List[str] = [s for t in self.tiers for s in t]
        self.ema_score: Dict[str, float] = {s: 0.0 for s in self.all_scenes}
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

        # Auto-unlock next tier once current frontier tier achieves >= unlock_threshold mean EMA!
        while self.unlocked_tiers < len(self.tiers):
            frontier = self.unlocked_tiers - 1
            if self.tier_mean_ema(frontier) >= self.unlock_threshold:
                self.unlocked_tiers += 1
            else:
                break

    def sample(self) -> str:
        # 70% frontier tier focus, 30% review of earlier unlocked tiers (anti-forgetting)
        if self.unlocked_tiers > 1 and self.rng.random() < 0.70:
            pool = self.tiers[self.unlocked_tiers - 1]
        else:
            pool = self.unlocked_scenes()

        weights = []
        for s in pool:
            stale = math.sqrt(max(1, self.total_episodes - self.last_visit[s] + 1))
            # Favor scenes that are not yet mastered (lower EMA -> higher frontier priority)
            frontier_bonus = 1.0 / (1.0 + max(self.ema_score[s], 0.0) / 80.0)
            weights.append(0.35 * stale + 0.65 * frontier_bonus)
        return self.rng.choices(pool, weights=weights, k=1)[0]

    def sampling_distribution(self) -> Tuple[List[str], List[float]]:
        """Return exact normalized (scenes, probs) distribution for async actor shards."""
        unlocked = self.unlocked_scenes()
        if not unlocked:
            return [], []

        def _pool_weights(pool: List[str]) -> Dict[str, float]:
            raw = {}
            for s in pool:
                stale = math.sqrt(max(1, self.total_episodes - self.last_visit[s] + 1))
                frontier_bonus = 1.0 / (1.0 + max(self.ema_score[s], 0.0) / 80.0)
                raw[s] = 0.35 * stale + 0.65 * frontier_bonus
            tot = sum(raw.values()) or 1.0
            return {s: w / tot for s, w in raw.items()}

        if self.unlocked_tiers > 1:
            fw = _pool_weights(self.tiers[self.unlocked_tiers - 1])
            aw = _pool_weights(unlocked)
            probs = [0.70 * fw.get(s, 0.0) + 0.30 * aw.get(s, 0.0) for s in unlocked]
        else:
            aw = _pool_weights(unlocked)
            probs = [aw[s] for s in unlocked]
        tot_p = sum(probs) or 1.0
        return unlocked, [p / tot_p for p in probs]

    def summary(self) -> Dict[str, float]:
        return {
            "unlocked_tiers": float(self.unlocked_tiers),
            **{f"tier{i}_ema": round(self.tier_mean_ema(i), 1) for i in range(len(self.tiers))},
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "unlocked_tiers": self.unlocked_tiers,
            "ema_score": dict(self.ema_score),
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
        for k, v in (st.get("visits") or {}).items():
            if k in self.visits:
                self.visits[k] = int(v)
        for k, v in (st.get("last_visit") or {}).items():
            if k in self.last_visit:
                self.last_visit[k] = int(v)
