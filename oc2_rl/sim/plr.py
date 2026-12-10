"""Prioritized Level Replay (PLR) Automatic Curriculum Scheduler (Ch 8.6 & Ch 26.1.4).

Eliminates manual per-level ratios & hand-tuned stage schedules:
  - Maintains a buffer of procedural kitchen seeds across the full difficulty spectrum
    ("starter", "easy", "medium", "hard").
  - Scores each played level seed by its observed positive value-loss / TD-error magnitude
    (Learning Potential, Jiang et al. 2021 PLR) blended with staleness.
  - Automatically progresses from simple 1-step kitchens (fast zero-expert first deliveries)
    into multi-step, dual-cookware, multi-item oven, split-island throw, conveyor, and
    fire-hazard kitchens as soon as simpler tiers saturate!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


TIERS = ("starter", "easy", "medium", "hard")


@dataclass
class LevelRecord:
    seed: int
    tier: str
    score: float = 1.0        # Learning potential (mean positive |adv_ext| / TD error)
    last_score_ep: float = 0.0
    last_played_step: int = 0
    plays: int = 0


class PLRScheduler:
    """Rank-prioritized Level Replay + Progressive Frontier Generator."""

    def __init__(
        self,
        max_seeds: int = 2048,
        replay_prob: float = 0.55,
        staleness_coef: float = 0.25,
        temp: float = 0.5,
        seed: int = 42,
        init_tier_emas: Optional[Dict[str, float]] = None,
    ):
        self.max_seeds = int(max_seeds)
        self.replay_prob = float(replay_prob)
        self.staleness_coef = float(staleness_coef)
        self.temp = float(temp)
        self.rng = np.random.default_rng(seed)
        self._next_seed_id = 100000 + seed * 1000
        self._step = 0
        self._records: Dict[Tuple[int, str], LevelRecord] = {}
        self._tier_ema_score: Dict[str, float] = {t: 0.0 for t in TIERS}
        if init_tier_emas:
            for t, v in init_tier_emas.items():
                if t in self._tier_ema_score:
                    self._tier_ema_score[t] = float(v)

        # Seed initial frontier proportional to current tier frontier!
        if init_tier_emas and max(self._tier_ema_score.values()) > 50.0:
            for _ in range(128):
                self._register_new(self._choose_new_tier())
        else:
            init_counts = {"starter": 32, "easy": 32, "medium": 32, "hard": 16}
            for tier, cnt in init_counts.items():
                for _ in range(cnt):
                    self._register_new(tier)

    def _register_new(self, tier: str) -> Tuple[int, str]:
        sid = self._next_seed_id
        self._next_seed_id += 1
        key = (sid, tier)
        # Evict lowest-priority oldest record if buffer full
        if len(self._records) >= self.max_seeds:
            worst_k = min(self._records.keys(), key=lambda k: (self._records[k].score, -self._records[k].plays))
            del self._records[worst_k]
        self._records[key] = LevelRecord(seed=sid, tier=tier, score=1.0, last_played_step=self._step, plays=0)
        return key

    def _choose_new_tier(self) -> str:
        """Self-paced tier probabilities driven purely by EMA game score on lower tiers."""
        s0 = self._tier_ema_score["starter"]
        s1 = self._tier_ema_score["easy"]
        s2 = self._tier_ema_score["medium"]
        # Smooth automatic progression without hard manual step thresholds!
        w_starter = max(0.05, 0.55 * float(np.exp(-s0 / 180.0)))
        w_easy = max(0.12, 0.30 * float(np.exp(-s1 / 320.0)) + 0.15 * min(1.0, s0 / 120.0))
        w_med = 0.12 + 0.38 * min(1.0, max(s0, s1) / 200.0)
        w_hard = 0.06 + 0.42 * min(1.0, max(s1, s2) / 300.0)
        probs = np.array([w_starter, w_easy, w_med, w_hard], dtype=np.float64)
        probs /= probs.sum()
        return str(self.rng.choice(TIERS, p=probs))

    def sample(self) -> Tuple[int, str]:
        """Sample next (seed, difficulty_tier) for a worker environment reset."""
        self._step += 1
        if len(self._records) < 16 or self.rng.random() >= self.replay_prob:
            tier = self._choose_new_tier()
            return self._register_new(tier)

        keys = list(self._records.keys())
        recs = [self._records[k] for k in keys]
        # Rank-based score priority (robust to reward scale across tiers)
        scores = np.array([r.score for r in recs], dtype=np.float64)
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(recs) + 1)
        p_score = np.power(1.0 / ranks, 1.0 / max(self.temp, 1e-3))
        p_score /= p_score.sum()

        # Staleness distribution (prevents forgetting older mastered mechanisms!)
        stale = np.array([max(1, self._step - r.last_played_step) for r in recs], dtype=np.float64)
        p_stale = stale / stale.sum()

        probs = (1.0 - self.staleness_coef) * p_score + self.staleness_coef * p_stale
        probs /= probs.sum()
        chosen_idx = int(self.rng.choice(len(keys), p=probs))
        key = keys[chosen_idx]
        rec = self._records[key]
        rec.last_played_step = self._step
        rec.plays += 1
        return key

    def update(
        self,
        seed: int,
        tier: str,
        learning_potential: Optional[float] = None,
        ep_score: Optional[float] = None,
    ) -> None:
        """Update level's PLR priority from observed TD-error/learning potential & optional completed ep score."""
        key = (int(seed), str(tier))
        if ep_score is not None and tier in self._tier_ema_score:
            self._tier_ema_score[tier] = 0.96 * self._tier_ema_score[tier] + 0.04 * float(max(0.0, ep_score))
        rec = self._records.get(key)
        if rec is None:
            return
        if learning_potential is not None:
            lp = max(0.05, float(learning_potential))
            rec.score = 0.7 * rec.score + 0.3 * lp
        if ep_score is not None:
            rec.last_score_ep = float(ep_score)

    def stats(self) -> Dict[str, float]:
        out = {f"plr_ema_{t}": round(v, 1) for t, v in self._tier_ema_score.items()}
        out["plr_pool"] = float(len(self._records))
        return out

    def state_dict(self) -> Dict[str, object]:
        return {
            "tier_ema_score": dict(self._tier_ema_score),
            "step": int(self._step),
            "next_seed_id": int(self._next_seed_id),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if not state:
            return
        emas = state.get("tier_ema_score")
        if isinstance(emas, dict):
            for t, v in emas.items():
                if t in self._tier_ema_score:
                    self._tier_ema_score[t] = float(v)
        self._step = int(state.get("step", self._step))
        self._next_seed_id = max(self._next_seed_id, int(state.get("next_seed_id", self._next_seed_id)))
