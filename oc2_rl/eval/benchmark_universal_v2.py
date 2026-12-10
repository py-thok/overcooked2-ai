"""Comprehensive Universal Generalization Benchmark v2 (All 9 Real Levels + All 4 Procgen v2 Tiers).

Evaluates v2 Dual-Head Zero-Expert checkpoints across:
  - All 9 exported real Overcooked! 2 campaign levels (1-1, 1-2, 1-3, 1-4, 2-1, 2-4, 3-1, 3-2, 4-1)
  - 24 completely unseen Procedural Kitchens v2 (6 starter, 6 easy, 6 medium, 6 hard)
Saves exact JSON report for analysis & visualization.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.eval.evaluator import evaluate_policy_on_level
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.procgen import generate_procedural_level


ALL_REAL_ORDER = [
    "s_sushi_1_1",
    "s_sushi_1_2",
    "s_sushi_1_3",
    "s_sushi_1_4",
    "s_rapids_2_1",
    "s_mine_2_4",
    "s_wizard_3_1",
    "s_wizard_3_2",
    "s_sushi_4_1",
]
HYBRID_SEEN = {"s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_4", "s_mine_2_4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pure-ckpt", required=True, help="Path to a100_generalize_v2_pure best_eval.pt")
    ap.add_argument("--hybrid-ckpt", required=True, help="Path to a100_generalize_v2_hybrid best_eval.pt")
    ap.add_argument("--n-ep-real", type=int, default=3)
    ap.add_argument("--out", default="runs/universal_v2_benchmark.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {"v2_pure": args.pure_ckpt, "v2_hybrid": args.hybrid_ckpt}

    agents: Dict[str, HybridMAPPOAgent] = {}
    ckpt_meta: Dict[str, Dict] = {}
    for name, path in ckpts.items():
        ck = torch.load(path, map_location=device, weights_only=False)
        agent = HybridMAPPOAgent().to(device)
        agent.load_state_dict(ck["model"])
        agent.eval()
        agents[name] = agent
        ckpt_meta[name] = {
            "path": path,
            "update_count": ck.get("update_count"),
            "global_step": ck.get("global_step"),
            "extra": ck.get("extra"),
        }
        print(f"[Load] {name}: upd={ck.get('update_count')} step={ck.get('global_step')}", flush=True)

    results = {"meta": ckpt_meta, "real_levels": {}, "procgen": {}}

    print("\n=== REAL CAMPAIGN LEVELS (9 total; ALL unseen for v2_pure!) ===", flush=True)
    for scene in ALL_REAL_ORDER:
        lvl_dir = os.path.join("data", "levels", scene)
        lvl = load_level_spec(lvl_dir)
        row = {
            "hybrid_seen": scene in HYBRID_SEEN,
            "shape": f"{lvl.height}x{lvl.width}",
            "recipes": [r.name for r in lvl.recipes],
        }
        for name, ag in agents.items():
            row[name] = evaluate_policy_on_level(ag, lvl, device, n_episodes=args.n_ep_real, deterministic=True, seed_base=9000)
        results["real_levels"][scene] = row
        tag = "H-SEEN  " if row["hybrid_seen"] else "UNSEEN  "
        print(
            f"  [{tag}] {scene:13s} ({row['shape']:5s}, {len(row['recipes'])} rec) | "
            f"Pure={row['v2_pure']['mean_score']:6.1f} (max {row['v2_pure']['max_score']:5.0f}) | "
            f"Hybrid={row['v2_hybrid']['mean_score']:6.1f} (max {row['v2_hybrid']['max_score']:5.0f})",
            flush=True,
        )

    print("\n=== UNSEEN PROCEDURAL KITCHENS v2 (6 seeds x 4 tiers = 24 maps) ===", flush=True)
    for diff, seed_offset in [("starter", 880000), ("easy", 880100), ("medium", 880200), ("hard", 880300)]:
        pg_scores = {k: [] for k in agents.keys()}
        for i in range(6):
            lvl = generate_procedural_level(seed=seed_offset + i, difficulty=diff, time_limit=180.0)
            for name, ag in agents.items():
                pg_scores[name].append(
                    evaluate_policy_on_level(ag, lvl, device, n_episodes=1, deterministic=True, seed_base=7000 + i)["mean_score"]
                )
        results["procgen"][diff] = {
            k: {"mean_score": float(np.mean(v)), "max_score": float(np.max(v)), "scores": v}
            for k, v in pg_scores.items()
        }
        print(
            f"  [PROCGEN-{diff:7s}] "
            f"Pure={results['procgen'][diff]['v2_pure']['mean_score']:6.1f} | "
            f"Hybrid={results['procgen'][diff]['v2_hybrid']['mean_score']:6.1f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved v2 universal benchmark -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
