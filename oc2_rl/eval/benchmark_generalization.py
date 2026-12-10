"""Comprehensive Cross-Level & Zero-Shot Generalization Benchmark.

Evaluates trained checkpoints + GenericScriptedExpert across:
  - All 9 exported real Overcooked! 2 campaign levels (4 seen + 5 completely unseen!)
  - 18 completely unseen Procedural Kitchens (6 easy, 6 medium, 6 hard)
Saves exact metrics JSON for analysis & visualization.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.eval.evaluator import evaluate_policy_on_level
from oc2_rl.models.hybrid_transformer import HybridMAPPOAgent
from oc2_rl.sim.macro_env import OC2MacroEnv
from oc2_rl.sim.procgen import generate_procedural_level
from oc2_rl.skills.scripted_expert import GenericScriptedExpert


SEEN_REAL = {"s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_4", "s_mine_2_4"}
ALL_REAL_ORDER = [
    "s_sushi_1_1",
    "s_sushi_1_2",
    "s_sushi_1_4",
    "s_mine_2_4",
    "s_sushi_1_3",
    "s_rapids_2_1",
    "s_wizard_3_1",
    "s_wizard_3_2",
    "s_sushi_4_1",
]


def eval_expert_on_level(level, n_episodes: int = 3, macro_ticks: int = 5, seed_base: int = 9000) -> Dict[str, float]:
    env = OC2MacroEnv(levels=[level], macro_ticks=macro_ticks, shaping_weight=0.0, seed=seed_base)
    expert = GenericScriptedExpert(level)
    scores, delivs = [], []
    for ep in range(n_episodes):
        env.reset(seed=seed_base + ep * 31)
        expert.reset(level)
        done = False
        while not done:
            acts = env.expert_pointer_actions(expert)
            _, _, term, trunc, info = env.step(acts)
            done = term or trunc
        scores.append(float(info["score"]))
        delivs.append(float(info["deliveries"]))
    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "mean_delivs": float(np.mean(delivs)),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-ckpt", default="checkpoints/a100/20261208_150443_a100_generalize_v1_best_eval.pt")
    ap.add_argument("--spec-ckpt", default="checkpoints/a100/20261208_150443_a100_sushi_1_4_push_best_eval.pt")
    ap.add_argument("--out", default="runs/generalization_benchmark.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
        "generalize_v1": args.gen_ckpt,
        "specialist_1_4": args.spec_ckpt,
    }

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
        print(f"[Load] {name}: upd={ck.get('update_count')} step={ck.get('global_step')} extra={ck.get('extra')}", flush=True)

    results = {"meta": ckpt_meta, "real_levels": {}, "procgen": {}}

    print("\n=== REAL CAMPAIGN LEVELS (9 total: 4 seen, 5 UNSEEN ZERO-SHOT) ===", flush=True)
    for scene in ALL_REAL_ORDER:
        lvl_dir = os.path.join("data", "levels", scene)
        lvl = load_level_spec(lvl_dir)
        is_seen = scene in SEEN_REAL
        n_ep = 5 if scene == "s_sushi_1_4" else 3
        rec_names = [r.name for r in lvl.recipes]
        row = {
            "seen": is_seen,
            "shape": f"{lvl.height}x{lvl.width}",
            "recipes": rec_names,
            "has_washing": any(s.station_type == "washing" for s in lvl.stations),
            "has_travelator": bool((lvl.travelator_vel != 0).any()),
        }
        row["expert"] = eval_expert_on_level(lvl, n_episodes=n_ep, seed_base=9000)
        for name, ag in agents.items():
            row[name] = evaluate_policy_on_level(ag, lvl, device, n_episodes=n_ep, deterministic=True, seed_base=9000)
        results["real_levels"][scene] = row
        tag = "SEEN  " if is_seen else "UNSEEN"
        print(
            f"  [{tag}] {scene:13s} ({row['shape']:5s}, {len(rec_names)} rec) | "
            f"GenV1={row['generalize_v1']['mean_score']:6.1f} (max {row['generalize_v1']['max_score']:5.0f}) | "
            f"Spec={row['specialist_1_4']['mean_score']:6.1f} | "
            f"Expert={row['expert']['mean_score']:6.1f}",
            flush=True,
        )

    print("\n=== UNSEEN PROCEDURAL KITCHENS (6 seeds x 3 difficulties = 18 maps) ===", flush=True)
    for diff, seed_offset in [("easy", 880100), ("medium", 880200), ("hard", 880300)]:
        pg_scores = {k: [] for k in ["generalize_v1", "specialist_1_4", "expert"]}
        for i in range(6):
            lvl = generate_procedural_level(seed=seed_offset + i, difficulty=diff, time_limit=180.0)
            pg_scores["expert"].append(eval_expert_on_level(lvl, n_episodes=1, seed_base=7000 + i)["mean_score"])
            for name, ag in agents.items():
                pg_scores[name].append(
                    evaluate_policy_on_level(ag, lvl, device, n_episodes=1, deterministic=True, seed_base=7000 + i)["mean_score"]
                )
        results["procgen"][diff] = {
            k: {"mean_score": float(np.mean(v)), "max_score": float(np.max(v)), "scores": v}
            for k, v in pg_scores.items()
        }
        print(
            f"  [PROCGEN-{diff:6s}] "
            f"GenV1={results['procgen'][diff]['generalize_v1']['mean_score']:6.1f} | "
            f"Spec={results['procgen'][diff]['specialist_1_4']['mean_score']:6.1f} | "
            f"Expert={results['procgen'][diff]['expert']['mean_score']:6.1f}",
            flush=True,
        )

    out_path = args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
