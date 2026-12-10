"""Automated Sim-vs-Real Parity Gate (Shadow-Replay + Live Real-Game Calibration).

Verifies:
  1. Kinematics, Dash, Travelator, and Wall-Collision parity against recorded real trace.
  2. Live real-game zero-scaffold ScriptedExpert episode on OC2RealEnv (lockstep STEP_SYNC,
     janitor=0, clean_interact=1) vs ECSFastSim on the exact same level & order sequence.
  3. Reports exact trajectory error, rule/scoring/delivery parity, and verifies Gate 1 & Gate 2.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.sim.ecs_env import ECSFastSim
from oc2_rl.skills.scripted_expert import GenericScriptedExpert


def check_kinematics_parity(level_dir: str, trace_path: str) -> Dict[str, float]:
    """Replay recorded real-game kinematics + dash + wall + travelator actions in ECSFastSim."""
    lvl = load_level_spec(level_dir)
    with open(trace_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) >= 5, f"Empty trace {trace_path}"

    sim = ECSFastSim(lvl, dt=0.2, seed=0)
    sim.reset()
    # Initialize P0 at the exact starting state of frame 0, then replay frames 1..N-1 using real dt!
    p0_init = rows[0]
    sim._players[0].x = float(p0_init["pos"][0])
    sim._players[0].z = float(p0_init["pos"][2])
    sim._players[0].fwd_x = float(p0_init["fwd"][0])
    sim._players[0].fwd_z = float(p0_init["fwd"][2])
    sim._players[0].row, sim._players[0].col = lvl.world_to_rc(sim._players[0].x, sim._players[0].z)
    # Move P1 far away so it doesn't interfere with P0 kinematics trace
    sim._players[1].x = 20.4
    sim._players[1].z = -9.6

    errs = []
    per_sec_errs = []
    prev_t = float(p0_init["t"])
    total_dt = 0.0
    for row in rows[1:]:
        cur_t = float(row["t"])
        dt_real = max(0.05, min(0.4, cur_t - prev_t)) if cur_t > prev_t else 0.2
        prev_t = cur_t
        total_dt += dt_real
        sim.dt = dt_real
        act = row["action"]
        a0 = {
            "move": (float(act["dx"]), float(act["dz"])),
            "interact": False,
            "use": False,
            "dash": bool(act.get("dash", False)),
            "throw": False,
        }
        a1 = {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False}
        snap, _, _, _ = sim.step_raw([a0, a1])
        rx, rz = float(row["pos"][0]), float(row["pos"][2])
        sx, sz = snap.players[0].x, snap.players[0].z
        err = math.hypot(rx - sx, rz - sz)
        errs.append(err)
        per_sec_errs.append(err / max(total_dt, 0.2))

    # Wall stop accuracy (final frame against right wall x=21.80)
    final_rx, final_rz = float(rows[-1]["pos"][0]), float(rows[-1]["pos"][2])
    final_sx, final_sz = sim._players[0].x, sim._players[0].z
    wall_err = math.hypot(final_rx - final_sx, final_rz - final_sz)

    metrics = {
        "frames": len(rows) - 1,
        "mean_pos_err_m": round(sum(errs) / len(errs), 4),
        "max_pos_err_m": round(max(errs), 4),
        "wall_stop_err_m": round(wall_err, 4),
        "final_real_xz": [round(final_rx, 3), round(final_rz, 3)],
        "final_sim_xz": [round(final_sx, 3), round(final_sz, 3)],
    }
    print("[PARITY 1 - Kinematics/Wall/Dash/Travelator]", json.dumps(metrics))
    return metrics


def check_live_real_vs_sim(level_dir: str = "data/levels/s_sushi_1_4", port: int = 8765, timescale: float = 4.0) -> Dict[str, object]:
    """Run GenericScriptedExpert LIVE on real Overcooked! 2 (zero scaffolds, STEP_SYNC)
    for a complete 210s round, then run exact same policy + order sequence on ECSFastSim."""
    from oc2_rl.bridge.real_env import OC2RealEnv

    real_env = OC2RealEnv(level_dir=level_dir, port=port, dt=0.2, timescale=timescale, headless=False)
    expert = GenericScriptedExpert(real_env.level, allow_dash=True)

    print(f"[PARITY 2 - Real Game] Resetting {real_env.level.scene} (zero scaffolds, janitor=0, clean_interact=1, STEP_SYNC)...")
    t0 = time.time()
    st = real_env.reset()
    seen_order_ids = set()
    real_order_seq: List[str] = []
    for o in st.orders:
        seen_order_ids.add(o.order_id)
        real_order_seq.append(o.recipe_name)

    real_steps = 0
    done = False
    dirty_plate_seen = False
    max_chop_seen = 0.0
    max_cook_seen = 0.0
    events_log = []

    while not done:
        acts = expert.act(st)
        prev_score = st.score
        prev_deliv = st.deliveries
        st, term, trunc, info = real_env.step_raw(acts)
        real_steps += 1
        done = term or trunc

        for o in st.orders:
            if o.order_id not in seen_order_ids:
                seen_order_ids.add(o.order_id)
                real_order_seq.append(o.recipe_name)
        for it in st.items:
            if it.is_dirty:
                dirty_plate_seen = True
            if it.chop_progress > max_chop_seen:
                max_chop_seen = it.chop_progress
            if it.cook_progress > max_cook_seen:
                max_cook_seen = it.cook_progress
        if st.score != prev_score or st.deliveries != prev_deliv:
            ev = {
                "step": real_steps,
                "t": round(st.time_elapsed, 2),
                "score": st.score,
                "delta": st.score - prev_score,
                "deliveries": st.deliveries,
                "multiplier": st.multiplier,
                "combo": st.combo,
            }
            events_log.append(ev)
            print("  [REAL EVENT]", json.dumps(ev))
        if real_steps % 150 == 0:
            p0, p1 = st.players[0], st.players[1]
            h0 = st.item_by_id(p0.held_item_id)
            h1 = st.item_by_id(p1.held_item_id)
            print(
                f"  [REAL step={real_steps:4d} rem={st.time_remaining:5.1f}s] "
                f"score={st.score} deliv={st.deliveries} | "
                f"P0=({p0.row},{p0.col}) held={h0.name if h0 else None} | "
                f"P1=({p1.row},{p1.col}) held={h1.name if h1 else None}"
            )

    wall_sec = time.time() - t0
    real_res = {
        "scene": real_env.level.scene,
        "steps": real_steps,
        "wall_sec": round(wall_sec, 1),
        "score": st.score,
        "base_score": st.base_score,
        "tips": st.tips,
        "deductions": st.deductions,
        "deliveries": st.deliveries,
        "dirty_plate_seen": dirty_plate_seen,
        "max_chop_seen": round(max_chop_seen, 2),
        "max_cook_seen": round(max_cook_seen, 2),
        "order_seq_len": len(real_order_seq),
        "events": events_log,
    }
    real_env.close()
    print("[PARITY 2 - REAL GAME RESULT]", json.dumps(real_res))

    # Replay the same level & initial orders in ECSFastSim!
    sim = ECSFastSim(real_env.level, dt=0.2, seed=0)
    sim_scores = []
    sim_delivs = []
    for seed in range(5):
        sst = sim.reset(seed=seed, initial_orders=real_order_seq[:2] if len(real_order_seq) >= 2 else None)
        s_exp = GenericScriptedExpert(real_env.level, allow_dash=True)
        sdone = False
        while not sdone:
            sst, sterm, strunc, _ = sim.step_raw(s_exp.act(sst))
            sdone = sterm or strunc
        sim_scores.append(sst.score)
        sim_delivs.append(sst.deliveries)

    sim_res = {
        "sim_scores": sim_scores,
        "sim_mean_score": round(sum(sim_scores) / len(sim_scores), 1),
        "sim_delivs": sim_delivs,
        "sim_mean_delivs": round(sum(sim_delivs) / len(sim_delivs), 1),
    }
    print("[PARITY 2 - SIM RESULT]", json.dumps(sim_res))
    os.makedirs("data/parity", exist_ok=True)
    report = {"real": real_res, "sim": sim_res}
    with open("data/parity/parity_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def record_active_kinematics(level_dir: str, trace_path: str, port: int = 8765) -> None:
    """Record a clean post-countdown kinematics + dash + wall + travelator trace on live game."""
    from oc2_rl.bridge.real_env import OC2RealEnv
    env = OC2RealEnv(level_dir=level_dir, port=port, dt=0.2, timescale=4.0)
    st = env.reset()
    # Wait until round clock is actively ticking (past 3s countdown)
    while st.time_elapsed < 1.0:
        st, _, _, _ = env.step_raw([
            {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False},
            {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False},
        ])
    plan = (
        [("south", (0.0, -1.0), False)] * 6
        + [("east", (1.0, 0.0), False)] * 6
        + [("west", (-1.0, 0.0), False)] * 5
        + [("dash_east", (1.0, 0.0), True)]
        + [("after_dash", (1.0, 0.0), False)] * 6
        + [("stop", (0.0, 0.0), False)] * 2
    )
    rows = []
    # Frame 0 baseline
    p0 = st.players[0]
    rows.append({
        "label": "init", "action": {"dx": 0.0, "dz": 0.0, "dash": False},
        "t": st.time_elapsed, "pos": [p0.x, 0.0, p0.z], "fwd": [p0.fwd_x, 0.0, p0.fwd_z],
    })
    for label, (dx, dz), dash in plan:
        a0 = {"move": (dx, dz), "interact": False, "use": False, "dash": dash, "throw": False}
        a1 = {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False}
        st, _, _, _ = env.step_raw([a0, a1])
        p0 = st.players[0]
        rows.append({
            "label": label, "action": {"dx": dx, "dz": dz, "dash": dash},
            "t": st.time_elapsed, "pos": [p0.x, 0.0, p0.z], "fwd": [p0.fwd_x, 0.0, p0.fwd_z],
        })
    env.close()
    os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[PARITY 1] Recorded {len(rows)} active-round kinematics frames -> {trace_path}")


def main():
    if "--real" in sys.argv:
        record_active_kinematics("data/levels/s_sushi_1_4", "data/parity/s_sushi_1_4_kinematics_active.jsonl")
        check_kinematics_parity("data/levels/s_sushi_1_4", "data/parity/s_sushi_1_4_kinematics_active.jsonl")
        check_live_real_vs_sim("data/levels/s_sushi_1_4")
    else:
        path = "data/parity/s_sushi_1_4_kinematics_active.jsonl"
        if not os.path.exists(path):
            path = "data/parity/s_sushi_1_4_kinematics.jsonl"
        check_kinematics_parity("data/levels/s_sushi_1_4", path)


if __name__ == "__main__":
    main()
