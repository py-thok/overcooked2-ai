"""Export full level metadata + verify Mod v2 lockstep (STEP_SYNC, PAUSE, HEADLESS)
and record deterministic real-game parity probes for Sim-vs-Real calibration."""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from oc2_rl.bridge.client import BridgeClient


def load_level_robust(cli: BridgeClient, scene: str) -> dict:
    cli.set_paused(False)
    for attempt in range(4):
        st = cli.get_state()
        if st.get("scene") == "StartScreen":
            print("[export] StartScreen detected -> ENGAGE")
            cli.engage()
            time.sleep(5.0)
        print(f"[export] LOADLEVEL {scene} (attempt {attempt + 1})")
        cli.load_level(scene)
        t0 = time.time()
        while time.time() - t0 < 60:
            time.sleep(0.5)
            try:
                st = cli.get_state(fresh=True)
            except Exception:
                continue
            if (
                st.get("scene") == scene
                and st.get("in_round")
                and st.get("round", {}).get("time_elapsed", -1) >= 0.0
                and len(st.get("players", [])) >= 2
            ):
                time.sleep(2.5)
                return cli.get_state(fresh=True)
    raise RuntimeError(f"Failed to load level {scene}")


def verify_lockstep(cli: BridgeClient) -> dict:
    """Verify STEP_SYNC advances exact game-time and PAUSE freezes clock to 0.000s."""
    cli.set_mode("drive")
    cli.set_config("janitor", 0)
    cli.set_config("clean_interact", 1)
    cli.set_timescale(4.0)
    # Zero both players
    for p in range(2):
        cli.send_action(player=p, move=(0.0, 0.0), pickup=False, use=False, dash=False)

    st0 = cli.step_sync(0.2)
    t0 = st0["round"]["time_elapsed"]
    # Wait 1 frame (~0.1s) for current Unity frame to finish, then verify 0.000s drift over 2.0s wall sleep
    time.sleep(0.15)
    t1 = cli.get_state(fresh=True)["round"]["time_elapsed"]
    time.sleep(2.0)
    st_after_pause = cli.get_state(fresh=True)
    t_after_pause = st_after_pause["round"]["time_elapsed"]
    frame_settle = abs(t1 - t0)
    pause_drift = abs(t_after_pause - t1)

    # Step 10 times of 0.2s game-time = 2.0s game-time
    dts = []
    prev_t = t_after_pause
    wall0 = time.time()
    for _ in range(10):
        st = cli.step_sync(0.2)
        cur_t = st["round"]["time_elapsed"]
        dts.append(round(cur_t - prev_t, 4))
        prev_t = cur_t
    wall_elapsed = time.time() - wall0

    res = {
        "frame_settle_sec": round(frame_settle, 5),
        "pause_drift_sec": round(pause_drift, 5),
        "step_dts": dts,
        "mean_dt": round(sum(dts) / len(dts), 4),
        "total_game_dt": round(prev_t - t_after_pause, 4),
        "wall_sec_for_10_steps": round(wall_elapsed, 3),
        "hz_wall": round(10.0 / max(wall_elapsed, 1e-6), 1),
    }
    print("[lockstep check]", json.dumps(res))
    assert pause_drift < 0.001, f"Sustained pause drift too high: {pause_drift}"
    assert frame_settle < 0.12, f"Frame settle too high: {frame_settle}"
    return res


def record_kinematics_trace(cli: BridgeClient, out_path: str) -> None:
    """Record deterministic movement + dash trace on P0 for physics parity."""
    cli.set_timescale(4.0)
    for p in range(2):
        cli.send_action(player=p, move=(0.0, 0.0), pickup=False, use=False, dash=False)
    st = cli.get_state(fresh=True)
    sign = st["players"][0].get("move_sign") or [1, 1]

    trace = []
    # 5 steps South (-z), 5 steps East (+x), 5 steps West (-x), 3 steps Dash East
    plan = (
        [("south", (0.0, -1.0), False)] * 6
        + [("east", (1.0, 0.0), False)] * 6
        + [("west", (-1.0, 0.0), False)] * 6
        + [("dash_east", (1.0, 0.0), True)]
        + [("after_dash", (1.0, 0.0), False)] * 5
        + [("stop", (0.0, 0.0), False)] * 3
    )
    for label, (dx, dz), dash in plan:
        cli.send_action(player=0, move=(dx * sign[0], -dz * sign[1]), dash=dash)
        st = cli.step_sync(0.2)
        p0 = st["players"][0]
        trace.append({
            "label": label,
            "action": {"dx": dx, "dz": dz, "dash": dash},
            "t": st["round"]["time_elapsed"],
            "pos": p0["pos"],
            "fwd": p0["fwd"],
            "vel": p0.get("vel"),
            "grid": p0["grid"],
        })
    cli.send_action(player=0, move=(0.0, 0.0), dash=False)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in trace:
            f.write(json.dumps(row) + "\n")
    print(f"[trace] saved {len(trace)} frames -> {out_path}")


def export_level(cli: BridgeClient, scene: str, out_dir: str) -> bool:
    try:
        st = load_level_robust(cli, scene)
    except Exception as e:
        print(f"[export] skip {scene}: {e}")
        return False
    # Wait until fresh station & levelinfo scan matches this exact scene
    cli.set_paused(False)
    stations = {}
    levelinfo = {}
    for _ in range(15):
        time.sleep(0.3)
        st = cli.get_state(fresh=True)
        stations = cli.get_stations()
        levelinfo = cli.get_level_info()
        if stations.get("scene") == scene and len(stations.get("stations", [])) > 0 and levelinfo.get("scene") == scene:
            break

    lvl_dir = os.path.join(out_dir, scene)
    os.makedirs(lvl_dir, exist_ok=True)
    with open(os.path.join(lvl_dir, "stations.json"), "w", encoding="utf-8") as f:
        json.dump(stations, f, indent=2, ensure_ascii=False)
    with open(os.path.join(lvl_dir, "levelinfo.json"), "w", encoding="utf-8") as f:
        json.dump(levelinfo, f, indent=2, ensure_ascii=False)
    with open(os.path.join(lvl_dir, "init_state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)
    print(
        f"[export] {scene}: stations={len(stations.get('stations', []))}, "
        f"crates={len(stations.get('crates', []))}, "
        f"recipes={len(levelinfo.get('recipes', []))}, "
        f"time_limit={levelinfo.get('time_limit')}"
    )
    return True


def main():
    cli = BridgeClient(port=8765).connect()
    assert cli.ping(), "Bridge PING failed"
    print("[export] connected to OC2StateBridge v2")

    out_dir = "data/levels"
    assert export_level(cli, "s_sushi_1_4", out_dir), "Failed to export s_sushi_1_4"

    # Verify lockstep & headless on s_sushi_1_4
    verify_lockstep(cli)
    record_kinematics_trace(cli, "data/parity/s_sushi_1_4_kinematics.jsonl")

    # Test HEADLESS mode briefly and verify STEP_SYNC still works fast
    cli.set_headless(True)
    t0 = time.time()
    for _ in range(10):
        cli.step_sync(0.2)
    dt_headless = time.time() - t0
    print(f"[headless check] 10 lockstep steps in {dt_headless:.3f}s ({10.0/max(dt_headless,1e-6):.1f} Hz)")
    cli.set_headless(False)
    cli.set_paused(False)

    # Export additional diverse real campaign levels for multi-level training & held-out zero-shot eval
    extra_scenes = [
        "s_sushi_1_1",
        "s_sushi_1_2",
        "s_sushi_1_3",
        "s_rapids_2_1",
        "s_mine_2_4",
        "s_wizard_3_1",
        "s_wizard_3_2",
        "s_sushi_4_1",
    ]
    for sc in extra_scenes:
        export_level(cli, sc, out_dir)
    # Return to s_sushi_1_4 so game stays ready on target level
    load_level_robust(cli, "s_sushi_1_4")
    cli.set_paused(False)
    cli.close()


if __name__ == "__main__":
    main()
