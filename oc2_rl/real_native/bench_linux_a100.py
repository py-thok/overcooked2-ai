"""End-to-End Verification & Scaling Benchmark for Slimmed Linux Overcooked! 2 on A100.

Verifies:
  1. Single-instance boot, multi-level loading across diverse Unity mechanics
     (s_sushi_1_4, s_wizard_3_2, s_balloon_6_4, MovingPlatform2), real chef movement,
     memory footprint, idle leak rate under GC_DONT_GC=1, and clean voluntary QUIT exit.
  2. Parallel N-instance (e.g. 8x, 16x) STEP_2P aggregate throughput + clean QUIT exit.
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from oc2_rl.real_native.native_env import OC2NativeRealEnv, ParallelNativeRealVecEnv, _read_rss_mb


def run_single_smoke(game_dir: str, port: int = 8950):
    print("\n=== 1. SINGLE-INSTANCE SLIMMED LINUX VERIFICATION ===", flush=True)
    env = OC2NativeRealEnv(
        game_dir=game_dir,
        port=port,
        scenes=["s_sushi_1_4", "s_wizard_3_2", "s_balloon_6_4", "MovingPlatform2"],
        step_dt=0.20,
        timescale=5.0,
        d4_augment=False,
        cpu_core=0,
        max_idle_sec=90.0,
    )
    try:
        for sc in ["s_sushi_1_4", "s_wizard_3_2", "s_balloon_6_4", "MovingPlatform2"]:
            t0 = time.time()
            obs = env.reset(scene=sc)
            load_dt = time.time() - t0
            rss = _read_rss_mb(env._proc.pid) if env._proc else 0.0
            n_ent = int(obs[0].entity_mask.sum())
            # Step 25 steps (5s game time) with real movement + pickup/use
            t_s0 = time.time()
            for step_i in range(25):
                a0 = 1 + (step_i % 8)
                a1 = 9 if (step_i % 5 == 0) else (1 + ((step_i + 3) % 8))
                obs, r, term, trunc, info = env.step((a0, a1))
            s_wall = time.time() - t_s0
            rss_after = _read_rss_mb(env._proc.pid) if env._proc else 0.0
            print(
                f"  [OK] {sc:16s} | load={load_dt:4.2f}s | entities={n_ent:2d} | "
                f"25 steps={25/s_wall:5.1f} step/s ({5.0/s_wall:4.1f}x) | RSS={rss:.0f}->{rss_after:.0f} MB",
                flush=True,
            )

        # Measure 100-step sustained throughput & 5-second idle leak rate!
        rss_idle0 = _read_rss_mb(env._proc.pid)
        time.sleep(5.0)
        rss_idle1 = _read_rss_mb(env._proc.pid)
        t_b0 = time.time()
        for i in range(100):
            env.step((1 + (i % 8), 1 + ((i + 4) % 8)))
        b_wall = time.time() - t_b0
        rss_b1 = _read_rss_mb(env._proc.pid)
        print(
            f"  [1x SUSTAINED] 100 steps in {b_wall:.2f}s -> {100/b_wall:.1f} step/s "
            f"({20.0/b_wall:.1f}x nominal) | idle_5s_leak={rss_idle1-rss_idle0:+.1f} MB | "
            f"100step_rss={rss_idle1:.0f}->{rss_b1:.0f} MB",
            flush=True,
        )
    finally:
        t_q0 = time.time()
        pid = env._proc.pid if env._proc else None
        env.close()
        alive = os.path.exists(f"/proc/{pid}") if pid else False
        print(f"  [QUIT CHECK] pid={pid} closed in {time.time()-t_q0:.2f}s | still_alive={alive}", flush=True)


def run_parallel_bench(game_dir: str, n_envs: int, base_port: int = 8960):
    print(f"\n=== 2. PARALLEL {n_envs}x HEADLESS LINUX BENCHMARK ===", flush=True)
    scenes = [
        "s_sushi_1_1", "s_sushi_1_2", "s_sushi_1_3", "s_sushi_1_4",
        "s_mine_2_4", "s_wizard_3_2", "s_balloon_6_4", "MovingPlatform2",
    ]
    vec = ParallelNativeRealVecEnv(
        game_dir=game_dir,
        num_envs=n_envs,
        base_port=base_port,
        scenes=scenes,
        step_dt=0.20,
        timescale=5.0,
        d4_augment=True,
        pin_cores=False,
    )
    try:
        t0 = time.time()
        vec.reset(scene_list=[scenes[i % len(scenes)] for i in range(n_envs)])
        boot_dt = time.time() - t0
        rss_list = [_read_rss_mb(e._proc.pid) for e in vec.envs if e._proc]
        print(
            f"  [{n_envs}x BOOTED] {boot_dt:.1f}s | Total RSS={sum(rss_list):.0f} MB "
            f"({np.mean(rss_list):.0f} MB/inst)",
            flush=True,
        )
        t_b0 = time.time()
        n_steps = 100
        for i in range(n_steps):
            acts = np.full((n_envs, 2), 1 + (i % 8), dtype=np.int64)
            vec.step(acts)
        wall = time.time() - t_b0
        tot_steps = n_envs * n_steps
        rss_after = sum(_read_rss_mb(e._proc.pid) for e in vec.envs if e._proc)
        print(
            f"  [{n_envs}x PARALLEL] {tot_steps} steps in {wall:.2f}s -> "
            f"AGGREGATE={tot_steps/wall:.1f} step/s ({(tot_steps*0.20)/wall:.1f}x nominal realtime, "
            f"{(tot_steps*10)/wall:.0f} physics ticks/s) | RSS_after={rss_after:.0f} MB",
            flush=True,
        )
    finally:
        t_q0 = time.time()
        pids = [e._proc.pid for e in vec.envs if e._proc]
        vec.close()
        still_alive = sum(1 for pid in pids if os.path.exists(f"/proc/{pid}"))
        print(f"  [{n_envs}x QUIT CHECK] closed in {time.time()-t_q0:.2f}s | still_alive={still_alive}/{len(pids)}", flush=True)


if __name__ == "__main__":
    game_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/oc2_linux")
    n_par = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    run_single_smoke(game_dir, port=8950)
    if n_par > 1:
        run_parallel_bench(game_dir, n_envs=n_par, base_port=8960)
