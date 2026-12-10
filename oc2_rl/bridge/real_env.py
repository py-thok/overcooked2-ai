"""Lockstep, zero-scaffold real Overcooked! 2 environment (OC2StateBridge v2).

Fixes every real-game bug identified in the audit:
- Uses STEP_SYNC <dt_game_sec> so the game freezes at Time.timeScale=0 between steps
  (zero cross-instance starvation, zero drift during PPO updates, exact Markov dt).
- Zero preloading scaffolds, zero 0.7s wall-clock cooldowns, zero janitor/magnet cheats.
- Strict separation of `terminated` (round timer naturally reached 0) vs `truncated` (step limit).
- Emits the exact same `StateSnapshot` schema as ECSFastSim.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from oc2_rl.bridge.client import BridgeClient
from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.core.schema import LevelSpec, StateSnapshot
from oc2_rl.core.state_adapter import state_from_bridge_json


# Micro-action primitives shared with ECSFastSim:
# move_dir: (dx, dz) in world XZ (0,0), (0,1)=N, (0,-1)=S, (-1,0)=W, (1,0)=E, + diagonals
# btn: "none" | "interact" | "use" | "dash" | "throw"


class OC2RealEnv:
    def __init__(
        self,
        level_dir: str,
        port: int = 8765,
        dt: float = 0.2,
        timescale: float = 4.0,
        headless: bool = False,
        max_steps: Optional[int] = None,
    ):
        self.level: LevelSpec = load_level_spec(level_dir)
        self.port = port
        self.dt = float(dt)
        self.timescale = float(timescale)
        self.headless = bool(headless)
        self.max_steps = max_steps or int(self.level.time_limit / self.dt) + 40
        self.client = BridgeClient(port=port)
        self._connected = False
        self._move_sign = [1, 1]
        self._step_count = 0
        self.state: Optional[StateSnapshot] = None

    def connect(self) -> None:
        if not self._connected:
            self.client.connect()
            assert self.client.ping(), f"Bridge on port {self.port} did not respond to PING"
            self._connected = True

    def close(self) -> None:
        if self._connected:
            try:
                self.client.set_headless(False)
                self.client.set_paused(False)
                for p in range(2):
                    self.client.send_action(player=p, move=(0.0, 0.0), pickup=False, use=False, dash=False)
            except Exception:
                pass
            self.client.close()
            self._connected = False

    def reset(self) -> StateSnapshot:
        self.connect()
        self.client.set_paused(False)
        self.client.set_headless(self.headless)
        self.client.set_mode("drive")
        self.client.set_config("janitor", 0)
        self.client.set_config("clean_interact", 1)
        self.client.set_timescale(self.timescale)

        # Zero both players' inputs before reset
        for p in range(2):
            self.client.send_action(player=p, move=(0.0, 0.0), pickup=False, use=False, dash=False)

        raw = self.client.get_state(fresh=True)
        if raw.get("scene") == self.level.scene and raw.get("in_round"):
            self.client.reset_level()
        else:
            if raw.get("scene") == "StartScreen":
                self.client.engage()
                time.sleep(4.0)
            self.client.load_level(self.level.scene)

        # Wait for new round countdown to finish:
        # Note: on tutorial/first-delivery levels (m_recipesBeforeTimerStarts > 0, e.g. s_mine_2_4, s_sushi_1_2),
        # time_elapsed stays 0.0 until the first dish is delivered, while active orders spawn immediately on GO!
        t0 = time.time()
        seen_reload = False
        while time.time() - t0 < 60.0:
            time.sleep(0.2)
            raw = self.client.get_state(fresh=True)
            te = float((raw.get("round") or {}).get("time_elapsed", -1.0))
            n_orders = len(raw.get("orders") or [])
            if raw.get("scene") != self.level.scene or not raw.get("in_round") or te < 2.0:
                seen_reload = True
            ready_clock = (0.01 < te < 10.0) or (
                self.level.recipes_before_timer_starts > 0 and te >= 0.0 and n_orders > 0
            )
            if (
                seen_reload
                and raw.get("scene") == self.level.scene
                and raw.get("in_round")
                and ready_clock
                and len(raw.get("players") or []) >= 2
            ):
                # On first-delivery levels, wait an extra 1.5s past Ready-Set-GO so gameplay layer unpauses
                if te <= 0.01:
                    time.sleep(1.5)
                break

        # Freeze immediately at start of round!
        self.client.set_mode("drive")
        self.client.set_config("janitor", 0)
        self.client.set_config("clean_interact", 1)
        self.client.set_timescale(self.timescale)
        self.client.set_headless(self.headless)
        for p in range(2):
            self.client.send_action(player=p, move=(0.0, 0.0), pickup=False, use=False, dash=False)
        raw = self.client.step_sync(0.05)
        if raw.get("players"):
            ms = raw["players"][0].get("move_sign")
            if ms and len(ms) == 2:
                self._move_sign = [int(ms[0]), int(ms[1])]
        self._step_count = 0
        self.state = state_from_bridge_json(raw, self.level)
        return self.state

    def step_raw(
        self,
        actions: List[Dict[str, Any]],
    ) -> Tuple[StateSnapshot, bool, bool, Dict[str, Any]]:
        """Execute one lockstep decision step for both players.

        Each action dict: {"move": (dx, dz), "interact": bool, "use": bool, "dash": bool, "throw": bool}
        Returns: (state_snapshot, terminated, truncated, info)
        """
        sx, sy = self._move_sign
        for p_idx, act in enumerate(actions):
            dx, dz = act.get("move", (0.0, 0.0))
            self.client.send_action(
                player=p_idx,
                move=(float(dx) * sx, -float(dz) * sy),
                pickup=False,
                use=bool(act.get("use", False)),
                dash=bool(act.get("dash", False)),
            )
            if act.get("interact", False):
                self.client.interact(p_idx)
            elif act.get("throw", False):
                self.client.throw_item(p_idx)

        raw = self.client.step_sync(self.dt)
        self._step_count += 1
        prev = self.state
        snap = state_from_bridge_json(raw, self.level, prev_state=prev)
        self.state = snap

        # Strict terminated vs truncated separation
        terminated = (not snap.in_round) or (snap.time_remaining <= 0.05) or (snap.scene != self.level.scene)
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        info = {
            "score": snap.score,
            "score_delta": (snap.score - prev.score) if prev is not None and not terminated else 0,
            "deliveries": snap.deliveries,
            "time_remaining": snap.time_remaining,
            "step": self._step_count,
        }
        return snap, terminated, truncated, info
