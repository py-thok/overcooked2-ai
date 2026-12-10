"""Source-calibrated, level-agnostic ECS Digital Twin Simulator (OC2-FastSim).

Implements Overcooked! 2 mechanics directly from decompiled Assembly-CSharp:
- 60Hz-equivalent continuous XZ movement, turning, SinusoidalSCurve Dash, Travelators
- Exact AABB counter/wall collision (0.6m half-cell + 0.40m player radius = 1.00m)
- Generic recipe-graph matching (works for Sushi, Salad, Pasta, Burger, Burrito, Procgen)
- Chopping (with non-pickup mid-chop rule), Cooking (cooked @ 1.0, overdone @ 1.3, burned @ 2.0)
- Plate assembly, Serving Hatch exact Tip * Combo Multiplier (up to 4x), Order Expiry & Reset
- Plate return timer (dirty plates if washing station exists, clean otherwise) + Dishwashing
- Throwable ingredients (cross-counter throws, direct throw-into-pot, partner catch)
- Domain Randomization hooks (speed, chop/cook rate, action delay jitter) for Sim-to-Real robustness

Emits the exact same `StateSnapshot` as `OC2RealEnv` (Single Source of Truth).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from oc2_rl.core.schema import (
    IngredientReq,
    ItemTokenState,
    LevelSpec,
    OrderSnapshot,
    PlayerSnapshot,
    RecipeDef,
    StateSnapshot,
    StationDef,
)


@dataclass
class DomainRandConfig:
    """Optional physical perturbation ranges for Sim-to-Real Domain Randomization."""
    enabled: bool = False
    speed_scale: Tuple[float, float] = (0.88, 1.12)
    chop_rate_scale: Tuple[float, float] = (0.85, 1.15)
    cook_rate_scale: Tuple[float, float] = (0.90, 1.10)
    action_drop_prob: float = 0.03


@dataclass
class _FlyingProjectile:
    item_id: int
    vx: float
    vz: float
    flight_time: float = 0.0
    max_flight: float = 0.42
    thrower_idx: int = -1


class ECSFastSim:
    """Single-kitchen high-fidelity Overcooked! 2 digital twin."""

    def __init__(
        self,
        level: LevelSpec,
        dt: float = 0.2,
        substeps: int = 3,
        seed: int = 0,
        domain_rand: Optional[DomainRandConfig] = None,
    ):
        self.level = level
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.rng = np.random.default_rng(seed)
        self.dr_cfg = domain_rand or DomainRandConfig(enabled=False)

        # Effective per-episode randomized physics multipliers
        self._speed_mult = 1.0
        self._chop_mult = 1.0
        self._cook_mult = 1.0

        # Lookup caches (populated cleanly by _rebind_level)
        self._recipe_by_name: Dict[str, RecipeDef] = {}
        self._recipe_weights = np.array([], dtype=np.float64)
        self._has_washing = False
        self._plate_return_station: Optional[StationDef] = None
        self._drying_station: Optional[StationDef] = None
        self._washing_stations: List[StationDef] = []
        self._max_pot_items = 1
        self._max_items_by_step: Dict[str, int] = {}
        self._complete_multisets_by_step: Dict[str, List[Tuple[str, ...]]] = {}
        self._stage1_to_stage2: Dict[str, set] = {}
        self._conveyor_next: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._portal_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._portal_cd: List[float] = []
        self._bridge_set: set = set()
        self._topology_mode: int = 0
        self._solid_rows_modes: List[List[Tuple[bool, ...]]] = []
        self._rebind_level(level)

        # Runtime state
        self._next_item_id = 100
        self._next_order_id = 1
        self._step_count = 0
        self._time_elapsed = 0.0
        self._order_spawn_timer = 0.0
        self._score = 0
        self._base_score = 0
        self._tips = 0
        self._deductions = 0
        self._multiplier = 0
        self._combo = 0
        self._deliveries = 0

        self._players: List[PlayerSnapshot] = []
        self._dash_timers: List[float] = []  # >0 while dashing; tracks dash_time - timer >= dash_cd
        self._items: Dict[int, ItemTokenState] = {}
        self._station_item: Dict[Tuple[int, int], int] = {}  # (r, c) -> item_id sitting on station
        self._orders: List[OrderSnapshot] = []
        self._plate_return_timers: List[float] = []
        self._wash_progress: Dict[Tuple[int, int], float] = {}
        self._projectiles: List[_FlyingProjectile] = []
        self._fire_cells: Dict[Tuple[int, int], float] = {}
        self._fire_smolder: Dict[Tuple[int, int], float] = {}
        self._fire_enc_suppress: Dict[Tuple[int, int], float] = {}
        self._fire_cd_suppress: Dict[Tuple[int, int], float] = {}
        self._conveyor_timer: float = 0.0
        self._auto_spawn_timer: float = 0.0
        self._auto_spawn_idx: List[int] = []
        self._enable_fire: bool = True

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Reset & Initialization
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        level: Optional[LevelSpec] = None,
        initial_orders: Optional[List[str]] = None,
    ) -> StateSnapshot:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if level is not None:
            self._rebind_level(level)

        if self.dr_cfg.enabled:
            self._speed_mult = float(self.rng.uniform(*self.dr_cfg.speed_scale))
            self._chop_mult = float(self.rng.uniform(*self.dr_cfg.chop_rate_scale))
            self._cook_mult = float(self.rng.uniform(*self.dr_cfg.cook_rate_scale))
        else:
            self._speed_mult = 1.0
            self._chop_mult = 1.0
            self._cook_mult = 1.0

        self._next_item_id = 100
        self._next_order_id = 1
        self._step_count = 0
        self._time_elapsed = 0.0
        self._order_spawn_timer = self.level.time_between_orders
        self._score = 0
        self._base_score = 0
        self._tips = 0
        self._deductions = 0
        self._multiplier = 0
        self._combo = 0
        self._deliveries = 0
        self._items.clear()
        self._station_item.clear()
        self._orders.clear()
        self._plate_return_timers.clear()
        self._wash_progress.clear()
        self._projectiles.clear()
        self._fire_cells.clear()
        self._fire_smolder.clear()
        self._fire_enc_suppress.clear()
        self._fire_cd_suppress.clear()
        self._conveyor_timer = 0.0
        self._auto_spawn_timer = 0.5
        self._auto_spawn_idx = [0 for _ in self.level.auto_spawners]
        self._topology_mode = 0
        if self._solid_rows_modes:
            self._solid_rows = self._solid_rows_modes[0]

        # Spawn players
        self._players = []
        self._dash_timers = []
        self._portal_cd = []
        for idx, (px, pz, fx, fz) in enumerate(self.level.init_players):
            r, c = self.level.world_to_rc(px, pz)
            self._players.append(
                PlayerSnapshot(
                    idx=idx,
                    x=px,
                    z=pz,
                    fwd_x=fx,
                    fwd_z=fz,
                    vx=0.0,
                    vz=0.0,
                    row=r,
                    col=c,
                    held_item_id=-1,
                )
            )
            self._dash_timers.append(-10.0)
            self._portal_cd.append(0.0)

        # Spawn initial cookers (pots/pans/fryers/steamers/dual-handler mixers)
        for ck in self.level.init_cookers:
            r, c = ck["rc"]
            if (r, c) in self._station_item:
                continue
            wx, wz = self.level.rc_to_world(r, c)
            iid = self._alloc_id()
            c_step = str(ck.get("cook_step") or ck.get("name") or "Pot")
            has_mix = bool(ck.get("has_mixer", c_step == "Mixer"))
            has_oven = bool(ck.get("has_oven_cooker", False))
            st_req = str(ck.get("cook_station_type") or ck.get("station_type") or ("Oven" if c_step == "Oven" else ("DeepFatFryer" if c_step == "DeepFatFryer" else ("Mixer" if has_mix else "Hob"))))
            item = ItemTokenState(
                item_id=iid,
                name=str(ck.get("name", c_step)),
                kind="utensil",
                x=wx,
                z=wz,
                row=r,
                col=c,
                cook_time=float(ck.get("cook_time", self.level.physics.default_cook_time)),
                cook_step=c_step,
                immovable=bool(ck.get("immovable", False)),
                is_throwable=False,
                has_mixer=has_mix,
                has_oven_cooker=has_oven,
                mix_time=float(ck.get("mix_time", 12.0)),
                cook_station_type=st_req,
            )
            self._items[iid] = item
            self._station_item[(r, c)] = iid

        # Spawn initial plates / plate stacks
        for pl in self.level.init_plates:
            r, c = pl["rc"]
            if (r, c) in self._station_item:
                continue
            wx, wz = self.level.rc_to_world(r, c)
            cnt = int(pl.get("count", 1))
            dirty = bool(pl.get("dirty", False))
            iid = self._alloc_id()
            kind = "plate" if cnt == 1 and not dirty else ("dirty_plate_stack" if dirty else "clean_plate_stack")
            item = ItemTokenState(
                item_id=iid,
                name="DirtyPlateStack" if dirty else ("PlateStack" if cnt > 1 else "Plate"),
                kind=kind,
                x=wx,
                z=wz,
                row=r,
                col=c,
                is_dirty=dirty,
                plate_count=cnt,
                is_throwable=False,
            )
            self._items[iid] = item
            self._station_item[(r, c)] = iid

        # Spawn initial misc objects (e.g. fire extinguishers)
        for obj in self.level.init_objects:
            r, c = obj["rc"]
            if (r, c) in self._station_item:
                continue
            wx, wz = self.level.rc_to_world(r, c)
            iid = self._alloc_id()
            self._items[iid] = ItemTokenState(
                item_id=iid,
                name=str(obj.get("name", "Object")),
                kind=str(obj.get("kind", "object")),
                x=wx,
                z=wz,
                row=r,
                col=c,
                is_throwable=False,
            )
            self._station_item[(r, c)] = iid

        # Spawn natural environmental hazard fires (exact ServerFlammable state!)
        if self._enable_fire and self.level.init_fires:
            for frc in self.level.init_fires:
                st_iid = self._station_item.get(frc)
                if st_iid is not None and st_iid in self._items and self._items[st_iid].kind == "extinguisher":
                    continue
                self._fire_cells[frc] = 1.0
                if st_iid is not None and st_iid in self._items:
                    self._items[st_iid].on_fire = True
                    self._items[st_iid].fire_level = 1.0

        # Initial orders: ServerOrderControllerBase keeps at least 2 orders active immediately
        if initial_orders:
            for rname in initial_orders:
                if rname in self._recipe_by_name:
                    self._add_order(self._recipe_by_name[rname])
        else:
            for _ in range(min(2, self.level.max_orders)):
                self._spawn_random_order()

        return self.get_snapshot()

    def _rebind_level(self, level: LevelSpec) -> None:
        self.level = level
        self._recipe_by_name = {r.name: r for r in level.recipes}
        self._recipe_weights = np.array([max(r.weight, 1e-3) for r in level.recipes], dtype=np.float64)
        if len(self._recipe_weights) > 0:
            self._recipe_weights /= self._recipe_weights.sum()
        self._has_washing = any(s.station_type == "washing" for s in level.stations)
        self._plate_return_station = next((s for s in level.stations if s.station_type == "plate_return"), None)
        self._drying_station = next((s for s in level.stations if s.station_type == "drying"), None)
        self._washing_stations = [s for s in level.stations if s.station_type == "washing"]
        self._max_pot_items = 1
        self._max_items_by_step = {}
        self._complete_multisets_by_step = {}
        self._stage1_to_stage2 = {}
        for rec in level.recipes:
            step_lists: Dict[str, List[str]] = {}
            for req in rec.requirements:
                if req.needs_cook:
                    cs = req.cook_step or "Pot"
                    step_lists.setdefault(cs, []).append(req.raw_name)
                    if req.cook_step_2:
                        step_lists.setdefault(req.cook_step_2, []).append(req.raw_name)
                        self._stage1_to_stage2.setdefault(cs, set()).add(req.cook_step_2)
            for cs, raws in step_lists.items():
                cnt = len(raws)
                self._max_items_by_step[cs] = max(self._max_items_by_step.get(cs, 1), cnt)
                if cnt > self._max_pot_items:
                    self._max_pot_items = cnt
                key_t = tuple(sorted(raws))
                bucket = self._complete_multisets_by_step.setdefault(cs, [])
                if key_t not in bucket:
                    bucket.append(key_t)

        # Pure-Python geometry caches for blazing-fast _collides_solid / physics hot loop
        self._H = int(level.height)
        self._W = int(level.width)
        self._ox = float(level.grid_origin[0])
        self._oz = float(level.grid_origin[1])
        self._csx = float(level.cell_size[0])
        self._csz = float(level.cell_size[1])
        self._hsx = self._csx * 0.5
        self._hsz = self._csz * 0.5
        self._gx_min = int(level.gx_min)
        self._gz_max = int(level.gz_max)

        # Precompute mode-0 (bridges closed) and mode-1 (bridges open) solid grids for O(1) toggle!
        self._bridge_set = set(level.bridge_cells)
        solid_m0 = [tuple(bool(v) for v in row) for row in level.solid]
        if self._bridge_set:
            solid_arr_m1 = level.solid.copy()
            for br, bc in self._bridge_set:
                if 0 <= br < self._H and 0 <= bc < self._W:
                    solid_arr_m1[br, bc] = False
            solid_m1 = [tuple(bool(v) for v in row) for row in solid_arr_m1]
        else:
            solid_m1 = solid_m0
        self._solid_rows_modes = [solid_m0, solid_m1]
        self._topology_mode = 0
        self._solid_rows = self._solid_rows_modes[0]

        self._trav_x = [[float(level.travelator_vel[r, c, 0]) for c in range(self._W)] for r in range(self._H)]
        self._trav_z = [[float(level.travelator_vel[r, c, 1]) for c in range(self._W)] for r in range(self._H)]

        # Topological shortcut edges (portal_pairs)
        self._portal_map = {}
        for a, b in level.portal_pairs:
            self._portal_map[a] = b
            self._portal_map[b] = a

        # Build item conveyor belt chain using exact Unity ServerConveyorStation.GetNextGridIndex() when exported!
        self._conveyor_next = {}
        self._conveyor_speed = 1.0
        conv_stations = [s for s in level.stations if s.station_type == "conveyor"]
        conv_set = {(s.row, s.col) for s in conv_stations}
        has_exact_conv = any(s.conveyor_next_rc is not None for s in conv_stations)
        if conv_stations:
            self._conveyor_speed = max(float(conv_stations[0].conveyor_speed or 1.0), 0.25)
        if has_exact_conv:
            for s in conv_stations:
                if s.conveyor_next_rc is not None and s.conveyor_next_rc in level.station_by_rc:
                    self._conveyor_next[(s.row, s.col)] = s.conveyor_next_rc
        else:
            for r, c in sorted(conv_set):
                for dr, dc in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    nxt = (r + dr, c + dc)
                    if nxt in conv_set and self._conveyor_next.get(nxt) != (r, c):
                        self._conveyor_next[(r, c)] = nxt
                        break

    def _alloc_id(self) -> int:
        iid = self._next_item_id
        self._next_item_id += 1
        return iid

    # ------------------------------------------------------------------
    # Step Dynamics
    # ------------------------------------------------------------------
    def step_raw(
        self,
        actions: List[Dict[str, Any]],
    ) -> Tuple[StateSnapshot, bool, bool, Dict[str, Any]]:
        """Advance simulation by self.dt game seconds for all players.

        Each action dict: {"move": (dx, dz), "interact": bool, "use": bool, "dash": bool, "throw": bool}
        """
        prev_score = self._score
        prev_deliv = self._deliveries
        sub_dt = self.dt / self.substeps

        # Edge-triggered buttons fire once at start of decision step
        for p_idx, act in enumerate(actions):
            if p_idx >= len(self._players):
                continue
            if self.dr_cfg.enabled and self.rng.random() < self.dr_cfg.action_drop_prob:
                continue
            # Rotate immediately slightly toward move direction if stationary before interact/throw
            dx, dz = act.get("move", (0.0, 0.0))
            if act.get("dash", False):
                self._try_start_dash(p_idx)
            if act.get("interact", False):
                self._handle_interact(p_idx)
            elif act.get("throw", False):
                self._handle_throw(p_idx)

        # Sub-step continuous player physics, collisions, projectiles, and use (chopping/washing/spraying)
        for _ in range(self.substeps):
            for p_idx, act in enumerate(actions):
                if p_idx >= len(self._players):
                    continue
                dx, dz = act.get("move", (0.0, 0.0))
                use_btn = bool(act.get("use", False))
                self._players[p_idx].is_chopping = False
                self._update_player_physics(p_idx, float(dx), float(dz), use_btn, sub_dt)
                if use_btn:
                    self._update_player_use(p_idx, sub_dt)
            self._resolve_player_collisions()
            if self._projectiles:
                self._update_projectiles(sub_dt)

        # Station timers advance cleanly once per dt (0.2s) outside physics substeps
        self._update_cookers(self.dt)
        if self._fire_cells or self._fire_smolder:
            self._update_fires(self.dt)
        if self._conveyor_next:
            self._update_conveyors(self.dt)
        if self.level.auto_spawners:
            self._update_auto_spawners(self.dt)
        if self._plate_return_timers:
            self._update_plate_returns(self.dt)
        self._update_orders(self.dt)
        self._time_elapsed += self.dt

        self._step_count += 1
        snap = self.get_snapshot()
        terminated = self._time_elapsed >= self.level.time_limit - 1e-4
        truncated = False
        info = {
            "score": self._score,
            "score_delta": self._score - prev_score,
            "deliveries": self._deliveries,
            "delivery_delta": self._deliveries - prev_deliv,
            "time_remaining": snap.time_remaining,
            "step": self._step_count,
        }
        return snap, terminated, truncated, info

    # ------------------------------------------------------------------
    # Physics (matches ClientPlayerControlsImpl_Default.Update_Movement)
    # ------------------------------------------------------------------
    def _try_start_dash(self, p_idx: int) -> None:
        phys = self.level.physics
        if phys.dash_time - self._dash_timers[p_idx] >= phys.dash_cooldown:
            self._dash_timers[p_idx] = phys.dash_time

    def _update_player_physics(
        self, p_idx: int, dx: float, dz: float, use_btn: bool, dt: float
    ) -> None:
        p = self._players[p_idx]
        phys = self.level.physics
        if p.pickup_cd > 0.0:
            p.pickup_cd = max(0.0, p.pickup_cd - dt)

        mag = math.hypot(dx, dz)
        if mag > 1e-5:
            ndx, ndz = dx / mag, dz / mag
            # Smooth turning (Vector3.RotateTowards)
            cur_ang = math.atan2(p.fwd_x, p.fwd_z)
            tgt_ang = math.atan2(ndx, ndz)
            diff = (tgt_ang - cur_ang + math.pi) % (2.0 * math.pi) - math.pi
            max_turn = phys.turn_speed * dt
            if abs(diff) <= max_turn:
                new_ang = tgt_ang
            else:
                new_ang = cur_ang + math.copysign(max_turn, diff)
            p.fwd_x = math.sin(new_ang)
            p.fwd_z = math.cos(new_ang)
        else:
            ndx, ndz = 0.0, 0.0

        # Base run velocity preserves analog magnitude <= 1.0 (matches Unity stick input!)
        # ClientSprayingUtensil.StartSpray sets MovementScale = 0 while spraying extinguisher!
        spraying_lock = (
            use_btn
            and p.held_item_id != -1
            and p.held_item_id in self._items
            and self._items[p.held_item_id].kind == "extinguisher"
        )
        speed_frac = 0.0 if spraying_lock else (1.0 if mag >= 1.0 else mag)
        vx = ndx * phys.run_speed * self._speed_mult * speed_frac
        vz = ndz * phys.run_speed * self._speed_mult * speed_frac

        # Dash velocity blend (SinusoidalSCurve from ClientPlayerControlsImpl_Default.cs:422)
        d_timer = self._dash_timers[p_idx]
        if d_timer > 0.0:
            t_norm = max(0.0, min(1.0, d_timer / max(phys.dash_time, 1e-4)))
            alpha = 0.5 - 0.5 * math.cos(math.pi * t_norm)
            dvx = p.fwd_x * phys.dash_speed * self._speed_mult
            dvz = p.fwd_z * phys.dash_speed * self._speed_mult
            vx = (1.0 - alpha) * vx + alpha * dvx
            vz = (1.0 - alpha) * vz + alpha * dvz
            p.is_dashing = True
        else:
            p.is_dashing = False
        self._dash_timers[p_idx] = d_timer - dt
        p.dash_cd = max(0.0, phys.dash_cooldown - (phys.dash_time - self._dash_timers[p_idx]))

        # Clamp max speed
        spd = math.hypot(vx, vz)
        if spd > phys.max_speed:
            scale = phys.max_speed / spd
            vx *= scale
            vz *= scale

        # Ground travelator velocity (fast Python cached lookup)
        r_cur, c_cur = p.row, p.col
        tvx = self._trav_x[r_cur][c_cur]
        tvz = self._trav_z[r_cur][c_cur]

        p.vx = vx
        p.vz = vz

        # Integrate with axis-separated AABB collision sliding (auto-subdivide fast dashes to prevent tunneling!)
        total_dx = (vx + tvx) * dt
        total_dz = (vz + tvz) * dt
        if abs(total_dx) > 0.45 or abs(total_dz) > 0.45:
            nx, nz = self._move_with_collision(p.x, p.z, total_dx * 0.5, total_dz * 0.5)
            nx, nz = self._move_with_collision(nx, nz, total_dx * 0.5, total_dz * 0.5)
        else:
            nx, nz = self._move_with_collision(p.x, p.z, total_dx, total_dz)
        p.x = nx
        p.z = nz
        c_new = int(round((nx - self._ox) / self._csx)) - self._gx_min
        r_new = self._gz_max - int(round((nz - self._oz) / self._csz))
        p.row = 0 if r_new < 0 else (self._H - 1 if r_new >= self._H else r_new)
        p.col = 0 if c_new < 0 else (self._W - 1 if c_new >= self._W else c_new)

        # Primitive 2: Topological Shortcut Edge (Portal teleport with anti-bounce cooldown)
        if self._portal_map:
            if p_idx < len(self._portal_cd) and self._portal_cd[p_idx] > 0.0:
                self._portal_cd[p_idx] = max(0.0, self._portal_cd[p_idx] - dt)
            elif (p.row, p.col) in self._portal_map:
                pcx, pcz = self.level.rc_to_world(p.row, p.col)
                if math.hypot(p.x - pcx, p.z - pcz) < 0.55:
                    dest_r, dest_c = self._portal_map[(p.row, p.col)]
                    p.x, p.z = self.level.rc_to_world(dest_r, dest_c)
                    p.row, p.col = dest_r, dest_c
                    if p_idx < len(self._portal_cd):
                        self._portal_cd[p_idx] = 0.85

        # Keep held item attached to player
        if p.held_item_id != -1 and p.held_item_id in self._items:
            hi = self._items[p.held_item_id]
            hi.x = p.x + p.fwd_x * 0.45
            hi.z = p.z + p.fwd_z * 0.45
            hi.row, hi.col = p.row, p.col

    def _move_with_collision(self, x: float, z: float, dx: float, dz: float) -> Tuple[float, float]:
        rad = self.level.physics.player_radius
        # Resolve X then Z for smooth wall sliding
        tx = x + dx
        if self._collides_solid(tx, z, rad):
            tx = self._push_out_x(x, tx, z, rad)
        tz = z + dz
        if self._collides_solid(tx, tz, rad):
            tz = self._push_out_z(tx, z, tz, rad)
        return tx, tz

    def _collides_solid(self, x: float, z: float, rad: float) -> bool:
        ox = self._ox
        oz = self._oz
        csx = self._csx
        csz = self._csz
        hsx = self._hsx
        hsz = self._hsz
        gx_min = self._gx_min
        gz_max = self._gz_max
        H = self._H
        W = self._W
        solid_rows = self._solid_rows
        rad2 = rad * rad - 1e-6

        cf = (x - ox) / csx - gx_min
        rf = gz_max - (z - oz) / csz
        r0 = int(math.floor(rf)) - 1
        c0 = int(math.floor(cf)) - 1
        for r in (r0, r0 + 1, r0 + 2):
            oob_r = r < 0 or r >= H
            s_row = None if oob_r else solid_rows[r]
            cz = oz + (gz_max - r) * csz
            z_lo = cz - hsz
            z_hi = cz + hsz
            clz = z_lo if z < z_lo else (z_hi if z > z_hi else z)
            ddz = z - clz
            ddz2 = ddz * ddz
            if ddz2 >= rad2:
                continue
            for c in (c0, c0 + 1, c0 + 2):
                if oob_r or c < 0 or c >= W or s_row[c]:
                    cx = ox + (c + gx_min) * csx
                    x_lo = cx - hsx
                    x_hi = cx + hsx
                    clx = x_lo if x < x_lo else (x_hi if x > x_hi else x)
                    ddx = x - clx
                    if ddx * ddx + ddz2 < rad2:
                        return True
        return False

    def _push_out_x(self, old_x: float, new_x: float, z: float, rad: float) -> float:
        # Binary search 6 steps for exact contact edge (error < 0.003m)
        lo, hi = old_x, new_x
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            if self._collides_solid(mid, z, rad):
                hi = mid
            else:
                lo = mid
        return lo

    def _push_out_z(self, x: float, old_z: float, new_z: float, rad: float) -> float:
        lo, hi = old_z, new_z
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            if self._collides_solid(x, mid, rad):
                hi = mid
            else:
                lo = mid
        return lo

    def _resolve_player_collisions(self) -> None:
        if len(self._players) < 2:
            return
        min_d = 2.0 * self.level.physics.player_radius
        for i in range(len(self._players)):
            for j in range(i + 1, len(self._players)):
                p1, p2 = self._players[i], self._players[j]
                dx = p2.x - p1.x
                dz = p2.z - p1.z
                d = math.hypot(dx, dz)
                if 1e-5 < d < min_d:
                    push = 0.5 * (min_d - d)
                    nx, nz = dx / d, dz / d
                    p1.x, p1.z = self._move_with_collision(p1.x, p1.z, -nx * push, -nz * push)
                    p2.x, p2.z = self._move_with_collision(p2.x, p2.z, nx * push, nz * push)
                    p1.row, p1.col = self.level.world_to_rc(p1.x, p1.z)
                    p2.row, p2.col = self.level.world_to_rc(p2.x, p2.z)

    # ------------------------------------------------------------------
    # Proximity Target Scan (matches PlayerControls.UpdateNearbyObjects)
    # ------------------------------------------------------------------
    def _find_target_station(self, p: PlayerSnapshot) -> Optional[StationDef]:
        """Find best station in front of player within reach radius."""
        reach = self.level.physics.interact_radius
        best_st: Optional[StationDef] = None
        best_score = -1e9
        for st in self.level.stations:
            dx = st.world_x - p.x
            dz = st.world_z - p.z
            dist = math.hypot(dx, dz)
            # Serving hatch can be 2 cells wide
            eff_reach = reach + (0.45 if st.station_type == "serving" else 0.0)
            if dist > eff_reach or dist < 1e-4:
                continue
            dot = (dx * p.fwd_x + dz * p.fwd_z) / dist
            if dot < 0.20:
                continue
            # Higher score for closer & more directly faced stations
            sc = dot * 1.5 - dist
            if sc > best_score:
                best_score = sc
                best_st = st
        return best_st

    def _find_loose_floor_item(self, p: PlayerSnapshot) -> Optional[ItemTokenState]:
        """Find nearest loose unheld, un-stationed item in front of player."""
        best_it: Optional[ItemTokenState] = None
        best_d = 1.25
        station_item_ids = set(self._station_item.values())
        for it in self._items.values():
            if it.is_held or it.is_flying or it.item_id in station_item_ids:
                continue
            dx = it.x - p.x
            dz = it.z - p.z
            d = math.hypot(dx, dz)
            if d < best_d:
                if d < 0.45 or (dx * p.fwd_x + dz * p.fwd_z) / max(d, 1e-5) > 0.15:
                    best_d = d
                    best_it = it
        return best_it

    # ------------------------------------------------------------------
    # Interactions (Clean native OC2 semantics, zero cheats)
    # ------------------------------------------------------------------
    def _handle_interact(self, p_idx: int) -> None:
        p = self._players[p_idx]
        st = self._find_target_station(p)

        # Primitive 3: Causal Switch / Trigger (usable empty-handed OR while carrying!)
        if st is not None and st.station_type == "switch":
            rc = (st.row, st.col)
            if self._fire_cells.get(rc, 0.0) <= 0.0 and self._bridge_set:
                new_mode = 1 - self._topology_mode
                # Physical safety: do not retract bridge directly under a standing chef
                if new_mode == 0 and any((pl.row, pl.col) in self._bridge_set for pl in self._players):
                    return
                self._topology_mode = new_mode
                self._solid_rows = self._solid_rows_modes[new_mode]
            return

        if p.held_item_id == -1:
            # --- EMPTY HANDED: PICKUP ---
            # If chef is standing right on top of a loose floor item (<0.58m), pick it up first
            # so an adjacent crate/counter doesn't steal floor pickup!
            loose_near = self._find_loose_floor_item(p)
            if loose_near is not None and math.hypot(loose_near.x - p.x, loose_near.z - p.z) < 0.58:
                loose_near.is_held = True
                loose_near.held_by = p_idx
                p.held_item_id = loose_near.item_id
                return
            if st is not None:
                rc = (st.row, st.col)
                # Burning cells are locked until extinguished (faithful Overcooked! 2 fire physics)
                if self._fire_cells.get(rc, 0.0) > 0.0:
                    return
                st_iid = self._station_item.get(rc)
                if st_iid is not None and st_iid in self._items:
                    it = self._items[st_iid]
                    # ServerWorkstation.CanPickupItem: cannot pick up mid-chop item!
                    if st.station_type == "chopping_board" and 0.0 < it.chop_progress < 1.0 and not it.is_chopped:
                        return
                    # Built-in immovable Oven tray: cannot pick up oven itself; if burned & extinguished, pull out ruined food!
                    if it.immovable:
                        if it.is_burned and not it.on_fire and it.contents:
                            it.contents.clear()
                            it.cook_progress = 0.0
                            it.is_cooked = False
                            it.is_overcooked = False
                            it.is_burned = False
                            new_id = self._alloc_id()
                            burnt = ItemTokenState(
                                item_id=new_id,
                                name="BurntFood",
                                kind="ingredient",
                                x=p.x,
                                z=p.z,
                                row=p.row,
                                col=p.col,
                                is_held=True,
                                held_by=p_idx,
                                is_burned=True,
                            )
                            self._items[new_id] = burnt
                            p.held_item_id = new_id
                        return
                    if it.kind in ("clean_plate_stack", "dirty_plate_stack") and it.plate_count > 1:
                        # Take 1 plate off the stack
                        it.plate_count -= 1
                        if it.plate_count == 1 and not it.is_dirty:
                            it.kind = "plate"
                            it.name = "Plate"
                        new_id = self._alloc_id()
                        new_plate = ItemTokenState(
                            item_id=new_id,
                            name="DirtyPlate" if it.is_dirty else "Plate",
                            kind="plate",
                            x=p.x,
                            z=p.z,
                            row=p.row,
                            col=p.col,
                            is_held=True,
                            held_by=p_idx,
                            is_dirty=it.is_dirty,
                            plate_count=1,
                        )
                        self._items[new_id] = new_plate
                        p.held_item_id = new_id
                        return
                    # Pick up the whole item
                    del self._station_item[rc]
                    it.is_held = True
                    it.held_by = p_idx
                    it.x, it.z = p.x, p.z
                    it.row, it.col = p.row, p.col
                    p.held_item_id = it.item_id
                    return
                elif st.station_type == "crate" and st.spawns:
                    # Dispense raw ingredient from crate using Unity prefab ground-truth properties!
                    new_id = self._alloc_id()
                    props = self.level.ingredient_props.get(st.spawns, {})
                    is_prep = bool(props.get("is_prep", False))
                    is_cook_prep = bool(props.get("is_cookable_prep", False))
                    needs_chop = bool(props.get("needs_chop", False))
                    is_throw = bool(props.get("throwable", True))
                    if is_cook_prep and not needs_chop:
                        # Unchopped cookable prep base directly enters as Oven utensil
                        c_step = str(props.get("prep_cook_step") or "Oven")
                        c_st = str(props.get("prep_cook_station") or "Oven")
                        c_t = float(props.get("prep_cook_time") or 10.0)
                        ing = ItemTokenState(
                            item_id=new_id,
                            name=st.spawns,
                            kind="utensil",
                            x=p.x,
                            z=p.z,
                            row=p.row,
                            col=p.col,
                            is_held=True,
                            held_by=p_idx,
                            is_chopped=True,
                            chop_progress=1.0,
                            cook_step=c_step,
                            cook_station_type=c_st,
                            cook_time=c_t,
                            contents=[(st.spawns, True, False, False)],
                            is_throwable=is_throw,
                            is_prep_container=True,
                            is_cookable_prep=True,
                        )
                    else:
                        ing = ItemTokenState(
                            item_id=new_id,
                            name=st.spawns,
                            kind="ingredient",
                            x=p.x,
                            z=p.z,
                            row=p.row,
                            col=p.col,
                            is_held=True,
                            held_by=p_idx,
                            is_throwable=is_throw,
                            is_prep_container=is_prep,
                            is_cookable_prep=is_cook_prep,
                        )
                    self._items[new_id] = ing
                    p.held_item_id = new_id
                    return

            # Fallback: pick up loose floor item
            loose = self._find_loose_floor_item(p)
            if loose is not None:
                loose.is_held = True
                loose.held_by = p_idx
                p.held_item_id = loose.item_id
            return

        # --- HOLDING AN ITEM: PLACE / COMBINE / SERVE / DROP ---
        held = self._items.get(p.held_item_id)
        if held is None:
            p.held_item_id = -1
            return

        # If holding a clean plate right on top of a loose compatible floor ingredient (<0.58m), scoop it first!
        if held.kind == "plate" and not held.is_dirty:
            loose_near = self._find_loose_floor_item(p)
            if loose_near is not None and loose_near.kind == "ingredient" and math.hypot(loose_near.x - p.x, loose_near.z - p.z) < 0.58:
                tup = (loose_near.name, loose_near.is_chopped, loose_near.is_cooked, loose_near.is_burned)
                if self._can_add_to_plate([tup], held):
                    held.contents.append(tup)
                    del self._items[loose_near.item_id]
                    return

        if st is not None:
            rc = (st.row, st.col)
            # Cannot place/combine onto an actively burning cell until extinguished!
            if self._fire_cells.get(rc, 0.0) > 0.0:
                return
            st_iid = self._station_item.get(rc)
            target = self._items.get(st_iid) if st_iid is not None else None

            # 1) Serving hatch
            if st.station_type == "serving":
                if held.kind == "plate" and not held.is_dirty:
                    self._deliver_plate(p_idx, held)
                return

            # 2) Trash bin
            if st.station_type == "bin":
                if held.kind == "ingredient" or held.is_cookable_prep:
                    del self._items[held.item_id]
                    p.held_item_id = -1
                elif held.kind in ("plate", "utensil"):
                    self._clear_utensil_or_plate(held)
                return

            # 3) Washing station (accepts dirty plates)
            if st.station_type == "washing":
                if held.kind in ("plate", "dirty_plate_stack") and held.is_dirty:
                    if target is None:
                        self._place_on_station(p_idx, held, st)
                        self._wash_progress[rc] = 0.0
                    elif target.is_dirty:
                        target.plate_count += held.plate_count
                        target.kind = "dirty_plate_stack"
                        del self._items[held.item_id]
                        p.held_item_id = -1
                return

            # 4) Target station already holds an item -> attempt container combination!
            if target is not None:
                if self._try_combine(p_idx, held, target, st):
                    return
                # Exact real OC2 PlayerControlsHelper.PlaceHeldItem_Client:
                # incompatible placement falls through to Take (drop at feet on walkable floor)!
                self._drop_held_on_floor(p_idx, held)
                return

            # 5) Empty station -> check station placement restrictions (exact CookingStation / MixingStation CanAddItem)
            if st.station_type == "cooker":
                if held.kind == "utensil" and self._can_place_utensil_on_cooker(held, st):
                    self._place_on_station(p_idx, held, st)
                    return
                self._drop_held_on_floor(p_idx, held)
                return
            if st.station_type == "plate_return" or st.station_type == "drying":
                return  # cannot place arbitrary items on return/drying slots
            if st.station_type == "chopping_board":
                # Any carryable item can rest on a chopping board
                self._place_on_station(p_idx, held, st)
                return
            # Counter, crate top, conveyor: allow placement!
            self._place_on_station(p_idx, held, st)
            return

        # No station in front -> first check combining held clean plate with a loose floor ingredient!
        if held.kind == "plate" and not held.is_dirty:
            loose = self._find_loose_floor_item(p)
            if loose is not None and loose.kind == "ingredient":
                tups = list(loose.contents) if loose.contents else [(loose.name, loose.is_chopped, loose.is_cooked, loose.is_burned)]
                if self._can_add_to_plate(tups, held):
                    held.contents.extend(tups)
                    del self._items[loose.item_id]
                    return

        # Otherwise drop item on floor in front of chef
        self._drop_held_on_floor(p_idx, held)

    def _drop_held_on_floor(self, p_idx: int, held: ItemTokenState) -> None:
        p = self._players[p_idx]
        held.is_held = False
        held.held_by = -1
        fx = p.x + p.fwd_x * 0.55
        fz = p.z + p.fwd_z * 0.55
        fr, fc = self.level.world_to_rc(fx, fz)
        if 0 <= fr < self._H and 0 <= fc < self._W and not self._solid_rows[fr][fc]:
            held.x, held.z, held.row, held.col = fx, fz, fr, fc
        else:
            held.x, held.z, held.row, held.col = p.x, p.z, p.row, p.col
        p.held_item_id = -1

    def _clear_utensil_or_plate(self, item: ItemTokenState) -> None:
        item.contents.clear()
        item.cook_progress = 0.0
        item.is_cooked = False
        item.is_overcooked = False
        item.is_burned = False
        item.mix_progress = 0.0
        item.is_mixed = False
        item.is_overmixed = False
        if item.has_mixer:
            item.cook_step = "Mixer"

    def _can_place_utensil_on_cooker(self, held: ItemTokenState, st: StationDef) -> bool:
        """Exact CookingStation.CanAddItem & ServerMixingStation.CanAddItem station-type check!"""
        st_ct = (st.cooker_type or "").strip()
        if not st_ct:
            return True
        if st_ct == "Mixer":
            # ServerMixingStation.CanAddItem: requires IMixable, and not already oven-baked
            if not held.has_mixer:
                return False
            if held.contents and (held.cook_step == "Oven" and (held.cook_progress > 0.0 or held.is_cooked)):
                return False
            return True
        if st_ct == "Oven":
            # CookingStation(Oven): accepts rolled Pizza Dough (CookablePreparationContainer) OR mixed Mixer bowl (OvenCakeTin)!
            if held.is_cookable_prep or held.cook_step == "Oven":
                return True
            if held.has_oven_cooker:
                return (not held.contents) or (held.is_mixed and not held.is_overmixed)
            return False
        if st_ct == "DeepFatFryer":
            return held.cook_step == "DeepFatFryer" or held.cook_station_type == "DeepFatFryer"
        if st_ct == "Hob":
            return held.cook_step in ("Pot", "FryingPan", "Steamer") or held.cook_station_type == "Hob"
        return True

    def _place_on_station(self, p_idx: int, item: ItemTokenState, st: StationDef) -> None:
        item.is_held = False
        item.held_by = -1
        item.x = st.world_x
        item.z = st.world_z
        item.row = st.row
        item.col = st.col
        self._station_item[(st.row, st.col)] = item.item_id
        self._players[p_idx].held_item_id = -1

    def _can_put_in_pot(self, ing: ItemTokenState, pot: ItemTokenState) -> bool:
        if pot.kind != "utensil" or pot.is_burned or pot.on_fire or pot.is_overmixed:
            return False
        # ServerCookablePreparationContainer.CanAddIngredient: cannot add toppings once Pizza Dough is cooked/baking!
        if pot.is_cookable_prep and (pot.is_cooked or pot.cook_progress > 1e-4):
            return False
        # MixableContainer.AllowItemPlacement: cannot add raw ingredients once placed on an Oven or after Oven baking started!
        if pot.has_mixer and pot.cook_step == "Oven":
            return False
        pot_step = pot.cook_step or "Pot"
        cap = self._max_items_by_step.get(pot_step, self._max_pot_items)
        if len(pot.contents) >= cap:
            return False
        props = self.level.ingredient_props.get(ing.name, {})
        if not props.get("needs_cook", False):
            return False
        req_step = str(props.get("cook_step") or "")
        if req_step and pot_step and req_step != pot_step:
            return False
        if props.get("needs_chop", False) and not ing.is_chopped:
            return False
        # For multi-ingredient vessels (Oven / Soup Pot / Mixer), check candidate is a valid cooked subset of some recipe!
        cand_raws = [c[0] for c in pot.contents] + [ing.name]
        for rec in self.level.recipes:
            needed = [r.raw_name for r in rec.requirements if r.needs_cook and (not r.cook_step or not pot_step or r.cook_step == pot_step)]
            rem = list(needed)
            ok = True
            for x in cand_raws:
                if x in rem:
                    rem.remove(x)
                else:
                    ok = False
                    break
            if ok:
                return True
        return False

    def _can_add_to_plate(self, items_to_add: List[Tuple[str, bool, bool, bool]], plate: ItemTokenState) -> bool:
        if plate.kind != "plate" or plate.is_dirty or not items_to_add:
            return False
        # Every added ingredient must not be burned and must satisfy its required processing (chop/cook)
        for raw, is_ch, is_ck, is_bn in items_to_add:
            if is_bn:
                return False
        candidate = list(plate.contents) + list(items_to_add)
        # Candidate must be a valid subset of at least one recipe in this level!
        return any(self._is_valid_subset_of_recipe(candidate, rec) for rec in self.level.recipes)

    def _is_valid_subset_of_recipe(
        self, contents: List[Tuple[str, bool, bool, bool]], rec: RecipeDef
    ) -> bool:
        if len(contents) > len(rec.requirements):
            return False
        remaining = list(rec.requirements)
        for raw, is_ch, is_ck, is_bn in contents:
            if is_bn:
                return False
            matched_idx = -1
            for i, req in enumerate(remaining):
                if req.raw_name != raw:
                    continue
                if req.needs_chop and not is_ch:
                    continue
                if req.needs_cook and not is_ck:
                    continue
                if (not req.needs_cook) and is_ck:
                    continue
                matched_idx = i
                break
            if matched_idx < 0:
                return False
            remaining.pop(matched_idx)
        return True

    def _matches_recipe_exact(
        self, contents: List[Tuple[str, bool, bool, bool]], rec: RecipeDef
    ) -> bool:
        return len(contents) == len(rec.requirements) and self._is_valid_subset_of_recipe(contents, rec)

    def _add_ing_to_pot(self, ing: ItemTokenState, pot: ItemTokenState) -> None:
        """Insert ingredient into pot/pan/mixer/dough using exact ServerCookableContainer.CalculateCombinedCookingProgress!"""
        had_contents = len(pot.contents) > 0
        pot.contents.append((ing.name, ing.is_chopped, False, False))
        if pot.is_cookable_prep:
            # ServerCookablePreparationContainer.AddOrderContents resets cooking progress to 0 & disables throwing
            pot.cook_progress = 0.0
            pot.is_cooked = False
            pot.is_overcooked = False
            pot.is_throwable = False
        elif had_contents:
            # Exact ServerCookableContainer.cs:133 & ServerMixableContainer.cs:74:
            # (min(recipientProgress, 1.0) + 0.0) * 0.5
            if pot.has_mixer and pot.cook_step == "Mixer":
                pot.mix_progress = min(pot.mix_progress, 1.0) * 0.5
                pot.cook_progress = pot.mix_progress
                pot.is_mixed = False
            else:
                pot.cook_progress = min(pot.cook_progress, 1.0) * 0.5
            pot.is_cooked = False
            pot.is_overcooked = False
        del self._items[ing.item_id]

    def _try_combine(
        self, p_idx: int, held: ItemTokenState, target: ItemTokenState, st: StationDef
    ) -> bool:
        # Case A: held ingredient -> target pot / mixer / rolled Dough
        if held.kind == "ingredient" and target.kind == "utensil":
            if self._can_put_in_pot(held, target):
                self._add_ing_to_pot(held, target)
                self._players[p_idx].held_item_id = -1
                return True
            return False

        # Case A2: held rolled Dough (is_cookable_prep) -> target chopped topping on counter (reverse assembly!)
        if held.kind == "utensil" and held.is_cookable_prep and target.kind == "ingredient":
            if self._can_put_in_pot(target, held):
                rc = (st.row, st.col)
                if self._station_item.get(rc) == target.item_id:
                    del self._station_item[rc]
                self._add_ing_to_pot(target, held)
                return True
            return False

        # Case A3: Non-cookable PreparationContainer (Tortilla / Bun) assembly on counter (both directions + cooked utensil -> prep!)
        if target.kind == "ingredient" and target.is_prep_container and not target.is_cookable_prep:
            base_tups = list(target.contents) if target.contents else [(target.name, target.is_chopped, target.is_cooked, target.is_burned)]
            if held.kind == "ingredient" and not held.is_prep_container:
                add_tup = (held.name, held.is_chopped, held.is_cooked, held.is_burned)
                cand = base_tups + [add_tup]
                if any(self._is_valid_subset_of_recipe(cand, rec) for rec in self.level.recipes):
                    target.contents = cand
                    target.is_throwable = False
                    del self._items[held.item_id]
                    self._players[p_idx].held_item_id = -1
                    return True
            elif held.kind == "utensil" and held.is_cooked and not held.is_burned and held.contents and not self._utensil_needs_stage2(held):
                cooked_tups = [(raw, ch, True, False) for (raw, ch, _, _) in held.contents]
                cand = base_tups + cooked_tups
                if any(self._is_valid_subset_of_recipe(cand, rec) for rec in self.level.recipes):
                    target.contents = cand
                    target.is_throwable = False
                    self._clear_utensil_or_plate(held)
                    return True

        # Case B: held ingredient (or populated Tortilla/Bun) -> target clean plate
        if held.kind == "ingredient" and target.kind == "plate" and not target.is_dirty:
            tups = list(held.contents) if held.contents else [(held.name, held.is_chopped, held.is_cooked, held.is_burned)]
            if self._can_add_to_plate(tups, target):
                target.contents.extend(tups)
                del self._items[held.item_id]
                self._players[p_idx].held_item_id = -1
                return True
            return False

        # Case C: held clean plate -> target cooked pot / baked Pizza / baked Cake (SCOOP!)
        if held.kind == "plate" and not held.is_dirty and target.kind == "utensil":
            if target.is_cooked and not target.is_burned and target.contents and not self._utensil_needs_stage2(target):
                cooked_tups = [(raw, ch, True, False) for (raw, ch, _, _) in target.contents]
                if self._can_add_to_plate(cooked_tups, held):
                    held.contents.extend(cooked_tups)
                    if target.is_cookable_prep:
                        # Baked Pizza Dough is consumed onto the Plate!
                        rc = (st.row, st.col)
                        if self._station_item.get(rc) == target.item_id:
                            del self._station_item[rc]
                        del self._items[target.item_id]
                    else:
                        self._clear_utensil_or_plate(target)
                    return True
            return False

        # Case D: held cooked pot / baked Pizza / baked Cake -> target clean plate (POUR!)
        if held.kind == "utensil" and target.kind == "plate" and not target.is_dirty:
            if held.is_cooked and not held.is_burned and held.contents and not self._utensil_needs_stage2(held):
                cooked_tups = [(raw, ch, True, False) for (raw, ch, _, _) in held.contents]
                if self._can_add_to_plate(cooked_tups, target):
                    target.contents.extend(cooked_tups)
                    if held.is_cookable_prep:
                        del self._items[held.item_id]
                        self._players[p_idx].held_item_id = -1
                    else:
                        self._clear_utensil_or_plate(held)
                    return True
            return False

        # Case G: Generic 2-Stage Container Chain (e.g., mixed Mixer -> empty FryingPan / Steamer, both directions!)
        if held.kind == "utensil" and target.kind == "utensil":
            if (
                held.is_cooked and not held.is_burned and held.contents
                and not target.contents and not target.is_burned and not target.on_fire
                and target.cook_step in self._stage1_to_stage2.get(held.cook_step, ())
            ):
                target.contents = [(raw, ch, False, False) for (raw, ch, _, _) in held.contents]
                target.cook_progress = 0.0
                target.is_cooked = False
                target.is_overcooked = False
                target.is_burned = False
                self._clear_utensil_or_plate(held)
                return True
            if (
                target.is_cooked and not target.is_burned and target.contents
                and not held.contents and not held.is_burned and not held.on_fire
                and held.cook_step in self._stage1_to_stage2.get(target.cook_step, ())
            ):
                held.contents = [(raw, ch, False, False) for (raw, ch, _, _) in target.contents]
                held.cook_progress = 0.0
                held.is_cooked = False
                held.is_overcooked = False
                held.is_burned = False
                self._clear_utensil_or_plate(target)
                return True
            return False

        # Case E: held clean plate -> target ready ingredient (or populated Tortilla/Bun) on counter/board
        if held.kind == "plate" and not held.is_dirty and target.kind == "ingredient":
            tups = list(target.contents) if target.contents else [(target.name, target.is_chopped, target.is_cooked, target.is_burned)]
            if self._can_add_to_plate(tups, held):
                held.contents.extend(tups)
                rc = (st.row, st.col)
                if self._station_item.get(rc) == target.item_id:
                    del self._station_item[rc]
                del self._items[target.item_id]
                return True
            return False

        # Case F: held plate -> target clean plate (merge contents if compatible)
        if held.kind == "plate" and target.kind == "plate" and not held.is_dirty and not target.is_dirty:
            if held.contents and self._can_add_to_plate(held.contents, target):
                target.contents.extend(held.contents)
                held.contents.clear()
                return True
            if target.contents and self._can_add_to_plate(target.contents, held):
                held.contents.extend(target.contents)
                target.contents.clear()
                return True
        return False

    # ------------------------------------------------------------------
    # Use (Exact ServerFireExtinguishSpray, ServerWorkstation, ServerWashingStation)
    # ------------------------------------------------------------------
    def _update_player_use(self, p_idx: int, dt: float) -> None:
        p = self._players[p_idx]
        phys = self.level.physics
        # Case 1: Holding Fire Extinguisher -> exact ServerSprayingUtensil cone + FireExtinguishSpray.m_exinguishTime!
        if p.held_item_id != -1:
            held = self._items.get(p.held_item_id)
            if held is not None and held.kind == "extinguisher" and self._fire_cells:
                max_dist = phys.spray_distance + 0.6
                sin_half = math.sin(math.radians(phys.spray_angle_deg * 0.5))
                rate = 1.0 / max(phys.extinguish_time, 0.05)
                hit_any = False
                for frc in list(self._fire_cells.keys()):
                    flvl = self._fire_cells.get(frc, 0.0)
                    if flvl <= 0.0:
                        continue
                    fx, fz = self.level.rc_to_world(frc[0], frc[1])
                    dx, dz = fx - p.x, fz - p.z
                    if dx * dx + dz * dz >= max_dist * max_dist:
                        continue
                    dot = dx * p.fwd_x + dz * p.fwd_z
                    if dot <= 0.0 or dot >= max_dist:
                        continue
                    perp_r = dot * sin_half + 0.6
                    px_err = dx - p.fwd_x * dot
                    pz_err = dz - p.fwd_z * dot
                    if px_err * px_err + pz_err * pz_err < perp_r * perp_r:
                        hit_any = True
                        self._fire_enc_suppress[frc] = phys.fire_encourage_suppress_time
                        new_lvl = flvl - rate * dt
                        if new_lvl <= 0.0:
                            del self._fire_cells[frc]
                            self._fire_smolder.pop(frc, None)
                            st_iid = self._station_item.get(frc)
                            if st_iid is not None and st_iid in self._items:
                                self._items[st_iid].on_fire = False
                                self._items[st_iid].fire_level = 0.0
                        else:
                            self._fire_cells[frc] = new_lvl
                            st_iid = self._station_item.get(frc)
                            if st_iid is not None and st_iid in self._items:
                                self._items[st_iid].fire_level = new_lvl
                if hit_any:
                    p.is_chopping = True
            return
        st = self._find_target_station(p)
        if st is None:
            return
        rc = (st.row, st.col)
        if self._fire_cells.get(rc, 0.0) > 0.0:
            return
        st_iid = self._station_item.get(rc)
        if st_iid is None or st_iid not in self._items:
            return
        it = self._items[st_iid]

        # Chopping board (exact ServerWorkableItem -> swaps Dough into rolled CookablePreparationContainer!)
        if st.station_type == "chopping_board" and it.kind == "ingredient" and not it.is_chopped:
            props = self.level.ingredient_props.get(it.name, {})
            if props.get("choppable", False) or props.get("needs_chop", False):
                p.is_chopping = True
                stages = int(props.get("chop_stages", phys.chop_stages) or phys.chop_stages)
                total_chop_sec = max(
                    (stages - 1) * phys.chop_clip_duration * phys.chop_chops_per_slice,
                    0.4,
                )
                it.chop_progress = min(1.0, it.chop_progress + (dt * self._chop_mult) / total_chop_sec)
                if it.chop_progress >= 1.0 - 1e-5:
                    it.chop_progress = 1.0
                    it.is_chopped = True
                    it.is_throwable = bool(props.get("chopped_throwable", True))
                    if it.is_cookable_prep:
                        # Raw Dough kneaded -> rolled Pizza base (CookablePreparationContainer + CookingHandler(Oven))!
                        it.kind = "utensil"
                        it.cook_step = str(props.get("prep_cook_step") or "Oven")
                        it.cook_station_type = str(props.get("prep_cook_station") or "Oven")
                        it.cook_time = float(props.get("prep_cook_time") or 10.0)
                        it.contents = [(it.name, True, False, False)]
                        it.is_throwable = True
                return

        # Washing station
        if st.station_type == "washing" and it.is_dirty and it.plate_count > 0:
            p.is_chopping = True
            prog = self._wash_progress.get(rc, 0.0) + dt / max(self.level.physics.wash_time, 0.5)
            if prog >= 1.0:
                prog = 0.0
                # Move 1 washed clean plate to drying rack
                it.plate_count -= 1
                if it.plate_count <= 0:
                    del self._station_item[rc]
                    del self._items[it.item_id]
                elif it.plate_count == 1:
                    it.kind = "plate"
                    it.name = "DirtyPlate"
                self._spawn_clean_plate_at_drying()
            self._wash_progress[rc] = prog

    def _spawn_clean_plate_at_drying(self) -> None:
        st = self._drying_station or self._plate_return_station
        if st is None:
            return
        rc = (st.row, st.col)
        cur_id = self._station_item.get(rc)
        if cur_id is not None and cur_id in self._items and not self._items[cur_id].is_dirty:
            cur = self._items[cur_id]
            cur.plate_count += 1
            cur.kind = "clean_plate_stack"
            cur.name = "PlateStack"
        else:
            nid = self._alloc_id()
            self._items[nid] = ItemTokenState(
                item_id=nid,
                name="Plate",
                kind="plate",
                x=st.world_x,
                z=st.world_z,
                row=st.row,
                col=st.col,
                is_dirty=False,
                plate_count=1,
            )
            self._station_item[rc] = nid

    # ------------------------------------------------------------------
    # Throwing (Overcooked! 2 cross-counter throw & direct pot throw)
    # ------------------------------------------------------------------
    def _handle_throw(self, p_idx: int) -> None:
        p = self._players[p_idx]
        if p.held_item_id == -1:
            return
        held = self._items.get(p.held_item_id)
        if held is None or not held.is_throwable:
            return  # Exact Unity ThrowableItem + ServerPreparationContainer.AllowThrowing()!
        held.is_held = False
        held.held_by = -1
        held.is_flying = True
        held.x = p.x + p.fwd_x * 0.5
        held.z = p.z + p.fwd_z * 0.5
        p.held_item_id = -1
        # Horizontal throw speed (~10.5 m/s for ~0.40s = ~4.2m = 3.5 cells, matching force=18, incl=12 deg)
        speed = self.level.physics.throw_force * 0.58
        self._projectiles.append(
            _FlyingProjectile(
                item_id=held.item_id,
                vx=p.fwd_x * speed,
                vz=p.fwd_z * speed,
                flight_time=0.0,
                max_flight=0.45,
                thrower_idx=p_idx,
            )
        )

    def _update_projectiles(self, dt: float) -> None:
        if not self._projectiles:
            return
        alive: List[_FlyingProjectile] = []
        for proj in self._projectiles:
            it = self._items.get(proj.item_id)
            if it is None or not it.is_flying:
                continue
            proj.flight_time += dt
            nx = it.x + proj.vx * dt
            nz = it.z + proj.vz * dt
            nr, nc = self.level.world_to_rc(nx, nz)

            # Check catch by teammate!
            caught = False
            for other in self._players:
                if other.idx == proj.thrower_idx or other.held_item_id != -1:
                    continue
                if math.hypot(other.x - nx, other.z - nz) < 0.75:
                    it.is_flying = False
                    it.is_held = True
                    it.held_by = other.idx
                    it.x, it.z = other.x, other.z
                    it.row, it.col = other.row, other.col
                    other.held_item_id = it.item_id
                    caught = True
                    break
            if caught:
                continue

            # Check out-of-bounds or full-height wall collision
            oob = nr < 0 or nr >= self.level.height or nc < 0 or nc >= self.level.width
            hit_wall = oob or (bool(self.level.solid[nr, nc]) and not bool(self.level.counter_low[nr, nc]))
            if hit_wall or proj.flight_time >= proj.max_flight:
                # Land at last valid position / station
                it.is_flying = False
                if not hit_wall:
                    it.x, it.z = nx, nz
                    it.row, it.col = nr, nc
                self._settle_thrown_item(it)
                continue

            # Check direct throw into a pot on a cooker/counter along flight path!
            st_iid = self._station_item.get((nr, nc))
            if st_iid is not None and st_iid in self._items and proj.flight_time >= 0.08:
                target = self._items[st_iid]
                if target.kind == "utensil" and self._can_put_in_pot(it, target):
                    self._add_ing_to_pot(it, target)
                    continue

            it.x, it.z = nx, nz
            it.row, it.col = nr, nc
            alive.append(proj)
        self._projectiles = alive

    def _settle_thrown_item(self, it: ItemTokenState) -> None:
        rc = (it.row, it.col)
        st = self.level.station_by_rc.get(rc)
        if st is not None:
            st_iid = self._station_item.get(rc)
            if st_iid is not None and st_iid in self._items:
                target = self._items[st_iid]
                if target.kind == "utensil" and self._can_put_in_pot(it, target):
                    self._add_ing_to_pot(it, target)
                    return
                if target.kind == "plate" and not target.is_dirty:
                    tup = (it.name, it.is_chopped, it.is_cooked, it.is_burned)
                    if self._can_add_to_plate([tup], target):
                        target.contents.append(tup)
                        del self._items[it.item_id]
                        return
            elif st.station_type in ("counter", "chopping_board", "crate", "conveyor"):
                it.x, it.z = st.world_x, st.world_z
                self._station_item[rc] = it.item_id
                return
        # Walkable floor (including open dynamic bridge): item rests on floor (pickable by either chef)
        if 0 <= rc[0] < self.level.height and 0 <= rc[1] < self.level.width and not self._solid_rows[rc[0]][rc[1]]:
            return
        # Unwalkable chasm/river/outer void: item falls into abyss and is destroyed (faithful OC2!)
        self._items.pop(it.item_id, None)

    def _utensil_needs_stage2(self, pot: ItemTokenState) -> bool:
        """True iff pot is a Stage-1 vessel (e.g. Mixer) whose contents require a Stage-2 cook_step_2 (e.g. Oven)."""
        s2_targets = self._stage1_to_stage2.get(pot.cook_step)
        if not s2_targets or not pot.contents:
            return False
        raws = {c[0] for c in pot.contents}
        for rec in self.level.recipes:
            for req in rec.requirements:
                if req.raw_name in raws and req.cook_step == pot.cook_step and req.cook_step_2:
                    return True
        return False

    # ------------------------------------------------------------------
    # Cookers, Delivery, Orders, Plate Returns (exact Assembly-CSharp formulas)
    # ------------------------------------------------------------------
    def _utensil_is_complete_recipe_group(self, pot: ItemTokenState) -> bool:
        """True iff pot.contents completes a full required cooked-ingredient multiset for some recipe."""
        c_step = pot.cook_step or "Pot"
        cap = self._max_items_by_step.get(c_step, self._max_pot_items)
        if cap <= 1:
            return len(pot.contents) >= 1
        valid_sets = self._complete_multisets_by_step.get(c_step)
        if not valid_sets:
            return len(pot.contents) >= cap
        cur = tuple(sorted(c[0] for c in pot.contents))
        return cur in valid_sets

    def _update_cookers(self, dt: float) -> None:
        for rc, iid in list(self._station_item.items()):
            st = self.level.station_by_rc.get(rc)
            if st is None or st.station_type != "cooker":
                continue
            if self._fire_cells.get(rc, 0.0) > 0.0:
                continue
            pot = self._items.get(iid)
            if pot is None or pot.kind != "utensil" or not pot.contents or pot.is_burned or pot.is_overmixed:
                continue

            st_ct = (st.cooker_type or "").strip()

            # 1) ServerMixingStation: mixes MixableContainer (utensil_mixer_01); OverMixed ruins WITHOUT catching fire!
            if st_ct == "Mixer" or (not st_ct and pot.has_mixer and pot.cook_step == "Mixer"):
                if not pot.has_mixer:
                    continue
                is_complete = self._utensil_is_complete_recipe_group(pot)
                cap = self._max_items_by_step.get("Mixer", self._max_pot_items)
                if not is_complete:
                    max_partial = min(0.92, len(pot.contents) / max(cap, 1))
                    if pot.mix_progress < max_partial:
                        pot.mix_progress = min(max_partial, pot.mix_progress + (dt * self._cook_mult) / max(pot.mix_time, 1e-3))
                    pot.cook_step = "Mixer"
                    pot.cook_progress = pot.mix_progress
                    pot.is_mixed = False
                    pot.is_cooked = False
                    pot.is_overcooked = False
                    continue
                pot.cook_step = "Mixer"
                pot.mix_progress += (dt * self._cook_mult) / max(pot.mix_time, 1e-3)
                pot.cook_progress = pot.mix_progress
                if pot.mix_progress >= 1.0:
                    pot.is_mixed = True
                    pot.is_cooked = True
                if pot.mix_progress > self.level.physics.overcook_multiplier:
                    pot.is_overcooked = True
                if pot.mix_progress > self.level.physics.burn_multiplier:
                    # Exact ServerMixingStation.cs:58-61: OverMixed stops mixer & ruins batter WITHOUT fire!
                    pot.is_overmixed = True
                    pot.is_burned = True
                    pot.is_overcooked = False
                continue

            # 2) ServerCookingStation (Hob, Oven, DeepFatFryer): verify station type matches vessel!
            if st_ct == "Oven":
                if pot.has_oven_cooker:
                    # Dual-handler Cake Mixer bowl placed into Oven: requires is_mixed first!
                    if not pot.is_mixed or pot.is_overmixed:
                        continue
                    if pot.cook_step != "Oven":
                        pot.cook_step = "Oven"
                        pot.cook_progress = 0.0
                        pot.is_cooked = False
                        pot.is_overcooked = False
                        pot.is_burned = False
                elif not (pot.is_cookable_prep or pot.cook_step == "Oven"):
                    continue
            elif st_ct == "DeepFatFryer":
                if pot.cook_step != "DeepFatFryer":
                    continue
            elif st_ct == "Hob":
                if pot.cook_step not in ("Pot", "FryingPan", "Steamer"):
                    continue

            c_step = pot.cook_step or "Pot"
            cap = self._max_items_by_step.get(c_step, self._max_pot_items)
            is_complete = self._utensil_is_complete_recipe_group(pot)
            if not is_complete:
                # ServerCookingStation.CanCook: MixedCompositeAssembledNode in Oven/Pan/Steamer won't cook unless valid recipe!
                if pot.has_oven_cooker and st_ct == "Oven":
                    continue
                max_partial = min(0.92, len(pot.contents) / max(cap, 1))
                if pot.cook_progress < max_partial:
                    pot.cook_progress = min(max_partial, pot.cook_progress + (dt * self._cook_mult) / max(pot.cook_time, 1e-3))
                pot.is_cooked = False
                pot.is_overcooked = False
                continue

            pot.cook_progress += (dt * self._cook_mult) / max(pot.cook_time, 1e-3)
            if pot.cook_progress >= 1.0:
                pot.is_cooked = True
            if pot.cook_progress > self.level.physics.overcook_multiplier:
                pot.is_overcooked = True
            if pot.cook_progress > self.level.physics.burn_multiplier:
                pot.is_burned = True
                pot.is_overcooked = False
                if self._enable_fire and st.is_flammable:
                    pot.on_fire = True
                    pot.fire_level = 1.0
                    self._fire_cells[rc] = 1.0
                    self._fire_smolder.pop(rc, None)

    def _update_fires(self, dt: float) -> None:
        """Exact ServerFlammable.cs:349-474 & FireConfigData simultaneous 4-way additive fire spread + recovery!"""
        phys = self.level.physics
        flam_t = max(phys.fire_flammability_time, 0.5)
        rec_t = max(phys.fire_recovery_time, 0.5)
        cd_t = max(phys.fire_cooldown_time, 0.2)
        cd_sup = phys.fire_cooldown_suppress_time

        # Tick suppression timers
        for rc in list(self._fire_enc_suppress.keys()):
            nv = self._fire_enc_suppress[rc] - dt
            if nv <= 0.0:
                del self._fire_enc_suppress[rc]
            else:
                self._fire_enc_suppress[rc] = nv
        for rc in list(self._fire_cd_suppress.keys()):
            nv = self._fire_cd_suppress[rc] - dt
            if nv <= 0.0:
                del self._fire_cd_suppress[rc]
            else:
                self._fire_cd_suppress[rc] = nv

        # Every active burning tile simultaneously encourages ALL 4 cardinal flammable neighbors (m_fireSpreadRadius = 1.5m vs 1.2m cell)!
        enc_counts: Dict[Tuple[int, int], int] = {}
        for rc in list(self._fire_cells.keys()):
            if self._fire_cells.get(rc, 0.0) <= 0.0:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nrc = (rc[0] + dr, rc[1] + dc)
                if nrc in self._fire_cells:
                    continue
                st = self.level.station_by_rc.get(nrc)
                if st is None or not st.is_flammable:
                    continue
                # Fire extinguishers are fireproof (ServerFireExtinguishSpray)
                occ_iid = self._station_item.get(nrc)
                if occ_iid is not None and occ_iid in self._items and self._items[occ_iid].kind == "extinguisher":
                    continue
                enc_counts[nrc] = enc_counts.get(nrc, 0) + 1

        # Apply additive encouragement velocity = (num_burning_neighbors / FlammabilityTime)
        for nrc, cnt in enc_counts.items():
            if self._fire_enc_suppress.get(nrc, 0.0) > 0.0:
                continue
            self._fire_cd_suppress[nrc] = cd_sup
            val = self._fire_smolder.get(nrc, 0.0) + (cnt / flam_t) * dt
            if val >= 1.0:
                self._fire_smolder.pop(nrc, None)
                self._fire_cells[nrc] = 1.0
                st_iid = self._station_item.get(nrc)
                if st_iid is not None and st_iid in self._items:
                    self._items[st_iid].on_fire = True
                    self._items[st_iid].fire_level = 1.0
            else:
                self._fire_smolder[nrc] = val

        # Active fires partially sprayed recover at 1 / FireRecoveryTime once suppression expires
        for rc in list(self._fire_cells.keys()):
            flvl = self._fire_cells[rc]
            if flvl < 1.0 and self._fire_enc_suppress.get(rc, 0.0) <= 0.0:
                nlvl = min(1.0, flvl + dt / rec_t)
                self._fire_cells[rc] = nlvl
                st_iid = self._station_item.get(rc)
                if st_iid is not None and st_iid in self._items:
                    self._items[st_iid].fire_level = nlvl

        # Unignited smoldering cells cool down when not encouraged
        for rc in list(self._fire_smolder.keys()):
            if rc in enc_counts or self._fire_cd_suppress.get(rc, 0.0) > 0.0:
                continue
            nv = self._fire_smolder[rc] - dt / cd_t
            if nv <= 0.0:
                del self._fire_smolder[rc]
            else:
                self._fire_smolder[rc] = nv

    def _update_conveyors(self, dt: float) -> None:
        if not self._conveyor_next:
            return
        step_period = 1.0 / max(getattr(self, "_conveyor_speed", 1.0), 0.25)
        self._conveyor_timer += dt
        if self._conveyor_timer < step_period:
            return
        self._conveyor_timer -= step_period
        moves: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
        for src, dst in self._conveyor_next.items():
            iid = self._station_item.get(src)
            if iid is not None and dst not in self._station_item and self._fire_cells.get(src, 0.0) <= 0.0:
                moves.append((src, dst, iid))
        occupied_dsts = set()
        for src, dst, iid in moves:
            if dst in occupied_dsts or dst in self._station_item:
                continue
            del self._station_item[src]
            self._station_item[dst] = iid
            occupied_dsts.add(dst)
            it = self._items[iid]
            wx, wz = self.level.rc_to_world(dst[0], dst[1])
            it.row, it.col = dst
            it.x, it.z = wx, wz

    def _update_auto_spawners(self, dt: float) -> None:
        """TriggerAttachedSpawn conveyor ingredient spawners (s_sushi_4_1, s_sushi_5_1, s_city_h8)."""
        self._auto_spawn_timer -= dt
        if self._auto_spawn_timer > 0.0:
            return
        self._auto_spawn_timer = 2.4
        for idx, asp in enumerate(self.level.auto_spawners):
            rc = asp["rc"]
            if rc in self._station_item or self._fire_cells.get(rc, 0.0) > 0.0:
                continue
            prefabs = asp.get("prefabs") or []
            if not prefabs:
                continue
            if asp.get("spawn_in_order"):
                chosen = prefabs[self._auto_spawn_idx[idx] % len(prefabs)]
                self._auto_spawn_idx[idx] += 1
            else:
                chosen = prefabs[int(self.rng.integers(0, len(prefabs)))]
            nm = str(chosen["name"])
            props = self.level.ingredient_props.get(nm, {})
            wx, wz = self.level.rc_to_world(rc[0], rc[1])
            nid = self._alloc_id()
            self._items[nid] = ItemTokenState(
                item_id=nid,
                name=nm,
                kind="ingredient",
                x=wx,
                z=wz,
                row=rc[0],
                col=rc[1],
                is_throwable=bool(props.get("throwable", True)),
                is_prep_container=bool(props.get("is_prep", False)),
                is_cookable_prep=bool(props.get("is_cookable_prep", False)),
            )
            self._station_item[rc] = nid

    def _calculate_tip(self, pct_remaining: float) -> int:
        best_pct = -1.0
        best_score = 0
        for tb in self.level.tip_boundaries:
            if tb.pct < pct_remaining and tb.pct > best_pct:
                best_pct = tb.pct
                best_score = tb.score
        return best_score

    def _deliver_plate(self, p_idx: int, plate: ItemTokenState) -> None:
        # Find matching active order with lowest remaining time (ServerOrderControllerBase.FindBestOrderForRecipe)
        best_idx = -1
        best_rem = 1e9
        for i, o in enumerate(self._orders):
            rec = self._recipe_by_name.get(o.recipe_name)
            if rec is not None and self._matches_recipe_exact(plate.contents, rec):
                if o.remaining < best_rem:
                    best_rem = o.remaining
                    best_idx = i

        if best_idx >= 0:
            order = self._orders.pop(best_idx)
            rec = self._recipe_by_name[order.recipe_name]
            pct = max(0.0, min(1.0, order.remaining / max(order.lifetime, 1e-3)))
            raw_tip = self._calculate_tip(pct)
            tip_score = raw_tip * max(self._multiplier, 1)
            self._base_score += rec.score
            self._tips += tip_score
            self._score = self._base_score + self._tips - self._deductions
            self._deliveries += 1
            if best_idx == 0:
                self._combo += 1
                if self._multiplier < 4:
                    self._multiplier += 1
            else:
                self._multiplier = 0
                self._combo = 0
            # Re-tag combo head
            for idx, o in enumerate(self._orders):
                o.is_combo_head = (idx == 0)
        else:
            # Failed delivery resets combo & multiplier
            self._multiplier = 0
            self._combo = 0

        # Consume plate & enqueue return after plate_return_time
        del self._items[plate.item_id]
        self._players[p_idx].held_item_id = -1
        self._plate_return_timers.append(self.level.plate_return_time)

    def _update_plate_returns(self, dt: float) -> None:
        if not self._plate_return_timers:
            return
        still: List[float] = []
        for t in self._plate_return_timers:
            nt = t - dt
            if nt <= 0.0:
                self._spawn_returned_plate()
            else:
                still.append(nt)
        self._plate_return_timers = still

    def _spawn_returned_plate(self) -> None:
        st = self._plate_return_station
        if st is None:
            return
        rc = (st.row, st.col)
        dirty = self._has_washing
        cur_id = self._station_item.get(rc)
        if cur_id is not None and cur_id in self._items:
            cur = self._items[cur_id]
            if cur.kind in ("plate", "clean_plate_stack", "dirty_plate_stack") and cur.is_dirty == dirty:
                cur.plate_count += 1
                cur.kind = "dirty_plate_stack" if dirty else "clean_plate_stack"
                cur.name = "DirtyPlateStack" if dirty else "PlateStack"
                return
        nid = self._alloc_id()
        self._items[nid] = ItemTokenState(
            item_id=nid,
            name="DirtyPlate" if dirty else "Plate",
            kind="dirty_plate_stack" if dirty else "plate",
            x=st.world_x,
            z=st.world_z,
            row=st.row,
            col=st.col,
            is_dirty=dirty,
            plate_count=1,
        )
        self._station_item[rc] = nid

    def _add_order(self, rec: RecipeDef) -> None:
        oid = self._next_order_id
        self._next_order_id += 1
        self._orders.append(
            OrderSnapshot(
                order_id=oid,
                recipe_name=rec.name,
                remaining=self.level.order_lifetime,
                lifetime=self.level.order_lifetime,
                is_combo_head=(len(self._orders) == 0),
            )
        )

    def _spawn_random_order(self) -> None:
        if not self.level.recipes:
            return
        idx = int(self.rng.choice(len(self.level.recipes), p=self._recipe_weights))
        self._add_order(self.level.recipes[idx])

    def _update_orders(self, dt: float) -> None:
        for o in self._orders:
            o.remaining -= dt
            if o.remaining <= 0.0:
                # Exact ServerKitchenFlowControllerBase.OnOrderExpired
                self._deductions += self.level.timeout_penalty
                self._score = self._base_score + self._tips - self._deductions
                self._multiplier = 0
                self._combo = 0
                o.remaining = o.lifetime
        self._order_spawn_timer -= dt
        if len(self._orders) < self.level.max_orders and (
            self._order_spawn_timer < 0.0 or len(self._orders) < 2
        ):
            self._spawn_random_order()
            self._order_spawn_timer = self.level.time_between_orders
        for idx, o in enumerate(self._orders):
            o.is_combo_head = (idx == 0)

    # ------------------------------------------------------------------
    # Snapshot Export (identical to OC2RealEnv!)
    # ------------------------------------------------------------------
    def get_snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            scene=self.level.scene,
            time_elapsed=self._time_elapsed,
            time_limit=self.level.time_limit,
            time_remaining=max(self.level.time_limit - self._time_elapsed, 0.0),
            score=self._score,
            base_score=self._base_score,
            tips=self._tips,
            deductions=self._deductions,
            multiplier=self._multiplier,
            combo=self._combo,
            deliveries=self._deliveries,
            players=list(self._players),
            items=list(self._items.values()),
            orders=list(self._orders),
            pending_plate_returns=len(self._plate_return_timers),
            in_round=(self._time_elapsed < self.level.time_limit),
            fire_cells=dict(self._fire_cells),
            topology_mode=self._topology_mode,
        )
