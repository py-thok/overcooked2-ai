"""Level-agnostic, Unbiased Pure-Geometry Pointer Executor (shared by ECSFastSim & OC2RealEnv).

Zero asymmetric human rules or task heuristics:
  - Pure all-pairs BFS shortest walkable path navigation + smooth corridor centering + travelator feedforward
  - Supports cross-river / split-island THROW_AT by navigating to the closest walkable bank cell
    aligned within throw range of an unreachable target across a river/counter divider!
  - Supports firefighting WORK when holding an extinguisher facing an active fire cell!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from oc2_rl.core.schema import LevelSpec, PlayerSnapshot, StateSnapshot


# Cardinal step vectors matching level_graph.compute_all_pairs_bfs:
# 0=stay, 1=N(dr=-1,dc=0 -> dz=+1), 2=S(dr=+1,dc=0 -> dz=-1), 3=W(dc=-1 -> dx=-1), 4=E(dc=+1 -> dx=+1)
_STEP_DRC = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
_STEP_WORLD = ((0.0, 0.0), (0.0, 1.0), (0.0, -1.0), (-1.0, 0.0), (1.0, 0.0))

SKILL_INTERACT = 0   # Go adjacent to target cell, face it, press interact
SKILL_WORK = 1       # Go adjacent to chopping board / sink / burning cell, face it, hold use
SKILL_THROW_AT = 2   # Walk to aligned throw bank cell facing target (within throw range), press throw
SKILL_WAIT = 3       # Stand still


def _get_bfs_tables(level: LevelSpec, topology_mode: int = 0):
    if level.walk_dist_modes is not None and level.next_step_modes is not None:
        m = 1 if (topology_mode and len(level.walk_dist_modes) > 1) else 0
        return level.walk_dist_modes[m], level.next_step_modes[m]
    return level.walk_dist, level.next_step


def _is_cell_walkable(level: LevelSpec, r: int, c: int, topology_mode: int = 0) -> bool:
    if not (0 <= r < level.height and 0 <= c < level.width):
        return False
    if level.walkable[r, c]:
        return True
    if topology_mode and level.bridge_cells and (r, c) in level.bridge_cells:
        return True
    return False


def best_stand_cell(
    level: LevelSpec,
    player_rc: Tuple[int, int],
    target_rc: Tuple[int, int],
    avoid_rc: Optional[Tuple[int, int]] = None,
    topology_mode: int = 0,
) -> Optional[Tuple[int, int]]:
    """Find shortest-path reachable walkable stand cell adjacent to (or on) target_rc."""
    pr, pc = player_rc
    tr, tc = target_rc
    st = level.station_by_rc.get((tr, tc))
    candidates: List[Tuple[int, int]] = []
    if st is not None and st.stand_cells:
        candidates = list(st.stand_cells)
        if topology_mode and level.bridge_cells:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = tr + dr, tc + dc
                if (nr, nc) in level.bridge_cells and (nr, nc) not in candidates:
                    candidates.append((nr, nc))
    else:
        if _is_cell_walkable(level, tr, tc, topology_mode):
            candidates.append((tr, tc))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = tr + dr, tc + dc
            if _is_cell_walkable(level, nr, nc, topology_mode):
                candidates.append((nr, nc))

    walk_dist, _ = _get_bfs_tables(level, topology_mode)
    if not candidates or walk_dist is None:
        return None

    best_rc = None
    best_cost = 1e9
    for sr, sc in candidates:
        d = float(walk_dist[pr, pc, sr, sc])
        if not np.isfinite(d):
            continue
        # Slight physical preference for static floor over moving belt when standing to interact/chop
        tv = level.travelator_vel[sr, sc]
        trav_pen = 4.0 if (tv[0] * tv[0] + tv[1] * tv[1] > 0.01) else 0.0
        # Mild avoidance of exact cell occupied by partner
        partner_pen = 2.0 if (avoid_rc is not None and (sr, sc) == avoid_rc) else 0.0
        if d + trav_pen + partner_pen < best_cost:
            best_cost = d + trav_pen + partner_pen
            best_rc = (sr, sc)
    return best_rc


def best_throw_origin_cell(
    level: LevelSpec,
    player_rc: Tuple[int, int],
    target_rc: Tuple[int, int],
    max_throw_cells: int = 4,
    topology_mode: int = 0,
) -> Optional[Tuple[int, int]]:
    """Find closest reachable walkable cell along same row/col (or clear line) within throw range of target_rc.

    Works identically whether target_rc is on the same island OR across an unwalkable river/chasm!
    """
    walk_dist, _ = _get_bfs_tables(level, topology_mode)
    if walk_dist is None:
        return None
    pr, pc = player_rc
    tr, tc = target_rc
    best_rc = None
    best_cost = 1e9

    # Check cardinal lines from target_rc out to max_throw_cells (cleanest throw trajectories in OC2)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        blocked = False
        for dist_cells in range(1, max_throw_cells + 1):
            cr = tr + dr * dist_cells
            cc = tc + dc * dist_cells
            if not (0 <= cr < level.height and 0 <= cc < level.width):
                break
            if _is_cell_walkable(level, cr, cc, topology_mode):
                if not blocked and dist_cells >= 1:
                    wd = float(walk_dist[pr, pc, cr, cc])
                    if np.isfinite(wd):
                        # Prefer minimal walking + crisp 2-3 cell throw distance
                        cost = wd + 0.25 * abs(dist_cells - 2.5)
                        if cost < best_cost:
                            best_cost = cost
                            best_rc = (cr, cc)
            else:
                # Can only throw across low counters / river chasms (`counter_low == True`)
                if level.solid[cr, cc] and not level.counter_low[cr, cc]:
                    blocked = True
                    break
    return best_rc


def min_walk_distance_to_cell(
    level: LevelSpec,
    player_rc: Tuple[int, int],
    target_rc: Tuple[int, int],
    topology_mode: int = 0,
) -> float:
    """Exact shortest walkable grid distance from player_rc to interact with target_rc."""
    walk_dist, _ = _get_bfs_tables(level, topology_mode)
    if walk_dist is None:
        return float(abs(player_rc[0] - target_rc[0]) + abs(player_rc[1] - target_rc[1]))
    pr, pc = player_rc
    tr, tc = target_rc
    st = level.station_by_rc.get((tr, tc))
    if st is not None and st.stand_cells:
        return min(float(walk_dist[pr, pc, sr, sc]) for (sr, sc) in st.stand_cells)
    if _is_cell_walkable(level, tr, tc, topology_mode):
        return float(walk_dist[pr, pc, tr, tc])
    best = float("inf")
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = tr + dr, tc + dc
        if _is_cell_walkable(level, nr, nc, topology_mode):
            d = float(walk_dist[pr, pc, nr, nc])
            if d < best:
                best = d
    return best


def _steer_bfs(
    level: LevelSpec,
    p: PlayerSnapshot,
    sr: int,
    sc: int,
    partner_rc: Optional[Tuple[int, int]],
    allow_dash: bool,
    topology_mode: int = 0,
) -> Tuple[Dict[str, Any], bool]:
    """Pure-geometry BFS waypoint steering with lateral corridor centering & travelator feedforward."""
    idle = {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False}
    walk_dist, next_step = _get_bfs_tables(level, topology_mode)
    assert next_step is not None and walk_dist is not None
    step_idx = int(next_step[p.row, p.col, sr, sc])
    if step_idx <= 0:
        return idle, True
    dr, dc = _STEP_DRC[step_idx]
    nr, nc = p.row + dr, p.col + dc

    # Symmetric dynamic local detour if partner directly blocks the next cell
    if partner_rc is not None and (nr, nc) == partner_rc:
        best_alt = None
        best_alt_d = 1e9
        for alt_idx in (1, 2, 3, 4):
            adr, adc = _STEP_DRC[alt_idx]
            ar, ac = p.row + adr, p.col + adc
            if _is_cell_walkable(level, ar, ac, topology_mode) and (ar, ac) != partner_rc:
                ad = float(walk_dist[ar, ac, sr, sc])
                if ad < best_alt_d:
                    best_alt_d = ad
                    best_alt = (ar, ac)
        if best_alt is not None and best_alt_d < float(walk_dist[p.row, p.col, sr, sc]) + 3.0:
            nr, nc = best_alt

    wx, wz = level.rc_to_world(nr, nc)
    next2_idx = int(next_step[nr, nc, sr, sc])
    straight_run = (next2_idx == step_idx) and (float(walk_dist[p.row, p.col, sr, sc]) >= 3.0)
    dx = wx - p.x
    dz = wz - p.z
    if dr != 0 and abs(dx) > 0.16:
        dx *= 3.5
    elif dc != 0 and abs(dz) > 0.16:
        dz *= 3.5
    d = math.hypot(dx, dz)
    des_vx, des_vz = _STEP_WORLD[step_idx] if d < 1e-4 else (dx / d, dz / d)

    # Travelator velocity feedforward
    tvx = float(level.travelator_vel[p.row, p.col, 0])
    tvz = float(level.travelator_vel[p.row, p.col, 1])
    if abs(tvx) > 0.05 or abs(tvz) > 0.05:
        spd = max(level.physics.run_speed, 1.0)
        cvx = des_vx * spd - tvx
        cvz = des_vz * spd - tvz
        cd = math.hypot(cvx, cvz)
        if cd > 1e-4:
            des_vx, des_vz = cvx / cd, cvz / cd
    mv = (des_vx, des_vz)

    use_dash = False
    perp_err = abs(wx - p.x) if dr != 0 else abs(wz - p.z)
    if allow_dash and straight_run and perp_err < 0.25 and p.dash_cd <= 0.01:
        if mv[0] * p.fwd_x + mv[1] * p.fwd_z > 0.90:
            use_dash = True

    return {
        "move": mv,
        "interact": False,
        "use": False,
        "dash": use_dash,
        "throw": False,
    }, False


def compute_skill_micro_action(
    level: LevelSpec,
    state: StateSnapshot,
    player_idx: int,
    target_rc: Tuple[int, int],
    skill_op: int,
    allow_dash: bool = True,
) -> Tuple[Dict[str, Any], bool]:
    """Compute one low-level micro-action for player_idx pursuing (target_rc, skill_op)."""
    idle = {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False}
    if skill_op == SKILL_WAIT or player_idx >= len(state.players):
        return idle, True

    p: PlayerSnapshot = state.players[player_idx]
    partner_rc = None
    for other in state.players:
        if other.idx != player_idx:
            partner_rc = (other.row, other.col)
            break

    topo_mode = int(getattr(state, "topology_mode", 0))
    tr, tc = target_rc
    st = level.station_by_rc.get((tr, tc))
    tx, tz = (st.world_x, st.world_z) if st is not None else level.rc_to_world(tr, tc)

    # --- SKILL_THROW_AT: works seamlessly across rivers & split islands! ---
    if skill_op == SKILL_THROW_AT:
        origin = best_throw_origin_cell(level, (p.row, p.col), (tr, tc), max_throw_cells=4, topology_mode=topo_mode)
        if origin is None:
            return idle, True
        sr, sc = origin
        if (p.row, p.col) == (sr, sc):
            dx = tx - p.x
            dz = tz - p.z
            dist = math.hypot(dx, dz)
            if dist > 1e-4:
                ndx, ndz = dx / dist, dz / dist
                dot = ndx * p.fwd_x + ndz * p.fwd_z
                if dot >= 0.92:
                    return {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": True}, True
                return {"move": (ndx * 0.25, ndz * 0.25), "interact": False, "use": False, "dash": False, "throw": False}, False
            return idle, True
        return _steer_bfs(level, p, sr, sc, partner_rc, allow_dash, topology_mode=topo_mode)

    # --- SKILL_INTERACT / SKILL_WORK ---
    # Special pure-geometry handling for loose floor items (st is None):
    # Walk directly onto the floor cell and interact cleanly without full-speed overshoot!
    if st is None and skill_op == SKILL_INTERACT:
        dist_to_target = math.hypot(tx - p.x, tz - p.z)
        if dist_to_target <= 0.55:
            return {"move": (0.0, 0.0), "interact": True, "use": False, "dash": False, "throw": False}, True
        if (p.row, p.col) == (tr, tc) or dist_to_target <= 1.25:
            dx = tx - p.x
            dz = tz - p.z
            d = max(dist_to_target, 1e-4)
            ndx, ndz = dx / d, dz / d
            # Proportional approach speed (never overshoots past the floor item!)
            spd_frac = min(0.85, max(0.25, d / 1.2))
            return {"move": (ndx * spd_frac, ndz * spd_frac), "interact": False, "use": False, "dash": False, "throw": False}, False
        return _steer_bfs(level, p, tr, tc, partner_rc, allow_dash, topology_mode=topo_mode)

    # Station interaction: navigate adjacent & face target
    stand = best_stand_cell(level, (p.row, p.col), (tr, tc), avoid_rc=partner_rc, topology_mode=topo_mode)
    if stand is None:
        return idle, True
    sr, sc = stand
    sx, sz = level.rc_to_world(sr, sc)

    dist_to_target = math.hypot(tx - p.x, tz - p.z)
    contact_dist = 1.48 if (st is not None and st.station_type == "serving") else 1.18
    # Real OC2 FireExtinguishSpray cone reaches 4.0m (+0.6m radius)!
    if skill_op == SKILL_WORK and state.fire_cells.get((tr, tc), 0.0) > 0.0:
        contact_dist = 2.40
    in_reach = ((p.row, p.col) == (sr, sc)) and (dist_to_target <= contact_dist)

    if in_reach:
        dx = tx - p.x
        dz = tz - p.z
        d = math.hypot(dx, dz)
        if d > 1e-4:
            ndx, ndz = dx / d, dz / d
            if ndx * p.fwd_x + ndz * p.fwd_z < 0.85:
                # Gentle turn-in-place speed (prevents overshooting out of stand cell!)
                return {"move": (ndx * 0.35, ndz * 0.35), "interact": False, "use": False, "dash": False, "throw": False}, False
        if skill_op == SKILL_WORK:
            return {"move": (0.0, 0.0), "interact": False, "use": True, "dash": False, "throw": False}, False
        return {"move": (0.0, 0.0), "interact": True, "use": False, "dash": False, "throw": False}, True

    if (p.row, p.col) == (sr, sc):
        aim_x = sx + (tx - sx) * 0.22
        aim_z = sz + (tz - sz) * 0.22
        dx = aim_x - p.x
        dz = aim_z - p.z
        d = math.hypot(dx, dz)
        if d > 1e-4:
            return {"move": (dx / d, dz / d), "interact": False, "use": False, "dash": False, "throw": False}, False
        return idle, False

    return _steer_bfs(level, p, sr, sc, partner_rc, allow_dash, topology_mode=topo_mode)
