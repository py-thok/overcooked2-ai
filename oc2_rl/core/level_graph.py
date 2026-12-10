"""Level-agnostic kitchen map & recipe graph builder.

Reads ANY exported real level directory (stations.json + levelinfo.json + init_state.json)
and constructs a unified LevelSpec with:
- Zero hardcoded coordinates, station names, or recipe IDs
- Exact walkability, solid obstacles, low counters (throwable over), and travelator velocities
- Precomputed all-pairs shortest walkable path distances & next-step lookup (BFS)
- Generic recursive recipe tree parser -> per-ingredient processing flags (needs_chop, needs_cook)
"""
from __future__ import annotations

import json
import os
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from oc2_rl.core.schema import (
    IngredientReq,
    LevelSpec,
    PhysicsParams,
    RecipeDef,
    StationDef,
    TipBoundary,
    canonical_cook_step,
)


# Canonicalize ingredient / item names across crates, items, and OrderDefinitionNodes
def canonical_ingredient_name(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = raw.strip()
    # Strip prefixes like "Chopped", "Cooked", "Boiled", "Fried", "Raw", "Burnt", "Steamed", "Uncooked", "Stew", "Pasta"
    for prefix in ("Chopped", "Cooked", "Boiled", "Fried", "Steamed", "Burnt", "Raw", "Sliced", "Diced", "Uncooked", "Stew"):
        if s.startswith(prefix) and len(s) > len(prefix):
            s = s[len(prefix):]
    # Remove trailing clone/index artifacts
    if "(" in s:
        s = s.split("(")[0].strip()
    if s.endswith("_Raw"):
        s = s[:-4]
    # Normalize common Overcooked! 2 prefab vs OrderNode naming variations
    aliases = {
        "Nori": "Seaweed",
        "Rice": "SushiRice",
        "Fish": "SushiFish",
        "Prawn": "SushiPrawn",
        "Shrimp": "SushiPrawn",
        "PastaTomato": "Tomato",
    }
    return aliases.get(s, s)


def parse_recipe_tree(
    node: Dict[str, Any],
    cook_step: str = "",
    cook_step_2: str = "",
    choppable_hints: Optional[Set[str]] = None,
) -> List[IngredientReq]:
    """Recursively flatten an Overcooked! 2 OrderDefinitionNode tree into leaf IngredientReqs.

    Supports arbitrary 1-stage and 2-stage nested Cook nodes (e.g. Oven(Mixer(Flour, Egg)) ->
    cook_step='Mixer', cook_step_2='Oven') with zero recipe hardcoding!
    """
    if not node:
        return []
    ntype = node.get("type", "")
    name = node.get("name", "")
    children = node.get("children") or []

    if ntype in ("CookedCompositeOrderNode", "MixedCompositeOrderNode"):
        default_step = "Mixer" if ntype == "MixedCompositeOrderNode" else (cook_step or "Pot")
        step = canonical_cook_step(node.get("cooking_step") or default_step)
        if cook_step and step != cook_step:
            # Outer node was `cook_step` (stage 2, e.g. Oven/FryingPan/Steamer), inner node is `step` (stage 1, e.g. Mixer)
            s1, s2 = step, cook_step
        else:
            s1, s2 = step, cook_step_2
        out: List[IngredientReq] = []
        for ch in children:
            out.extend(parse_recipe_tree(ch, cook_step=s1, cook_step_2=s2, choppable_hints=choppable_hints))
        return out

    if children:
        out = []
        for ch in children:
            out.extend(parse_recipe_tree(ch, cook_step=cook_step, cook_step_2=cook_step_2, choppable_hints=choppable_hints))
        return out

    # Leaf IngredientOrderNode
    raw = canonical_ingredient_name(name)
    needs_cook = bool(cook_step)
    needs_chop = False
    if choppable_hints is not None and raw in choppable_hints:
        needs_chop = True
    return [
        IngredientReq(
            raw_name=raw,
            needs_chop=needs_chop,
            needs_cook=needs_cook,
            cook_step=cook_step,
            cook_step_2=cook_step_2,
        )
    ]


# Ingredients in Overcooked! 2 whose raw crate prefab carries WorkableItem (requires chopping).
# Used as fallback when a level hasn't yet spawned a workable item in init_state.json;
# dynamically augmented by any item observed with work_stages > 1 in live states!
KNOWN_CHOPPABLE_RAW: Set[str] = {
    "Cucumber",
    "SushiFish",
    "SushiPrawn",
    "Lettuce",
    "Tomato",
    "Onion",
    "Carrot",
    "Mushroom",
    "Potato",
    "BurritoMeat",
    "BurritoChicken",
    "NuggetChicken",
    "Meat",
    "Beef",
    "Chicken",
    "Cheese",
    "Pepperoni",
    "Dough",
    "Sausage",
    "Cabbage",
    "Pineapple",
    "Strawberry",
    "Chocolate",
    "Honey",
    "Honeycomb",
}


def compute_all_pairs_bfs(
    walkable: np.ndarray,
    portal_pairs: Optional[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact shortest-path grid distances and first-step actions for all walkable cells.

    Supports optional bidirectional topological shortcut edges (`portal_pairs`), allowing chefs
    to naturally navigate across disconnected rooms via portals using pure graph shortest paths.

    Returns:
      dist: float32 (H, W, H, W), inf if unreachable
      next_step: int8 (H, W, H, W), index into DIRS = [(0,0),(-1,0),(1,0),(0,-1),(0,1)]
                 where next_step[r1, c1, r2, c2] is the first move from (r1,c1) toward (r2,c2).
    """
    H, W = walkable.shape
    dist = np.full((H, W, H, W), np.inf, dtype=np.float32)
    next_step = np.full((H, W, H, W), -1, dtype=np.int8)
    # Cardinal moves: 1=N(-1,0), 2=S(+1,0), 3=W(0,-1), 4=E(0,+1)
    dirs = [(-1, 0, 1), (1, 0, 2), (0, -1, 3), (0, 1, 4)]

    portal_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
    if portal_pairs:
        for a, b in portal_pairs:
            if (
                0 <= a[0] < H and 0 <= a[1] < W and walkable[a[0], a[1]]
                and 0 <= b[0] < H and 0 <= b[1] < W and walkable[b[0], b[1]]
            ):
                portal_map[a] = b
                portal_map[b] = a

    for sr in range(H):
        for sc in range(W):
            if not walkable[sr, sc]:
                continue
            d = dist[sr, sc]
            ns = next_step[sr, sc]
            d[sr, sc] = 0.0
            ns[sr, sc] = 0
            q = deque()
            first_walk_act = -1
            for dr, dc, action_idx in dirs:
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < H and 0 <= nc < W and walkable[nr, nc]:
                    if first_walk_act < 0:
                        first_walk_act = action_idx
                    if np.isinf(d[nr, nc]):
                        d[nr, nc] = 1.0
                        ns[nr, nc] = action_idx
                        q.append((nr, nc, action_idx))
                    # Stepping onto portal cell immediately teleports to paired portal!
                    dest = portal_map.get((nr, nc))
                    if dest is not None and np.isinf(d[dest[0], dest[1]]):
                        d[dest[0], dest[1]] = 1.5
                        ns[dest[0], dest[1]] = action_idx
                        q.append((dest[0], dest[1], action_idx))
            # If starting directly ON a portal cell, stepping 1 cell off & back re-triggers teleport!
            if (sr, sc) in portal_map and first_walk_act > 0:
                dest = portal_map[(sr, sc)]
                if np.isinf(d[dest[0], dest[1]]):
                    d[dest[0], dest[1]] = 2.0
                    ns[dest[0], dest[1]] = first_walk_act
                    q.append((dest[0], dest[1], first_walk_act))
            while q:
                r, c, first_act = q.popleft()
                cd = d[r, c]
                for dr, dc, _ in dirs:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and walkable[nr, nc]:
                        if np.isinf(d[nr, nc]):
                            d[nr, nc] = cd + 1.0
                            ns[nr, nc] = first_act
                            q.append((nr, nc, first_act))
                        dest = portal_map.get((nr, nc))
                        if dest is not None and np.isinf(d[dest[0], dest[1]]):
                            d[dest[0], dest[1]] = cd + 1.5
                            ns[dest[0], dest[1]] = first_act
                            q.append((dest[0], dest[1], first_act))
    return dist, next_step


def _resolve_grid_xz(
    obj: Dict[str, Any],
    grid_origin: Tuple[float, float],
    cell_size: Tuple[float, float],
) -> Optional[Tuple[int, int]]:
    """Resolve true (gx, gz) using world coordinates when Unity's primary GridManager clamped a multi-grid station."""
    g = obj.get("grid")
    pos = obj.get("pos")
    if pos is not None and len(pos) >= 3:
        wx, wz = float(pos[0]), float(pos[2])
        wgx = int(round((wx - grid_origin[0]) / max(cell_size[0], 1e-6)))
        wgz = int(round((wz - grid_origin[1]) / max(cell_size[1], 1e-6)))
        if g is None:
            return (wgx, wgz)
        gx, gz = int(g[0]), int(g[2])
        gx_w = grid_origin[0] + gx * cell_size[0]
        gz_w = grid_origin[1] + gz * cell_size[1]
        err = ((wx - gx_w) ** 2 + (wz - gz_w) ** 2) ** 0.5
        # Preserve exact primary-grid index on calibrated levels (e.g. wide half-cell serving hatches),
        # while fixing secondary GridManager / upper-deck / 2nd-raft clamping where error > 0.85m!
        if err > 0.85:
            return (wgx, wgz)
        return (gx, gz)
    if g is not None:
        return (int(g[0]), int(g[2]))
    return None


def classify_station(
    st: Dict[str, Any],
    crate_by_grid: Dict[Tuple[int, int], Dict[str, Any]],
    resolved_xz: Optional[Tuple[int, int]] = None,
) -> Tuple[str, Optional[str]]:
    """Determine canonical station_type and spawned raw ingredient from component flags."""
    spawns = st.get("spawns_order_node") or st.get("spawns")
    if not spawns:
        key = resolved_xz
        if key is None:
            g = st.get("grid")
            key = (int(g[0]), int(g[2])) if g is not None else None
        if key is not None:
            cr = crate_by_grid.get(key)
            if cr and (cr.get("spawns_order_node") or cr.get("spawns")):
                spawns = cr.get("spawns_order_node") or cr.get("spawns")

    name_l = (st.get("name") or "").lower()
    if spawns:
        return "crate", canonical_ingredient_name(spawns)
    if st.get("is_serving"):
        return "serving", None
    if st.get("is_washing"):
        return "washing", None
    if st.get("is_drying") or "drying" in name_l:
        return "drying", None
    if st.get("is_plate_return") or "plate_return" in name_l:
        return "plate_return", None
    if st.get("is_chopping_board") or "chopping" in name_l:
        return "chopping_board", None
    if st.get("is_mixer") or st.get("is_cooker") or "cooker" in name_l or "mixer" in name_l:
        return "cooker", None
    if st.get("is_bin") or "bin" in name_l:
        return "bin", None
    if st.get("is_conveyor") or "conveyor" in name_l:
        return "conveyor", None
    if st.get("is_switch") or "switch" in name_l or "button" in name_l or "lever" in name_l:
        return "switch", None
    return "counter", None


def load_level_spec(level_dir: str) -> LevelSpec:
    """Load an exported real Overcooked! 2 level directory into a complete LevelSpec."""
    with open(os.path.join(level_dir, "stations.json"), "r", encoding="utf-8") as f:
        st_json = json.load(f)
    with open(os.path.join(level_dir, "levelinfo.json"), "r", encoding="utf-8") as f:
        li_json = json.load(f)
    with open(os.path.join(level_dir, "init_state.json"), "r", encoding="utf-8") as f:
        init_json = json.load(f)

    scene = li_json.get("scene") or st_json.get("scene") or os.path.basename(level_dir)
    g_orig = st_json.get("grid_origin") or [0.0, 0.0, 0.0]
    c_size = st_json.get("cell_size") or [1.2, 0.0, 1.2]
    grid_origin = (float(g_orig[0]), float(g_orig[2]))
    cell_size = (abs(float(c_size[0])) or 1.2, abs(float(c_size[2])) or 1.2)

    raw_stations = st_json.get("stations") or []
    raw_crates = st_json.get("crates") or []
    raw_occ = st_json.get("grid_occupied") or []

    # Map crates by true world-resolved (gx, gz) (immune to secondary GridManager clamping!)
    crate_by_grid: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for cr in raw_crates:
        gxz = _resolve_grid_xz(cr, grid_origin, cell_size)
        if gxz is not None:
            crate_by_grid[gxz] = cr

    # Determine bounding box from all stations, crates, occupied cells, and players
    all_gx: List[int] = []
    all_gz: List[int] = []
    for s in raw_stations:
        gxz = _resolve_grid_xz(s, grid_origin, cell_size)
        if gxz is not None:
            all_gx.append(gxz[0])
            all_gz.append(gxz[1])
    for cr in raw_crates:
        gxz = _resolve_grid_xz(cr, grid_origin, cell_size)
        if gxz is not None:
            all_gx.append(gxz[0])
            all_gz.append(gxz[1])
    for o in raw_occ:
        gxz = _resolve_grid_xz(o, grid_origin, cell_size)
        if gxz is not None:
            all_gx.append(gxz[0])
            all_gz.append(gxz[1])
    for p in init_json.get("players") or []:
        gxz = _resolve_grid_xz(p, grid_origin, cell_size)
        if gxz is not None:
            all_gx.append(gxz[0])
            all_gz.append(gxz[1])

    if not all_gx:
        raise ValueError(f"Empty grid geometry in {level_dir}")

    gx_min, gx_max = min(all_gx), max(all_gx)
    gz_min, gz_max = min(all_gz), max(all_gz)
    H = gz_max - gz_min + 1
    W = gx_max - gx_min + 1

    def to_rc(gx: int, gz: int) -> Tuple[int, int]:
        return gz_max - gz, gx - gx_min

    solid = np.zeros((H, W), dtype=bool)
    counter_low = np.zeros((H, W), dtype=bool)
    travelator_vel = np.zeros((H, W, 2), dtype=np.float32)

    # First pass: mark occupied cells from GridManager (distinguishing travelators from solid blocks!)
    bin_cells: Set[Tuple[int, int]] = set()
    for o in raw_occ:
        gxz = _resolve_grid_xz(o, grid_origin, cell_size)
        if gxz is None:
            continue
        r, c = to_rc(gxz[0], gxz[1])
        if not (0 <= r < H and 0 <= c < W):
            continue
        name_l = (o.get("name") or "").lower()
        is_trav = bool(o.get("is_travelator")) or ("travelator" in name_l)
        if is_trav:
            tv = o.get("travelator_vel") or [0.0, 0.0, 0.0]
            travelator_vel[r, c, 0] = float(tv[0])
            travelator_vel[r, c, 1] = float(tv[2])
            continue
        solid[r, c] = True
        if "counter" in name_l or "workstation" in name_l or "crate" in name_l or "bin" in name_l or "washing" in name_l or "drying" in name_l:
            counter_low[r, c] = True
        if o.get("is_bin") or "bin" in name_l:
            bin_cells.add((r, c))

    # Build deduplicated stations list using true world-resolved (gx, gz)
    stations: List[StationDef] = []
    station_by_rc: Dict[Tuple[int, int], StationDef] = {}
    for idx, s in enumerate(raw_stations):
        gxz = _resolve_grid_xz(s, grid_origin, cell_size)
        if gxz is None:
            continue
        gx, gz = gxz
        r, c = to_rc(gx, gz)
        if not (0 <= r < H and 0 <= c < W):
            continue
        stype, spawns = classify_station(s, crate_by_grid, resolved_xz=(gx, gz))
        pos = s.get("pos") or [grid_origin[0] + gx * cell_size[0], 0.0, grid_origin[1] + gz * cell_size[1]]
        c_type = str(s.get("cooker_type") or ("Mixer" if s.get("is_mixer") or "mixer" in (s.get("name") or "").lower() else ""))
        conv_next_rc: Optional[Tuple[int, int]] = None
        cnp = s.get("conveyor_next_pos")
        if cnp is not None and len(cnp) >= 3:
            ngx = int(round((float(cnp[0]) - grid_origin[0]) / max(cell_size[0], 1e-6)))
            ngz = int(round((float(cnp[2]) - grid_origin[1]) / max(cell_size[1], 1e-6)))
            nr, nc = to_rc(ngx, ngz)
            if 0 <= nr < H and 0 <= nc < W:
                conv_next_rc = (nr, nc)
        st_def = StationDef(
            station_id=int(s.get("id", idx)),
            name=s.get("name", f"station_{idx}"),
            station_type=stype,
            gx=gx,
            gz=gz,
            row=r,
            col=c,
            world_x=float(pos[0]),
            world_z=float(pos[2]),
            spawns=spawns,
            cooker_type=c_type,
            conveyor_next_rc=conv_next_rc,
            conveyor_speed=float(s.get("conveyor_speed", 1.0) or 1.0),
            is_flammable=bool(s.get("is_flammable", True)),
        )
        # Prefer functional stations over plain counters if two objects share a grid cell
        if (r, c) not in station_by_rc or (station_by_rc[(r, c)].station_type == "counter" and stype != "counter"):
            station_by_rc[(r, c)] = st_def
        solid[r, c] = True
        counter_low[r, c] = True
        # Wide 2-cell serving hatch (e.g. x=15.0 straddling gx=0 and gx=1): seal BOTH cells!
        if stype == "serving":
            gxf = (st_def.world_x - grid_origin[0]) / cell_size[0]
            if abs(gxf - round(gxf)) > 0.25:
                other_gx = int(np.floor(gxf)) if round(gxf) > gxf else int(np.ceil(gxf))
                _, oc = to_rc(other_gx, gz)
                if 0 <= oc < W:
                    solid[r, oc] = True
                    counter_low[r, oc] = True
            gzf = (st_def.world_z - grid_origin[1]) / cell_size[1]
            if abs(gzf - round(gzf)) > 0.25:
                other_gz = int(np.floor(gzf)) if round(gzf) > gzf else int(np.ceil(gzf))
                orow, _ = to_rc(gx, other_gz)
                if 0 <= orow < H:
                    solid[orow, c] = True
                    counter_low[orow, c] = True

    # Ensure any crate not on an AttachStation is also registered
    for idx, cr in enumerate(raw_crates):
        gxz = _resolve_grid_xz(cr, grid_origin, cell_size)
        if gxz is None:
            continue
        gx, gz = gxz
        r, c = to_rc(gx, gz)
        if 0 <= r < H and 0 <= c < W and ((r, c) not in station_by_rc or station_by_rc[(r, c)].station_type != "crate"):
            spawns = canonical_ingredient_name(cr.get("spawns_order_node") or cr.get("spawns"))
            pos = cr.get("pos") or [grid_origin[0] + gx * cell_size[0], 0.0, grid_origin[1] + gz * cell_size[1]]
            station_by_rc[(r, c)] = StationDef(
                station_id=int(cr.get("id", 900000 + idx)),
                name=cr.get("name", f"crate_{idx}"),
                station_type="crate",
                gx=gx,
                gz=gz,
                row=r,
                col=c,
                world_x=float(pos[0]),
                world_z=float(pos[2]),
                spawns=spawns,
            )
            solid[r, c] = True
            counter_low[r, c] = True

    # Ensure bins detected in grid_occupied are registered
    for r, c in bin_cells:
        if (r, c) not in station_by_rc:
            gx = c + gx_min
            gz = gz_max - r
            station_by_rc[(r, c)] = StationDef(
                station_id=800000 + r * W + c,
                name="Bin",
                station_type="bin",
                gx=gx,
                gz=gz,
                row=r,
                col=c,
                world_x=grid_origin[0] + gx * cell_size[0],
                world_z=grid_origin[1] + gz * cell_size[1],
            )

    # Determine walkable area by flood-filling non-solid cells reachable from initial player positions!
    # This cleanly excludes exterior void outside the kitchen walls in ANY irregular map shape!
    init_players: List[Tuple[float, float, float, float]] = []
    seed_rcs: List[Tuple[int, int]] = []
    for p in init_json.get("players") or []:
        pos = p.get("pos") or [0.0, 0.0, 0.0]
        fwd = p.get("fwd") or [0.0, 0.0, -1.0]
        init_players.append((float(pos[0]), float(pos[2]), float(fwd[0]), float(fwd[2])))
        gxz = _resolve_grid_xz(p, grid_origin, cell_size)
        if gxz is not None:
            r, c = to_rc(gxz[0], gxz[1])
            if 0 <= r < H and 0 <= c < W:
                seed_rcs.append((r, c))

    walkable = np.zeros((H, W), dtype=bool)
    q = deque()
    for r, c in seed_rcs:
        if not solid[r, c] and not walkable[r, c]:
            walkable[r, c] = True
            q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not solid[nr, nc] and not walkable[nr, nc]:
                walkable[nr, nc] = True
                q.append((nr, nc))

    # Any non-walkable, non-solid exterior cell is treated as solid boundary for collision.
    # Interior unwalkable cells (rivers, chasms, counters) allow projectiles to fly over them!
    solid = ~walkable
    if H > 2 and W > 2:
        counter_low[1 : H - 1, 1 : W - 1] |= solid[1 : H - 1, 1 : W - 1]

    # Populate station stand_cells (cardinal walkable neighbors)
    stations = sorted(station_by_rc.values(), key=lambda s: (s.row, s.col))
    for st in stations:
        stands = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = st.row + dr, st.col + dc
            if 0 <= nr < H and 0 <= nc < W and walkable[nr, nc]:
                stands.append((nr, nc))
        # Special case: wide serving hatch (e.g. x=15.0 spans grid x=0 and x=1!)
        # If station sits between two grid columns (half-cell world offset), also allow adjacent col's stand cells
        if st.station_type == "serving":
            gxf = (st.world_x - grid_origin[0]) / cell_size[0]
            if abs(gxf - round(gxf)) > 0.25:
                other_gx = int(np.floor(gxf)) if round(gxf) > gxf else int(np.ceil(gxf))
                _, oc = to_rc(other_gx, st.gz)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = st.row + dr, oc + dc
                    if 0 <= nr < H and 0 <= nc < W and walkable[nr, nc] and (nr, nc) not in stands:
                        stands.append((nr, nc))
        st.stand_cells = stands

    # Collect ground-truth prefab metadata directly from Unity crate/station/auto_spawner prefabs!
    prefab_meta: Dict[str, Dict[str, Any]] = {}
    def _ingest_prefab_meta(obj: Dict[str, Any]) -> None:
        raw_nm = canonical_ingredient_name(obj.get("spawns_order_node") or obj.get("spawns"))
        if not raw_nm or "spawns_choppable" not in obj:
            return
        pm = prefab_meta.setdefault(raw_nm, {})
        pm["choppable"] = bool(obj.get("spawns_choppable", False))
        if obj.get("spawns_chop_stages"):
            pm["chop_stages"] = int(obj["spawns_chop_stages"])
        pm["throwable"] = bool(obj.get("spawns_throwable", True))
        if "spawns_chopped_throwable" in obj:
            pm["chopped_throwable"] = bool(obj.get("spawns_chopped_throwable", True))
        if obj.get("spawns_is_prep"):
            pm["is_prep"] = True
        if obj.get("spawns_is_cookable_prep"):
            pm["is_cookable_prep"] = True
        if obj.get("spawns_cook_station"):
            pm["cook_station"] = str(obj["spawns_cook_station"])
        if obj.get("spawns_cook_step"):
            pm["cook_step"] = canonical_cook_step(str(obj["spawns_cook_step"]))
        if obj.get("spawns_cook_time"):
            pm["cook_time"] = float(obj["spawns_cook_time"])

    for s in raw_stations:
        _ingest_prefab_meta(s)
    for cr in raw_crates:
        _ingest_prefab_meta(cr)

    auto_spawners_list: List[Dict[str, object]] = []
    for asp in st_json.get("auto_spawners") or []:
        apos = asp.get("pos") or [0.0, 0.0, 0.0]
        agx = int(round((float(apos[0]) - grid_origin[0]) / max(cell_size[0], 1e-6)))
        agz = int(round((float(apos[2]) - grid_origin[1]) / max(cell_size[1], 1e-6)))
        ar, ac = to_rc(agx, agz)
        sp_entries = []
        for pf in asp.get("prefabs") or []:
            _ingest_prefab_meta(pf)
            cn = canonical_ingredient_name(pf.get("spawns_order_node") or pf.get("spawns"))
            if cn:
                sp_entries.append({"name": cn, "weight": float(pf.get("weight", 1.0) or 1.0)})
        if sp_entries and 0 <= ar < H and 0 <= ac < W:
            auto_spawners_list.append({
                "rc": (ar, ac),
                "spawn_in_order": bool(asp.get("spawn_in_order", False)),
                "prefabs": sp_entries,
            })

    # Parse recipes & infer ingredient properties directly from Unity prefab ground truth!
    choppable_hints = set(KNOWN_CHOPPABLE_RAW)
    for nm, pm in prefab_meta.items():
        if pm.get("choppable"):
            choppable_hints.add(nm)
        else:
            choppable_hints.discard(nm)
    for it in init_json.get("items") or []:
        if int(it.get("work_stages", 0) or 0) > 1:
            choppable_hints.add(canonical_ingredient_name(it.get("order_node") or it.get("name")))

    # Only mark needs_chop=True if the level actually has at least one chopping board!
    has_chopping_board = any(s.station_type == "chopping_board" for s in stations)
    recipes: List[RecipeDef] = []
    for rec in li_json.get("recipes") or []:
        reqs = parse_recipe_tree(
            rec.get("tree") or {},
            choppable_hints=(choppable_hints if has_chopping_board else set()),
        )
        recipes.append(
            RecipeDef(
                name=str(rec.get("name", "unknown")),
                score=int(rec.get("score", 60)),
                weight=float(rec.get("weight", 1.0)),
                requirements=reqs,
                needs_plate=True,
            )
        )

    # Aggregate generic per-ingredient processing metadata (augmented with Unity prefab ground truth!)
    ingredient_props: Dict[str, Dict[str, object]] = {}
    for rec in recipes:
        for req in rec.requirements:
            pm = prefab_meta.get(req.raw_name, {})
            p = ingredient_props.setdefault(
                req.raw_name,
                {
                    "needs_chop": False,
                    "needs_cook": False,
                    "cook_step": "",
                    "cook_step_2": "",
                    "choppable": False,
                    "cookable": False,
                    "chop_stages": int(pm.get("chop_stages", 8)),
                    "throwable": bool(pm.get("throwable", True)),
                    "chopped_throwable": bool(pm.get("chopped_throwable", True)),
                    "is_prep": bool(pm.get("is_prep", req.raw_name in ("Dough", "Tortilla", "Bun"))),
                    "is_cookable_prep": bool(pm.get("is_cookable_prep", req.raw_name == "Dough")),
                    "prep_cook_station": str(pm.get("cook_station", "Oven" if req.raw_name == "Dough" else "")),
                    "prep_cook_step": str(pm.get("cook_step", "Oven" if req.raw_name == "Dough" else "")),
                    "prep_cook_time": float(pm.get("cook_time", 10.0)),
                },
            )
            if req.needs_chop:
                p["needs_chop"] = True
                p["choppable"] = True
            if req.needs_cook:
                p["needs_cook"] = True
                p["cookable"] = True
                p["cook_step"] = req.cook_step
                if req.cook_step_2:
                    p["cook_step_2"] = req.cook_step_2
    for st in stations:
        if st.station_type == "crate" and st.spawns and st.spawns not in ingredient_props:
            pm = prefab_meta.get(st.spawns, {})
            is_ch = has_chopping_board and (st.spawns in choppable_hints)
            ingredient_props[st.spawns] = {
                "needs_chop": is_ch,
                "needs_cook": False,
                "cook_step": "",
                "cook_step_2": "",
                "choppable": is_ch,
                "cookable": False,
                "chop_stages": int(pm.get("chop_stages", 8)),
                "throwable": bool(pm.get("throwable", True)),
                "chopped_throwable": bool(pm.get("chopped_throwable", True)),
                "is_prep": bool(pm.get("is_prep", st.spawns in ("Dough", "Tortilla", "Bun"))),
                "is_cookable_prep": bool(pm.get("is_cookable_prep", st.spawns == "Dough")),
                "prep_cook_station": str(pm.get("cook_station", "Oven" if st.spawns == "Dough" else "")),
                "prep_cook_step": str(pm.get("cook_step", "Oven" if st.spawns == "Dough" else "")),
                "prep_cook_time": float(pm.get("cook_time", 10.0)),
            }

    # Physics params directly from levelinfo.json (FireConfigData, FireExtinguishSpray, WashingStation, Movement)
    mv = li_json.get("movement") or {}
    th = li_json.get("throw") or {}
    fcfg = li_json.get("fire_config") or {}
    ecfg = li_json.get("extinguisher_config") or {}
    cookers_init = init_json.get("cookers") or []
    mixers_init = init_json.get("mixers") or []
    default_cook_time = float(cookers_init[0].get("cook_time", 12.0)) if cookers_init else 12.0
    observed_stages = [int(pm["chop_stages"]) for pm in prefab_meta.values() if pm.get("chop_stages")]
    default_chop_stages = int(observed_stages[0]) if observed_stages else 8
    physics = PhysicsParams(
        run_speed=float(mv.get("run_speed", 6.0)),
        turn_speed=float(mv.get("turn_speed", 20.0)),
        dash_speed=float(mv.get("dash_speed", 18.0)),
        dash_time=float(mv.get("dash_time", 0.3)),
        dash_cooldown=float(mv.get("dash_cooldown", 0.4)),
        max_speed=float(mv.get("max_speed", 18.0)),
        pickup_delay=float(mv.get("pickup_delay", 0.5)),
        throw_force=float(th.get("force", 18.0)),
        throw_inclination=float(th.get("inclination", 12.0)),
        chop_clip_duration=float(li_json.get("chop_clip_duration", 0.2) or 0.2),
        chop_stages=default_chop_stages,
        default_cook_time=default_cook_time,
        wash_time=float(li_json.get("wash_time", 2.5) or 2.5),
        fire_flammability_time=float(fcfg.get("flammability_time", 5.0) or 5.0),
        fire_recovery_time=float(fcfg.get("fire_recovery_time", 5.0) or 5.0),
        fire_cooldown_time=float(fcfg.get("cooldown_time", 1.0) or 1.0),
        fire_encourage_suppress_time=float(fcfg.get("encouragement_supressed_time", 2.0) or 2.0),
        fire_cooldown_suppress_time=float(fcfg.get("cooldown_supressed_time", 2.0) or 2.0),
        extinguish_time=float(ecfg.get("extinguish_time", 0.5) or 0.5),
        spray_distance=float(ecfg.get("spray_distance", 4.0) or 4.0),
        spray_angle_deg=float(ecfg.get("spray_angle", 15.0) or 15.0),
    )

    tip_boundaries = [
        TipBoundary(pct=float(tb.get("pct", 0.0)), score=int(tb.get("score", 0)))
        for tb in (li_json.get("tip_boundaries") or [{"pct": 0.0, "score": 3}, {"pct": 0.33, "score": 5}, {"pct": 0.66, "score": 8}])
    ]

    # Parse initial dynamic utensils (Pots, Pans, Steamers, Fryers, dual-handler Mixers) & plates using world-resolved coords!
    # NEVER synthesize fake immovable Ovens — in real OC2 Ovens start empty and receive rolled Dough or mixed Mixer bowls!
    ck_by_id: Dict[int, Dict[str, Any]] = {int(ck["id"]): ck for ck in cookers_init if ck.get("id") is not None}
    mx_by_id: Dict[int, Dict[str, Any]] = {int(mx["id"]): mx for mx in mixers_init if mx.get("id") is not None}
    ck_by_rc: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for ck in cookers_init:
        gxz = _resolve_grid_xz(ck, grid_origin, cell_size)
        if gxz is not None:
            r, c = to_rc(gxz[0], gxz[1])
            if 0 <= r < H and 0 <= c < W:
                ck_by_rc[(r, c)] = ck
    mx_by_rc: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for mx in mixers_init:
        gxz = _resolve_grid_xz(mx, grid_origin, cell_size)
        if gxz is not None:
            r, c = to_rc(gxz[0], gxz[1])
            if 0 <= r < H and 0 <= c < W:
                mx_by_rc[(r, c)] = mx

    init_cookers_list: List[Dict[str, object]] = []
    cooker_rcs_covered: Set[Tuple[int, int]] = set()
    init_plates_list: List[Dict[str, object]] = []
    init_objects_list: List[Dict[str, object]] = []
    plate_cells_seen: Set[Tuple[int, int]] = set()

    for it in init_json.get("items") or []:
        gxz = _resolve_grid_xz(it, grid_origin, cell_size)
        if gxz is None:
            continue
        r, c = to_rc(gxz[0], gxz[1])
        if not (0 <= r < H and 0 <= c < W):
            continue
        kind = it.get("kind", "object")
        name = str(it.get("name", ""))
        iid = it.get("id")
        if kind in ("plate", "clean_plate_stack", "dirty_plate_stack") or "plate" in name.lower():
            if (r, c) not in plate_cells_seen:
                cnt = int(it.get("plate_count", 1) or 1)
                init_plates_list.append({
                    "rc": (r, c),
                    "count": cnt,
                    "dirty": (kind == "dirty_plate_stack") or ("dirty" in name.lower()),
                })
                plate_cells_seen.add((r, c))
        elif kind == "utensil":
            if (r, c) in cooker_rcs_covered:
                continue
            ck = (ck_by_id.get(int(iid)) if iid is not None else None) or ck_by_rc.get((r, c))
            mx = (mx_by_id.get(int(iid)) if iid is not None else None) or mx_by_rc.get((r, c))
            has_mixer = (mx is not None) or ("mix_time" in it) or ("mixer" in name.lower())
            cook_st_type = str(it.get("cook_station_type") or (ck.get("station_type") if ck else "") or "Hob")
            has_oven_cooker = has_mixer and (cook_st_type == "Oven" or (ck is not None and ck.get("station_type") == "Oven"))
            if has_mixer:
                c_step = "Mixer"
            else:
                raw_step = it.get("cook_step") or (ck.get("cook_step") if ck else None) or name or cook_st_type
                c_step = canonical_cook_step(str(raw_step))
            c_time = float(it.get("cook_time") or (ck.get("cook_time") if ck else default_cook_time) or default_cook_time)
            m_time = float(it.get("mix_time") or (mx.get("mix_time") if mx else 12.0) or 12.0)
            init_cookers_list.append({
                "rc": (r, c),
                "station_type": "Mixer" if has_mixer else cook_st_type,
                "cook_station_type": cook_st_type,
                "cook_time": c_time,
                "mix_time": m_time,
                "name": c_step,
                "cook_step": c_step,
                "immovable": False,
                "has_mixer": has_mixer,
                "has_oven_cooker": has_oven_cooker,
            })
            cooker_rcs_covered.add((r, c))
        elif "extinguisher" in name.lower():
            init_objects_list.append({"rc": (r, c), "name": "Extinguisher", "kind": "extinguisher"})

    # Fallback for any cooker/mixer present in cookers_init/mixers_init not already covered by items[]
    for (r, c), ck in ck_by_rc.items():
        if (r, c) in cooker_rcs_covered:
            continue
        st_type = str(ck.get("station_type", "Hob"))
        raw_step = ck.get("cook_step") or ck.get("name") or st_type
        c_step = canonical_cook_step(str(raw_step))
        mx = mx_by_rc.get((r, c))
        has_mixer = (mx is not None) or (c_step == "Mixer")
        init_cookers_list.append({
            "rc": (r, c),
            "station_type": "Mixer" if has_mixer else st_type,
            "cook_station_type": st_type,
            "cook_time": float(ck.get("cook_time", default_cook_time) or default_cook_time),
            "mix_time": float(mx.get("mix_time", 12.0) if mx else 12.0),
            "name": "Mixer" if has_mixer else c_step,
            "cook_step": "Mixer" if has_mixer else c_step,
            "immovable": False,
            "has_mixer": has_mixer,
            "has_oven_cooker": has_mixer and (st_type == "Oven"),
        })
        cooker_rcs_covered.add((r, c))

    walk_dist, next_step = compute_all_pairs_bfs(walkable)

    return LevelSpec(
        scene=scene,
        time_limit=float(li_json.get("time_limit", 210.0)),
        order_lifetime=float(li_json.get("order_lifetime", 211.0)),
        time_between_orders=float(li_json.get("time_between_orders", 15.0)),
        plate_return_time=float(li_json.get("plate_return_time", 10.0)),
        max_orders=int(li_json.get("max_orders", 5)),
        timeout_penalty=int(li_json.get("timeout_penalty", 30)),
        tip_boundaries=tip_boundaries,
        recipes=recipes,
        physics=physics,
        grid_origin=grid_origin,
        cell_size=cell_size,
        gx_min=gx_min,
        gx_max=gx_max,
        gz_min=gz_min,
        gz_max=gz_max,
        height=H,
        width=W,
        walkable=walkable,
        solid=solid,
        counter_low=counter_low,
        travelator_vel=travelator_vel,
        stations=stations,
        station_by_rc=station_by_rc,
        ingredient_props=ingredient_props,
        init_players=init_players,
        init_cookers=init_cookers_list,
        init_plates=init_plates_list,
        init_objects=init_objects_list,
        walk_dist=walk_dist,
        next_step=next_step,
        recipes_before_timer_starts=int(li_json.get("recipes_before_timer_starts", 0) or 0),
        auto_spawners=auto_spawners_list,
    )
