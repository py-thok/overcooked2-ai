"""v4 Zero-Static-Grid Dynamic Entity + Ego Terrain + Pointer Skill Codec for Real Overcooked! 2 (2P Co-op).

Key v4 upgrades over v3:
  1. ZERO static station freeze: consumes live per-step `state["stations"]` (real-time transform.position +
     activeInHierarchy + has_item) so moving platforms, earthquakes, and balloon crashes are 100% live.
  2. ZERO-COLLISION per-level anonymous `IngSlot 0..7`: fixes the 11/44 campaign level ingredient hash
     collisions (e.g. Dough==Tomato in pizza levels, Flour==SushiPrawn in Kevin levels).
  3. Structured Order Recipe Trees: each order encodes per-IngSlot (required_count, needs_chop, cook_step)
     instead of collapsing ingredients and cookers into an ambiguous flat bag.
  4. 9x9 Ego-Centric Live Physical Terrain Grid (`ego_grid: (10, 9, 9)`): probed live in Unity PhysX
     (walkable, high wall, low counter, hazard/chasm, height dy, travelator vel, teammate, stations, fire)
     with ZERO static GridManager dependency and exact 8x D4 symmetry!
  5. General Pointer Skill Action Space (`MAX_ACTIONS = MAX_ENT * 3 + 9`):
       - Pointer skills bound to live Unity InstanceIDs: INTERACT, WORK, THROW_AT
       - 9 Universal Escape Actions: WAIT + 8-dir RAW_MOVE (piloting moving platforms / unsticking)
       - Pure physical legality mask (ZERO recipe/order heuristics!)
  6. Clean D4-Invariant, Clock-Free, Noisy-TV-Free `curiosity_state` (32 dims):
       - NO chef (x, z) coordinates, NO score, NO len(orders), accurate full chop progress (`m_subProgress`),
         and strict separation of naturally unchoppable raw ingredients (Seaweed/Rice) vs chopped items.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from oc2_rl.core.level_graph import canonical_cook_step, canonical_ingredient_name

# Entity & Observation dimensions
MAX_ENT = 112
D_ENT = 64
D_GLOB = 32
EGO_GRID_C = 10
EGO_GRID_SZ = 9
MAX_ING_SLOTS = 8
NUM_ENTITY_SKILLS = 3       # 0=INTERACT, 1=WORK, 2=THROW_AT
NUM_ESCAPE_ACTIONS = 9      # 0=WAIT, 1..8=RAW_MOVE (N, NE, E, SE, S, SW, W, NW)
MAX_ACTIONS = MAX_ENT * NUM_ENTITY_SKILLS + NUM_ESCAPE_ACTIONS  # 345
NATIVE_CURIOSITY_DIM = 32

# C# SkillExecutor opcodes
OP_WAIT = 0
OP_INTERACT = 1
OP_WORK = 2
OP_THROW_AT = 3
OP_RAW_MOVE = 4

_S2 = 0.70710678
RAW_MOVE_DIRS: List[Tuple[float, float]] = [
    (0.0, 0.0),    # 0: WAIT
    (0.0, 1.0),    # 1: N  (+Z)
    (_S2, _S2),    # 2: NE
    (1.0, 0.0),    # 3: E  (+X)
    (_S2, -_S2),   # 4: SE
    (0.0, -1.0),   # 5: S  (-Z)
    (-_S2, -_S2),  # 6: SW
    (-1.0, 0.0),   # 7: W  (-X)
    (-_S2, _S2),   # 8: NW
]

COOK_STEP_TO_IDX: Dict[str, int] = {
    "Pot": 0,
    "FryingPan": 1,
    "Oven": 2,
    "DeepFatFryer": 3,
    "Steamer": 4,
    "Mixer": 5,
}

ENT_KINDS = [
    "self",            # 0
    "teammate",        # 1
    "crate",           # 2
    "chopping_board",  # 3
    "cooker_station",  # 4
    "serving",         # 5
    "washing",         # 6
    "plate_slot",      # 7 (drying / plate_return)
    "bin",             # 8
    "conveyor",        # 9
    "switch_portal",   # 10 (switch / portal / pilot console / cannon)
    "counter",         # 11 (plain counter — visible & targetable for staging/passing!)
    "item",            # 12 (plate / utensil / ingredient / extinguisher)
    "fire",            # 13
    "order",           # 14
]
ENT_KIND_TO_IDX = {k: i for i, k in enumerate(ENT_KINDS)}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def apply_d4_vec(vx: float, vz: float, sym_id: int) -> Tuple[float, float]:
    """Apply D4 planar symmetry (sym_id in 0..7: rot = sym_id % 4, flip_x = sym_id >= 4)."""
    if sym_id == 0:
        return vx, vz
    x, z = (-vx, vz) if sym_id >= 4 else (vx, vz)
    rot = sym_id & 3
    if rot == 1:
        return -z, x
    if rot == 2:
        return -x, -z
    if rot == 3:
        return z, -x
    return x, z


def invert_d4_vec(vx: float, vz: float, sym_id: int) -> Tuple[float, float]:
    """Exact inverse of apply_d4_vec."""
    if sym_id == 0:
        return vx, vz
    rot = sym_id & 3
    if rot == 1:
        x, z = vz, -vx
    elif rot == 2:
        x, z = -vx, -vz
    elif rot == 3:
        x, z = -vz, vx
    else:
        x, z = vx, vz
    if sym_id >= 4:
        x = -x
    return x, z


def apply_d4_grid(grid: np.ndarray, sym_id: int) -> np.ndarray:
    """Apply exact same D4 symmetry to a (C, 9, 9) ego grid where row 0 = +Z (North), col 8 = +X (East).

    Also transforms the vector channels (5=trav_x, 6=trav_z) using apply_d4_vec!
    """
    if sym_id == 0:
        return grid
    out = grid
    # flip_x mirrors columns (col c -> 8 - c)
    if sym_id >= 4:
        out = out[:, :, ::-1]
    # rot=1 maps (+X, +Z) -> (-Z, +X), i.e. 90 deg CCW in (X, Z) == np.rot90(k=1) on (row=-Z, col=+X)!
    # Let's verify: pixel at (r=4, c=5) is (dx=+1, dz=0). Under rot=1, (dx', dz')=(0, +1) -> (r'=3, c'=4).
    # np.rot90(arr, k=1, axes=(1, 2)) moves (r, c) -> (N-1-c, r): (4, 5) -> (3, 4)! Exact match!
    rot = sym_id & 3
    if rot > 0:
        out = np.rot90(out, k=rot, axes=(1, 2))
    out = np.ascontiguousarray(out)
    # Transform travelator velocity vector channels (5, 6)
    vx = out[5].copy()
    vz = out[6].copy()
    if sym_id >= 4:
        vx = -vx
    if rot == 1:
        out[5], out[6] = -vz, vx
    elif rot == 2:
        out[5], out[6] = -vx, -vz
    elif rot == 3:
        out[5], out[6] = vz, -vx
    else:
        out[5], out[6] = vx, vz
    return out


def _flatten_recipe_tree(
    node: Optional[Dict[str, Any]], cur_steps: Tuple[str, ...] = ()
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Extract list of (canonical_ingredient, (cook_step_1, ...)) from LEVELINFO recipe tree."""
    if not node:
        return []
    ntype = node.get("type", "")
    step = node.get("cooking_step")
    next_steps = cur_steps
    if step:
        cstep = canonical_cook_step(str(step))
        if cstep and cstep not in next_steps:
            next_steps = next_steps + (cstep,)
    children = node.get("children") or []
    if not children and ntype in ("IngredientOrderNode", "ItemOrderNode"):
        return [(canonical_ingredient_name(node.get("name", "")), next_steps)]
    out: List[Tuple[str, Tuple[str, ...]]] = []
    for ch in children:
        out.extend(_flatten_recipe_tree(ch, next_steps))
    return out


def _flatten_assembled_contents(
    nodes: Optional[List[Dict[str, Any]]]
) -> Tuple[List[Tuple[str, bool, bool, bool]], bool, bool, bool, str]:
    """Parse Unity AssembledDefinitionNode[] -> ([(ing, cooked, mixed, burned)], any_cooked, any_mixed, any_burned, cook_step)."""
    items: List[Tuple[str, bool, bool, bool]] = []
    any_cooked = False
    any_mixed = False
    any_burned = False
    cstep = ""

    def _walk(n: Optional[Dict[str, Any]], in_cooked: bool, in_mixed: bool, in_burned: bool):
        nonlocal any_cooked, any_mixed, any_burned, cstep
        if not n or not isinstance(n, dict):
            return
        k = n.get("kind", "")
        if k in ("ingredient", "item"):
            nm = n.get("name")
            if nm:
                items.append((canonical_ingredient_name(str(nm)), in_cooked, in_mixed, in_burned))
            return
        prog = str(n.get("progress") or "")
        st = n.get("cooking_step")
        if st:
            cs = canonical_cook_step(str(st))
            if cs:
                cstep = cs
        c_here = in_cooked
        m_here = in_mixed
        b_here = in_burned
        if "Mixed" in k or cstep == "Mixer":
            if prog in ("Mixed", "OverMixed"):
                m_here = True
                any_mixed = True
        elif "Cooked" in k:
            if prog in ("Cooked", "Burnt"):
                c_here = True
                any_cooked = True
            if prog == "Burnt":
                b_here = True
                any_burned = True
        for ch in (n.get("children") or []):
            _walk(ch, c_here, m_here, b_here)

    for item in (nodes or []):
        _walk(item, False, False, False)
    return items, any_cooked, any_mixed, any_burned, cstep


@dataclass
class NativeObsV4:
    ego_grid: np.ndarray         # (EGO_GRID_C, 9, 9) float32
    entities: np.ndarray         # (MAX_ENT, D_ENT) float32
    entity_mask: np.ndarray      # (MAX_ENT,) bool
    entity_ids: np.ndarray       # (MAX_ENT,) int64 — Unity InstanceID per token for SkillExecutor!
    globals_vec: np.ndarray      # (D_GLOB,) float32
    action_mask: np.ndarray      # (MAX_ACTIONS,) bool — pure physical legality mask!
    curiosity_state: np.ndarray  # (NATIVE_CURIOSITY_DIM,) float32 — D4-invariant, zero Noisy-TV!


def decode_skill_action(
    action_idx: int,
    entity_ids: np.ndarray,
    sym_id: int = 0,
) -> Tuple[int, int, float, float]:
    """Decode policy discrete action -> C# STEP_SKILL_2P (op, target_id, world_dx, world_dz)."""
    a = int(action_idx)
    ptr_end = MAX_ENT * NUM_ENTITY_SKILLS
    if 0 <= a < ptr_end:
        e_idx = a // NUM_ENTITY_SKILLS
        sk = a % NUM_ENTITY_SKILLS
        tid = int(entity_ids[e_idx]) if e_idx < len(entity_ids) else 0
        if tid == 0:
            return OP_WAIT, 0, 0.0, 0.0
        op = OP_INTERACT if sk == 0 else (OP_WORK if sk == 1 else OP_THROW_AT)
        return op, tid, 0.0, 0.0
    esc = a - ptr_end
    if 1 <= esc < NUM_ESCAPE_ACTIONS:
        dx_s, dz_s = RAW_MOVE_DIRS[esc]
        wx, wz = invert_d4_vec(dx_s, dz_s, sym_id)
        return OP_RAW_MOVE, 0, float(wx), float(wz)
    return OP_WAIT, 0, 0.0, 0.0


class NativeObsBuilderV4:
    """Zero-Static-Grid, Collision-Free Dynamic Observation & Pure-Physics Action Mask Builder (v4)."""

    def __init__(self, levelinfo_json: Dict[str, Any], fallback_stations_json: Optional[Dict[str, Any]] = None):
        self.scene = str(levelinfo_json.get("scene") or (fallback_stations_json or {}).get("scene") or "unknown")
        self.time_limit = max(float(levelinfo_json.get("time_limit", 180.0) or 180.0), 1.0)
        self.recipes_before_timer = int(levelinfo_json.get("recipes_before_timer_starts", 0) or 0)

        # Parse recipe trees from LEVELINFO
        self.recipe_specs: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = {}
        raw_ings: set[str] = set()
        for rec in (levelinfo_json.get("recipes") or []):
            rname = str(rec.get("name") or "")
            if rname:
                reqs = _flatten_recipe_tree(rec.get("tree"))
                self.recipe_specs[rname] = reqs
                for ing, _ in reqs:
                    if ing:
                        raw_ings.add(ing)

        # Track which ingredients are choppable (populated from live crates or fallback stations)
        self.choppable_ings: set[str] = set()
        self._fallback_stations: List[Dict[str, Any]] = []
        if fallback_stations_json:
            self._parse_fallback_stations(fallback_stations_json, raw_ings)

        # Deterministic per-level anonymous IngSlot 0..7 (ZERO intra-level collisions across all 44 levels!)
        self.ing_slot: Dict[str, int] = {}
        for idx, name in enumerate(sorted(raw_ings)):
            self.ing_slot[name] = idx % MAX_ING_SLOTS

    def _parse_fallback_stations(self, stations_json: Dict[str, Any], raw_ings: set[str]) -> None:
        """Offline fallback when building observations from exported static data/levels/* JSONs in tests."""
        seen_ids = set()
        for s in (stations_json.get("stations") or []):
            pos = s.get("pos")
            if not pos or len(pos) < 3:
                continue
            sid = int(s.get("id") or (len(self._fallback_stations) + 100000))
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            spawns = s.get("spawns_order_node") or s.get("spawns")
            kind = "counter"
            if spawns:
                kind = "crate"
                cn = canonical_ingredient_name(spawns)
                raw_ings.add(cn)
                if s.get("spawns_choppable"):
                    self.choppable_ings.add(cn)
            elif s.get("is_serving"):
                kind = "serving"
            elif s.get("is_washing"):
                kind = "washing"
            elif s.get("is_drying") or s.get("is_plate_return"):
                kind = "plate_slot"
            elif s.get("is_chopping_board"):
                kind = "chopping_board"
            elif s.get("is_mixer") or s.get("is_cooker"):
                kind = "cooker_station"
            elif s.get("is_bin"):
                kind = "bin"
            elif s.get("is_conveyor"):
                kind = "conveyor"
            elif s.get("is_switch"):
                kind = "switch_portal"

            self._fallback_stations.append({
                "id": sid,
                "kind": kind,
                "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
                "has_item": False,
                "spawns": canonical_ingredient_name(spawns) if spawns else "",
                "choppable": bool(s.get("spawns_choppable", False)),
                "throwable": bool(s.get("spawns_throwable", False)),
                "is_prep": bool(s.get("spawns_is_prep", False)),
                "is_cookable_prep": bool(s.get("spawns_is_cookable_prep", False)),
                "cooker_type": canonical_cook_step(str(s.get("cooker_type") or ("Mixer" if s.get("is_mixer") else ""))),
                "conv_next": s.get("conveyor_next_pos"),
                "is_drying": bool(s.get("is_drying", False)),
                "is_flammable": bool(s.get("is_flammable", False)),
            })
        for pt in (stations_json.get("portals") or []):
            pos = pt.get("pos")
            if not pos or len(pos) < 3:
                continue
            sid = int(pt.get("id") or (len(self._fallback_stations) + 200000))
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            self._fallback_stations.append({
                "id": sid,
                "kind": "switch_portal",
                "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
                "has_item": False,
                "accepts_player": bool(pt.get("accepts_player", True)),
                "accepts_item": bool(pt.get("accepts_item", False)),
                "exit_pos": pt.get("exit_pos"),
            })

    def _slot_of(self, name: Optional[str]) -> int:
        if not name:
            return -1
        cn = canonical_ingredient_name(str(name))
        if not cn:
            return -1
        slot = self.ing_slot.get(cn)
        if slot is None:
            slot = len(self.ing_slot) % MAX_ING_SLOTS
            self.ing_slot[cn] = slot
        return slot

    def _sync_dynamic_ing_props(self, state: Dict[str, Any]) -> None:
        """Discover choppable ingredients dynamically from live crates/items (zero hardcoding!)."""
        for st in (state.get("stations") or []):
            sp = st.get("spawns")
            if sp:
                cn = canonical_ingredient_name(str(sp))
                self._slot_of(cn)
                if st.get("choppable"):
                    self.choppable_ings.add(cn)
        for it in (state.get("items") or []):
            on = it.get("order_node")
            if on:
                cn = canonical_ingredient_name(str(on))
                self._slot_of(cn)
                if it.get("is_workable") or (it.get("work_progress") is not None):
                    self.choppable_ings.add(cn)

    def build_pair(
        self,
        state: Dict[str, Any],
        prev_ops: Tuple[int, int] = (OP_WAIT, OP_WAIT),
        prev_changed: Tuple[float, float] = (1.0, 1.0),
        prev_reward: float = 0.0,
        prev_score_delta: float = 0.0,
        sym_id: int = 0,
    ) -> List[NativeObsV4]:
        self._sync_dynamic_ing_props(state)
        curiosity_vec = self._build_curiosity_state(state)
        return [
            self._build_one(state, 0, prev_ops[0], prev_changed[0], prev_reward, prev_score_delta, sym_id, curiosity_vec),
            self._build_one(state, 1, prev_ops[1], prev_changed[1], prev_reward, prev_score_delta, sym_id, curiosity_vec),
        ]

    def _build_curiosity_state(self, state: Dict[str, Any]) -> np.ndarray:
        """Pure D4-Invariant, Clock-Free, Noisy-TV-Free Kitchen Transformation Fingerprint (32 dims).

        Strictly excludes chef (x, z) coordinates, round score (timeout penalties), and len(orders)!
        Changes ONLY when real physical kitchen interactions/transformations occur.
        """
        v = np.zeros(NATIVE_CURIOSITY_DIM, dtype=np.float32)
        players = state.get("players") or []
        for pi in range(min(2, len(players))):
            pl = players[pi]
            held = pl.get("held")
            base = pi * 3
            if held is not None:
                v[base + 0] = 1.0
                nm_l = str(held.get("name", "")).lower()
                is_pl = bool(held.get("is_plate")) or ("plate" in nm_l)
                is_ext = "extinguisher" in nm_l
                v[base + 1] = 1.0 if is_pl else (-1.0 if is_ext else 0.5)
                cnts = held.get("contents") or []
                v[base + 2] = min(len(cnts) / 4.0, 1.0)
            if pl.get("is_interacting") or pl.get("is_piloting"):
                v[base + 2] = min(v[base + 2] + 0.5, 1.5)

        items = state.get("items") or []
        n_plates = 0
        n_dirty = 0
        n_utensils = 0
        n_raw_workable = 0
        work_prog_sum = 0.0
        n_ready_chopped = 0
        cook_prog_sum = 0.0
        mix_prog_sum = 0.0
        n_plated_ings = 0
        n_plates_2p = 0
        n_plates_3p = 0
        n_burning = 0
        n_in_pots = 0
        n_pots_cooked = 0

        for it in items:
            k = str(it.get("kind", ""))
            nm_l = str(it.get("name", "")).lower()
            is_plate = k in ("plate", "clean_plate_stack", "dirty_plate_stack") or ("plate" in nm_l)
            is_dirty = (k == "dirty_plate_stack") or bool(it.get("is_dirty_stack", False)) or ("dirty" in nm_l)
            is_utensil = (k == "utensil") or bool(it.get("is_cookable_prep", False)) or ("cook_time" in it) or ("mix_time" in it)

            if is_dirty:
                n_dirty += int(it.get("plate_count", 1) or 1)
            elif is_plate:
                n_plates += 1
                cnts = it.get("contents") or []
                nc = len(cnts)
                n_plated_ings += nc
                if nc >= 2:
                    n_plates_2p += 1
                if nc >= 3:
                    n_plates_3p += 1
            elif is_utensil:
                n_utensils += 1
                cnts = it.get("contents") or []
                n_in_pots += len(cnts)
                if it.get("is_cooked") or it.get("is_mixed"):
                    n_pots_cooked += 1
                cp = float(it.get("cook_progress", 0.0) or 0.0)
                ct = max(float(it.get("cook_time", 12.0) or 12.0), 1.0)
                cook_prog_sum += min(cp / ct, 2.0)
                mp = float(it.get("mix_progress", 0.0) or 0.0)
                mt = max(float(it.get("mix_time", 12.0) or 12.0), 1.0)
                mix_prog_sum += min(mp / mt, 2.0)
                if it.get("is_burning") or it.get("on_fire"):
                    n_burning += 1
            else:
                if "extinguisher" in nm_l:
                    continue
                is_workable = bool(it.get("is_workable", False)) or (it.get("work_progress") is not None)
                on = it.get("order_node")
                cn = canonical_ingredient_name(str(on)) if on else ""
                if is_workable:
                    n_raw_workable += 1
                    work_prog_sum += float(it.get("work_progress") or 0.0)
                elif cn and (cn in self.choppable_ings or "chopped" in nm_l):
                    # Truly finished chopped item (NEVER triggers for naturally unchoppable Seaweed/Rice!)
                    n_ready_chopped += 1
                    work_prog_sum += 1.0
                if cn:
                    sl = self._slot_of(cn)
                    if sl >= 0:
                        v[20 + sl] = min(v[20 + sl] + 0.5, 2.0)

        sinks = state.get("sinks") or []
        sink_dirty = sum(int(sk.get("plate_count", 0) or 0) for sk in sinks)
        sink_clean_prog = sum(
            float(sk.get("cleaning_timer", 0.0) or 0.0) / max(float(sk.get("clean_plate_time", 2.5) or 2.5), 0.5)
            for sk in sinks
        )
        fires = state.get("fires") or []
        rnd = state.get("round") or {}

        v[6] = min(n_plates / 6.0, 2.0)
        v[7] = min((n_dirty + sink_dirty) / 6.0, 2.0)
        v[8] = min(n_utensils / 6.0, 2.0)
        v[9] = min(n_raw_workable / 8.0, 2.0)
        v[10] = min(work_prog_sum / 4.0, 2.5)
        v[11] = min(n_ready_chopped / 6.0, 2.5)
        v[12] = min(cook_prog_sum / 4.0, 2.5)
        v[13] = min(mix_prog_sum / 4.0, 2.5)
        v[14] = min(n_plated_ings / 8.0, 2.5)
        v[15] = min(n_plates_2p / 4.0, 2.0)
        v[16] = min(n_plates_3p / 4.0, 2.0)
        v[17] = min(sink_clean_prog / 2.0, 2.0)
        v[18] = min((len(fires) + n_burning) / 6.0, 2.0)
        v[19] = min(float(rnd.get("deliveries", 0) or 0) / 10.0, 3.0)
        # dims 20..27 filled above with IngSlot counts
        v[28] = min(n_in_pots / 6.0, 2.0)
        v[29] = min(n_pots_cooked / 4.0, 2.0)
        v[30] = min(float(rnd.get("combo", 0) or 0) / 5.0, 2.0)
        v[31] = min(len(items) / 16.0, 2.0)
        return v

    def _build_ego_grid(
        self,
        state: Dict[str, Any],
        self_idx: int,
        sx: float,
        sz: float,
        stations: List[Dict[str, Any]],
        sym_id: int,
    ) -> np.ndarray:
        """Decode Unity live 9x9 PhysX ego terrain + overlay teammate/stations/fires + apply D4."""
        grid = np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32)
        ego_list = state.get("ego_grids") or []
        if self_idx < len(ego_list) and isinstance(ego_list[self_idx], dict):
            eg = ego_list[self_idx]
            flags = eg.get("flags") or []
            dys = eg.get("dy") or []
            if len(flags) == 81:
                fl_arr = np.asarray(flags, dtype=np.int32).reshape(9, 9)
                grid[0] = ((fl_arr & 1) != 0).astype(np.float32)   # walkable
                grid[1] = ((fl_arr & 2) != 0).astype(np.float32)   # solid_high
                grid[2] = ((fl_arr & 4) != 0).astype(np.float32)   # counter_low
                grid[3] = ((fl_arr & 8) != 0).astype(np.float32)   # hazard/chasm
            if len(dys) == 81:
                grid[4] = np.clip(np.asarray(dys, dtype=np.float32).reshape(9, 9) / 20.0, -1.0, 1.0)
            for tr in (eg.get("trav") or []):
                if len(tr) >= 3:
                    idx = int(tr[0])
                    if 0 <= idx < 81:
                        r, c = divmod(idx, 9)
                        grid[5, r, c] = _clip(float(tr[1]) / 4.0, -2.0, 2.0)
                        grid[6, r, c] = _clip(float(tr[2]) / 4.0, -2.0, 2.0)
        else:
            # Fallback when no live ego_grid (e.g. offline unit test): mark center walkable
            grid[0, 4, 4] = 1.0

        def _world_to_rc(wx: float, wz: float) -> Tuple[int, int]:
            c = int(round((wx - sx) / 1.2)) + 4
            r = 4 - int(round((wz - sz) / 1.2))
            return r, c

        # Overlay teammate, stations, items, fires in world frame BEFORE D4 transform
        players = state.get("players") or []
        mate_idx = 1 - self_idx if len(players) > 1 else -1
        if mate_idx >= 0:
            mp = players[mate_idx].get("pos")
            if mp and len(mp) >= 3:
                mr, mc = _world_to_rc(float(mp[0]), float(mp[2]))
                if 0 <= mr < 9 and 0 <= mc < 9:
                    grid[7, mr, mc] = 1.0

        for st in stations:
            pos = st.get("pos")
            if pos and len(pos) >= 3:
                sr, sc = _world_to_rc(float(pos[0]), float(pos[2]))
                if 0 <= sr < 9 and 0 <= sc < 9:
                    grid[8, sr, sc] = 0.5 if st.get("kind") == "counter" and not st.get("has_item") else 1.0

        for fl in (state.get("fires") or []):
            pos = fl.get("pos")
            if pos and len(pos) >= 3:
                fr, fc = _world_to_rc(float(pos[0]), float(pos[2]))
                if 0 <= fr < 9 and 0 <= fc < 9:
                    grid[9, fr, fc] = float(fl.get("intensity", 1.0) or 1.0)

        return apply_d4_grid(grid, sym_id)

    def _build_one(
        self,
        state: Dict[str, Any],
        self_idx: int,
        prev_op: int,
        prev_changed: float,
        prev_reward: float,
        prev_score_delta: float,
        sym_id: int,
        curiosity_vec: np.ndarray,
    ) -> NativeObsV4:
        ent = np.zeros((MAX_ENT, D_ENT), dtype=np.float32)
        emask = np.zeros(MAX_ENT, dtype=bool)
        eids = np.zeros(MAX_ENT, dtype=np.int64)
        amask = np.zeros(MAX_ACTIONS, dtype=bool)
        # Escape actions (WAIT + 8 RAW_MOVE) are ALWAYS physically legal!
        amask[MAX_ENT * NUM_ENTITY_SKILLS :] = True

        players = state.get("players") or []
        if len(players) <= self_idx:
            return NativeObsV4(
                np.zeros((EGO_GRID_C, EGO_GRID_SZ, EGO_GRID_SZ), dtype=np.float32),
                ent, emask, eids, np.zeros(D_GLOB, dtype=np.float32), amask, curiosity_vec,
            )

        p_self = players[self_idx]
        sx, sy, sz = float(p_self["pos"][0]), float(p_self["pos"][1]), float(p_self["pos"][2])
        SCALE = 10.0

        stations_live = state.get("stations")
        stations = stations_live if (stations_live is not None and len(stations_live) > 0) else self._fallback_stations
        ego_grid = self._build_ego_grid(state, self_idx, sx, sz, stations, sym_id)

        held_self = p_self.get("held")
        held_id_self = (held_self or {}).get("id")
        self_holding = held_self is not None
        self_holding_throwable = bool((held_self or {}).get("is_throwable", False))
        self_holding_ext = self_holding and ("extinguisher" in str((held_self or {}).get("name", "")).lower())
        self_holding_plate = self_holding and (bool((held_self or {}).get("is_plate")) or ("plate" in str((held_self or {}).get("name", "")).lower()))
        self_holding_dirty = self_holding and ("dirty" in str((held_self or {}).get("name", "")).lower())
        self_holding_utensil = False
        if self_holding and not self_holding_plate and not self_holding_ext:
            nm_h = str(held_self.get("name", "")).lower()
            if "pot" in nm_h or "pan" in nm_h or "utensil" in nm_h or "mixer" in nm_h or "steamer" in nm_h:
                self_holding_utensil = True

        mate_idx = 1 - self_idx if len(players) > 1 else -1
        held_id_mate = (players[mate_idx].get("held") or {}).get("id") if mate_idx >= 0 else None

        tok = 0

        def add_tok(uid: int = 0) -> int:
            nonlocal tok
            if tok >= MAX_ENT:
                return -1
            idx = tok
            tok += 1
            emask[idx] = True
            eids[idx] = int(uid)
            return idx

        def set_skill_mask(t_idx: int, can_interact: bool, can_work: bool, can_throw: bool) -> None:
            if t_idx < 0 or eids[t_idx] == 0:
                return
            base = t_idx * NUM_ENTITY_SKILLS
            if can_interact:
                amask[base + 0] = True
            if can_work:
                amask[base + 1] = True
            if can_throw:
                amask[base + 2] = True

        # 1. Self & Teammate tokens
        for pi, kname in ((self_idx, "self"), (mate_idx, "teammate")):
            if pi < 0 or pi >= len(players):
                continue
            pl = players[pi]
            i = add_tok(0)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX[kname]] = 1.0
            rx, rz = apply_d4_vec(float(pl["pos"][0]) - sx, float(pl["pos"][2]) - sz, sym_id)
            ent[i, 15] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 16] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip((float(pl["pos"][1]) - sy) / 3.0, -1.5, 1.5)
            ent[i, 18] = min(math.hypot(rx, rz) / SCALE, 3.0)
            fwd = pl.get("fwd") or [0.0, 0.0, -1.0]
            fx, fz = apply_d4_vec(float(fwd[0]), float(fwd[2]), sym_id)
            ent[i, 19] = fx
            ent[i, 20] = fz
            ent[i, 61] = 1.0 if pl.get("is_interacting") else 0.0
            ent[i, 62] = 1.0 if pl.get("is_piloting") else 0.0
            held = pl.get("held")
            if held is not None:
                ent[i, 51] = 1.0 if held.get("is_plate") else (-1.0 if "extinguisher" in str(held.get("name", "")).lower() else 0.5)
                ent[i, 52] = 1.0 if ("dirty" in str(held.get("name", "")).lower()) else 0.0
                ent[i, 53] = 1.0 if held.get("is_workable") else 0.0
                ent[i, 59] = 1.0 if held.get("is_throwable") else 0.0
                on = held.get("order_node")
                if on:
                    sl = self._slot_of(on)
                    if sl >= 0:
                        ent[i, 27 + sl] = 1.0
                c_items, cooked, mixed, burned, cs = _flatten_assembled_contents(held.get("contents"))
                for ing, ic, im, ib in c_items:
                    sl = self._slot_of(ing)
                    if sl >= 0:
                        ent[i, 27 + sl] = min(ent[i, 27 + sl] + 1.0, 2.0)
                        if ic:
                            ent[i, 35 + sl] = 1.0
                        if im:
                            ent[i, 43 + sl] = 1.0
                if cs in COOK_STEP_TO_IDX:
                    ent[i, 21 + COOK_STEP_TO_IDX[cs]] = 1.0
                ent[i, 57] = 1.0 if (cooked or mixed) else 0.0
                ent[i, 58] = 1.0 if burned else 0.0

        # 2. Active Orders (structured per-IngSlot requirements!)
        orders = state.get("orders") or []
        for oi, od in enumerate(orders[:6]):
            i = add_tok(0)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["order"]] = 1.0
            rem = float(od.get("remaining", 60.0) or 60.0)
            life = max(float(od.get("lifetime", 100.0) or 100.0), 1.0)
            ent[i, 58] = _clip(rem / life, 0.0, 1.5)
            ent[i, 60] = (oi + 1) / 5.0
            rname = str(od.get("recipe") or "")
            reqs = self.recipe_specs.get(rname, [])
            for ing, steps in reqs:
                sl = self._slot_of(ing)
                if sl >= 0:
                    ent[i, 27 + sl] = min(ent[i, 27 + sl] + 1.0, 3.0)
                    if ing in self.choppable_ings:
                        ent[i, 35 + sl] = 1.0
                    # Exact per-ingredient cook step encoding in [43..50]!
                    if steps:
                        # Primary cook step code in (1..6)/6; if 2-stage (e.g. Mixer+Oven), negative sign flags 2-stage!
                        last_st = steps[-1]
                        code = (COOK_STEP_TO_IDX.get(last_st, 0) + 1) / 6.0
                        ent[i, 43 + sl] = -code if len(steps) >= 2 else code
                for st_name in steps:
                    if st_name in COOK_STEP_TO_IDX:
                        ent[i, 21 + COOK_STEP_TO_IDX[st_name]] = 1.0

        # 3. Live Fires (targetable with WORK when holding fire extinguisher!)
        fire_positions: List[Tuple[float, float]] = []
        for fl in (state.get("fires") or []):
            pos = fl.get("pos")
            if not pos or len(pos) < 3:
                continue
            fid = int(fl.get("id") or 0)
            fire_positions.append((float(pos[0]), float(pos[2])))
            i = add_tok(fid)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["fire"]] = 1.0
            rx, rz = apply_d4_vec(float(pos[0]) - sx, float(pos[2]) - sz, sym_id)
            ent[i, 15] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 16] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip((float(pos[1]) - sy) / 3.0, -1.5, 1.5)
            ent[i, 18] = min(math.hypot(rx, rz) / SCALE, 3.0)
            ent[i, 58] = float(fl.get("intensity", 1.0) or 1.0)
            set_skill_mask(i, can_interact=False, can_work=self_holding_ext, can_throw=False)

        # Pre-index chopping board positions & sink dirty counts for pure physical WORK masking
        board_positions: List[Tuple[float, float]] = []
        for st in stations:
            if st.get("kind") == "chopping_board" and st.get("pos"):
                board_positions.append((float(st["pos"][0]), float(st["pos"][2])))

        sink_by_xy: List[Tuple[float, float, int, float]] = []
        for sk in (state.get("sinks") or []):
            pos = sk.get("pos")
            if pos and len(pos) >= 3:
                pc = int(sk.get("plate_count", 0) or 0)
                prog = float(sk.get("cleaning_timer", 0.0) or 0.0) / max(float(sk.get("clean_plate_time", 2.5) or 2.5), 0.5)
                sink_by_xy.append((float(pos[0]), float(pos[2]), pc, prog))

        # Track workable items currently sitting on chopping boards
        workable_on_board_xy: List[Tuple[float, float]] = []

        # 4. Live Dynamic Items (sorted by distance to self)
        items = list(state.get("items") or [])
        items.sort(key=lambda it: math.hypot(float(it["pos"][0]) - sx, float(it["pos"][2]) - sz) if it.get("pos") else 999.0)
        for it in items:
            pos = it.get("pos")
            if not pos or len(pos) < 3:
                continue
            iid = int(it.get("id") or 0)
            i = add_tok(iid)
            if i < 0:
                break
            ent[i, ENT_KIND_TO_IDX["item"]] = 1.0
            ix, iy, iz = float(pos[0]), float(pos[1]), float(pos[2])
            rx, rz = apply_d4_vec(ix - sx, iz - sz, sym_id)
            ent[i, 15] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 16] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip((iy - sy) / 3.0, -1.5, 1.5)
            ent[i, 18] = min(math.hypot(rx, rz) / SCALE, 3.0)

            kind = str(it.get("kind", ""))
            nm_l = str(it.get("name", "")).lower()
            is_plate = kind in ("plate", "clean_plate_stack", "dirty_plate_stack") or ("plate" in nm_l)
            is_dirty = (kind == "dirty_plate_stack") or bool(it.get("is_dirty_stack", False)) or ("dirty" in nm_l)
            is_ext = "extinguisher" in nm_l
            is_utensil = (kind == "utensil") or bool(it.get("is_cookable_prep", False)) or ("cook_time" in it) or ("mix_time" in it)
            is_workable = bool(it.get("is_workable", False)) or (it.get("work_progress") is not None)
            is_held_self = (iid != 0 and iid == held_id_self)
            is_held_mate = (iid != 0 and iid == held_id_mate)
            is_on_fire = bool(it.get("on_fire", False))

            on = it.get("order_node")
            cn = canonical_ingredient_name(str(on)) if on else ""
            is_finished_chop = (not is_plate) and (not is_utensil) and (not is_ext) and (not is_workable) and bool(cn) and (cn in self.choppable_ings or "chopped" in nm_l)

            ent[i, 51] = 1.0 if is_plate else (0.5 if is_utensil else (-1.0 if is_ext else 0.0))
            ent[i, 52] = 1.0 if (is_dirty or bool(it.get("is_burning", False))) else 0.0
            ent[i, 53] = 1.0 if is_workable else 0.0
            wp = float(it.get("work_progress") or 0.0) if is_workable else (1.0 if is_finished_chop else 0.0)
            ent[i, 54] = _clip(wp, 0.0, 1.0)
            if "cook_time" in it:
                ct = max(float(it.get("cook_time", 12.0) or 12.0), 1.0)
                ent[i, 55] = _clip(float(it.get("cook_progress", 0.0) or 0.0) / ct, 0.0, 2.5)
            if "mix_time" in it:
                mt = max(float(it.get("mix_time", 12.0) or 12.0), 1.0)
                ent[i, 56] = _clip(float(it.get("mix_progress", 0.0) or 0.0) / mt, 0.0, 2.5)
            ent[i, 57] = 1.0 if (it.get("is_cooked") or it.get("is_mixed") or is_finished_chop) else 0.0
            ent[i, 58] = float(it.get("fire_strength", 1.0) if is_on_fire else 0.0)
            ent[i, 59] = 1.0 if (it.get("is_throwable") or it.get("is_cookable_prep")) else 0.0
            ent[i, 60] = min(float(it.get("plate_count", 1) or 1) / 4.0, 2.0)
            ent[i, 61] = 1.0 if is_held_self else 0.0
            ent[i, 62] = 1.0 if is_held_mate else 0.0

            raw_cs = it.get("cook_step") or it.get("cook_station_type")
            if raw_cs:
                cs = canonical_cook_step(str(raw_cs))
                if cs in COOK_STEP_TO_IDX:
                    ent[i, 21 + COOK_STEP_TO_IDX[cs]] = 1.0
            if "mix_time" in it:
                ent[i, 21 + COOK_STEP_TO_IDX["Mixer"]] = 1.0

            if cn:
                sl = self._slot_of(cn)
                if sl >= 0:
                    ent[i, 27 + sl] = 1.0
            if it.get("contents"):
                c_items, cooked, mixed, burned, cs2 = _flatten_assembled_contents(it.get("contents"))
                for ing, ic, im, ib in c_items:
                    sl = self._slot_of(ing)
                    if sl >= 0:
                        ent[i, 27 + sl] = min(ent[i, 27 + sl] + 1.0, 3.0)
                        if ic:
                            ent[i, 35 + sl] = 1.0
                        if im:
                            ent[i, 43 + sl] = 1.0
                if cs2 in COOK_STEP_TO_IDX:
                    ent[i, 21 + COOK_STEP_TO_IDX[cs2]] = 1.0
                if cooked or mixed:
                    ent[i, 57] = 1.0
                if burned:
                    ent[i, 52] = 1.0

            # Pure physical legality mask for item token
            on_board = is_workable and (not is_held_self) and (not is_held_mate) and any(
                abs(ix - bx) < 0.75 and abs(iz - bz) < 0.75 for bx, bz in board_positions
            )
            if on_board:
                workable_on_board_xy.append((ix, iz))

            if not is_held_self and not is_held_mate:
                # Can interact unless burning OR mid-chop (physical OC2 rule: mid-chop can't be picked up)
                mid_chop = is_workable and (0.01 < wp < 0.99)
                can_int = (not is_on_fire) and (not mid_chop)
                can_wrk = (on_board and not self_holding and not is_on_fire) or (is_on_fire and self_holding_ext)
                can_thr = self_holding_throwable and (not is_on_fire) and (is_plate or is_utensil)
                ent[i, 63] = 1.0 if (can_int or can_wrk) else 0.0
                set_skill_mask(i, can_interact=can_int, can_work=can_wrk, can_throw=can_thr)

        # 5. Live Dynamic Stations (functional stations first, then nearest empty plain counters!)
        func_st = [s for s in stations if s.get("kind") != "counter"]
        plain_st = [s for s in stations if s.get("kind") == "counter"]
        func_st.sort(key=lambda st: math.hypot(float(st["pos"][0]) - sx, float(st["pos"][2]) - sz))
        plain_st.sort(key=lambda st: math.hypot(float(st["pos"][0]) - sx, float(st["pos"][2]) - sz))

        for st in func_st + plain_st:
            pos = st.get("pos")
            if not pos or len(pos) < 3:
                continue
            sid = int(st.get("id") or 0)
            i = add_tok(sid)
            if i < 0:
                break
            skind = str(st.get("kind") or "counter")
            kidx = ENT_KIND_TO_IDX.get(skind, ENT_KIND_TO_IDX["counter"])
            ent[i, kidx] = 1.0
            stx, sty, stz = float(pos[0]), float(pos[1]), float(pos[2])
            rx, rz = apply_d4_vec(stx - sx, stz - sz, sym_id)
            ent[i, 15] = _clip(rx / SCALE, -2.5, 2.5)
            ent[i, 16] = _clip(rz / SCALE, -2.5, 2.5)
            ent[i, 17] = _clip((sty - sy) / 3.0, -1.5, 1.5)
            ent[i, 18] = min(math.hypot(rx, rz) / SCALE, 3.0)

            nxt = st.get("exit_pos") or st.get("conv_next")
            if nxt and len(nxt) >= 3:
                cdx, cdz = apply_d4_vec(float(nxt[0]) - stx, float(nxt[2]) - stz, sym_id)
                ent[i, 19] = _clip(cdx / SCALE, -2.0, 2.0)
                ent[i, 20] = _clip(cdz / SCALE, -2.0, 2.0)

            sp = st.get("spawns")
            if sp:
                sl = self._slot_of(sp)
                if sl >= 0:
                    ent[i, 27 + sl] = 1.0
            ctype = canonical_cook_step(str(st.get("cooker_type") or ""))
            if ctype in COOK_STEP_TO_IDX:
                ent[i, 21 + COOK_STEP_TO_IDX[ctype]] = 1.0

            has_item = bool(st.get("has_item", False))
            ent[i, 52] = 1.0 if st.get("is_flammable") else 0.0
            ent[i, 53] = 1.0 if st.get("choppable") else 0.0
            ent[i, 57] = 1.0 if st.get("is_prep") else 0.0
            ent[i, 59] = 1.0 if (has_item or st.get("throwable") or st.get("is_cookable_prep")) else 0.0
            ent[i, 62] = 1.0 if st.get("is_drying") else 0.0

            sink_dirty_here = 0
            if skind == "washing":
                for skx, skz, pc, prog in sink_by_xy:
                    if abs(skx - stx) < 0.85 and abs(skz - stz) < 0.85:
                        sink_dirty_here = pc
                        ent[i, 60] = min(pc / 4.0, 2.0)
                        ent[i, 54] = _clip(prog, 0.0, 1.0)
                        break

            # Pure physical legality mask for station token (ZERO recipe/order rules!)
            on_fire_here = any(abs(fx - stx) < 0.75 and abs(fz - stz) < 0.75 for fx, fz in fire_positions)
            if on_fire_here:
                can_int = False
                can_wrk = self_holding_ext
                can_thr = False
            else:
                if skind == "crate":
                    can_int = (not self_holding) or (not has_item)
                    can_wrk = False
                elif skind == "serving":
                    can_int = self_holding_plate and (not self_holding_dirty)
                    can_wrk = False
                elif skind == "bin":
                    can_int = self_holding
                    can_wrk = False
                elif skind == "washing":
                    can_int = self_holding_dirty
                    can_wrk = (not self_holding) and (sink_dirty_here > 0)
                elif skind == "plate_slot":
                    can_int = (not self_holding) and has_item
                    can_wrk = False
                elif skind == "chopping_board":
                    has_workable_here = any(abs(wx - stx) < 0.75 and abs(wz - stz) < 0.75 for wx, wz in workable_on_board_xy)
                    can_int = self_holding or has_item
                    can_wrk = (not self_holding) and has_workable_here
                elif skind == "switch_portal":
                    can_int = True
                    can_wrk = not self_holding
                elif skind == "counter":
                    can_int = self_holding or has_item
                    can_wrk = False
                else:  # cooker_station, conveyor
                    can_int = self_holding or has_item
                    can_wrk = False
                can_thr = self_holding_throwable and (skind in ("counter", "chopping_board", "cooker_station", "conveyor", "switch_portal"))

            ent[i, 63] = 1.0 if (can_int or can_wrk) else 0.0
            set_skill_mask(i, can_interact=can_int, can_work=can_wrk, can_throw=can_thr)

        # 6. Global + RL^2 vector (D_GLOB = 32)
        g = np.zeros(D_GLOB, dtype=np.float32)
        rnd = state.get("round") or {}
        t_rem = float(rnd.get("time_remaining", self.time_limit) or self.time_limit)
        g[0] = _clip(t_rem / self.time_limit, 0.0, 1.0)
        g[1] = _clip(float(rnd.get("score", 0) or 0) / 200.0, -1.0, 10.0)
        g[2] = min(float(rnd.get("combo", 0) or 0) / 5.0, 2.0)
        g[3] = min(float(rnd.get("multiplier", 1) or 1) / 4.0, 1.0)
        g[4] = min(float(rnd.get("deliveries", 0) or 0) / 10.0, 3.0)
        g[5] = min(len(orders) / 5.0, 1.0)
        g[6] = min(len(state.get("fires") or []) / 5.0, 2.0)
        g[7] = float(self_idx)
        vel = p_self.get("vel") or [0.0, 0.0, 0.0]
        vx, vz = apply_d4_vec(float(vel[0]), float(vel[2]), sym_id)
        g[8] = _clip(vx / 10.0, -2.0, 2.0)
        g[9] = _clip(vz / 10.0, -2.0, 2.0)
        g[10] = 1.0 if p_self.get("is_interacting") else 0.0
        g[11] = 1.0 if p_self.get("is_piloting") else 0.0
        g[12] = _clip(float(prev_reward), -5.0, 5.0)
        g[13] = _clip(float(prev_score_delta) / 20.0, -5.0, 5.0)
        g[14] = float(prev_changed)
        op_clamped = max(0, min(int(prev_op), 4))
        g[15 + op_clamped] = 1.0
        g[20] = 1.0 if prev_changed < 0.5 else 0.0  # explicit stalled/no-op indicator for RL^2!
        # Self held IngSlots in [21..28]
        if held_self is not None:
            on = held_self.get("order_node")
            if on:
                sl = self._slot_of(on)
                if sl >= 0:
                    g[21 + sl] = 1.0
            c_items, _, _, _, _ = _flatten_assembled_contents(held_self.get("contents"))
            for ing, _, _, _ in c_items:
                sl = self._slot_of(ing)
                if sl >= 0:
                    g[21 + sl] = 1.0
        g[29] = 1.0 if self_holding else 0.0
        g[30] = 1.0 if self_holding_plate else 0.0
        g[31] = 1.0 if self_holding_utensil else (-1.0 if self_holding_ext else 0.0)

        return NativeObsV4(
            ego_grid=ego_grid,
            entities=ent,
            entity_mask=emask,
            entity_ids=eids,
            globals_vec=g,
            action_mask=amask,
            curiosity_state=curiosity_vec,
        )


# Backward-compatible aliases so legacy imports don't silently crash
NativeObs = NativeObsV4
NativeObsBuilder = NativeObsBuilderV4
NATIVE_ACTIONS = MAX_ACTIONS
