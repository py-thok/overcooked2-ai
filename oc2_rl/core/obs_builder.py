"""Pure-Physics, Zero-Heuristic Ego-Centric Relational Observation Builder (v2).

Strictly adheres to Hands-on Modern RL (Ch 11.3 RL², Ch 12.1 Curiosity, Ch 12.2 Action Masking):
  1. ZERO recipe-name or coordinate hardcoding: ingredients within a level are mapped to
     anonymous per-level slots `IngSlot 0..7`.
  2. ZERO human-engineered reasoning features: active Orders are exposed as first-class
     objective Entity Tokens (with required IngSlots, chop/cook flags, and cookware type),
     letting the Entity Transformer's self-attention discover order-matching & division of labor!
  3. PURE PHYSICAL LEGALITY Action Masking:
       - INTERACT: any physically walkable-reachable non-burning station/item (no order-matching
         babysitter filters, no single-item pot caps — supports multi-item ovens & pre-staging!)
       - WORK: chopping board with unchopped item, washing sink with dirty plate, OR holding an
         extinguisher targeting an active fire cell!
       - THROW_AT: NO walkable-reachability constraint! Allowed across rivers/chasms whenever
         holding a throwable ingredient and a clear throw bank cell exists within range!
  4. RL² In-Context Adaptation Feedback: includes `(prev_r_ext, prev_state_changed, prev_op)`
     in globals_vec so the recurrent GRU detects failed interactions & adapts online!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)

from oc2_rl.core.schema import (
    COOK_STEP_TO_ID,
    ItemTokenState,
    LevelSpec,
    RecipeDef,
    StateSnapshot,
    StationDef,
    canonical_cook_step,
)
from oc2_rl.skills.macro_exec import (
    SKILL_INTERACT,
    SKILL_THROW_AT,
    SKILL_WORK,
    best_throw_origin_cell,
    min_walk_distance_to_cell,
)


LOCAL_GRID_C = 12
LOCAL_GRID_SIZE = 9
LOCAL_GRID_HALF = LOCAL_GRID_SIZE // 2

MAX_ORDERS = 5
MAX_ENTITIES = 56       # [0]=Self, [1]=Partner, [2..6]=Orders, [7..]=Stations + Items + Empty Counters
MAX_ING_SLOTS = 8       # Anonymous level-local ingredient slots (0..7)
D_ENT = 52              # Objective per-entity feature dimension
D_GLOB = 32             # Ego-centric global + RL^2 previous-step feedback
NUM_ENTITY_SKILLS = 3   # 0=INTERACT, 1=WORK, 2=THROW_AT
MAX_ACTIONS = MAX_ENTITIES * NUM_ENTITY_SKILLS + 1  # +1 for WAIT (index MAX_ACTIONS-1)
CURIOSITY_DIM = 48      # Compact noise-free kitchen state summary for RND & Episodic NGU


@dataclass
class AgentObs:
    """Single-agent ego-centric observation tensors + pure physical action mask."""
    local_grid: np.ndarray     # float32 (12, 9, 9)
    entities: np.ndarray       # float32 (MAX_ENTITIES, D_ENT)
    entity_mask: np.ndarray    # bool    (MAX_ENTITIES,) True = valid token
    entity_rcs: np.ndarray     # int32   (MAX_ENTITIES, 2) target (row, col)
    globals_vec: np.ndarray    # float32 (D_GLOB,)
    action_mask: np.ndarray    # bool    (MAX_ACTIONS,) True = physically legal action


class RelationalObsBuilder:
    """Stateless-per-step pure-physics observation & physical mask builder."""

    def __init__(self, level: LevelSpec):
        self.set_level(level)

    def set_level(self, level: LevelSpec) -> None:
        self.level = level
        self._recipe_by_name: Dict[str, RecipeDef] = {r.name: r for r in level.recipes}
        self._func_stations: List[StationDef] = [
            s for s in level.stations if s.station_type != "counter"
        ]
        self._counters: List[StationDef] = [
            s for s in level.stations if s.station_type == "counter"
        ]
        # Build deterministic anonymous per-level ingredient slot mapping (0..MAX_ING_SLOTS-1)
        raw_names = set()
        for rec in level.recipes:
            for req in rec.requirements:
                raw_names.add(req.raw_name)
        for st in level.stations:
            if st.station_type == "crate" and st.spawns:
                raw_names.add(st.spawns)
        self._ing_slot: Dict[str, int] = {
            name: (idx % MAX_ING_SLOTS) for idx, name in enumerate(sorted(raw_names))
        }
        # Precompute O(1) walk distance grids per station (supports dynamic topology modes!)
        H, W = level.height, level.width
        self._cell_walk_dist_modes: List[Dict[Tuple[int, int], np.ndarray]] = []
        wd_list = level.walk_dist_modes if level.walk_dist_modes is not None else ([level.walk_dist] if level.walk_dist is not None else [])
        for m_idx, wd in enumerate(wd_list):
            d_map: Dict[Tuple[int, int], np.ndarray] = {}
            if wd is not None:
                for st in level.stations:
                    scs = list(st.stand_cells)
                    if m_idx == 1 and level.bridge_cells:
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = st.row + dr, st.col + dc
                            if (nr, nc) in level.bridge_cells and (nr, nc) not in scs:
                                scs.append((nr, nc))
                    if scs:
                        arr = wd[:, :, scs[0][0], scs[0][1]]
                        for sr, sc in scs[1:]:
                            arr = np.minimum(arr, wd[:, :, sr, sc])
                        d_map[(st.row, st.col)] = arr
            self._cell_walk_dist_modes.append(d_map)
        self._cell_walk_dist = self._cell_walk_dist_modes[0] if self._cell_walk_dist_modes else {}

        # Precompute padded static local-grid layers (walk, solid, low, tvx, tvz, func_st, empty_counter)
        pad = LOCAL_GRID_HALF
        sg = np.zeros((7, H + 2 * pad, W + 2 * pad), dtype=np.float32)
        sg[1, :, :] = 1.0  # out-of-bounds is solid
        sg[0, pad : pad + H, pad : pad + W] = level.walkable.astype(np.float32)
        sg[1, pad : pad + H, pad : pad + W] = level.solid.astype(np.float32)
        sg[2, pad : pad + H, pad : pad + W] = level.counter_low.astype(np.float32)
        sg[3, pad : pad + H, pad : pad + W] = level.travelator_vel[:, :, 0] * 0.25
        sg[4, pad : pad + H, pad : pad + W] = level.travelator_vel[:, :, 1] * 0.25
        for st in level.stations:
            if st.station_type != "counter":
                sg[5, pad + st.row, pad + st.col] = 1.0
            else:
                sg[6, pad + st.row, pad + st.col] = 1.0
        self._static_grid = sg

    def _fast_walk_dist(self, pr: int, pc: int, rc: Tuple[int, int], topology_mode: int = 0) -> float:
        m = 1 if (topology_mode and len(self._cell_walk_dist_modes) > 1) else 0
        arr = self._cell_walk_dist_modes[m].get(rc) if self._cell_walk_dist_modes else None
        if arr is not None:
            return float(arr[pr, pc])
        wd_modes = self.level.walk_dist_modes
        wd = wd_modes[m] if (wd_modes is not None and m < len(wd_modes)) else self.level.walk_dist
        if wd is not None:
            tr, tc = rc
            if 0 <= tr < self.level.height and 0 <= tc < self.level.width:
                if self.level.walkable[tr, tc] or (m == 1 and (tr, tc) in self.level.bridge_cells):
                    return float(wd[pr, pc, tr, tc])
        return min_walk_distance_to_cell(self.level, (pr, pc), rc, topology_mode=topology_mode)

    def _encode_cook_step(self, feat: np.ndarray, offset: int, step_name: str) -> None:
        cs = canonical_cook_step(step_name) if step_name else ""
        cid = COOK_STEP_TO_ID.get(cs, 0)
        if 1 <= cid <= 6:
            feat[offset + cid - 1] = 1.0

    def _encode_ing_slots(self, feat: np.ndarray, offset: int, names: List[str]) -> None:
        for nm in names:
            s_idx = self._ing_slot.get(nm)
            if s_idx is not None and 0 <= s_idx < MAX_ING_SLOTS:
                feat[offset + s_idx] = 1.0

    def _is_physically_interactable(
        self,
        held: Optional[ItemTokenState],
        st: Optional[StationDef],
        item: Optional[ItemTokenState],
        fire_level: float,
    ) -> bool:
        """Pure physical legality of pressing INTERACT at (st, item) — ZERO recipe/order heuristics!"""
        if fire_level > 0.0:
            return False  # Burning tile is physically locked until extinguished

        # Causal switch/trigger is always physically interactable (empty-handed or carrying!)
        if st is not None and st.station_type == "switch":
            return True

        if held is None:
            if item is not None and not item.is_held:
                if st is not None and st.station_type == "chopping_board" and 0.0 < item.chop_progress < 1.0 and not item.is_chopped:
                    return False  # Physical OC2 rule: cannot pick up mid-chop item
                if item.immovable:
                    return bool(item.is_burned and item.contents)  # Can only pull out extinguished burnt food
                return True
            if st is not None and st.station_type == "crate":
                return True
            return False

        # Holding an item: allow interacting with ANY physically valid receptacle/station/item
        if st is not None:
            if st.station_type == "serving":
                return held.kind == "plate" and not held.is_dirty
            if st.station_type == "bin":
                return held.kind == "ingredient" or bool(held.contents) or held.is_burned
            if st.station_type == "washing":
                return held.kind in ("plate", "dirty_plate_stack") and held.is_dirty
            if st.station_type in ("plate_return", "drying"):
                return False
            if st.station_type == "cooker":
                if item is None:
                    return held.kind == "utensil"
                if item.kind == "utensil":
                    # Any ingredient, clean plate, OR utensil (2-stage Mixer->Pan/Steamer pouring!) can physically interact
                    return held.kind in ("ingredient", "plate", "utensil") and not held.is_dirty
                return False
            # Counters, chopping boards, crates, conveyors: physically accept placement or item-on-item combine!
            return True

        # Loose unheld item on floor
        return item is not None and not item.is_held

    def _is_physically_workable(
        self,
        held: Optional[ItemTokenState],
        st: Optional[StationDef],
        item: Optional[ItemTokenState],
        fire_level: float,
    ) -> bool:
        """Pure physical legality of holding USE (`WORK`) at (st, item)."""
        # Firefighting: holding extinguisher facing an active fire cell!
        if held is not None:
            return held.kind == "extinguisher" and fire_level > 0.0
        if fire_level > 0.0 or st is None or item is None:
            return False
        if st.station_type == "chopping_board" and item.kind == "ingredient" and not item.is_chopped:
            props = self.level.ingredient_props.get(item.name, {})
            return bool(props.get("choppable", False) or props.get("needs_chop", False))
        if st.station_type == "washing" and item.is_dirty and item.plate_count > 0:
            return True
        return False

    def build_agent_obs(
        self,
        state: StateSnapshot,
        agent_idx: int,
        prev_r_ext: float = 0.0,
        prev_changed: float = 1.0,
        prev_op: int = 3,
    ) -> AgentObs:
        """Build complete objective Ego-Centric observation & pure physical action mask."""
        lvl = self.level
        p_self = state.players[agent_idx]
        p_partner = state.players[1 - agent_idx] if len(state.players) > 1 else p_self
        held_self = state.item_by_id(p_self.held_item_id) if p_self.held_item_id != -1 else None
        held_partner = state.item_by_id(p_partner.held_item_id) if p_partner.held_item_id != -1 else None

        item_by_rc: Dict[Tuple[int, int], ItemTokenState] = {}
        for it in state.items:
            if not it.is_held and not it.is_flying:
                item_by_rc[(it.row, it.col)] = it

        # ==============================================================
        # 1. Local Ego-Centric Grid (12, 9, 9) — O(1) static slice + O(items) overlay
        # ==============================================================
        grid = np.zeros((LOCAL_GRID_C, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE), dtype=np.float32)
        sr0, sc0 = p_self.row, p_self.col
        topo_mode = int(getattr(state, "topology_mode", 0))
        sg = self._static_grid
        grid[0:5] = sg[0:5, sr0 : sr0 + LOCAL_GRID_SIZE, sc0 : sc0 + LOCAL_GRID_SIZE]
        grid[6] = sg[5, sr0 : sr0 + LOCAL_GRID_SIZE, sc0 : sc0 + LOCAL_GRID_SIZE]
        grid[11] = sg[6, sr0 : sr0 + LOCAL_GRID_SIZE, sc0 : sc0 + LOCAL_GRID_SIZE]

        # Dynamic walkable terrain overlay (when causal switch opened dynamic bridges!)
        if topo_mode and lvl.bridge_cells:
            for br, bc in lvl.bridge_cells:
                lr = br - sr0 + LOCAL_GRID_HALF
                lc = bc - sc0 + LOCAL_GRID_HALF
                if 0 <= lr < LOCAL_GRID_SIZE and 0 <= lc < LOCAL_GRID_SIZE:
                    grid[0, lr, lc] = 1.0  # walkable
                    grid[1, lr, lc] = 0.0  # not solid
                    grid[2, lr, lc] = 0.0  # not low counter/chasm

        pr_l = p_partner.row - sr0 + LOCAL_GRID_HALF
        pc_l = p_partner.col - sc0 + LOCAL_GRID_HALF
        if 0 <= pr_l < LOCAL_GRID_SIZE and 0 <= pc_l < LOCAL_GRID_SIZE:
            grid[5, pr_l, pc_l] = 1.0

        for (ir, ic), it in item_by_rc.items():
            lr = ir - sr0 + LOCAL_GRID_HALF
            lc = ic - sc0 + LOCAL_GRID_HALF
            if 0 <= lr < LOCAL_GRID_SIZE and 0 <= lc < LOCAL_GRID_SIZE:
                grid[7, lr, lc] = 1.0
                grid[11, lr, lc] = 0.0  # counter no longer empty
                if it.kind in ("plate", "clean_plate_stack", "dirty_plate_stack"):
                    grid[8, lr, lc] = 1.0
                elif it.kind == "utensil":
                    grid[9, lr, lc] = 1.0

        if state.fire_cells:
            for (fr, fc), flvl in state.fire_cells.items():
                lr = fr - sr0 + LOCAL_GRID_HALF
                lc = fc - sc0 + LOCAL_GRID_HALF
                if 0 <= lr < LOCAL_GRID_SIZE and 0 <= lc < LOCAL_GRID_SIZE:
                    grid[10, lr, lc] = float(flvl)

        # ==============================================================
        # 2. Pure Objective Entity Tokens (56, 52) + Pure Physical Mask
        # ==============================================================
        entities = np.zeros((MAX_ENTITIES, D_ENT), dtype=np.float32)
        entity_mask = np.zeros((MAX_ENTITIES,), dtype=bool)
        entity_rcs = np.zeros((MAX_ENTITIES, 2), dtype=np.int32)
        action_mask = np.zeros((MAX_ACTIONS,), dtype=bool)
        action_mask[-1] = True  # WAIT always legal

        def _fill_world_token(
            idx: int,
            wx: float,
            wz: float,
            rc: Tuple[int, int],
            cat_idx: int,
            st: Optional[StationDef],
            it: Optional[ItemTokenState],
            allow_pointer: bool,
        ) -> None:
            feat = entities[idx]
            entity_mask[idx] = True
            entity_rcs[idx, 0] = rc[0]
            entity_rcs[idx, 1] = rc[1]

            # Relative geometry & reachability (8 dims: 0..7) — zero scalar np.clip!
            feat[0] = _clamp((wx - p_self.x) * 0.1, -2.0, 2.0)
            feat[1] = _clamp((wz - p_self.z) * 0.1, -2.0, 2.0)
            wd_self = self._fast_walk_dist(p_self.row, p_self.col, rc, topo_mode)
            wd_part = self._fast_walk_dist(p_partner.row, p_partner.col, rc, topo_mode)
            reach_s = math.isfinite(wd_self)
            reach_p = math.isfinite(wd_part)
            feat[2] = (25.0 if wd_self > 25.0 else wd_self) * 0.05 if reach_s else 1.5
            feat[3] = _clamp((wx - p_partner.x) * 0.1, -2.0, 2.0)
            feat[4] = _clamp((wz - p_partner.z) * 0.1, -2.0, 2.0)
            feat[5] = (25.0 if wd_part > 25.0 else wd_part) * 0.05 if reach_p else 1.5
            feat[6] = 1.0 if reach_s else 0.0
            feat[7] = 1.0 if reach_p else 0.0

            # Entity category one-hot (13 dims: 8..20)
            feat[8 + cat_idx] = 1.0

            # Fire intensity on this cell
            fire_lvl = float(state.fire_cells.get(rc, 0.0))

            # Item kind & physical state (dims 21..51)
            if it is not None:
                if it.kind == "ingredient":
                    feat[21] = 1.0
                    props = lvl.ingredient_props.get(it.name, {})
                    feat[35] = 1.0 if props.get("needs_chop", False) else 0.0
                    feat[36] = 1.0 if props.get("needs_cook", False) else 0.0
                    if it.contents:
                        feat[37] = min(len(it.contents), 4) / 4.0
                        self._encode_ing_slots(feat, 44, [c[0] for c in it.contents])
                    else:
                        feat[37] = 0.25
                        self._encode_ing_slots(feat, 44, [it.name])
                    self._encode_cook_step(feat, 38, str(props.get("cook_step", "")))
                    if props.get("cook_step_2"):
                        self._encode_cook_step(feat, 38, str(props.get("cook_step_2", "")))
                elif it.kind in ("plate", "clean_plate_stack", "dirty_plate_stack"):
                    feat[22] = 1.0
                    feat[37] = min(len(it.contents), 4) / 4.0
                    self._encode_ing_slots(feat, 44, [c[0] for c in it.contents])
                    if it.contents:
                        feat[28] = 1.0 if all(c[1] or not lvl.ingredient_props.get(c[0], {}).get("needs_chop", False) for c in it.contents) else 0.0
                        feat[30] = 1.0 if any(c[2] for c in it.contents) else 0.0
                elif it.kind == "utensil":
                    feat[23] = 1.0
                    feat[37] = min(len(it.contents), 4) / 4.0
                    self._encode_cook_step(feat, 38, it.cook_step or it.name)
                    self._encode_ing_slots(feat, 44, [c[0] for c in it.contents])
                elif it.kind == "extinguisher":
                    feat[24] = 1.0
                feat[25] = 1.0 if (it.is_held and it.held_by == agent_idx) else 0.0
                feat[26] = 1.0 if (it.is_held and it.held_by != agent_idx) else 0.0
                feat[27] = 1.0 if it.is_dirty else 0.0
                if it.kind != "plate":
                    feat[28] = 1.0 if it.is_chopped else 0.0
                    feat[30] = 1.0 if it.is_cooked else 0.0
                feat[29] = _clamp(it.chop_progress, 0.0, 1.0)
                feat[31] = _clamp(it.cook_progress * 0.5, 0.0, 1.2)
                feat[32] = 1.0 if it.is_overcooked else 0.0
                feat[33] = 1.0 if it.is_burned else 0.0
                fire_lvl = max(fire_lvl, float(it.fire_level if it.on_fire else 0.0))
            elif st is not None and st.station_type == "crate" and st.spawns:
                feat[21] = 1.0
                props = lvl.ingredient_props.get(st.spawns, {})
                feat[35] = 1.0 if props.get("needs_chop", False) else 0.0
                feat[36] = 1.0 if props.get("needs_cook", False) else 0.0
                self._encode_cook_step(feat, 38, str(props.get("cook_step", "")))
                if props.get("cook_step_2"):
                    self._encode_cook_step(feat, 38, str(props.get("cook_step_2", "")))
                self._encode_ing_slots(feat, 44, [st.spawns])
            elif st is not None and st.station_type == "cooker":
                self._encode_cook_step(feat, 38, st.cooker_type or st.name)
            elif st is not None and st.station_type == "switch":
                # Pure physical causal trigger token: marker + current binary on/off topology state
                feat[35] = 1.0
                feat[30] = float(topo_mode)

            feat[34] = fire_lvl

            # --- Pure Physical Legality Action Mask ---
            if allow_pointer:
                base = idx * NUM_ENTITY_SKILLS
                if reach_s:
                    if self._is_physically_interactable(held_self, st, it, fire_lvl):
                        action_mask[base + SKILL_INTERACT] = True
                    if self._is_physically_workable(held_self, st, it, fire_lvl):
                        action_mask[base + SKILL_WORK] = True
                # THROW_AT: works ACROSS RIVERS / SPLIT ISLANDS (no reach_s requirement!)
                # Exact Unity ThrowableItem + ServerPreparationContainer.AllowThrowing() legality
                if (
                    held_self is not None
                    and held_self.is_throwable
                    and fire_lvl == 0.0
                    and (cat_idx in (1, 3, 4, 10, 11))
                    and best_throw_origin_cell(lvl, (p_self.row, p_self.col), rc, max_throw_cells=4, topology_mode=topo_mode) is not None
                ):
                    action_mask[base + SKILL_THROW_AT] = True

        # [0]=Self, [1]=Partner
        _fill_world_token(0, p_self.x, p_self.z, (p_self.row, p_self.col), 0, None, held_self, allow_pointer=False)
        _fill_world_token(1, p_partner.x, p_partner.z, (p_partner.row, p_partner.col), 1, None, held_partner, allow_pointer=(held_self is not None and held_self.is_throwable))

        # [2..6]=Active Order Tokens (objective first-class entities — NOT pointer targets!)
        for k, o in enumerate(state.orders[:MAX_ORDERS]):
            idx = 2 + k
            rec = self._recipe_by_name.get(o.recipe_name)
            if rec is None:
                continue
            feat = entities[idx]
            entity_mask[idx] = True
            feat[8 + 12] = 1.0  # category 12 = Order
            feat[29] = _clamp(o.remaining / max(o.lifetime, 1.0), 0.0, 1.0)  # remaining ratio
            feat[30] = 1.0 if o.is_combo_head else 0.0
            feat[31] = _clamp(rec.score * 0.01, 0.0, 2.0)
            feat[35] = 1.0 if any(r.needs_chop for r in rec.requirements) else 0.0
            feat[36] = 1.0 if any(r.needs_cook for r in rec.requirements) else 0.0
            feat[37] = min(len(rec.requirements), 4) / 4.0
            for req in rec.requirements:
                if req.cook_step:
                    self._encode_cook_step(feat, 38, req.cook_step)
                if req.cook_step_2:
                    self._encode_cook_step(feat, 38, req.cook_step_2)
            self._encode_ing_slots(feat, 44, [req.raw_name for req in rec.requirements])

        tok_idx = 2 + MAX_ORDERS
        covered_rcs = set()

        st_cat_map = {
            "crate": 2, "chopping_board": 3, "cooker": 4, "serving": 5,
            "washing": 6, "drying": 7, "plate_return": 8, "bin": 9, "conveyor": 10,
        }
        # All functional stations (including stations on opposite island!)
        for st in self._func_stations:
            if tok_idx >= MAX_ENTITIES:
                break
            rc = (st.row, st.col)
            it = item_by_rc.get(rc)
            _fill_world_token(tok_idx, st.world_x, st.world_z, rc, st_cat_map.get(st.station_type, 10), st, it, allow_pointer=True)
            covered_rcs.add(rc)
            tok_idx += 1

        # All dynamic unheld items not on functional stations + any burning regular counters
        dyn_items = [
            it for it in state.items
            if not it.is_held and not it.is_flying and (it.row, it.col) not in covered_rcs
        ]
        dyn_items.sort(key=lambda it: (0 if math.isfinite(self._fast_walk_dist(p_self.row, p_self.col, (it.row, it.col), topo_mode)) else 1, math.hypot(it.x - p_self.x, it.z - p_self.z)))
        for it in dyn_items:
            if tok_idx >= MAX_ENTITIES - 6:
                break
            rc = (it.row, it.col)
            st = lvl.station_by_rc.get(rc)
            _fill_world_token(tok_idx, it.x, it.z, rc, 11, st, it, allow_pointer=True)
            covered_rcs.add(rc)
            tok_idx += 1

        # Burning empty counters (so extinguisher can ALWAYS target spread fire!)
        for frc in state.fire_cells:
            if tok_idx >= MAX_ENTITIES - 4 or frc in covered_rcs:
                continue
            st = lvl.station_by_rc.get(frc)
            if st is not None:
                _fill_world_token(tok_idx, st.world_x, st.world_z, frc, 10, st, None, allow_pointer=True)
                covered_rcs.add(frc)
                tok_idx += 1

        # Empty counters: include both nearest reachable counters AND nearest opposite-island counters (for river throwing!)
        empty_counters = [c for c in self._counters if (c.row, c.col) not in item_by_rc and (c.row, c.col) not in covered_rcs]
        reach_c = []
        unreach_c = []
        for c in empty_counters:
            d_c = self._fast_walk_dist(p_self.row, p_self.col, (c.row, c.col), topo_mode)
            if math.isfinite(d_c):
                reach_c.append((d_c, c.row, c.col, c))
            else:
                unreach_c.append((math.hypot(c.world_x - p_self.x, c.world_z - p_self.z), c.row, c.col, c))
        reach_c.sort(key=lambda t: (t[0], t[1], t[2]))
        unreach_c.sort(key=lambda t: (t[0], t[1], t[2]))
        selected_counters = ([t[3] for t in unreach_c[:4]] + [t[3] for t in reach_c[:12]]) if unreach_c else [t[3] for t in reach_c[:16]]
        for c in selected_counters:
            if tok_idx >= MAX_ENTITIES:
                break
            _fill_world_token(tok_idx, c.world_x, c.world_z, (c.row, c.col), 10, c, None, allow_pointer=True)
            tok_idx += 1

        # ==============================================================
        # 3. Objective Global Vector + RL² Feedback (32 dims)
        # ==============================================================
        g = np.zeros((D_GLOB,), dtype=np.float32)
        g[0] = p_self.fwd_x
        g[1] = p_self.fwd_z
        g[2] = _clamp(p_self.vx / 6.0, -3.0, 3.0)
        g[3] = _clamp(p_self.vz / 6.0, -3.0, 3.0)
        if held_self is not None:
            g[4] = 1.0
            g[5] = 1.0 if held_self.kind == "ingredient" else 0.0
            g[6] = 1.0 if held_self.kind in ("plate", "clean_plate_stack", "dirty_plate_stack") else 0.0
            g[7] = 1.0 if held_self.kind == "utensil" else 0.0
            g[8] = 1.0 if held_self.kind == "extinguisher" else 0.0
            g[9] = 1.0 if held_self.is_dirty else 0.0
            g[10] = 1.0 if held_self.is_chopped else 0.0
            g[11] = 1.0 if held_self.is_cooked else 0.0
            g[12] = 1.0 if held_self.is_burned else 0.0
            held_names = [c[0] for c in held_self.contents] if held_self.contents else ([held_self.name] if held_self.kind == "ingredient" else [])
            self._encode_ing_slots(g, 13, held_names)
        g[21] = _clamp(p_self.dash_cd * 2.0, 0.0, 1.0)

        # Partner objective summary
        g[22] = _clamp((p_partner.x - p_self.x) * 0.1, -2.0, 2.0)
        g[23] = _clamp((p_partner.z - p_self.z) * 0.1, -2.0, 2.0)
        g[24] = 1.0 if held_partner is not None else 0.0
        g[25] = 1.0 if math.isfinite(self._fast_walk_dist(p_self.row, p_self.col, (p_partner.row, p_partner.col), topo_mode)) else 0.0

        # Round objective summary
        g[26] = _clamp(state.time_remaining / max(state.time_limit, 1.0), 0.0, 1.0)
        g[27] = _clamp(state.multiplier * 0.25, 0.0, 1.0)
        g[28] = 1.0 if len(state.fire_cells) > 0 else 0.0

        # RL^2 previous-step in-context feedback (Ch 11.3)
        g[29] = _clamp(prev_r_ext, -1.0, 1.0)
        g[30] = float(prev_changed)
        g[31] = float(prev_op) / 3.0

        return AgentObs(
            local_grid=grid,
            entities=entities,
            entity_mask=entity_mask,
            entity_rcs=entity_rcs,
            globals_vec=g,
            action_mask=action_mask,
        )

    def build_both(
        self,
        state: StateSnapshot,
        prev_r_ext: float = 0.0,
        prev_changed: Tuple[float, float] = (1.0, 1.0),
        prev_ops: Tuple[int, int] = (3, 3),
    ) -> List[AgentObs]:
        return [
            self.build_agent_obs(state, i, prev_r_ext=prev_r_ext, prev_changed=prev_changed[i], prev_op=prev_ops[i])
            for i in range(len(state.players))
        ]

    def build_curiosity_state(self, state: StateSnapshot) -> np.ndarray:
        """Compact, clock-free, noise-free kitchen state vector (48 dims) for RND & Episodic NGU.

        Contains ZERO wall/round timers so it is immune to the Noisy TV problem (Ch 12.1).
        Captures objective physical kitchen transformations: what each chef holds/stands near,
        how many chopped/cooking/cooked/plated/dirty/burning items exist across IngSlots,
        and whether ingredients crossed islands.
        """
        v = np.zeros((CURIOSITY_DIM,), dtype=np.float32)
        lvl = self.level
        # [0..7]: held item kinds & states for P0 and P1 (4 dims each)
        for pi in range(min(2, len(state.players))):
            p = state.players[pi]
            base = pi * 4
            v[base + 0] = p.row / max(lvl.height, 1)
            v[base + 1] = p.col / max(lvl.width, 1)
            h = state.item_by_id(p.held_item_id) if p.held_item_id != -1 else None
            if h is not None:
                v[base + 2] = 0.25 if h.kind == "ingredient" else (0.5 if h.kind == "plate" else (0.75 if h.kind == "utensil" else 1.0))
                v[base + 3] = 0.25 * float(h.is_chopped) + 0.5 * float(h.is_cooked) + 0.25 * min(len(h.contents), 4) / 4.0

        # [8..15]: count of chopped ingredients per anonymous IngSlot
        # [16..23]: count of cooking/cooked ingredients in utensils per IngSlot
        # [24..31]: count of plated ingredients per IngSlot
        raw_on_board = 0
        chopped_total = 0
        pots_cooking = 0
        pots_cooked = 0
        pots_multi = 0
        plates_1 = 0
        plates_2 = 0
        plates_3p = 0
        dirty_total = 0
        burned_total = 0
        flying_cnt = 0

        for it in state.items:
            if it.is_flying:
                flying_cnt += 1
            if it.is_dirty:
                dirty_total += it.plate_count
            if it.is_burned:
                burned_total += 1
            if it.kind == "ingredient":
                st = lvl.station_by_rc.get((it.row, it.col))
                if not it.is_held and st is not None and st.station_type == "chopping_board" and not it.is_chopped:
                    raw_on_board += 1
                if it.is_chopped:
                    chopped_total += 1
                    si = self._ing_slot.get(it.name)
                    if si is not None:
                        v[8 + si] = min(1.0, v[8 + si] + 0.5)
            elif it.kind == "utensil" and it.contents:
                if it.is_cooked:
                    pots_cooked += 1
                else:
                    pots_cooking += 1
                if len(it.contents) >= 2:
                    pots_multi += 1
                for raw, _, _, _ in it.contents:
                    si = self._ing_slot.get(raw)
                    if si is not None:
                        v[16 + si] = min(1.0, v[16 + si] + (0.5 if it.is_cooked else 0.25))
            elif it.kind == "plate" and not it.is_dirty and it.contents:
                n = len(it.contents)
                if n == 1:
                    plates_1 += 1
                elif n == 2:
                    plates_2 += 1
                else:
                    plates_3p += 1
                for raw, _, _, _ in it.contents:
                    si = self._ing_slot.get(raw)
                    if si is not None:
                        v[24 + si] = min(1.0, v[24 + si] + 0.5)

        # [32..47]: global milestone physical state counters (normalized, completely task-agnostic!)
        v[32] = min(raw_on_board, 4) / 4.0
        v[33] = min(chopped_total, 4) / 4.0
        v[34] = min(pots_cooking, 4) / 4.0
        v[35] = min(pots_cooked, 4) / 4.0
        v[36] = min(pots_multi, 3) / 3.0
        v[37] = min(plates_1, 4) / 4.0
        v[38] = min(plates_2, 4) / 4.0
        v[39] = min(plates_3p, 4) / 4.0
        v[40] = min(dirty_total, 4) / 4.0
        v[41] = min(burned_total, 4) / 4.0
        v[42] = min(len(state.fire_cells), 4) / 4.0
        v[43] = min(flying_cnt, 2) * 0.25 + 0.5 * float(getattr(state, "topology_mode", 0))
        v[44] = min(state.deliveries, 10) / 10.0
        v[45] = min(state.multiplier, 4) / 4.0
        v[46] = min(len(state.items), 20) / 20.0
        v[47] = 1.0 if any(it.kind == "extinguisher" and it.is_held for it in state.items) else 0.0
        return v
