"""Level-agnostic, recipe-driven cooperative Scripted Expert for Overcooked! 2.

Zero hardcoded coordinates or recipe names! Works across s_sushi_1_4, other real
campaign levels, and procedurally generated kitchens by reasoning purely over
LevelSpec.recipes, StateSnapshot.orders, stations, and items.

Serves three critical roles in the RL pipeline:
  1. Gate 1 Real-Game Verification (proves zero-scaffold real env achieves 400-800+ score)
  2. Gate 2 Sim-vs-Real Parity Gate (same policy run on OC2RealEnv & ECSFastSim)
  3. Optional BC / DAgger warmstart & benchmark baseline for MAPPO
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from oc2_rl.core.schema import (
    IngredientReq,
    ItemTokenState,
    LevelSpec,
    PlayerSnapshot,
    RecipeDef,
    StateSnapshot,
    StationDef,
)
from oc2_rl.skills.macro_exec import (
    SKILL_INTERACT,
    SKILL_WAIT,
    SKILL_WORK,
    compute_skill_micro_action,
    min_walk_distance_to_cell,
)


class GenericScriptedExpert:
    """Two-chef cooperative rule-based policy driven purely by LevelSpec & StateSnapshot."""

    def __init__(self, level: LevelSpec, allow_dash: bool = True):
        self.level = level
        self.allow_dash = allow_dash
        self._recipe_by_name: Dict[str, RecipeDef] = {r.name: r for r in level.recipes}
        self._crates_by_ing: Dict[str, List[StationDef]] = {}
        for st in level.stations:
            if st.station_type == "crate" and st.spawns:
                self._crates_by_ing.setdefault(st.spawns, []).append(st)
        self._boards = [s for s in level.stations if s.station_type == "chopping_board"]
        self._cookers = [s for s in level.stations if s.station_type == "cooker"]
        self._servings = [s for s in level.stations if s.station_type == "serving"]
        self._washings = [s for s in level.stations if s.station_type == "washing"]
        self._bins = [s for s in level.stations if s.station_type == "bin"]
        self._counters = [s for s in level.stations if s.station_type == "counter" and s.stand_cells]

    def reset(self, level: Optional[LevelSpec] = None) -> None:
        if level is not None:
            self.__init__(level, allow_dash=self.allow_dash)

    # ------------------------------------------------------------------
    # Recipe matching helpers
    # ------------------------------------------------------------------
    def _missing_reqs(
        self, contents: List[Tuple[str, bool, bool, bool]], rec: RecipeDef
    ) -> Optional[List[IngredientReq]]:
        """Return list of IngredientReqs still needed to complete `rec`, or None if incompatible."""
        rem = list(rec.requirements)
        for raw, is_ch, is_ck, is_bn in contents:
            if is_bn:
                return None
            match_i = -1
            for i, req in enumerate(rem):
                if req.raw_name != raw:
                    continue
                if req.needs_chop and not is_ch:
                    continue
                if req.needs_cook != is_ck:
                    continue
                match_i = i
                break
            if match_i < 0:
                return None
            rem.pop(match_i)
        return rem

    def _plate_matches_any_order(self, plate: ItemTokenState, state: StateSnapshot) -> bool:
        if plate.kind != "plate" or plate.is_dirty or not plate.contents:
            return False
        for o in state.orders:
            rec = self._recipe_by_name.get(o.recipe_name)
            if rec is not None:
                miss = self._missing_reqs(plate.contents, rec)
                if miss is not None and len(miss) == 0:
                    return True
        return False

    def _target_order_for_plate(
        self, plate: ItemTokenState, state: StateSnapshot
    ) -> Optional[Tuple[RecipeDef, List[IngredientReq]]]:
        """Pick highest-priority active order (preferring combo head index 0) compatible with plate."""
        for o in state.orders:
            rec = self._recipe_by_name.get(o.recipe_name)
            if rec is None:
                continue
            miss = self._missing_reqs(plate.contents, rec)
            if miss is not None:
                return rec, miss
        return None

    def _occupied_station_rcs(self, state: StateSnapshot) -> Dict[Tuple[int, int], ItemTokenState]:
        occ: Dict[Tuple[int, int], ItemTokenState] = {}
        for it in state.items:
            if not it.is_held and not it.is_flying:
                rc = (it.row, it.col)
                if rc in self.level.station_by_rc:
                    occ[rc] = it
        return occ

    def _nearest_station(
        self, p: PlayerSnapshot, stations: List[StationDef], exclude: Set[Tuple[int, int]]
    ) -> Optional[StationDef]:
        best_s = None
        best_d = 1e9
        for s in stations:
            if (s.row, s.col) in exclude or not s.stand_cells:
                continue
            d = min_walk_distance_to_cell(self.level, (p.row, p.col), (s.row, s.col))
            if d < best_d:
                best_d = d
                best_s = s
        return best_s

    def _nearest_empty_counter(
        self, p: PlayerSnapshot, occ: Dict[Tuple[int, int], ItemTokenState], exclude: Set[Tuple[int, int]]
    ) -> Optional[StationDef]:
        cands = [s for s in self._counters if (s.row, s.col) not in occ]
        return self._nearest_station(p, cands, exclude)

    # ------------------------------------------------------------------
    # Per-chef high-level decision -> (target_rc, skill_op)
    # ------------------------------------------------------------------
    def select_macro_goals(self, state: StateSnapshot) -> List[Tuple[Tuple[int, int], int]]:
        occ = self._occupied_station_rcs(state)
        claimed_rcs: Set[Tuple[int, int]] = set()
        goals: List[Tuple[Tuple[int, int], int]] = []

        # Collect world inventory summary
        clean_plates = [it for it in state.items if it.kind in ("plate", "clean_plate_stack") and not it.is_dirty]
        dirty_plates = [it for it in state.items if it.is_dirty]
        pots = [it for it in state.items if it.kind == "utensil"]

        # Determine what ingredients top orders need
        priority_orders = state.orders[:3] if state.orders else []
        needed_cook_raws: List[str] = []
        needed_chop_raws: List[str] = []
        for o in priority_orders:
            rec = self._recipe_by_name.get(o.recipe_name)
            if rec is None:
                continue
            for req in rec.requirements:
                if req.needs_cook:
                    needed_cook_raws.append(req.raw_name)
                if req.needs_chop:
                    needed_chop_raws.append(req.raw_name)

        # Count already-chopped / already-cooking items
        chopped_counts: Dict[str, int] = {}
        on_board_raw: List[Tuple[StationDef, ItemTokenState]] = []
        for it in state.items:
            if it.kind == "ingredient":
                if it.is_chopped:
                    chopped_counts[it.name] = chopped_counts.get(it.name, 0) + 1
                else:
                    st = self.level.station_by_rc.get((it.row, it.col))
                    if not it.is_held and st is not None and st.station_type == "chopping_board":
                        on_board_raw.append((st, it))

        for p in state.players:
            goal = self._decide_for_chef(
                p, state, occ, claimed_rcs, clean_plates, dirty_plates, pots,
                needed_cook_raws, needed_chop_raws, chopped_counts, on_board_raw,
            )
            goals.append(goal)
            claimed_rcs.add(goal[0])
        return goals

    def _decide_for_chef(
        self,
        p: PlayerSnapshot,
        state: StateSnapshot,
        occ: Dict[Tuple[int, int], ItemTokenState],
        claimed: Set[Tuple[int, int]],
        clean_plates: List[ItemTokenState],
        dirty_plates: List[ItemTokenState],
        pots: List[ItemTokenState],
        needed_cook_raws: List[str],
        needed_chop_raws: List[str],
        chopped_counts: Dict[str, int],
        on_board_raw: List[Tuple[StationDef, ItemTokenState]],
    ) -> Tuple[Tuple[int, int], int]:
        held = state.item_by_id(p.held_item_id) if p.held_item_id != -1 else None

        # ==============================================================
        # BRANCH 1: CHEF IS HOLDING SOMETHING
        # ==============================================================
        if held is not None:
            # 1a) Holding burned item / ruined pot -> empty at bin
            if held.is_burned:
                b = self._nearest_station(p, self._bins, set())
                if b is not None:
                    return (b.row, b.col), SKILL_INTERACT

            # 1b) Holding dirty plate -> put in washing sink
            if held.is_dirty:
                w = self._nearest_station(p, self._washings, set())
                if w is not None:
                    return (w.row, w.col), SKILL_INTERACT

            # 1c) Holding clean plate!
            if held.kind == "plate":
                # Ready to serve? Go straight to serving hatch!
                if self._plate_matches_any_order(held, state) and self._servings:
                    srv = self._nearest_station(p, self._servings, set())
                    if srv is not None:
                        return (srv.row, srv.col), SKILL_INTERACT

                # What does this plate still need for the top compatible order?
                match = self._target_order_for_plate(held, state)
                if match is None:
                    # Incompatible/poisoned plate -> dump in bin
                    b = self._nearest_station(p, self._bins, set())
                    if b is not None:
                        return (b.row, b.col), SKILL_INTERACT
                else:
                    rec, missing = match
                    # Priority 1: Scoop cooked pot if we need a cooked ingredient and one is ready!
                    for req in missing:
                        if req.needs_cook:
                            ready_pots = [
                                pt for pt in pots
                                if not pt.is_held and pt.is_cooked and not pt.is_burned
                                and any(c[0] == req.raw_name for c in pt.contents)
                                and (pt.row, pt.col) not in claimed
                            ]
                            if ready_pots:
                                ready_pots.sort(key=lambda pt: (-pt.cook_progress, min_walk_distance_to_cell(self.level, (p.row, p.col), (pt.row, pt.col))))
                                pt = ready_pots[0]
                                return (pt.row, pt.col), SKILL_INTERACT
                    # Priority 2: Combine directly with ready/chopped loose ingredient on a station!
                    for req in missing:
                        if not req.needs_cook:
                            ready_ings = [
                                it for it in state.items
                                if it.kind == "ingredient" and not it.is_held and not it.is_flying
                                and it.name == req.raw_name
                                and (not req.needs_chop or it.is_chopped)
                                and (it.row, it.col) in self.level.station_by_rc
                                and (it.row, it.col) not in claimed
                            ]
                            if ready_ings:
                                ready_ings.sort(key=lambda it: min_walk_distance_to_cell(self.level, (p.row, p.col), (it.row, it.col)))
                                it = ready_ings[0]
                                return (it.row, it.col), SKILL_INTERACT
                    # Otherwise set plate down on an empty counter near the action so chef can fetch/chop/cook!
                    cnt = self._nearest_empty_counter(p, occ, claimed)
                    if cnt is not None:
                        return (cnt.row, cnt.col), SKILL_INTERACT
                return (p.row, p.col), SKILL_WAIT

            # 1d) Holding utensil (pot)
            if held.kind == "utensil":
                if held.is_cooked and not held.is_burned:
                    # Pour onto compatible clean plate on counter
                    for pl in clean_plates:
                        if not pl.is_held and pl.kind == "plate":
                            res = self._target_order_for_plate(pl, state)
                            if res is not None and any(r.needs_cook and any(c[0] == r.raw_name for c in held.contents) for r in res[1]):
                                return (pl.row, pl.col), SKILL_INTERACT
                # Return pot to empty cooker (if cooking or empty), or empty counter (if cooked & avoiding burn)
                if held.is_cooked and not held.is_burned:
                    cnt = self._nearest_empty_counter(p, occ, claimed)
                    if cnt is not None:
                        return (cnt.row, cnt.col), SKILL_INTERACT
                free_cookers = [s for s in self._cookers if (s.row, s.col) not in occ]
                ck = self._nearest_station(p, free_cookers, claimed)
                if ck is not None:
                    return (ck.row, ck.col), SKILL_INTERACT
                cnt = self._nearest_empty_counter(p, occ, claimed)
                if cnt is not None:
                    return (cnt.row, cnt.col), SKILL_INTERACT
                return (p.row, p.col), SKILL_WAIT

            # 1e) Holding ingredient!
            if held.kind == "ingredient":
                props = self.level.ingredient_props.get(held.name, {})
                needs_chop = bool(props.get("needs_chop", False))
                needs_cook = bool(props.get("needs_cook", False))

                # Needs chopping first -> put on empty chopping board
                if needs_chop and not held.is_chopped:
                    free_boards = [b for b in self._boards if (b.row, b.col) not in occ]
                    bd = self._nearest_station(p, free_boards, claimed)
                    if bd is not None:
                        return (bd.row, bd.col), SKILL_INTERACT
                    cnt = self._nearest_empty_counter(p, occ, claimed)
                    if cnt is not None:
                        return (cnt.row, cnt.col), SKILL_INTERACT

                # Needs cooking -> put into an empty/accepting pot on a cooker!
                if needs_cook and not held.is_cooked:
                    avail_pots = [
                        pt for pt in pots
                        if not pt.is_held and not pt.is_burned and len(pt.contents) == 0
                        and (pt.row, pt.col) in self.level.station_by_rc
                        and self.level.station_by_rc[(pt.row, pt.col)].station_type == "cooker"
                        and (pt.row, pt.col) not in claimed
                        and min_walk_distance_to_cell(self.level, (p.row, p.col), (pt.row, pt.col)) < 1e6
                    ]
                    if avail_pots:
                        avail_pots.sort(key=lambda pt: min_walk_distance_to_cell(self.level, (p.row, p.col), (pt.row, pt.col)))
                        pt = avail_pots[0]
                        return (pt.row, pt.col), SKILL_INTERACT
                    cnt = self._nearest_empty_counter(p, occ, claimed)
                    if cnt is not None:
                        return (cnt.row, cnt.col), SKILL_INTERACT

                # Ready ingredient (e.g., Seaweed, Chopped Cucumber/Fish) -> put directly onto compatible plate!
                best_pl = None
                best_score = -1e9
                for pl in clean_plates:
                    if pl.is_held or pl.kind != "plate" or (pl.row, pl.col) in claimed:
                        continue
                    res = self._target_order_for_plate(pl, state)
                    if res is None:
                        continue
                    _, miss = res
                    if any(r.raw_name == held.name and (not r.needs_cook) and (not r.needs_chop or held.is_chopped) for r in miss):
                        d = min_walk_distance_to_cell(self.level, (p.row, p.col), (pl.row, pl.col))
                        # Strongly prefer partially filled plates (almost done!)
                        sc = len(pl.contents) * 10.0 - d
                        if sc > best_score:
                            best_score = sc
                            best_pl = pl
                if best_pl is not None:
                    return (best_pl.row, best_pl.col), SKILL_INTERACT

                # Otherwise park on empty counter
                cnt = self._nearest_empty_counter(p, occ, claimed)
                if cnt is not None:
                    return (cnt.row, cnt.col), SKILL_INTERACT
                return (p.row, p.col), SKILL_WAIT

            # Fallback for unknown held item
            cnt = self._nearest_empty_counter(p, occ, claimed)
            if cnt is not None:
                return (cnt.row, cnt.col), SKILL_INTERACT
            return (p.row, p.col), SKILL_WAIT

        # ==============================================================
        # BRANCH 2: CHEF IS EMPTY-HANDED — CHOOSE HIGHEST-VALUE TASK
        # ==============================================================
        # Priority 1: Pick up a COMPLETED plate on a counter and deliver it immediately!
        for pl in clean_plates:
            if not pl.is_held and pl.kind == "plate" and (pl.row, pl.col) not in claimed:
                if self._plate_matches_any_order(pl, state):
                    return (pl.row, pl.col), SKILL_INTERACT

        # Priority 2: Rescue an overcooking pot (cook_progress > 1.35) to prevent burning!
        for pt in pots:
            if not pt.is_held and pt.is_cooked and not pt.is_burned and pt.cook_progress > 1.35:
                st = self.level.station_by_rc.get((pt.row, pt.col))
                if st is not None and st.station_type == "cooker" and (pt.row, pt.col) not in claimed:
                    return (pt.row, pt.col), SKILL_INTERACT

        # Priority 3: Finish chopping any raw item already sitting on a chopping board!
        if on_board_raw:
            cands = [(st, it) for (st, it) in on_board_raw if (st.row, st.col) not in claimed]
            if cands:
                cands.sort(key=lambda x: min_walk_distance_to_cell(self.level, (p.row, p.col), (x[0].row, x[0].col)))
                st_b, _ = cands[0]
                return (st_b.row, st_b.col), SKILL_WORK

        # Priority 4: Wash dirty plates in sink if washing station has dirty plates!
        for ws in self._washings:
            it = occ.get((ws.row, ws.col))
            if it is not None and it.is_dirty and (ws.row, ws.col) not in claimed:
                return (ws.row, ws.col), SKILL_WORK

        # Priority 5: If few clean plates remain (<= 1), carry dirty plates to washing sink!
        total_clean = sum(pl.plate_count for pl in clean_plates)
        if total_clean <= 1 and dirty_plates and self._washings:
            for dp in dirty_plates:
                if not dp.is_held and (dp.row, dp.col) not in claimed:
                    st = self.level.station_by_rc.get((dp.row, dp.col))
                    if st is None or st.station_type != "washing":
                        return (dp.row, dp.col), SKILL_INTERACT

        # Priority 6: Keep pots cooking! If an empty pot is on a cooker and orders need cooked food, fetch raw!
        if needed_cook_raws:
            empty_pots = [
                pt for pt in pots
                if not pt.is_held and not pt.is_burned and len(pt.contents) == 0
                and (pt.row, pt.col) in self.level.station_by_rc
                and self.level.station_by_rc[(pt.row, pt.col)].station_type == "cooker"
            ]
            # Check if partner is already carrying that cookable raw
            carrying_cook_raw = any(
                other.held_item_id != -1
                and state.item_by_id(other.held_item_id) is not None
                and state.item_by_id(other.held_item_id).name in needed_cook_raws
                for other in state.players
            )
            if empty_pots and not carrying_cook_raw:
                raw_name = needed_cook_raws[0]
                cr = self._nearest_station(p, self._crates_by_ing.get(raw_name, []), claimed)
                if cr is not None:
                    return (cr.row, cr.col), SKILL_INTERACT

        # Priority 7: Advance the top active order (assemble plate -> scoop cooked -> chop missing -> add raw)
        if state.orders:
            # 7a) If a cooked pot is ready and we have an available clean plate that needs it, grab the plate to scoop!
            ready_pots = [pt for pt in pots if not pt.is_held and pt.is_cooked and not pt.is_burned and pt.contents]
            if ready_pots:
                for pl in clean_plates:
                    if pl.is_held or (pl.row, pl.col) in claimed:
                        continue
                    res = self._target_order_for_plate(pl, state) if pl.kind == "plate" else (self._recipe_by_name.get(state.orders[0].recipe_name), self._recipe_by_name[state.orders[0].recipe_name].requirements if state.orders[0].recipe_name in self._recipe_by_name else [])
                    if res is not None and res[0] is not None:
                        _, miss = res
                        if any(r.needs_cook and any(any(c[0] == r.raw_name for c in pt.contents) for pt in ready_pots) for r in miss):
                            return (pl.row, pl.col), SKILL_INTERACT

            # 7b) Inspect top orders for missing non-cooked ingredients
            # Prefer filling an existing partial clean plate on counter first!
            target_plate = None
            target_missing: List[IngredientReq] = []
            for pl in sorted(
                [x for x in clean_plates if not x.is_held and x.kind == "plate"],
                key=lambda x: -len(x.contents),
            ):
                res = self._target_order_for_plate(pl, state)
                if res is not None and res[1]:
                    target_plate = pl
                    target_missing = res[1]
                    break
            if target_plate is None and state.orders[0].recipe_name in self._recipe_by_name:
                target_missing = list(self._recipe_by_name[state.orders[0].recipe_name].requirements)

            for req in target_missing:
                if req.needs_cook:
                    continue
                # If already chopped/ready loose item exists on counter/board, grab it to put on plate!
                ready_loose = [
                    it for it in state.items
                    if it.kind == "ingredient" and not it.is_held and not it.is_flying
                    and it.name == req.raw_name
                    and (not req.needs_chop or it.is_chopped)
                    and (it.row, it.col) not in claimed
                ]
                if ready_loose and target_plate is not None:
                    ready_loose.sort(key=lambda it: min_walk_distance_to_cell(self.level, (p.row, p.col), (it.row, it.col)))
                    it = ready_loose[0]
                    return (it.row, it.col), SKILL_INTERACT
                # If needs chop and not yet chopped enough, fetch raw from crate!
                if req.needs_chop and chopped_counts.get(req.raw_name, 0) == 0:
                    cr = self._nearest_station(p, self._crates_by_ing.get(req.raw_name, []), claimed)
                    if cr is not None:
                        return (cr.row, cr.col), SKILL_INTERACT
                # If ready directly from crate (e.g. Seaweed) and we have a plate to put it on
                if not req.needs_chop and target_plate is not None:
                    cr = self._nearest_station(p, self._crates_by_ing.get(req.raw_name, []), claimed)
                    if cr is not None:
                        return (cr.row, cr.col), SKILL_INTERACT

        # Priority 8: Proactive prep — chop next needed choppable ingredient if a board is free!
        if needed_chop_raws and any((b.row, b.col) not in occ for b in self._boards):
            for raw_name in needed_chop_raws:
                if chopped_counts.get(raw_name, 0) < 2:
                    cr = self._nearest_station(p, self._crates_by_ing.get(raw_name, []), claimed)
                    if cr is not None:
                        return (cr.row, cr.col), SKILL_INTERACT

        # Priority 9: Pick up a plate from clean stack to place on a convenient counter
        for pl in clean_plates:
            if not pl.is_held and pl.kind == "clean_plate_stack" and (pl.row, pl.col) not in claimed:
                return (pl.row, pl.col), SKILL_INTERACT

        # Priority 10: Wash any remaining dirty plates
        if dirty_plates and self._washings:
            for dp in dirty_plates:
                if not dp.is_held and (dp.row, dp.col) not in claimed:
                    return (dp.row, dp.col), SKILL_INTERACT

        return (p.row, p.col), SKILL_WAIT

    def act(self, state: StateSnapshot) -> List[Dict[str, Any]]:
        """Return low-level micro-actions for all players in `state`."""
        goals = self.select_macro_goals(state)
        actions: List[Dict[str, Any]] = []
        for p_idx, (rc, op) in enumerate(goals):
            act, _ = compute_skill_micro_action(
                self.level, state, p_idx, rc, op, allow_dash=self.allow_dash
            )
            actions.append(act)
        return actions
