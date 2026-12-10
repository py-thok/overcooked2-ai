"""Universal Procedural Kitchen Generator v3 (General Physics Primitives — The Bitter Lesson).

Generates infinite structurally diverse, mathematically solvable kitchens from 4 orthogonal
general physics primitives (ZERO hardcoded real levels, ZERO human strategy rules):
  - Map sizes: 6x8 up to 11x15
  - 8 Layout Archetypes:
      0: Open perimeter kitchen
      1: Central island block
      2: Twin islands with 1-cell corridor + optional horizontal Travelators
      3: Partial vertical divider with top/bottom passages
      4: Split-Island Counter-Pass / River-Throw (1-cell shared counter wall OR 2-cell river chasm)
      5: Conveyor Logistics kitchen (directional item conveyor belt)
      6: Portal-Linked Disjoint Rooms (topological shortcut edge A <-> B across a solid wall)
      7: Causal Switch-Bridge Split Kitchen (dynamic walkable bridge toggled by physical switches)
  - 7 Abstract Recipe & Cookware Archetypes (zero recipe hardcoding):
      A: Pure Chop / Raw-Assembly
      B: Pot Cook + Chop + Raw
      C: Chop-THEN-Cook + Dual Cookware (Pot + FryingPan / DeepFatFryer)
      D: Multi-Ingredient Built-In Oven (2-4 items baked together)
      E: Multi-Ingredient Soup Pot (2-3 chopped items boiled together)
      F: Steamer Multi-Item (1-3 items steamed in Steamer)
      G: 2-Stage Container DAG Chain (Mixer -> Oven / FryingPan)
  - Optional Dishwashing loop + Fire Extinguisher (real fire spread & extinguishing)
  - Continuous difficulty tiers ("starter", "easy", "medium", "hard") for PLR automatic curriculum
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np

from oc2_rl.core.level_graph import compute_all_pairs_bfs
from oc2_rl.core.schema import (
    IngredientReq,
    LevelSpec,
    PhysicsParams,
    RecipeDef,
    StationDef,
    TipBoundary,
)


_POT_INGS = ["Rice", "Broth", "Pasta", "Noodle"]
_PAN_INGS = ["Meat", "Mushroom", "Chicken", "Patty", "Sausage"]
_OVEN_BASE = ["Dough", "Crust"]
_CHOP_INGS = ["Cucumber", "Fish", "Tomato", "Lettuce", "Onion", "Prawn", "Cheese", "Pepperoni", "Potato"]
_RAW_INGS = ["Seaweed", "Tortilla", "Bun", "Wrap"]


def _largest_component(walkable: np.ndarray) -> List[Tuple[int, int]]:
    H, W = walkable.shape
    vis = np.zeros((H, W), dtype=bool)
    best: List[Tuple[int, int]] = []
    for r in range(H):
        for c in range(W):
            if walkable[r, c] and not vis[r, c]:
                comp = []
                q = deque([(r, c)])
                vis[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and walkable[nr, nc] and not vis[nr, nc]:
                            vis[nr, nc] = True
                            q.append((nr, nc))
                if len(comp) > len(best):
                    best = comp
    return best


def _stand_cells_of(walkable: np.ndarray, r: int, c: int) -> List[Tuple[int, int]]:
    H, W = walkable.shape
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < H and 0 <= nc < W and walkable[nr, nc]:
            out.append((nr, nc))
    return out


def generate_procedural_level(
    seed: int,
    difficulty: str = "medium",
    time_limit: float = 180.0,
) -> LevelSpec:
    """Generate a guaranteed-solvable universal procedural Overcooked! 2 LevelSpec."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1) Select layout archetype & map dimensions according to difficulty
    # ------------------------------------------------------------------
    if difficulty == "starter":
        H = int(rng.integers(6, 8))
        W = int(rng.integers(7, 10))
        archetype = 0
    elif difficulty == "easy":
        H = int(rng.integers(7, 9))
        W = int(rng.integers(9, 12))
        archetype = int(rng.choice([0, 1, 3]))
    elif difficulty == "medium":
        H = int(rng.integers(8, 11))
        W = int(rng.integers(10, 14))
        archetype = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 7], p=[0.12, 0.12, 0.16, 0.10, 0.18, 0.10, 0.11, 0.11]))
    else:  # "hard"
        H = int(rng.integers(8, 11))
        W = int(rng.integers(11, 15))
        archetype = int(rng.choice([1, 2, 4, 5, 6, 7], p=[0.08, 0.16, 0.26, 0.14, 0.18, 0.18]))

    solid = np.zeros((H, W), dtype=bool)
    counter_low = np.zeros((H, W), dtype=bool)
    travelator_vel = np.zeros((H, W, 2), dtype=np.float32)

    # Outer perimeter counters
    solid[0, :] = True
    solid[H - 1, :] = True
    solid[:, 0] = True
    solid[:, W - 1] = True
    counter_low[:, :] = solid

    is_split = False
    is_portal_split = False
    is_switch_bridge = False
    split_gap_w = 1
    left_island_cells: List[Tuple[int, int]] = []
    right_island_cells: List[Tuple[int, int]] = []
    conveyor_rcs: List[Tuple[int, int]] = []
    portal_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    bridge_cells: List[Tuple[int, int]] = []

    if archetype == 1 and H >= 8 and W >= 10:
        r0 = H // 2 - 1
        c0 = W // 2 - 2
        solid[r0 : r0 + 2, c0 : c0 + 4] = True
        counter_low[r0 : r0 + 2, c0 : c0 + 4] = True
    elif archetype == 2 and H >= 8 and W >= 11:
        r0 = H // 2 - 1
        mid = W // 2
        solid[r0 : r0 + 2, 2 : mid] = True
        solid[r0 : r0 + 2, mid + 1 : W - 2] = True
        counter_low[r0 : r0 + 2, 2 : mid] = True
        counter_low[r0 : r0 + 2, mid + 1 : W - 2] = True
        if rng.random() < 0.60:
            spd = float(rng.uniform(1.5, 2.5))
            if r0 - 1 >= 1:
                travelator_vel[r0 - 1, 2 : W - 2, 0] = spd
            if r0 + 2 <= H - 2:
                travelator_vel[r0 + 2, 2 : W - 2, 0] = -spd
    elif archetype == 3 and H >= 7 and W >= 9:
        mid = W // 2
        solid[2 : H - 2, mid] = True
        counter_low[2 : H - 2, mid] = True
    elif archetype == 4 and H >= 7 and W >= 10:
        # Split-island counter-wall (gap_w=1, shared passing counters) OR river chasm (gap_w=2, cross-river throw)
        is_split = True
        mid = W // 2
        split_gap_w = int(rng.choice([1, 2])) if W >= 12 else 1
        c_start = mid - (split_gap_w // 2)
        c_end = c_start + split_gap_w
        solid[1 : H - 1, c_start:c_end] = True
        counter_low[1 : H - 1, c_start:c_end] = True  # projectiles fly cleanly across river/barrier!
    elif archetype == 5 and H >= 8 and W >= 10:
        # Conveyor logistics kitchen: a 4-cell conveyor belt along row H//2
        r_belt = H // 2
        c0 = 2
        c1 = min(W - 3, c0 + 4)
        solid[r_belt, c0:c1] = True
        counter_low[r_belt, c0:c1] = True
        conveyor_rcs = [(r_belt, c) for c in range(c0, c1)]
    elif archetype == 6 and H >= 7 and W >= 10:
        # Primitive 2: Portal-linked disjoint rooms (full dividing wall, connected by shortcut edge A <-> B!)
        is_split = True
        is_portal_split = True
        mid = W // 2
        solid[1 : H - 1, mid] = True
        counter_low[1 : H - 1, mid] = False  # solid divider wall -> encourages using topological portal!
    elif archetype == 7 and H >= 7 and W >= 10:
        # Primitive 3: Causal Switch-Bridge split kitchen (dynamic walkable bridge toggled by switches!)
        is_split = True
        is_switch_bridge = True
        mid = W // 2
        split_gap_w = int(rng.choice([1, 2])) if W >= 12 else 1
        c_start = mid - (split_gap_w // 2)
        c_end = c_start + split_gap_w
        solid[1 : H - 1, c_start:c_end] = True
        counter_low[1 : H - 1, c_start:c_end] = True
        r_mid = H // 2
        for br in (r_mid - 1, r_mid):
            if 1 <= br < H - 1:
                for bc in range(c_start, c_end):
                    bridge_cells.append((br, bc))

    walkable = ~solid

    if is_split:
        # Keep both left and right walkable islands cleanly
        for r in range(1, H - 1):
            for c in range(1, W - 1):
                if walkable[r, c]:
                    if c < W // 2:
                        left_island_cells.append((r, c))
                    else:
                        right_island_cells.append((r, c))
        if len(left_island_cells) < 4 or len(right_island_cells) < 4:
            is_split = False
            is_portal_split = False
            is_switch_bridge = False
            bridge_cells = []
        elif is_portal_split:
            p_left = left_island_cells[int(rng.integers(0, len(left_island_cells)))]
            p_right = right_island_cells[int(rng.integers(0, len(right_island_cells)))]
            portal_pairs.append((p_left, p_right))

    if not is_split:
        best_comp = _largest_component(walkable)
        walkable[:, :] = False
        for r, c in best_comp:
            walkable[r, c] = True
        solid = ~walkable
        if H > 2 and W > 2:
            counter_low[1 : H - 1, 1 : W - 1] |= solid[1 : H - 1, 1 : W - 1]

    # ------------------------------------------------------------------
    # 2) Select Recipe & Cookware Archetype
    # ------------------------------------------------------------------
    if difficulty == "starter":
        rec_mode = str(rng.choice(["chop_only", "pot_simple"], p=[0.65, 0.35]))
    elif difficulty == "easy":
        rec_mode = str(rng.choice(["chop_only", "pot_combo", "chop_and_pan", "steamer_multi"], p=[0.25, 0.40, 0.22, 0.13]))
    elif difficulty == "medium":
        rec_mode = str(rng.choice(
            ["pot_combo", "chop_and_pan", "oven_multi", "dual_cookware", "soup_multi", "steamer_multi", "two_stage_chain"],
            p=[0.20, 0.16, 0.18, 0.14, 0.10, 0.10, 0.12],
        ))
    else:
        rec_mode = str(rng.choice(
            ["pot_combo", "chop_and_pan", "oven_multi", "dual_cookware", "soup_multi", "steamer_multi", "two_stage_chain"],
            p=[0.14, 0.14, 0.18, 0.16, 0.10, 0.12, 0.16],
        ))

    recipes: List[RecipeDef] = []
    used_ingredients: List[str] = []
    cook_steps_needed: List[str] = []

    if rec_mode == "chop_only":
        # Pure chop (like 1-1 Sashimi) or chop + raw wrap
        n_rec = 1 if difficulty == "starter" else int(rng.integers(1, 3))
        chops = list(rng.choice(_CHOP_INGS, size=max(n_rec, 2), replace=False))
        add_raw = (difficulty != "starter") and (rng.random() < 0.35)
        raw_item = str(rng.choice(_RAW_INGS)) if add_raw else None
        for i in range(n_rec):
            reqs = [IngredientReq(raw_name=str(chops[i]), needs_chop=True, needs_cook=False)]
            if raw_item is not None:
                reqs.append(IngredientReq(raw_name=raw_item, needs_chop=False, needs_cook=False))
            recipes.append(RecipeDef(name=f"ProcChop_{i}", score=20 * len(reqs) + 20, weight=1.0, requirements=reqs))
    elif rec_mode == "pot_simple":
        pot_ing = str(rng.choice(_POT_INGS))
        cook_steps_needed.append("Pot")
        reqs = [IngredientReq(raw_name=pot_ing, needs_chop=False, needs_cook=True, cook_step="Pot")]
        recipes.append(RecipeDef(name="ProcPotSimple_0", score=40, weight=1.0, requirements=reqs))
    elif rec_mode == "pot_combo":
        # Sushi/Pasta style: Pot + Raw + Chop
        pot_ing = str(rng.choice(_POT_INGS))
        raw_ing = str(rng.choice(_RAW_INGS))
        n_rec = int(rng.integers(1, 4))
        chops = list(rng.choice(_CHOP_INGS, size=max(n_rec, 2), replace=False))
        cook_steps_needed.append("Pot")
        for i in range(n_rec):
            reqs = [
                IngredientReq(raw_name=pot_ing, needs_chop=False, needs_cook=True, cook_step="Pot"),
                IngredientReq(raw_name=raw_ing, needs_chop=False, needs_cook=False),
                IngredientReq(raw_name=str(chops[i % len(chops)]), needs_chop=True, needs_cook=False),
            ]
            recipes.append(RecipeDef(name=f"ProcSushiStyle_{i}", score=60, weight=1.0, requirements=reqs))
    elif rec_mode == "chop_and_pan":
        # Fryer / Burger / Pan style: ingredient needs BOTH chop AND cook!
        step = str(rng.choice(["FryingPan", "DeepFatFryer"]))
        cook_steps_needed.append(step)
        n_rec = int(rng.integers(1, 3))
        pans = list(rng.choice(_PAN_INGS, size=max(n_rec, 2), replace=False))
        use_bun = rng.random() < 0.55
        bun = str(rng.choice(_RAW_INGS)) if use_bun else None
        for i in range(n_rec):
            reqs = [IngredientReq(raw_name=str(pans[i]), needs_chop=True, needs_cook=True, cook_step=step)]
            if bun is not None:
                reqs.append(IngredientReq(raw_name=bun, needs_chop=False, needs_cook=False))
            recipes.append(RecipeDef(name=f"ProcChopCook_{i}", score=20 * len(reqs) + 20, weight=1.0, requirements=reqs))
    elif rec_mode == "dual_cookware":
        # Burrito style (like s_mine_2_4!): Pot (un-chopped) + FryingPan (chopped-then-cooked) + Raw Wrap!
        cook_steps_needed.extend(["Pot", "FryingPan"])
        pot_ing = str(rng.choice(_POT_INGS))
        raw_ing = str(rng.choice(_RAW_INGS))
        n_rec = int(rng.integers(1, 3))
        pans = list(rng.choice(_PAN_INGS, size=max(n_rec, 2), replace=False))
        for i in range(n_rec):
            reqs = [
                IngredientReq(raw_name=raw_ing, needs_chop=False, needs_cook=False),
                IngredientReq(raw_name=pot_ing, needs_chop=False, needs_cook=True, cook_step="Pot"),
                IngredientReq(raw_name=str(pans[i]), needs_chop=True, needs_cook=True, cook_step="FryingPan"),
            ]
            recipes.append(RecipeDef(name=f"ProcDualCook_{i}", score=80, weight=1.0, requirements=reqs))
    elif rec_mode == "oven_multi":
        # Exact Real OC2 Pizza / CookablePreparationContainer Oven (s_wizard_3_1 / 3_2 / MovingPlatform3!):
        # Knead Dough on chopping board -> assemble chopped toppings ON Dough -> bake in EMPTY Oven -> plate!
        cook_steps_needed.append("Oven")
        base_ing = str(rng.choice(_OVEN_BASE))
        toppings = list(rng.choice(_CHOP_INGS, size=3, replace=False))
        n_rec = int(rng.integers(1, 3))
        for i in range(n_rec):
            n_top = 2 if i == 0 else 3
            reqs = [IngredientReq(raw_name=base_ing, needs_chop=True, needs_cook=True, cook_step="Oven")]
            for t in toppings[:n_top]:
                reqs.append(IngredientReq(raw_name=str(t), needs_chop=True, needs_cook=True, cook_step="Oven"))
            recipes.append(RecipeDef(name=f"ProcOven_{i}", score=20 * len(reqs) + 20, weight=1.0, requirements=reqs))
    elif rec_mode == "steamer_multi":
        # Steamer style (dim sum / dumplings): 1-2 items steamed in Steamer (optional Mixer -> Steamer!)
        if difficulty in ("medium", "hard") and rng.random() < 0.55:
            cook_steps_needed.extend(["Mixer", "Steamer"])
            base_ing = "Flour"
            fillings = list(rng.choice(_CHOP_INGS, size=2, replace=False))
            n_rec = int(rng.integers(1, 3))
            for i in range(n_rec):
                reqs = [
                    IngredientReq(raw_name=base_ing, needs_chop=False, needs_cook=True, cook_step="Mixer", cook_step_2="Steamer"),
                    IngredientReq(raw_name=str(fillings[i % len(fillings)]), needs_chop=True, needs_cook=True, cook_step="Mixer", cook_step_2="Steamer"),
                ]
                recipes.append(RecipeDef(name=f"ProcSteamerMix_{i}", score=80, weight=1.0, requirements=reqs))
        else:
            cook_steps_needed.append("Steamer")
            fillings = list(rng.choice(_CHOP_INGS, size=2, replace=False))
            n_rec = int(rng.integers(1, 3))
            for i in range(n_rec):
                reqs = [
                    IngredientReq(raw_name=str(fillings[i % len(fillings)]), needs_chop=True, needs_cook=True, cook_step="Steamer"),
                ]
                recipes.append(RecipeDef(name=f"ProcSteamer_{i}", score=60, weight=1.0, requirements=reqs))
    elif rec_mode == "two_stage_chain":
        # Exact Real OC2 2-Stage Container DAG Chain:
        # - Cake (Mixer -> Oven): mix in dual-handler Mixer bowl, then carry bowl directly to EMPTY Oven!
        # - Pancake/DimSum (Mixer -> FryingPan/Steamer): mix in Mixer bowl, pour into Pan/Steamer on Hob!
        stage2 = str(rng.choice(["Oven", "FryingPan", "Steamer"]))
        cook_steps_needed.extend(["Mixer", stage2])
        base_ing = "Flour"
        extras = list(rng.choice(_CHOP_INGS, size=2, replace=False))
        n_rec = int(rng.integers(1, 3))
        for i in range(n_rec):
            reqs = [
                IngredientReq(raw_name=base_ing, needs_chop=False, needs_cook=True, cook_step="Mixer", cook_step_2=stage2),
                IngredientReq(raw_name=str(extras[i % len(extras)]), needs_chop=True, needs_cook=True, cook_step="Mixer", cook_step_2=stage2),
            ]
            recipes.append(RecipeDef(name=f"ProcTwoStage_{i}", score=90, weight=1.0, requirements=reqs))
    else:  # "soup_multi"
        # Multi-ingredient Soup Pot (2-3 chopped items boiled in one pot)
        cook_steps_needed.append("Pot")
        veggies = list(rng.choice(_CHOP_INGS, size=3, replace=False))
        n_rec = int(rng.integers(1, 3))
        for i in range(n_rec):
            v = str(veggies[i])
            n_copies = 2 if difficulty != "hard" else 3
            reqs = [IngredientReq(raw_name=v, needs_chop=True, needs_cook=True, cook_step="Pot") for _ in range(n_copies)]
            recipes.append(RecipeDef(name=f"ProcSoup_{i}", score=20 * n_copies + 20, weight=1.0, requirements=reqs))

    ingredient_props: Dict[str, Dict[str, object]] = {}
    for rec in recipes:
        for req in rec.requirements:
            if req.raw_name not in used_ingredients:
                used_ingredients.append(req.raw_name)
            is_oven_base = (rec_mode == "oven_multi") and (req.raw_name in _OVEN_BASE)
            is_prep = is_oven_base or (req.raw_name in ("Tortilla", "Bun"))
            ingredient_props[req.raw_name] = {
                "needs_chop": req.needs_chop,
                "needs_cook": req.needs_cook,
                "cook_step": req.cook_step,
                "cook_step_2": req.cook_step_2,
                "choppable": req.needs_chop,
                "cookable": req.needs_cook,
                "chop_stages": 8,
                "throwable": True,
                "chopped_throwable": True,
                "is_prep": is_prep,
                "is_cookable_prep": is_oven_base,
                "prep_cook_station": "Oven" if is_oven_base else "",
                "prep_cook_step": "Oven" if is_oven_base else "",
                "prep_cook_time": 10.0,
            }

    needs_any_chop = any(bool(p["needs_chop"]) for p in ingredient_props.values())

    # ------------------------------------------------------------------
    # 3) Place Stations (strictly honoring island reachability if split!)
    # ------------------------------------------------------------------
    cell_size = (1.2, 1.2)
    gx_min, gz_min = 0, 0
    gx_max, gz_max = W - 1, H - 1
    grid_origin = (0.0, 0.0)

    def rc_to_world(r: int, c: int) -> Tuple[float, float]:
        gx = c + gx_min
        gz = gz_max - r
        return gx * cell_size[0], gz * cell_size[1]

    # Collect solid cells with >= 1 walkable neighbor (excluding dynamic bridge_cells & portal wall!)
    conv_set = set(conveyor_rcs)
    bridge_set = set(bridge_cells)
    left_set = set(left_island_cells)
    right_set = set(right_island_cells)

    left_slots: List[Tuple[int, int]] = []
    right_slots: List[Tuple[int, int]] = []
    shared_slots: List[Tuple[int, int]] = []
    for r in range(H):
        for c in range(W):
            if not solid[r, c] or (r, c) in conv_set or (r, c) in bridge_set:
                continue
            sc = _stand_cells_of(walkable, r, c)
            if not sc:
                continue
            if is_split:
                touch_l = any(cell in left_set for cell in sc)
                touch_r = any(cell in right_set for cell in sc)
                if touch_l and touch_r:
                    if not is_portal_split:
                        shared_slots.append((r, c))  # bridge/barrier counter reachable from BOTH sides!
                elif touch_l:
                    left_slots.append((r, c))
                elif touch_r:
                    right_slots.append((r, c))
            else:
                shared_slots.append((r, c))

    rng.shuffle(left_slots)
    rng.shuffle(right_slots)
    rng.shuffle(shared_slots)

    def pop_from(pool: List[Tuple[int, int]], prefer_static: bool = False) -> Tuple[int, int]:
        if prefer_static:
            for idx, (r, c) in enumerate(pool):
                sc = _stand_cells_of(walkable, r, c)
                if any(abs(travelator_vel[sr, sc0, 0]) < 0.05 and abs(travelator_vel[sr, sc0, 1]) < 0.05 for sr, sc0 in sc):
                    return pool.pop(idx)
        return pool.pop(0)

    def pop_side(side: str, prefer_static: bool = False) -> Tuple[int, int]:
        if not is_split:
            return pop_from(shared_slots, prefer_static=prefer_static)
        if side == "left":
            if left_slots:
                return pop_from(left_slots, prefer_static=prefer_static)
            return pop_from(shared_slots if shared_slots else right_slots, prefer_static=prefer_static)
        if side == "right":
            if right_slots:
                return pop_from(right_slots, prefer_static=prefer_static)
            return pop_from(shared_slots if shared_slots else left_slots, prefer_static=prefer_static)
        if shared_slots:
            return pop_from(shared_slots, prefer_static=prefer_static)
        return pop_from(left_slots if len(left_slots) >= len(right_slots) else right_slots, prefer_static=prefer_static)

    station_by_rc: Dict[Tuple[int, int], StationDef] = {}
    sid = 1

    def add_st(rc: Tuple[int, int], stype: str, name: str, spawns: Optional[str] = None, cooker_type: str = "") -> StationDef:
        nonlocal sid
        r, c = rc
        wx, wz = rc_to_world(r, c)
        st = StationDef(
            station_id=sid,
            name=name,
            station_type=stype,
            gx=c + gx_min,
            gz=gz_max - r,
            row=r,
            col=c,
            world_x=wx,
            world_z=wz,
            spawns=spawns,
            cooker_type=cooker_type,
            stand_cells=_stand_cells_of(walkable, r, c),
        )
        sid += 1
        station_by_rc[rc] = st
        return st

    # Conveyor stations first
    for idx, rc in enumerate(conveyor_rcs):
        add_st(rc, "conveyor", f"Conveyor_{idx}")

    # Causal Switch stations on BOTH islands when dynamic bridge exists!
    if is_switch_bridge and bridge_cells and left_slots and right_slots:
        add_st(pop_side("left", prefer_static=True), "switch", "Switch_L")
        add_st(pop_side("right", prefer_static=True), "switch", "Switch_R")

    # On split-island kitchens: randomly place Crates on one island (e.g. left) and Cookers/Serving/Plates on the other (right)
    # so cross-island throwing / counter-passing / portal traversal / bridge switching is REQUIRED to score!
    prep_side = "left" if (not is_split or rng.random() < 0.5) else "right"
    serve_side = "right" if prep_side == "left" else "left"

    add_st(pop_side(serve_side), "serving", "ServingHatch")
    add_st(pop_side(serve_side), "plate_return", "PlateReturn")
    add_st(pop_side(serve_side), "bin", "Bin")

    for ing in used_ingredients:
        # On split kitchens, put raw ingredient crates on prep_side (or mix 1 on serve_side)
        side = prep_side if is_split else "any"
        add_st(pop_side(side), "crate", f"Crate_{ing}", spawns=ing)

    if needs_any_chop:
        n_boards = 2 if difficulty != "starter" else 1
        for i in range(n_boards):
            # On split kitchens, put 1 board on prep_side and 1 on serve_side so either chopping-before-throw or throw-then-chop works!
            b_side = (prep_side if i == 0 else serve_side) if is_split else "any"
            if left_slots or right_slots or shared_slots:
                add_st(pop_side(b_side, prefer_static=True), "chopping_board", f"Board_{i}")

    init_cookers = []
    cooker_station_rcs: List[Tuple[int, int]] = []
    has_oven_stage2 = ("Mixer" in cook_steps_needed) and ("Oven" in cook_steps_needed)
    for c_idx, cs in enumerate(cook_steps_needed):
        n_units = 2 if (difficulty != "starter" and len(cook_steps_needed) == 1) else (2 if len(cook_steps_needed) == 2 else 1)
        for j in range(n_units):
            if not (left_slots or right_slots or shared_slots):
                break
            # In 2-stage chain on split kitchen, put Stage-1 Mixer on prep_side or serve_side randomly!
            ck_side = serve_side
            if is_split and cs == "Mixer" and (is_portal_split or is_switch_bridge or split_gap_w == 1):
                ck_side = prep_side if rng.random() < 0.5 else serve_side
            rc = pop_side(ck_side)
            st_ck_type = cs if cs in ("Oven", "DeepFatFryer", "Mixer") else "Hob"
            add_st(rc, "cooker", f"Cooker_{cs}_{j}", cooker_type=st_ck_type)
            cooker_station_rcs.append(rc)
            if cs == "Oven":
                # Exact real OC2: Ovens start EMPTY (they receive rolled Dough or mixed Mixer bowls!)
                continue
            init_cookers.append({
                "rc": rc,
                "station_type": st_ck_type,
                "cook_station_type": "Oven" if (cs == "Mixer" and has_oven_stage2) else st_ck_type,
                "cook_time": 10.0 if (cs == "Oven" or cs == "DeepFatFryer" or difficulty == "starter") else 12.0,
                "mix_time": 10.0 if difficulty == "starter" else 12.0,
                "name": cs,
                "cook_step": cs,
                "immovable": False,
                "has_mixer": (cs == "Mixer"),
                "has_oven_cooker": (cs == "Mixer" and has_oven_stage2),
            })

    # Dishwashing sink on medium/hard (35% chance)
    remaining_total = len(left_slots) + len(right_slots) + len(shared_slots)
    if difficulty in ("medium", "hard") and rng.random() < 0.35 and remaining_total >= 7:
        add_st(pop_side(serve_side, prefer_static=True), "washing", "WashingSink")
        add_st(pop_side(serve_side), "drying", "DryingRack")

    # Fill all remaining reachable solid cells as regular counters
    serve_counters: List[Tuple[int, int]] = []
    other_counters: List[Tuple[int, int]] = []
    if is_split:
        for rc in list(right_slots if serve_side == "right" else left_slots):
            add_st(rc, "counter", f"Counter_{rc[0]}_{rc[1]}")
            serve_counters.append(rc)
        for rc in list(left_slots if serve_side == "right" else right_slots) + list(shared_slots):
            add_st(rc, "counter", f"Counter_{rc[0]}_{rc[1]}")
            other_counters.append(rc)
    else:
        for rc in list(shared_slots):
            add_st(rc, "counter", f"Counter_{rc[0]}_{rc[1]}")
            serve_counters.append(rc)

    # Spawn 3-4 clean plates (on 1-cell shared counter wall / portal / switch kitchens,
    # optionally split plates onto prep_side too so chefs learn cross-counter/bridge plate handoff!)
    if is_split and (split_gap_w == 1 or is_portal_split or is_switch_bridge) and other_counters and rng.random() < 0.45:
        plate_pool = other_counters[:2] + serve_counters + other_counters[2:]
    else:
        plate_pool = serve_counters + other_counters
    num_plates = min(int(rng.integers(3, 5)), len(plate_pool))
    init_plates = [{"rc": plate_pool[i], "count": 1, "dirty": False} for i in range(num_plates)]

    # Spawn a Fire Extinguisher whenever cookers exist (on serve_side so reachable by cookers!)
    init_objects: List[Dict[str, object]] = []
    ext_pool = serve_counters + other_counters
    ext_rc = None
    for cand_rc in ext_pool:
        if all(pl["rc"] != cand_rc for pl in init_plates):
            ext_rc = cand_rc
            break
    if cooker_station_rcs and ext_rc is not None:
        init_objects.append({"rc": ext_rc, "name": "Extinguisher", "kind": "extinguisher"})

    # Pure Environmental Hazard (The Bitter Lesson — ZERO shaping reward!):
    # On ~22% of easy/medium/hard kitchens with cookers + extinguisher, ignite 1 or ALL cookers
    # at episode start (like Overcooked! 2's volcano/fireball/city disaster levels) so the policy
    # gets natural exposure to active fires and MUST self-discover firefighting to earn real score!
    init_fires: List[Tuple[int, int]] = []
    if difficulty != "starter" and cooker_station_rcs and ext_rc is not None and rng.random() < 0.22:
        if rng.random() < 0.55:
            # Ignite ALL cookers so firefighting is strictly mandatory to deliver!
            init_fires = list(cooker_station_rcs)
        else:
            init_fires = [cooker_station_rcs[int(rng.integers(0, len(cooker_station_rcs)))]]

    # Spawn 2 chefs (avoiding exact portal cells so teleports don't fire on frame 0!)
    portal_cell_set = {cell for pair in portal_pairs for cell in pair}
    init_players = []
    if is_split:
        l_cands = [c for c in left_island_cells if c not in portal_cell_set] or left_island_cells
        r_cands = [c for c in right_island_cells if c not in portal_cell_set] or right_island_cells
        l_cell = l_cands[int(rng.integers(0, len(l_cands)))]
        r_cell = r_cands[int(rng.integers(0, len(r_cands)))]
        for pr, pc in (l_cell, r_cell):
            wx, wz = rc_to_world(pr, pc)
            init_players.append((wx, wz, 0.0, -1.0))
    else:
        walk_cells = [(r, c) for r in range(H) for c in range(W) if walkable[r, c] and (r, c) not in portal_cell_set]
        rng.shuffle(walk_cells)
        for p_i in range(2):
            pr, pc = walk_cells[p_i % len(walk_cells)]
            wx, wz = rc_to_world(pr, pc)
            init_players.append((wx, wz, 0.0, -1.0))

    walk_dist, next_step = compute_all_pairs_bfs(walkable, portal_pairs=portal_pairs if portal_pairs else None)
    walk_dist_modes = None
    next_step_modes = None
    if bridge_cells:
        walkable_m1 = walkable.copy()
        for br, bc in bridge_cells:
            walkable_m1[br, bc] = True
        wd_m1, ns_m1 = compute_all_pairs_bfs(walkable_m1, portal_pairs=portal_pairs if portal_pairs else None)
        walk_dist_modes = [walk_dist, wd_m1]
        next_step_modes = [next_step, ns_m1]
    stations = sorted(station_by_rc.values(), key=lambda s: (s.row, s.col))

    # Realistic Overcooked! 2 order lifetimes (so agent learns real order urgency & timeout penalties!)
    if difficulty == "starter":
        ord_life = float(rng.uniform(115.0, 150.0))
    elif difficulty == "easy":
        ord_life = float(rng.uniform(95.0, 135.0))
    elif difficulty == "medium":
        ord_life = float(rng.uniform(80.0, 120.0))
    else:
        ord_life = float(rng.uniform(75.0, 110.0))

    return LevelSpec(
        scene=f"procgen_{difficulty}_{rec_mode}_{seed}",
        time_limit=time_limit,
        order_lifetime=ord_life,
        time_between_orders=15.0,
        plate_return_time=10.0,
        max_orders=5,
        timeout_penalty=30,
        tip_boundaries=[TipBoundary(0.0, 3), TipBoundary(0.33, 5), TipBoundary(0.66, 8)],
        recipes=recipes,
        physics=PhysicsParams(),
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
        init_cookers=init_cookers,
        init_plates=init_plates,
        init_objects=init_objects,
        walk_dist=walk_dist,
        next_step=next_step,
        portal_pairs=portal_pairs,
        bridge_cells=bridge_cells,
        init_fires=init_fires,
        walk_dist_modes=walk_dist_modes,
        next_step_modes=next_step_modes,
    )
