"""Gate 3 v2 Test Suite: Full Overcooked! 2 Pure-Physics Mechanics & Procgen v2 Verification.

Verifies EVERY previously-broken campaign mechanic purely via objective physics:
  1. Cross-river / split-island throwing (s_sushi_1_3 & Procgen split_island)
  2. Dual cookware (Pot + FryingPan) + chop-then-cook delivery (s_mine_2_4 Burrito)
  3. Immovable multi-ingredient built-in Oven baking & delivery (s_wizard_3_1 Pizza)
  4. Real fire ignition (burn > 2.0), station lockout, spread, & fire-extinguisher recovery
  5. Conveyor belt item movement (s_sushi_4_1)
  6. Procgen v2 across all 4 curriculum tiers ("starter", "easy", "medium", "hard")
"""
from __future__ import annotations

import numpy as np

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.core.obs_builder import (
    CURIOSITY_DIM,
    MAX_ACTIONS,
    NUM_ENTITY_SKILLS,
    RelationalObsBuilder,
)
from oc2_rl.core.schema import ItemTokenState

_NOOP = {"move": (0.0, 0.0), "interact": False, "use": False, "dash": False, "throw": False}
from oc2_rl.sim.ecs_env import ECSFastSim
from oc2_rl.sim.macro_env import OC2MacroEnv
from oc2_rl.sim.procgen import generate_procedural_level
from oc2_rl.skills.macro_exec import (
    SKILL_INTERACT,
    SKILL_THROW_AT,
    SKILL_WORK,
    best_throw_origin_cell,
)


def test_cross_river_throw_legal_and_lands_across_split_island():
    """Verify holding a raw ingredient on a split-island kitchen unlocks cross-river THROW_AT and lands intact."""
    # Generate a guaranteed split_island procedural kitchen (seed scanning for split layout)
    split_lvl = None
    for s in range(1, 80):
        cand = generate_procedural_level(seed=s, difficulty="medium")
        p0, p1 = cand.init_players[0], cand.init_players[1]
        r0, c0 = cand.world_to_rc(p0[0], p0[1])
        r1, c1 = cand.world_to_rc(p1[0], p1[1])
        if not np.isfinite(cand.walk_dist[r0, c0, r1, c1]):
            split_lvl = cand
            break
    assert split_lvl is not None, "Procgen v2 did not generate a split-island river kitchen!"

    env = OC2MacroEnv(levels=[split_lvl], macro_ticks=5, shaping_weight=0.0, seed=1)
    obs_list = env.reset(seed=1)
    st = env.state
    assert st is not None

    # Find a crate reachable by P0 and give P0 that raw ingredient directly to test pure throw physics
    p0 = st.players[0]
    crate = next(
        s for s in split_lvl.stations
        if s.station_type == "crate" and s.spawns
    )
    iid = env.sim._alloc_id()
    ing = ItemTokenState(
        item_id=iid, name=crate.spawns, kind="ingredient",
        x=p0.x, z=p0.z, row=p0.row, col=p0.col, is_held=True, held_by=0,
    )
    env.sim._items[iid] = ing
    env.sim._players[0].held_item_id = iid
    env.state = env.sim.get_snapshot()

    obs0 = env.obs_builder.build_agent_obs(env.state, 0)
    # Find an entity on the UNREACHABLE opposite island where THROW_AT is unmasked!
    throw_action = None
    target_rc = None
    for e_idx in range(len(obs0.entity_mask)):
        if not obs0.entity_mask[e_idx]:
            continue
        act_id = e_idx * NUM_ENTITY_SKILLS + SKILL_THROW_AT
        if obs0.action_mask[act_id]:
            rc = (int(obs0.entity_rcs[e_idx, 0]), int(obs0.entity_rcs[e_idx, 1]))
            # Check if target is unreachable by walking from P0
            if not np.isfinite(split_lvl.walk_dist[p0.row, p0.col, rc[0], rc[1]]):
                # Prefer a target with an aligned throw origin cell
                if best_throw_origin_cell(split_lvl, (p0.row, p0.col), rc) is not None:
                    throw_action = act_id
                    target_rc = rc
                    break

    assert throw_action is not None, "No cross-river THROW_AT action was unmasked on split-island kitchen!"

    # Execute macro steps until P0 throws the ingredient across the river
    env._last_obs = env.obs_builder.build_both(env.state)
    threw = False
    for _ in range(15):
        obs_list, _, _, _, _ = env.step([throw_action, MAX_ACTIONS - 1])
        if env.state.players[0].held_item_id == -1:
            threw = True
            # Step a few more ticks for projectile flight to settle
            for _ in range(3):
                env.step([MAX_ACTIONS - 1, MAX_ACTIONS - 1])
            break
    assert threw, "P0 never released thrown ingredient across river!"
    # Verify ingredient still exists (was NOT destroyed by void or blocked by river wall)
    landed = env.sim._items.get(iid)
    assert landed is not None, f"Thrown ingredient was destroyed instead of landing across river (target={target_rc})!"
    assert not landed.is_flying, "Thrown ingredient never settled!"


def test_dual_cookware_and_chop_then_cook_delivers_burrito_on_mine_2_4():
    """Verify s_mine_2_4 enforces Pot vs FryingPan compatibility & chop-then-cook and delivers a Burrito."""
    lvl = load_level_spec("data/levels/s_mine_2_4")
    sim = ECSFastSim(lvl, dt=0.2, seed=7)
    sim.reset(seed=7, initial_orders=["Meat_Burrito"])

    pan = next(it for it in sim._items.values() if it.kind == "utensil" and it.cook_step == "FryingPan")
    pot = next(it for it in sim._items.values() if it.kind == "utensil" and it.cook_step == "Pot")
    plate = next(it for it in sim._items.values() if it.kind == "plate")

    # 1. Raw BurritoMeat must NOT enter FryingPan before chopping (needs_chop=True!)
    raw_meat = ItemTokenState(item_id=sim._alloc_id(), name="BurritoMeat", kind="ingredient", x=0, z=0, row=0, col=0, is_chopped=False)
    assert not sim._can_put_in_pot(raw_meat, pan), "Raw unchopped BurritoMeat should NOT enter FryingPan!"

    # 2. Chopped BurritoMeat must NOT enter Pot (wrong cook_step!), MUST enter FryingPan!
    chop_meat = ItemTokenState(item_id=sim._alloc_id(), name="BurritoMeat", kind="ingredient", x=0, z=0, row=0, col=0, is_chopped=True)
    assert not sim._can_put_in_pot(chop_meat, pot), "BurritoMeat (FryingPan) should NOT enter Pot!"
    assert sim._can_put_in_pot(chop_meat, pan), "Chopped BurritoMeat MUST enter FryingPan!"

    # 3. SushiRice enters Pot, NOT FryingPan!
    rice = ItemTokenState(item_id=sim._alloc_id(), name="SushiRice", kind="ingredient", x=0, z=0, row=0, col=0, is_chopped=False)
    assert sim._can_put_in_pot(rice, pot), "SushiRice MUST enter Pot!"
    assert not sim._can_put_in_pot(rice, pan), "SushiRice (Pot) should NOT enter FryingPan!"

    # 4. Cook both to completion, combine with Tortilla on plate, deliver -> real positive score!
    pan.contents.append(("BurritoMeat", True, False, False))
    pot.contents.append(("SushiRice", False, False, False))
    for _ in range(80):  # 16s > cook_time (10s)
        sim.step_raw([_NOOP, _NOOP])
        if pan.is_cooked and pot.is_cooked:
            break
    assert pan.is_cooked and pot.is_cooked, f"Dual cookware failed to cook: pan={pan.cook_progress}, pot={pot.cook_progress}"

    # Plate cooked meat + cooked rice + raw Tortilla and deliver
    plate.contents = [
        ("BurritoMeat", True, True, False),
        ("SushiRice", False, True, False),
        ("Tortilla", False, False, False),
    ]
    plate.is_held = True
    plate.held_by = 0
    sim._players[0].held_item_id = plate.item_id
    prev_score = sim._score
    sim._deliver_plate(0, plate)
    assert sim._score > prev_score and sim._deliveries == 1, f"Burrito delivery failed: score={sim._score}"


def test_multi_ingredient_oven_cookable_prep_bakes_pizza_on_wizard_3_1():
    """Verify real OC2 Pizza physics on s_wizard_3_1:
    1. Ovens start EMPTY (no fake built-in utensils!) and reject raw toppings directly.
    2. Raw Dough must be kneaded on chopping board -> becomes CookablePreparationContainer (Oven utensil).
    3. Chopped Tomato + Cheese assemble ONTO rolled Dough, then Dough bakes in empty Oven -> Plate -> Deliver!
    """
    lvl = load_level_spec("data/levels/s_wizard_3_1")
    sim = ECSFastSim(lvl, dt=0.2, seed=3)
    sim.reset(seed=3, initial_orders=["MargheritaPizza"])

    oven_st = next(s for s in lvl.stations if s.station_type == "cooker" and s.cooker_type == "Oven")
    assert (oven_st.row, oven_st.col) not in sim._station_item, "Real OC2 Ovens must start EMPTY!"

    # Raw chopped Tomato CANNOT be placed directly into an empty Oven!
    raw_tom = ItemTokenState(item_id=sim._alloc_id(), name="Tomato", kind="ingredient", x=0, z=0, row=0, col=0, is_chopped=True)
    assert not sim._can_place_utensil_on_cooker(raw_tom, oven_st), "Raw Tomato must NOT enter empty Oven!"

    # Dispense raw Dough and knead it on a chopping board -> transforms into rolled Oven utensil!
    board = next(s for s in lvl.stations if s.station_type == "chopping_board" and s.stand_cells)
    dough_id = sim._alloc_id()
    dough = ItemTokenState(
        item_id=dough_id, name="Dough", kind="ingredient",
        x=board.world_x, z=board.world_z, row=board.row, col=board.col,
        is_prep_container=True, is_cookable_prep=True,
    )
    sim._items[dough_id] = dough
    sim._station_item[(board.row, board.col)] = dough_id
    sr, sc = board.stand_cells[0]
    p0 = sim._players[0]
    p0.x, p0.z = lvl.rc_to_world(sr, sc)
    p0.row, p0.col = sr, sc
    dx, dz = board.world_x - p0.x, board.world_z - p0.z
    d = max(np.hypot(dx, dz), 1e-6)
    p0.fwd_x, p0.fwd_z = dx / d, dz / d
    for _ in range(30):
        sim.step_raw([{"move": (0.0, 0.0), "interact": False, "use": True, "dash": False, "throw": False}, _NOOP])
        if dough.kind == "utensil":
            break
    assert dough.kind == "utensil" and dough.cook_step == "Oven" and dough.is_cookable_prep
    assert len(dough.contents) == 1 and dough.contents[0][0] == "Dough"

    # Add chopped Tomato + chopped Cheese ONTO rolled Dough!
    for name in ("Tomato", "Cheese"):
        ing = ItemTokenState(item_id=sim._alloc_id(), name=name, kind="ingredient", x=0, z=0, row=0, col=0, is_chopped=True)
        sim._items[ing.item_id] = ing
        assert sim._can_put_in_pot(ing, dough), f"Rolled Dough rejected {name}!"
        sim._add_ing_to_pot(ing, dough)
    assert len(dough.contents) == 3 and not dough.is_throwable

    # Place assembled Dough into empty Oven and bake to completion!
    del sim._station_item[(board.row, board.col)]
    assert sim._can_place_utensil_on_cooker(dough, oven_st)
    dough.row, dough.col = oven_st.row, oven_st.col
    dough.x, dough.z = oven_st.world_x, oven_st.world_z
    sim._station_item[(oven_st.row, oven_st.col)] = dough_id

    for _ in range(90):
        sim.step_raw([_NOOP, _NOOP])
        if dough.is_cooked:
            break
    assert dough.is_cooked, f"Oven failed to bake assembled Pizza: progress={dough.cook_progress}"

    plate = next(it for it in sim._items.values() if it.kind == "plate")
    plate.is_held = True
    plate.held_by = 0
    sim._players[0].held_item_id = plate.item_id
    # Scoop baked MargheritaPizza out of Oven onto held plate (consumes Dough vessel!)
    assert sim._try_combine(0, plate, dough, oven_st), "Failed to scoop baked pizza out of Oven onto plate!"
    assert (oven_st.row, oven_st.col) not in sim._station_item and len(plate.contents) == 3
    prev_score = sim._score
    sim._deliver_plate(0, plate)
    assert sim._score > prev_score and sim._deliveries == 1, f"MargheritaPizza delivery failed: score={sim._score}"


def test_fire_ignition_station_lock_and_extinguisher_recovery():
    """Verify overcooking past burn_multiplier > 2.0 ignites fire, locks INTERACT, and extinguisher puts it out."""
    lvl = load_level_spec("data/levels/s_sushi_1_4")
    sim = ECSFastSim(lvl, dt=0.2, seed=11)
    sim.reset(seed=11)
    ob = RelationalObsBuilder(lvl)

    pot = next(it for it in sim._items.values() if it.kind == "utensil")
    pot_rc = (pot.row, pot.col)
    pot.contents.append(("SushiRice", False, False, False))

    # Let it cook and burn until ignition (> 2.0 * cook_time)
    ignited = False
    for _ in range(160):  # 32s > 2 * 10s
        st, _, _, _ = sim.step_raw([_NOOP, _NOOP])
        if pot_rc in st.fire_cells and st.fire_cells[pot_rc] > 0.0:
            ignited = True
            break
    assert ignited, f"Pot never caught fire after overcooking! cook_progress={pot.cook_progress}, burned={pot.is_burned}"
    assert pot.on_fire and pot.is_burned

    # Give P0 the fire extinguisher and place P0 next to the burning pot
    ext = next(it for it in sim._items.values() if it.kind == "extinguisher")
    ext.is_held = True
    ext.held_by = 0
    sim._players[0].held_item_id = ext.item_id
    st_pot = lvl.station_by_rc[pot_rc]
    stand_rc = st_pot.stand_cells[0]
    wx, wz = lvl.rc_to_world(*stand_rc)
    sim._players[0].x, sim._players[0].z = wx, wz
    sim._players[0].row, sim._players[0].col = stand_rc
    # Face toward pot
    dx, dz = st_pot.world_x - wx, st_pot.world_z - wz
    norm = max(np.hypot(dx, dz), 1e-6)
    sim._players[0].fwd_x, sim._players[0].fwd_z = dx / norm, dz / norm

    st_now = sim.get_snapshot()
    obs0 = ob.build_agent_obs(st_now, 0)
    pot_ent_idx = next(
        i for i in range(len(obs0.entity_mask))
        if obs0.entity_mask[i] and obs0.entity_rcs[i, 0] == pot_rc[0] and obs0.entity_rcs[i, 1] == pot_rc[1]
    )
    # Burning pot MUST lock INTERACT and unlock WORK (spray extinguisher)!
    assert not obs0.action_mask[pot_ent_idx * NUM_ENTITY_SKILLS + SKILL_INTERACT], "Burning station should lock INTERACT!"
    assert obs0.action_mask[pot_ent_idx * NUM_ENTITY_SKILLS + SKILL_WORK], "Extinguisher should unlock WORK on burning station!"

    # Spray extinguisher until fire is out
    extinguished = False
    for _ in range(30):
        st_now, _, _, _ = sim.step_raw([{"move": (0.0, 0.0), "interact": False, "use": True, "dash": False, "throw": False}, _NOOP])
        if pot_rc not in st_now.fire_cells:
            extinguished = True
            break
    assert extinguished, f"Fire was not extinguished by spraying! fire_cells={st_now.fire_cells}"


def test_conveyor_belt_moves_items_on_sushi_4_1():
    """Verify conveyor stations on s_sushi_4_1 physically advance unheld items along the belt."""
    lvl = load_level_spec("data/levels/s_sushi_4_1")
    sim = ECSFastSim(lvl, dt=0.2, seed=5)
    sim.reset(seed=5)

    convs = [s for s in lvl.stations if s.station_type == "conveyor"]
    assert len(convs) >= 2, "s_sushi_4_1 should have conveyor stations!"
    # Pick a conveyor cell that has an adjacent conveyor neighbor
    conv_rcs = {(c.row, c.col) for c in convs}
    start_c = None
    for c in convs:
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            if (c.row + dr, c.col + dc) in conv_rcs:
                start_c = c
                break
        if start_c is not None:
            break
    assert start_c is not None

    # Place a raw ingredient on an empty conveyor cell with a downstream belt link and step!
    start_rc = next(rc for rc in sim._conveyor_next.keys() if rc not in sim._station_item)
    start_c = lvl.station_by_rc[start_rc]
    iid = sim._alloc_id()
    item = ItemTokenState(
        item_id=iid, name="SushiFish", kind="ingredient",
        x=start_c.world_x, z=start_c.world_z, row=start_c.row, col=start_c.col,
    )
    sim._items[iid] = item
    sim._station_item[start_rc] = iid

    moved = False
    for _ in range(25):  # 5s
        sim.step_raw([_NOOP, _NOOP])
        if (item.row, item.col) != start_rc:
            moved = True
            break
    assert moved, f"Item on conveyor {start_rc} never moved!"


def test_procgen_v2_all_tiers_and_archetypes_valid():
    """Verify Procgen v2 generates clean, finite, legal kitchens across all 4 tiers."""
    for ti, tier in enumerate(("starter", "easy", "medium", "hard")):
        for k in range(6):
            lvl = generate_procedural_level(seed=5000 + ti * 100 + k, difficulty=tier)
            env = OC2MacroEnv(levels=[lvl], macro_ticks=5, shaping_weight=0.0, seed=k)
            obs_both = env.reset(seed=k)
            assert env.last_curiosity_state.shape == (CURIOSITY_DIM,)
            assert not np.isnan(env.last_curiosity_state).any()
            for o in obs_both:
                assert not np.isnan(o.local_grid).any()
                assert not np.isnan(o.entities).any()
                assert not np.isnan(o.globals_vec).any()
                assert o.action_mask.any()
            # Take 2 valid random steps
            acts = [int(np.where(o.action_mask)[0][0]) for o in obs_both]
            obs_next, r, term, trunc, info = env.step(acts)
            assert np.isfinite(r)
            assert len(obs_next) == 2


def test_floor_item_pickup_and_plate_combine_via_macro_exec():
    """Regression test for Bug #1: floor items must be picked up cleanly via OC2MacroEnv without overshoot oscillation."""
    lvl = load_level_spec("data/levels/s_sushi_1_4")
    env = OC2MacroEnv(levels=[lvl], macro_ticks=5, shaping_weight=0.0, seed=0)
    env.reset(seed=0)

    p0 = env.sim._players[0]
    floor_rc = (p0.row, p0.col + 1)
    assert lvl.walkable[floor_rc[0], floor_rc[1]]
    fx, fz = lvl.rc_to_world(*floor_rc)
    fid = env.sim._alloc_id()
    env.sim._items[fid] = ItemTokenState(
        item_id=fid, name="Cucumber", kind="ingredient",
        x=fx, z=fz, row=floor_rc[0], col=floor_rc[1], is_chopped=True,
    )
    env.state = env.sim.get_snapshot()
    env._last_obs = env.obs_builder.build_both(env.state)

    fl_idx = next(
        i for i in range(len(env._last_obs[0].entity_mask))
        if env._last_obs[0].entity_mask[i]
        and (int(env._last_obs[0].entity_rcs[i, 0]), int(env._last_obs[0].entity_rcs[i, 1])) == floor_rc
    )
    act = fl_idx * NUM_ENTITY_SKILLS + SKILL_INTERACT
    assert env._last_obs[0].action_mask[act], "Floor item INTERACT must be unmasked!"

    picked = False
    for _ in range(5):
        env.step([act, MAX_ACTIONS - 1])
        if env.state.players[0].held_item_id == fid:
            picked = True
            break
    assert picked, "Chef failed to pick up loose floor item via macro_exec!"

    # Also test holding a clean plate and scooping a ready ingredient directly from the floor!
    plate = next(it for it in env.sim._items.values() if it.kind == "plate" and not it.is_dirty)
    if (plate.row, plate.col) in env.sim._station_item:
        del env.sim._station_item[(plate.row, plate.col)]
    plate.is_held = True
    plate.held_by = 0
    env.sim._players[0].held_item_id = plate.item_id
    fid2 = env.sim._alloc_id()
    env.sim._items[fid2] = ItemTokenState(
        item_id=fid2, name="Seaweed", kind="ingredient",
        x=env.sim._players[0].x, z=env.sim._players[0].z,
        row=env.sim._players[0].row, col=env.sim._players[0].col,
    )
    env.sim._handle_interact(0)
    assert any(c[0] == "Seaweed" for c in plate.contents), "Holding clean plate failed to scoop floor ingredient!"


def test_multi_ingredient_oven_does_not_burn_prematurely_when_incomplete():
    """Verify incomplete Pizza Dough in Oven never cooks or burns prematurely, and completes once toppings added."""
    lvl = load_level_spec("data/levels/s_wizard_3_1")
    sim = ECSFastSim(lvl, dt=0.2, seed=0)
    sim.reset(seed=0, initial_orders=["MargheritaPizza"])
    oven_st = next(s for s in lvl.stations if s.station_type == "cooker" and s.cooker_type == "Oven")
    did = sim._alloc_id()
    dough = ItemTokenState(
        item_id=did, name="Dough", kind="utensil",
        x=oven_st.world_x, z=oven_st.world_z, row=oven_st.row, col=oven_st.col,
        is_chopped=True, cook_step="Oven", cook_station_type="Oven", cook_time=10.0,
        contents=[("Dough", True, False, False)], is_prep_container=True, is_cookable_prep=True,
    )
    sim._items[did] = dough
    sim._station_item[(oven_st.row, oven_st.col)] = did

    # Only 1/3 bare Dough in Oven for 40 full seconds -> MUST NOT cook or catch fire!
    for _ in range(200):  # 40s > 2x burn time!
        st, _, _, _ = sim.step_raw([_NOOP, _NOOP])
    assert not dough.is_cooked, f"Incomplete 1/3 Pizza prematurely cooked! progress={dough.cook_progress}"
    assert not dough.is_burned and not dough.on_fire and not st.fire_cells, "Incomplete 1/3 Pizza caught fire prematurely!"
    assert dough.cook_progress <= 0.40

    # Add remaining 2 ingredients (chopped Tomato + chopped Cheese) -> NOW completes and bakes cleanly!
    dough.contents.append(("Tomato", True, False, False))
    dough.contents.append(("Cheese", True, False, False))
    for _ in range(90):  # 18s
        sim.step_raw([_NOOP, _NOOP])
        if dough.is_cooked:
            break
    assert dough.is_cooked, f"Complete 3/3 Pizza failed to bake! progress={dough.cook_progress}"


def test_procgen_v2_realistic_order_lifetimes_and_exact_server_flammable_spread():
    """Verify Procgen order lifetimes, fireproof extinguisher, and exact ServerFlammable 4-way additive spread."""
    for tier in ("starter", "easy", "medium", "hard"):
        lvl = generate_procedural_level(seed=4242, difficulty=tier, time_limit=180.0)
        assert 70.0 <= lvl.order_lifetime <= 155.0, f"Unrealistic order_lifetime={lvl.order_lifetime} on {tier}"

    # Verify exact ServerFlammable simultaneous 4-way additive spread AND fireproof extinguisher
    lvl14 = load_level_spec("data/levels/s_sushi_1_4")
    sim = ECSFastSim(lvl14, dt=0.2, seed=0)
    sim.reset(seed=0)
    ext = next(it for it in sim._items.values() if it.kind == "extinguisher")
    ext_rc = (ext.row, ext.col)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nrc = (ext_rc[0] + dr, ext_rc[1] + dc)
        if nrc in lvl14.station_by_rc:
            sim._fire_cells[nrc] = 1.0
    for _ in range(20):
        sim._update_fires(1.0)
    assert ext_rc not in sim._fire_cells, "Fire spread onto fire extinguisher cell!"
    # Verify simultaneous spread ignited multiple adjacent flammable stations within ~5s!
    assert len(sim._fire_cells) >= 3, f"Expected simultaneous 4-way fire spread, got {len(sim._fire_cells)}!"
