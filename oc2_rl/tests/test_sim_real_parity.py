"""Gate 2/3 Test 5: Real-vs-Sim Parity & Multi-Level Structural Verification."""
from __future__ import annotations

import os
import numpy as np

from oc2_rl.core.level_graph import load_level_spec
from oc2_rl.sim.ecs_env import ECSFastSim
from oc2_rl.skills.scripted_expert import GenericScriptedExpert


def test_all_exported_real_levels_load_cleanly():
    levels_root = "data/levels"
    assert os.path.isdir(levels_root)
    scenes = sorted(os.listdir(levels_root))
    assert "s_sushi_1_4" in scenes
    for sc in scenes:
        lvl = load_level_spec(os.path.join(levels_root, sc))
        assert lvl.height >= 4 and lvl.width >= 6
        assert lvl.walkable.sum() > 0
        assert len(lvl.recipes) >= 1
        assert len(lvl.init_players) >= 2
        assert lvl.walk_dist is not None


def test_exact_scoring_tip_and_combo_parity_with_real_game():
    """Verify ECSFastSim matches exact Overcooked! 2 ServerKitchenFlowControllerBase scoring
    observed on live s_sushi_1_4 (+63 mult=1, +63 mult=2, +66 mult=3 at <33% remaining)."""
    lvl = load_level_spec("data/levels/s_sushi_1_4")
    sim = ECSFastSim(lvl, dt=0.2, seed=0)
    sim.reset(seed=0, initial_orders=["Sushi_Cucumber", "Sushi_Fish", "Sushi_Cucumber"])

    # Fast-forward orders to <33% remaining (matches real game t=143s -> raw tip = 3)
    for o in sim._orders:
        o.remaining = 50.0  # 50/211 = 23.7% -> raw tip = 3

    # Construct 3 consecutive combo-head deliveries matching orders[0]
    expected_deltas = [63, 63, 66]  # 60+3*1, 60+3*1, 60+3*2 (exact match to real game!)
    for idx, exp_delta in enumerate(expected_deltas):
        head_rec_name = sim._orders[0].recipe_name
        rec = sim._recipe_by_name[head_rec_name]
        # Give player 0 a completed plate matching head order
        iid = sim._alloc_id()
        from oc2_rl.core.schema import ItemTokenState
        contents = [(r.raw_name, r.needs_chop, r.needs_cook, False) for r in rec.requirements]
        plate = ItemTokenState(item_id=iid, name="Plate", kind="plate", x=0.0, z=0.0, row=0, col=0, is_held=True, held_by=0, contents=contents)
        sim._items[iid] = plate
        sim._players[0].held_item_id = iid
        prev_sc = sim._score
        sim._deliver_plate(0, plate)
        # Keep remaining < 33% for newly spawned orders too
        for o in sim._orders:
            o.remaining = min(o.remaining, 50.0)
        assert sim._score - prev_sc == exp_delta, f"Delivery {idx+1}: got +{sim._score - prev_sc}, expected +{exp_delta}"
        assert sim._multiplier == idx + 1
        assert sim._combo == idx + 1


def test_sushi_1_4_travelator_and_wall_geometry():
    lvl = load_level_spec("data/levels/s_sushi_1_4")
    # Verified from live s_sushi_1_4 stations.json: 18 travelators at +/-2.5 m/s
    trav_speeds = np.hypot(lvl.travelator_vel[..., 0], lvl.travelator_vel[..., 1])
    assert int((trav_speeds > 2.0).sum()) == 18
    # Sealed south kitchen wall: serving hatch only reachable from north (row 8)
    srv = next(s for s in lvl.stations if s.station_type == "serving")
    assert all(r == 8 for (r, c) in srv.stand_cells), f"Unsealed serving hatch stands: {srv.stand_cells}"


def test_scripted_expert_clears_target_levels_in_fastsim():
    lvl = load_level_spec("data/levels/s_sushi_1_4")
    sim = ECSFastSim(lvl, dt=0.2, seed=42)
    exp = GenericScriptedExpert(lvl, allow_dash=True)
    st = sim.reset(seed=100)
    done = False
    while not done:
        st, term, trunc, _ = sim.step_raw(exp.act(st))
        done = term or trunc
    assert st.score >= 250 and st.deliveries >= 4, f"FastSim expert score too low: {st.score} ({st.deliveries} delivs)"
