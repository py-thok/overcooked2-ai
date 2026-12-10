"""Adapter converting live OC2StateBridge v2 JSON snapshots into unified StateSnapshot.

Guarantees Single Source of Truth: RealEnv and ECS FastSim both emit identical
StateSnapshot instances consumed by ObsBuilder, Reward, and Skills.
Calibrated 1:1 against decompiled Assembly-CSharp.dll:
  - Uses exact Unity `order_node` from IngredientPropertiesComponent / PreparationContainer
  - Accurately parses CookedCompositeAssembledNode & MixedCompositeAssembledNode progress (Raw/Cooked/Burnt/Unmixed/Mixed/OverMixed)
  - Supports dual-handler `utensil_mixer_01` (ServerMixingHandler + ServerCookingHandler(Oven))
  - Supports `CookablePreparationContainer` (rolled Pizza Dough -> Oven) & `PreparationContainer` (Tortilla/Bun)
  - Synthesizes dirty plates inside `ServerWashingStation` from `raw["sinks"]` (Unity destroys DirtyPlateStack on sink deposit!)
  - Maps exact `ServerFlammable.m_fireStrength` into `fire_cells`
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from oc2_rl.core.level_graph import canonical_ingredient_name
from oc2_rl.core.schema import (
    ItemTokenState,
    LevelSpec,
    OrderSnapshot,
    PlayerSnapshot,
    StateSnapshot,
    canonical_cook_step,
)


def _flatten_contents(
    nodes: Any,
    level: LevelSpec,
    in_cooked: bool = False,
    in_burned: bool = False,
) -> List[Tuple[str, bool, bool, bool]]:
    """Recursively flatten Overcooked! 2 AssembledDefinitionNode JSON into canonical tuples."""
    if not nodes:
        return []
    if isinstance(nodes, dict):
        nodes = [nodes]
    out: List[Tuple[str, bool, bool, bool]] = []
    for n in nodes:
        if not isinstance(n, dict):
            continue
        kind = str(n.get("kind") or "")
        name = str(n.get("name") or "")
        prog = str(n.get("progress") or "")
        if prog:
            is_cooked = in_cooked or (prog == "Cooked")
            is_burned = in_burned or (prog in ("Burnt", "OverMixed"))
        else:
            is_cooked = in_cooked or ("Cooked" in kind) or name.startswith(("Cooked", "Boiled", "Fried", "Steamed"))
            is_burned = in_burned or ("Burnt" in kind) or name.startswith("Burnt")
        children = n.get("children")
        if children:
            out.extend(_flatten_contents(children, level, in_cooked=is_cooked, in_burned=is_burned))
        elif name:
            raw = canonical_ingredient_name(name)
            props = level.ingredient_props.get(raw, {})
            is_chopped = name.startswith(("Chopped", "Sliced", "Diced")) or bool(props.get("needs_chop", False))
            out.append((raw, is_chopped, is_cooked, is_burned))
    return out


def state_from_bridge_json(
    raw: Dict[str, Any],
    level: LevelSpec,
    prev_state: Optional[StateSnapshot] = None,
) -> StateSnapshot:
    """Convert raw GET/STEP_SYNC JSON from OC2StateBridge v2 into unified StateSnapshot."""
    rnd = raw.get("round") or {}
    time_elapsed = float(rnd.get("time_elapsed", 0.0) or 0.0)
    time_limit = float(rnd.get("time_limit", level.time_limit) or level.time_limit)
    time_remaining = float(rnd.get("time_remaining", max(time_limit - time_elapsed, 0.0)))
    score = int(rnd.get("score", 0) or 0)
    base_score = int(rnd.get("base_score", 0) or 0)
    tips = int(rnd.get("tips", 0) or 0)
    deductions = int(rnd.get("deductions", 0) or 0)
    multiplier = int(rnd.get("multiplier", 0) or 0)
    combo = int(rnd.get("combo", 0) or 0)
    deliveries = int(rnd.get("deliveries", 0) or 0)

    raw_cookers = raw.get("cookers") or []
    raw_mixers = raw.get("mixers") or []
    ck_by_id: Dict[int, Dict[str, Any]] = {int(c["id"]): c for c in raw_cookers if c.get("id") is not None}
    mx_by_id: Dict[int, Dict[str, Any]] = {int(m["id"]): m for m in raw_mixers if m.get("id") is not None}

    # Parse players & record which item ID each player holds
    players: List[PlayerSnapshot] = []
    held_owner: Dict[int, int] = {}
    for p in raw.get("players") or []:
        idx = int(p.get("i", len(players)))
        pos = p.get("pos") or [0.0, 0.0, 0.0]
        fwd = p.get("fwd") or [0.0, 0.0, -1.0]
        vel = p.get("vel") or [0.0, 0.0, 0.0]
        wx, wz = float(pos[0]), float(pos[2])
        r, c = level.world_to_rc(wx, wz)
        held = p.get("held")
        held_id = -1
        if isinstance(held, dict) and held.get("id") is not None:
            held_id = int(held["id"])
            held_owner[held_id] = idx
        inp = p.get("input") or {}
        players.append(
            PlayerSnapshot(
                idx=idx,
                x=wx,
                z=wz,
                fwd_x=float(fwd[0]),
                fwd_z=float(fwd[2]),
                vx=float(vel[0]),
                vz=float(vel[2]),
                row=r,
                col=c,
                held_item_id=held_id,
                is_chopping=bool(inp.get("use", False)),
            )
        )

    # Parse items (PhysicalAttachment list includes held items with is_held=True)
    items: List[ItemTokenState] = []
    seen_ids = set()
    for it in raw.get("items") or []:
        iid = int(it.get("id", len(items)))
        if iid in seen_ids:
            continue
        seen_ids.add(iid)
        pos = it.get("pos") or [0.0, 0.0, 0.0]
        wx, wz = float(pos[0]), float(pos[2])
        r, c = level.world_to_rc(wx, wz)
        raw_name = str(it.get("name") or "")
        order_node = it.get("order_node")
        raw_kind = str(it.get("kind") or "object")
        is_prep = bool(it.get("is_prep_container", False))
        is_cookable_prep = bool(it.get("is_cookable_prep", False))
        is_throwable = bool(it.get("is_throwable", raw_kind == "carryable"))

        if "extinguisher" in raw_name.lower():
            kind = "extinguisher"
        elif is_cookable_prep:
            # Rolled Pizza Dough (CookablePreparationContainer) acts as an Oven utensil holding [Dough, toppings...]!
            kind = "utensil"
        elif raw_kind == "carryable":
            kind = "ingredient"
        elif raw_kind in ("plate", "utensil", "clean_plate_stack", "dirty_plate_stack"):
            kind = raw_kind
        else:
            kind = "object"

        canon_nm = canonical_ingredient_name(str(order_node) if order_node else raw_name)
        name = canon_nm if (kind == "ingredient" or is_cookable_prep) else raw_name
        is_held = bool(it.get("is_held")) or (iid in held_owner)
        owner = held_owner.get(iid, -1)

        props = level.ingredient_props.get(canon_nm, {}) if (kind == "ingredient" or is_cookable_prep) else {}
        needs_chop = bool(props.get("needs_chop", False))
        has_workable = it.get("work_stages") is not None or it.get("work_progress") is not None
        is_chopped = raw_name.startswith(("Chopped", "Sliced", "Diced")) or is_cookable_prep or (
            kind == "ingredient" and needs_chop and not has_workable
        )
        work_prog = float(it.get("work_progress", 0.0) or 0.0)
        if is_chopped:
            work_prog = 1.0

        is_cooked = raw_name.startswith(("Cooked", "Boiled", "Fried", "Steamed"))
        is_overcooked = False
        is_burned = raw_name.startswith("Burnt")
        cook_prog = 0.0
        cook_time = level.physics.default_cook_time
        cook_step = ""
        cook_station_type = ""
        has_mixer = False
        has_oven_cooker = False
        mix_prog = 0.0
        mix_time = 12.0
        is_mixed = False
        is_overmixed = False
        on_fire = bool(it.get("on_fire", False))
        fire_level = float(it.get("fire_strength", 1.0) or 1.0) if on_fire else 0.0
        contents: List[Tuple[str, bool, bool, bool]] = []

        if kind == "utensil":
            # Read direct handler fields on item (new bridge) or fallback to cookers[] / mixers[] by ID / distance
            ck = ck_by_id.get(iid)
            mx = mx_by_id.get(iid)
            if ck is None and "cook_time" not in it:
                best_d = 0.85
                for c_cand in raw_cookers:
                    cp = c_cand.get("pos") or [0.0, 0.0, 0.0]
                    d = math.hypot(float(cp[0]) - wx, float(cp[2]) - wz)
                    if d < best_d:
                        best_d = d
                        ck = c_cand
            if mx is None and "mix_time" not in it:
                best_d = 0.85
                for m_cand in raw_mixers:
                    mp = m_cand.get("pos") or [0.0, 0.0, 0.0]
                    d = math.hypot(float(mp[0]) - wx, float(mp[2]) - wz)
                    if d < best_d:
                        best_d = d
                        mx = m_cand

            has_mixer = (mx is not None) or ("mix_time" in it) or ("mixer" in raw_name.lower())
            if has_mixer:
                mix_time = float(it.get("mix_time") or (mx.get("mix_time") if mx else 12.0) or 12.0)
                m_sec = float(it.get("mix_progress") if "mix_progress" in it else (mx.get("progress", 0.0) if mx else 0.0))
                mix_prog = m_sec / max(mix_time, 1e-3)
                is_mixed = bool(it.get("is_mixed") if "is_mixed" in it else (mx.get("is_mixed", False) if mx else False))
                is_overmixed = bool(it.get("is_overmixed") if "is_overmixed" in it else (mx.get("is_overmixed", False) if mx else False))

            has_cook_h = ("cook_time" in it) or (ck is not None)
            if has_cook_h:
                cook_time = float(it.get("cook_time") or (ck.get("cook_time") if ck else cook_time) or cook_time)
                c_sec = float(it.get("cook_progress") if "cook_progress" in it else (ck.get("progress", 0.0) if ck else 0.0))
                c_prog_val = c_sec / max(cook_time, 1e-3)
                c_is_cooked = bool(it.get("is_cooked") if "is_cooked" in it else (ck.get("is_cooked", False) if ck else False))
                c_is_burning = bool(it.get("is_burning") if "is_burning" in it else (ck.get("is_burning", False) if ck else False))
                cook_station_type = str(it.get("cook_station_type") or (ck.get("station_type") if ck else "") or "")
                raw_cstep = it.get("cook_step") or (ck.get("cook_step") if ck else None) or raw_name or cook_station_type
                has_oven_cooker = has_mixer and (cook_station_type == "Oven")
                if ck is not None and ck.get("on_fire"):
                    on_fire = True
                    fire_level = max(fire_level, 1.0)
            else:
                c_prog_val = 0.0
                c_is_cooked = False
                c_is_burning = False
                raw_cstep = raw_name

            # Unify dual-handler utensil_mixer_01 (Mixer phase -> Oven baking phase!)
            st_here = level.station_by_rc.get((r, c)) if not is_held else None
            in_oven_phase = has_oven_cooker and (
                c_prog_val > 1e-4 or (is_mixed and st_here is not None and st_here.cooker_type == "Oven")
            )
            if has_mixer and not in_oven_phase:
                cook_step = "Mixer"
                cook_prog = mix_prog
                is_cooked = is_mixed
                is_burned = is_overmixed
                is_overcooked = (not is_burned) and (mix_prog > level.physics.overcook_multiplier)
            else:
                cook_step = canonical_cook_step(str(raw_cstep))
                cook_prog = c_prog_val
                is_cooked = c_is_cooked
                is_burned = c_is_burning
                is_overcooked = (not is_burned) and (cook_prog > level.physics.overcook_multiplier)

            raw_cont = it.get("contents")
            if raw_cont is None and ck is not None:
                raw_cont = ck.get("contents")
            if raw_cont is None and mx is not None:
                raw_cont = mx.get("contents")
            contents = _flatten_contents(raw_cont, level, in_cooked=is_cooked, in_burned=is_burned)
            if is_cookable_prep:
                # ServerCookablePreparationContainer appends its base ingredient (Dough) implicitly in GetAsOrderComposite()
                if not any(x[0] == canon_nm for x in contents):
                    contents.insert(0, (canon_nm, True, is_cooked, is_burned))
                is_throwable = is_throwable and (len(contents) <= 1) and (cook_prog <= 1e-4)
        elif kind == "plate":
            contents = _flatten_contents(it.get("contents"), level)
        elif kind == "ingredient" and is_prep and it.get("contents"):
            # Non-cookable PreparationContainer (Tortilla / Bun) carrying assembled fillings on a counter!
            contents = _flatten_contents(it.get("contents"), level)
            if not any(x[0] == canon_nm for x in contents):
                contents.insert(0, (canon_nm, is_chopped, is_cooked, is_burned))
            is_throwable = False

        is_dirty = ("dirty" in raw_name.lower()) or (kind == "dirty_plate_stack")
        plate_count = int(it.get("plate_count", 1) or 1)

        items.append(
            ItemTokenState(
                item_id=iid,
                name=name,
                kind=kind,
                x=wx,
                z=wz,
                row=r,
                col=c,
                is_held=is_held,
                held_by=owner,
                is_chopped=is_chopped,
                chop_progress=work_prog,
                is_cooked=is_cooked,
                is_overcooked=is_overcooked,
                is_burned=is_burned,
                cook_progress=cook_prog,
                cook_time=cook_time,
                is_dirty=is_dirty,
                plate_count=plate_count,
                contents=contents,
                cook_step=cook_step,
                immovable=False,
                on_fire=on_fire,
                fire_level=fire_level,
                is_throwable=is_throwable,
                is_prep_container=is_prep,
                is_cookable_prep=is_cookable_prep,
                has_mixer=has_mixer,
                has_oven_cooker=has_oven_cooker,
                mix_progress=mix_prog,
                mix_time=mix_time,
                is_mixed=is_mixed,
                is_overmixed=is_overmixed,
                cook_station_type=cook_station_type,
            )
        )

    # Synthesize dirty plates stored inside ServerWashingStation (Unity destroys the DirtyPlateStack GameObject on deposit!)
    synth_sink_id = -2000
    for sk in raw.get("sinks") or []:
        pcnt = int(sk.get("plate_count", 0) or 0)
        if pcnt <= 0:
            continue
        spos = sk.get("pos") or [0.0, 0.0, 0.0]
        swx, swz = float(spos[0]), float(spos[2])
        sr, sc = level.world_to_rc(swx, swz)
        ct = float(sk.get("cleaning_timer", 0.0) or 0.0)
        cpt = float(sk.get("clean_plate_time", level.physics.wash_time) or level.physics.wash_time)
        items.append(
            ItemTokenState(
                item_id=synth_sink_id,
                name="DirtyPlateStack" if pcnt > 1 else "DirtyPlate",
                kind="dirty_plate_stack" if pcnt > 1 else "plate",
                x=swx,
                z=swz,
                row=sr,
                col=sc,
                is_dirty=True,
                plate_count=pcnt,
                chop_progress=min(1.0, ct / max(cpt, 1e-3)),
                is_throwable=False,
            )
        )
        synth_sink_id -= 1

    fire_cells: Dict[Tuple[int, int], float] = {}
    for fc in raw.get("fires") or []:
        if not isinstance(fc, dict):
            continue
        fpos = fc.get("pos")
        g = fc.get("grid")
        if fpos is not None and len(fpos) >= 3:
            fr, fcol = level.world_to_rc(float(fpos[0]), float(fpos[2]))
        elif g is not None:
            fr, fcol = level.grid_to_rc(int(g[0]), int(g[2]))
        else:
            continue
        if 0 <= fr < level.height and 0 <= fcol < level.width:
            fire_cells[(fr, fcol)] = float(fc.get("intensity", 1.0) or 1.0)
    for it in items:
        if it.on_fire and not it.is_held:
            fire_cells[(it.row, it.col)] = max(fire_cells.get((it.row, it.col), 0.0), it.fire_level)

    # Parse orders (index 0 is the combo-maintaining head order!)
    orders: List[OrderSnapshot] = []
    for idx, o in enumerate(raw.get("orders") or []):
        orders.append(
            OrderSnapshot(
                order_id=int(o.get("id", idx) or idx),
                recipe_name=str(o.get("recipe") or ""),
                remaining=float(o.get("remaining", 0.0) or 0.0),
                lifetime=float(o.get("lifetime", level.order_lifetime) or level.order_lifetime),
                is_combo_head=(idx == 0),
            )
        )

    return StateSnapshot(
        scene=str(raw.get("scene") or level.scene),
        time_elapsed=time_elapsed,
        time_limit=time_limit,
        time_remaining=time_remaining,
        score=score,
        base_score=base_score,
        tips=tips,
        deductions=deductions,
        multiplier=multiplier,
        combo=combo,
        deliveries=deliveries,
        players=players,
        items=items,
        orders=orders,
        in_round=bool(raw.get("in_round", True)),
        fire_cells=fire_cells,
    )
