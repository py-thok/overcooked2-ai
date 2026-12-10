"""Unified Single-Source-of-Truth State & Level Schema shared by RealEnv and ECS FastSim.

Zero level-specific or recipe-specific hardcoding: every ingredient, recipe tree,
station type, and kitchen geometry is represented generically so the same encoder,
skills, and neural policy work across all Overcooked! 2 levels and procedural kitchens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Generic Station / Item / Cooking / Ingredient Processing Taxonomy
# ---------------------------------------------------------------------------

STATION_TYPES = (
    "counter",
    "crate",
    "chopping_board",
    "cooker",
    "serving",
    "plate_return",
    "washing",
    "drying",
    "bin",
    "conveyor",
    "switch",
)
STATION_TYPE_TO_ID = {t: i for i, t in enumerate(STATION_TYPES)}

ITEM_KINDS = (
    "ingredient",
    "plate",
    "utensil",
    "clean_plate_stack",
    "dirty_plate_stack",
    "extinguisher",
    "object",
)
ITEM_KIND_TO_ID = {k: i for i, k in enumerate(ITEM_KINDS)}

COOK_STEP_TYPES = ("", "Pot", "FryingPan", "Oven", "DeepFatFryer", "Mixer", "Steamer")
COOK_STEP_TO_ID = {c: i for i, c in enumerate(COOK_STEP_TYPES)}


def canonical_cook_step(raw: Optional[str]) -> str:
    """Normalize cooker / utensil / OrderNode cooking_step names into canonical COOK_STEP_TYPES."""
    if not raw:
        return ""
    s = str(raw).strip().lower().replace("_", "").replace(" ", "")
    if "fryer" in s or "frier" in s or "deepfat" in s or "fryingstation" in s:
        return "DeepFatFryer"
    if "fryingpan" in s or "pan" in s:
        return "FryingPan"
    if "oven" in s or "bake" in s:
        return "Oven"
    if "mixer" in s:
        return "Mixer"
    if "steamer" in s or "steam" in s:
        return "Steamer"
    if "pot" in s or "boil" in s or "hob" in s:
        return "Pot"
    return "Pot"


@dataclass(frozen=True)
class IngredientReq:
    """One leaf ingredient requirement inside a recipe (e.g., Chopped Cucumber, Boiled SushiRice)."""
    raw_name: str               # canonical raw ingredient name, e.g. "SushiRice", "Cucumber", "Seaweed"
    needs_chop: bool = False    # whether raw must be chopped on a chopping board
    needs_cook: bool = False    # whether it must be cooked in a cooking vessel
    cook_step: str = ""         # Stage-1 vessel, e.g. "Pot", "FryingPan", "Oven", "Mixer", "Steamer", ""
    min_cook_progress: str = "Cooked"  # "Cooked"
    cook_step_2: str = ""       # Optional Stage-2 vessel for 2-stage DAG chains (e.g. Mixer -> Oven/FryingPan)


@dataclass
class RecipeDef:
    """Generic parsed recipe definition from Overcooked! 2 OrderDefinitionNode tree."""
    name: str
    score: int
    weight: float
    requirements: List[IngredientReq] = field(default_factory=list)
    needs_plate: bool = True

    def required_raw_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for req in self.requirements:
            counts[req.raw_name] = counts.get(req.raw_name, 0) + 1
        return counts


@dataclass
class StationDef:
    """Static station in a kitchen level."""
    station_id: int
    name: str
    station_type: str           # one of STATION_TYPES
    gx: int                     # grid x (world GridIndex.X)
    gz: int                     # grid z (world GridIndex.Z)
    row: int                    # 0-based grid row (z-axis mapped)
    col: int                    # 0-based grid col (x-axis mapped)
    world_x: float
    world_z: float
    spawns: Optional[str] = None      # raw ingredient name if crate
    cooker_type: str = ""             # e.g. "Hob", "Oven", "DeepFatFryer", "Mixer"
    stand_cells: List[Tuple[int, int]] = field(default_factory=list)  # reachable adjacent (row, col)
    conveyor_next_rc: Optional[Tuple[int, int]] = None  # exact ServerConveyorStation.GetNextGridIndex()
    conveyor_speed: float = 1.0                         # exact ServerConveyorStation.GetConveySpeed()
    is_flammable: bool = True                           # exact Unity Flammable component presence


@dataclass
class TipBoundary:
    pct: float
    score: int


@dataclass
class PhysicsParams:
    """Exact physics & timing parameters calibrated from Assembly-CSharp & real-game probes."""
    run_speed: float = 6.0
    turn_speed: float = 20.0
    dash_speed: float = 18.0
    dash_time: float = 0.3
    dash_cooldown: float = 0.4
    max_speed: float = 18.0
    pickup_delay: float = 0.5
    throw_force: float = 18.0
    throw_inclination: float = 12.0
    chop_clip_duration: float = 0.2
    chop_stages: int = 8             # WorkableItem.m_stages (verified live on real OC2 = 8)
    chop_chops_per_slice: int = 1    # ServerWorkableItem.m_chopsPerSlice
    default_cook_time: float = 12.0
    burn_multiplier: float = 2.0     # IsBurning() > 2.0 * cook_time
    overcook_multiplier: float = 1.3 # OverDoing > 1.3 * cook_time
    wash_time: float = 2.5           # WashingStation.m_cleanPlateTime (2.0-3.0s per level)
    player_radius: float = 0.40      # measured: 22.8 - 21.8 = 1.0 = 0.6 (half cell) + 0.40
    interact_radius: float = 1.35    # proximity scan reach from chef center
    # Exact ServerFlammable / FireConfigData / FireExtinguishSpray / SprayingUtensil constants
    fire_flammability_time: float = 5.0
    fire_recovery_time: float = 5.0
    fire_cooldown_time: float = 1.0
    fire_encourage_suppress_time: float = 2.0
    fire_cooldown_suppress_time: float = 2.0
    extinguish_time: float = 0.5
    spray_distance: float = 4.0
    spray_angle_deg: float = 15.0


@dataclass
class LevelSpec:
    """Complete, level-agnostic static blueprint of a kitchen (real or procedural)."""
    scene: str
    time_limit: float
    order_lifetime: float
    time_between_orders: float
    plate_return_time: float
    max_orders: int
    timeout_penalty: int
    tip_boundaries: List[TipBoundary]
    recipes: List[RecipeDef]
    physics: PhysicsParams

    # Grid geometry
    grid_origin: Tuple[float, float]     # (x0, z0) of GridIndex (0, 0)
    cell_size: Tuple[float, float]       # (sx, sz), typically (1.2, 1.2)
    gx_min: int
    gx_max: int
    gz_min: int
    gz_max: int
    height: int                          # num rows (gz_max - gz_min + 1)
    width: int                           # num cols (gx_max - gx_min + 1)

    # Dense spatial arrays: shape (H, W)
    # walkable[r, c] = True if chefs can stand/walk on cell (r, c)
    # solid[r, c] = True if cell is a counter/station/wall blocking movement
    # counter_low[r, c] = True if cell is a counter/station that throws can pass over
    walkable: np.ndarray                 # bool (H, W)
    solid: np.ndarray                    # bool (H, W)
    counter_low: np.ndarray              # bool (H, W)
    travelator_vel: np.ndarray           # float32 (H, W, 2) -> (vx, vz)

    # Stations & ingredient metadata
    stations: List[StationDef]
    station_by_rc: Dict[Tuple[int, int], StationDef]
    # Ingredient properties inferred from level recipes + crates:
    # raw_name -> {"needs_chop": bool, "needs_cook": bool, "cook_step": str, "choppable": bool, "cookable": bool}
    ingredient_props: Dict[str, Dict[str, object]]

    # Initial dynamic entities (for deterministic simulator resets matching init_state.json)
    init_players: List[Tuple[float, float, float, float]]  # (x, z, fwd_x, fwd_z)
    init_cookers: List[Dict[str, object]]                  # [{rc, station_type, cook_time, name}]
    init_plates: List[Dict[str, object]]                   # [{rc, count, dirty}]
    init_objects: List[Dict[str, object]]                  # [{rc, name, kind}]

    # Precomputed shortest-path distance table:
    # walk_dist[r1, c1, r2, c2] = shortest grid steps between walkable cells (inf if unreachable)
    # next_step[r1, c1, r2, c2] = index in [(0,0),(-1,0),(1,0),(0,-1),(0,1)] or -1
    walk_dist: Optional[np.ndarray] = None
    next_step: Optional[np.ndarray] = None

    # General Physics Primitives (v3):
    # - portal_pairs: bidirectional topological shortcut edges [(rc_a, rc_b), ...]
    # - bridge_cells: dynamic walkable cells controlled by causal "switch" triggers (mode 0=closed, 1=open)
    # - walk_dist_modes / next_step_modes: O(1) precomputed BFS tables per topology_mode (0 and 1)
    portal_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)
    bridge_cells: List[Tuple[int, int]] = field(default_factory=list)
    init_fires: List[Tuple[int, int]] = field(default_factory=list)
    walk_dist_modes: Optional[List[np.ndarray]] = None
    next_step_modes: Optional[List[np.ndarray]] = None
    recipes_before_timer_starts: int = 0
    auto_spawners: List[Dict[str, object]] = field(default_factory=list)

    def grid_to_rc(self, gx: int, gz: int) -> Tuple[int, int]:
        # Row 0 = northmost (gz_max), row H-1 = southmost (gz_min) so grid looks natural
        r = self.gz_max - gz
        c = gx - self.gx_min
        return r, c

    def rc_to_grid(self, r: int, c: int) -> Tuple[int, int]:
        gx = c + self.gx_min
        gz = self.gz_max - r
        return gx, gz

    def rc_to_world(self, r: int, c: int) -> Tuple[float, float]:
        gx, gz = self.rc_to_grid(r, c)
        wx = self.grid_origin[0] + gx * self.cell_size[0]
        wz = self.grid_origin[1] + gz * self.cell_size[1]
        return wx, wz

    def world_to_rc(self, wx: float, wz: float) -> Tuple[int, int]:
        gx = int(round((wx - self.grid_origin[0]) / max(self.cell_size[0], 1e-6)))
        gz = int(round((wz - self.grid_origin[1]) / max(self.cell_size[1], 1e-6)))
        r, c = self.grid_to_rc(gx, gz)
        r = max(0, min(self.height - 1, r))
        c = max(0, min(self.width - 1, c))
        return r, c

    def world_to_rc_float(self, wx: float, wz: float) -> Tuple[float, float]:
        gxf = (wx - self.grid_origin[0]) / max(self.cell_size[0], 1e-6)
        gzf = (wz - self.grid_origin[1]) / max(self.cell_size[1], 1e-6)
        rf = self.gz_max - gzf
        cf = gxf - self.gx_min
        return rf, cf


# ---------------------------------------------------------------------------
# Unified Runtime State Snapshot (produced identically by RealEnv & FastSim)
# ---------------------------------------------------------------------------

@dataclass
class ItemTokenState:
    """A single dynamic item (ingredient, plate, pot/utensil, plate stack, extinguisher)."""
    item_id: int
    name: str                    # canonical name, e.g. "SushiRice", "Cucumber", "Plate", "Pot"
    kind: str                    # one of ITEM_KINDS
    x: float
    z: float
    row: int
    col: int
    is_held: bool = False
    held_by: int = -1            # player index or -1
    is_chopped: bool = False
    chop_progress: float = 0.0   # 0..1
    is_cooked: bool = False
    is_overcooked: bool = False
    is_burned: bool = False
    cook_progress: float = 0.0   # 0..2+ (1.0 = cooked, 2.0 = burned)
    cook_time: float = 12.0
    is_dirty: bool = False
    plate_count: int = 1         # >1 for plate stacks
    # For plates & pots: list of normalized content tuples:
    # (raw_name, is_chopped, is_cooked, is_burned)
    contents: List[Tuple[str, bool, bool, bool]] = field(default_factory=list)
    is_flying: bool = False
    cook_step: str = ""          # for utensils: canonical COOK_STEP_TYPES ("Pot","FryingPan","Oven","DeepFatFryer","Mixer","Steamer")
    immovable: bool = False      # True only for fixed non-carryable chambers
    on_fire: bool = False        # True when actively burning (locked until extinguished!)
    fire_level: float = 0.0      # 0..1 active fire intensity
    is_throwable: bool = True    # Exact Unity ThrowableItem presence / AllowThrowing()
    is_prep_container: bool = False     # PreparationContainer (Tortilla, Bun, rolled Dough)
    is_cookable_prep: bool = False      # CookablePreparationContainer (rolled Dough -> OvenTray)
    has_mixer: bool = False             # True for MixableContainer (utensil_mixer_01)
    has_oven_cooker: bool = False       # True for dual-handler utensil_mixer_01 (Mixer + OvenCakeTin)
    mix_progress: float = 0.0           # 0..2+ (1.0 = mixed, 2.0 = overmixed)
    mix_time: float = 12.0
    is_mixed: bool = False
    is_overmixed: bool = False
    cook_station_type: str = ""         # Required CookingStationType ("Hob","Oven","DeepFatFryer","Mixer")


@dataclass
class PlayerSnapshot:
    idx: int
    x: float
    z: float
    fwd_x: float
    fwd_z: float
    vx: float
    vz: float
    row: int
    col: int
    held_item_id: int = -1
    dash_cd: float = 0.0
    is_dashing: bool = False
    is_chopping: bool = False
    pickup_cd: float = 0.0


@dataclass
class OrderSnapshot:
    order_id: int
    recipe_name: str
    remaining: float
    lifetime: float
    is_combo_head: bool = False  # True for index 0 (oldest order that maintains combo!)


@dataclass
class StateSnapshot:
    """Single-Source-of-Truth state passed to ObsBuilder, Reward, and Skills."""
    scene: str
    time_elapsed: float
    time_limit: float
    time_remaining: float
    score: int
    base_score: int
    tips: int
    deductions: int
    multiplier: int
    combo: int
    deliveries: int
    players: List[PlayerSnapshot]
    items: List[ItemTokenState]
    orders: List[OrderSnapshot]
    pending_plate_returns: int = 0
    in_round: bool = True
    # Active fire intensity (0..1) on any burning grid cell (r, c) (both pots & spread counter fires!)
    fire_cells: Dict[Tuple[int, int], float] = field(default_factory=dict)
    # Dynamic topology state for causal switch-controlled bridges/platforms (0=closed, 1=open)
    topology_mode: int = 0

    def item_by_id(self, item_id: int) -> Optional[ItemTokenState]:
        for it in self.items:
            if it.item_id == item_id:
                return it
        return None
