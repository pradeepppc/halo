"""Procedural, deterministic tabletop manipulation tasks for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any


TABLE_X_BOUNDS = (-0.32, 0.32)
TABLE_Y_BOUNDS = (-0.26, 0.26)
TABLE_Z_SURFACE = 0.0
BLOCK_HALF = 0.025  # 5 cm cubes (full height = 0.05 m)
ZONE_HALF = 0.065   # 13 cm x 13 cm target pads
DEFAULT_CLEAR_Z = 0.16

TASK_FAMILIES = (
    "pick_and_place",
    "stack_blocks",
    "clear_and_place",
    "sort_by_color",
    "constrained_retrieval",
)

COLORS: dict[str, tuple[float, float, float, float]] = {
    "red": (0.85, 0.20, 0.20, 1.0),
    "blue": (0.20, 0.42, 0.85, 1.0),
    "green": (0.20, 0.72, 0.32, 1.0),
    "yellow": (0.90, 0.78, 0.18, 1.0),
    "purple": (0.62, 0.28, 0.82, 1.0),
    "orange": (0.92, 0.48, 0.15, 1.0),
}


@dataclass(frozen=True)
class BlockSpec:
    name: str
    color: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float] = (BLOCK_HALF, BLOCK_HALF, BLOCK_HALF)


@dataclass(frozen=True)
class ZoneSpec:
    name: str
    color: str
    center: tuple[float, float]
    half_size: tuple[float, float] = (ZONE_HALF, ZONE_HALF)


@dataclass(frozen=True)
class BarrierSpec:
    name: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float]


@dataclass(frozen=True)
class GoalSpec:
    """Declarative goal predicates evaluated against final settled physics state."""

    # list of (block_name, zone_name)
    in_zone: tuple[tuple[str, str], ...] = ()
    # list of (top_block, bottom_block)
    on_top_of: tuple[tuple[str, str], ...] = ()
    # blocks that must NOT be inside a given zone: (block_name, zone_name)
    not_in_zone: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    family: str
    seed: int
    instruction: str
    blocks: tuple[BlockSpec, ...]
    zones: tuple[ZoneSpec, ...]
    barriers: tuple[BarrierSpec, ...]
    goal: GoalSpec
    gripper_start: tuple[float, float, float] = (0.0, 0.0, 0.22)
    max_turns: int = 24
    metadata: dict[str, Any] = field(default_factory=dict)


def _sample_free_xy(
    rng: random.Random,
    occupied: list[tuple[float, float, float]],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    min_clearance: float,
) -> tuple[float, float]:
    """Sample an (x, y) point at least `min_clearance + r` away from all occupied circles."""
    for _ in range(400):
        x = round(rng.uniform(*x_range), 3)
        y = round(rng.uniform(*y_range), 3)
        if all(((x - ox) ** 2 + (y - oy) ** 2) ** 0.5 >= (min_clearance + r) for ox, oy, r in occupied):
            return (x, y)
    raise RuntimeError(f"Failed to sample collision-free position in {x_range} x {y_range}")


def _build_pick_and_place(seed: int, rng: random.Random) -> TaskSpec:
    colors = rng.sample(list(COLORS.keys()), 3)
    target_color, dist_color, zone_color = colors[0], colors[1], colors[2]

    # Divider wall along x=0 forcing a high lift over the barrier
    barrier_height = round(rng.uniform(0.09, 0.13), 3)
    barrier = BarrierSpec(
        name="center_barrier",
        pos=(0.0, 0.0, barrier_height / 2.0),
        half_size=(0.015, 0.20, barrier_height / 2.0),
    )

    left_to_right = rng.choice([True, False])
    src_x = (-0.25, -0.10) if left_to_right else (0.10, 0.25)
    dst_x = (0.12, 0.23) if left_to_right else (-0.23, -0.12)

    occupied: list[tuple[float, float, float]] = []
    tx, ty = _sample_free_xy(rng, occupied, src_x, (-0.18, 0.18), 0.05)
    occupied.append((tx, ty, 0.045))
    dx, dy = _sample_free_xy(rng, occupied, src_x, (-0.18, 0.18), 0.06)
    occupied.append((dx, dy, 0.045))
    zx, zy = _sample_free_xy(rng, occupied, dst_x, (-0.15, 0.15), 0.07)

    target_name = f"{target_color}_block"
    dist_name = f"{dist_color}_block"
    zone_name = f"{zone_color}_zone"

    blocks = (
        BlockSpec(target_name, target_color, (tx, ty, BLOCK_HALF)),
        BlockSpec(dist_name, dist_color, (dx, dy, BLOCK_HALF)),
    )
    zones = (ZoneSpec(zone_name, zone_color, (zx, zy)),)
    goal = GoalSpec(in_zone=((target_name, zone_name),))
    instruction = (
        f"Pick up the {target_name} and place it inside the {zone_name} on the other side of the "
        f"center_barrier without colliding with the barrier or knocking over the {dist_name}."
    )
    return TaskSpec(
        task_id=f"pick_and_place_{seed}",
        family="pick_and_place",
        seed=seed,
        instruction=instruction,
        blocks=blocks,
        zones=zones,
        barriers=(barrier,),
        goal=goal,
        max_turns=16,
        metadata={"barrier_top_z": barrier_height},
    )


def _build_stack_blocks(seed: int, rng: random.Random) -> TaskSpec:
    num_blocks = rng.choice([2, 3])
    chosen_colors = rng.sample(list(COLORS.keys()), num_blocks + 1)
    stack_colors = chosen_colors[:num_blocks]
    dist_color = chosen_colors[-1]

    occupied: list[tuple[float, float, float]] = []
    blocks_list: list[BlockSpec] = []
    for c in stack_colors + [dist_color]:
        bx, by = _sample_free_xy(rng, occupied, (-0.24, 0.24), (-0.18, 0.18), 0.06)
        occupied.append((bx, by, 0.05))
        blocks_list.append(BlockSpec(f"{c}_block", c, (bx, by, BLOCK_HALF)))

    # Bottom-to-top order
    order = [f"{c}_block" for c in stack_colors]
    on_top_pairs = tuple((order[i + 1], order[i]) for i in range(len(order) - 1))
    if num_blocks == 2:
        instruction = (
            f"Stack {order[1]} stably on top of {order[0]}. "
            f"Leave {dist_color}_block untouched on the table."
        )
    else:
        instruction = (
            f"Build a 3-block tower from bottom to top: {order[0]} on the table, "
            f"{order[1]} on top of {order[0]}, and {order[2]} on top of {order[1]}."
        )

    return TaskSpec(
        task_id=f"stack_blocks_{seed}",
        family="stack_blocks",
        seed=seed,
        instruction=instruction,
        blocks=tuple(blocks_list),
        zones=(),
        barriers=(),
        goal=GoalSpec(on_top_of=on_top_pairs),
        max_turns=24 if num_blocks == 3 else 16,
        metadata={"stack_order_bottom_to_top": order},
    )


def _build_clear_and_place(seed: int, rng: random.Random) -> TaskSpec:
    target_color, blocker_color, zone_color = rng.sample(list(COLORS.keys()), 3)

    occupied: list[tuple[float, float, float]] = []
    zx, zy = _sample_free_xy(rng, occupied, (-0.20, 0.20), (-0.14, 0.14), 0.08)
    occupied.append((zx, zy, 0.09))

    # Blocker sits right inside the target zone
    bx = round(zx + rng.uniform(-0.015, 0.015), 3)
    by = round(zy + rng.uniform(-0.015, 0.015), 3)

    tx, ty = _sample_free_xy(rng, occupied, (-0.24, 0.24), (-0.18, 0.18), 0.06)
    occupied.append((tx, ty, 0.05))

    target_name = f"{target_color}_block"
    blocker_name = f"{blocker_color}_block"
    zone_name = f"{zone_color}_zone"

    blocks = (
        BlockSpec(target_name, target_color, (tx, ty, BLOCK_HALF)),
        BlockSpec(blocker_name, blocker_color, (bx, by, BLOCK_HALF)),
    )
    zones = (ZoneSpec(zone_name, zone_color, (zx, zy)),)
    goal = GoalSpec(
        in_zone=((target_name, zone_name),),
        not_in_zone=((blocker_name, zone_name),),
    )
    instruction = (
        f"The {zone_name} is currently blocked by the {blocker_name}. First move the {blocker_name} "
        f"completely outside the {zone_name}, then place the {target_name} inside the {zone_name}."
    )
    return TaskSpec(
        task_id=f"clear_and_place_{seed}",
        family="clear_and_place",
        seed=seed,
        instruction=instruction,
        blocks=blocks,
        zones=zones,
        barriers=(),
        goal=goal,
        max_turns=22,
    )


def _build_sort_by_color(seed: int, rng: random.Random) -> TaskSpec:
    c1, c2 = rng.sample(list(COLORS.keys()), 2)
    occupied: list[tuple[float, float, float]] = []

    z1x, z1y = _sample_free_xy(rng, occupied, (-0.22, -0.08), (0.08, 0.16), 0.08)
    occupied.append((z1x, z1y, 0.095))
    z2x, z2y = _sample_free_xy(rng, occupied, (0.08, 0.22), (0.08, 0.16), 0.08)
    occupied.append((z2x, z2y, 0.095))

    b1x, b1y = _sample_free_xy(rng, occupied, (-0.24, 0.24), (-0.18, -0.04), 0.06)
    occupied.append((b1x, b1y, 0.05))
    b2x, b2y = _sample_free_xy(rng, occupied, (-0.24, 0.24), (-0.18, -0.04), 0.06)
    occupied.append((b2x, b2y, 0.05))

    b1, b2 = f"{c1}_block", f"{c2}_block"
    z1, z2 = f"{c1}_zone", f"{c2}_zone"

    blocks = (
        BlockSpec(b1, c1, (b1x, b1y, BLOCK_HALF)),
        BlockSpec(b2, c2, (b2x, b2y, BLOCK_HALF)),
    )
    zones = (
        ZoneSpec(z1, c1, (z1x, z1y)),
        ZoneSpec(z2, c2, (z2x, z2y)),
    )
    goal = GoalSpec(in_zone=((b1, z1), (b2, z2)))
    instruction = (
        f"Sort each block into its matching colored zone: place {b1} inside {z1} "
        f"and {b2} inside {z2}."
    )
    return TaskSpec(
        task_id=f"sort_by_color_{seed}",
        family="sort_by_color",
        seed=seed,
        instruction=instruction,
        blocks=blocks,
        zones=zones,
        barriers=(),
        goal=goal,
        max_turns=22,
    )


def _build_constrained_retrieval(seed: int, rng: random.Random) -> TaskSpec:
    target_color, cover_color, zone_color = rng.sample(list(COLORS.keys()), 3)
    occupied: list[tuple[float, float, float]] = []

    # Target block is initially buried underneath cover_block!
    sx, sy = _sample_free_xy(rng, occupied, (-0.22, -0.06), (-0.15, 0.15), 0.06)
    occupied.append((sx, sy, 0.07))

    zx, zy = _sample_free_xy(rng, occupied, (0.08, 0.22), (-0.14, 0.14), 0.08)
    occupied.append((zx, zy, 0.09))

    target_name = f"{target_color}_block"
    cover_name = f"{cover_color}_block"
    zone_name = f"{zone_color}_zone"

    blocks = (
        BlockSpec(target_name, target_color, (sx, sy, BLOCK_HALF)),
        BlockSpec(cover_name, cover_color, (sx, sy, BLOCK_HALF * 3.0)),
    )
    zones = (ZoneSpec(zone_name, zone_color, (zx, zy)),)
    goal = GoalSpec(
        in_zone=((target_name, zone_name),),
        not_in_zone=((cover_name, zone_name),),
    )
    instruction = (
        f"Retrieve the {target_name}, which is currently underneath the {cover_name}. "
        f"First unstack the {cover_name} onto a free spot on the table outside {zone_name}, "
        f"then pick up the {target_name} and place it inside the {zone_name}."
    )
    return TaskSpec(
        task_id=f"constrained_retrieval_{seed}",
        family="constrained_retrieval",
        seed=seed,
        instruction=instruction,
        blocks=blocks,
        zones=zones,
        barriers=(),
        goal=goal,
        max_turns=24,
    )


_BUILDERS = {
    "pick_and_place": _build_pick_and_place,
    "stack_blocks": _build_stack_blocks,
    "clear_and_place": _build_clear_and_place,
    "sort_by_color": _build_sort_by_color,
    "constrained_retrieval": _build_constrained_retrieval,
}


def generate_task(family: str, seed: int) -> TaskSpec:
    """Deterministically build a TaskSpec from (family, seed)."""
    if family not in _BUILDERS:
        raise ValueError(f"Unknown task family {family!r}; expected one of {TASK_FAMILIES}")
    rng = random.Random(f"{family}:{seed}")
    return _BUILDERS[family](seed, rng)


def generate_split(
    start_seed: int,
    count_per_family: int,
    families: tuple[str, ...] = TASK_FAMILIES,
) -> list[TaskSpec]:
    """Generate a balanced list of tasks across all requested families."""
    tasks: list[TaskSpec] = []
    for offset in range(count_per_family):
        seed = start_seed + offset
        for fam in families:
            tasks.append(generate_task(fam, seed))
    return tasks
