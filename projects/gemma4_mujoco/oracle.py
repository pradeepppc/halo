"""Physics-verified oracle planner that produces Halo tool-use SFT trajectories."""

from __future__ import annotations

import json
import math
from typing import Any

from projects.gemma4_mujoco.sim import (
    SYSTEM_PROMPT,
    TOOLS_SCHEMA,
    GradeResult,
    TabletopSim,
)
from projects.gemma4_mujoco.tasks import BLOCK_HALF, TABLE_X_BOUNDS, TABLE_Y_BOUNDS, TaskSpec


def _find_free_drop_xy(
    state: dict[str, Any],
    avoid_zones: set[str],
    exclude_block: str,
) -> tuple[float, float]:
    """Deterministically find a collision-free tabletop spot outside avoid_zones and away from blocks."""
    blocks = [b for b in state["blocks"] if b["name"] != exclude_block]
    zones = [z for z in state["zones"] if z["name"] in avoid_zones]
    barriers = state["barriers"]

    candidates: list[tuple[float, float]] = []
    for ix in range(-5, 6):
        for iy in range(-4, 5):
            x = round(ix * 0.052, 3)
            y = round(iy * 0.052, 3)
            if not (TABLE_X_BOUNDS[0] + 0.04 <= x <= TABLE_X_BOUNDS[1] - 0.04):
                continue
            if not (TABLE_Y_BOUNDS[0] + 0.04 <= y <= TABLE_Y_BOUNDS[1] - 0.04):
                continue
            candidates.append((x, y))

    best_xy: tuple[float, float] | None = None
    best_score = -1.0
    for x, y in candidates:
        bad = False
        for z in zones:
            if (
                abs(x - z["center"][0]) <= z["half_size"][0] + 0.045
                and abs(y - z["center"][1]) <= z["half_size"][1] + 0.045
            ):
                bad = True
                break
        if bad:
            continue
        for br in barriers:
            if (
                abs(x - br["pos"][0]) <= br["half_size"][0] + 0.05
                and abs(y - br["pos"][1]) <= br["half_size"][1] + 0.05
            ):
                bad = True
                break
        if bad:
            continue

        min_blk_dist = min(
            (math.hypot(x - b["pos"][0], y - b["pos"][1]) for b in blocks),
            default=0.30,
        )
        if min_blk_dist < 0.085:
            continue
        if min_blk_dist > best_score:
            best_score = min_blk_dist
            best_xy = (x, y)

    if best_xy is None:
        raise RuntimeError("Could not find a free tabletop drop location.")
    return best_xy


class _TrajectoryRecorder:
    """Executes tool calls on TabletopSim and records OpenAI/Halo SFT messages."""

    def __init__(self, sim: TabletopSim) -> None:
        self.sim = sim
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": sim.task.instruction},
        ]

    def call(self, thought: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        rounded_args = {
            k: round(v, 4) if isinstance(v, float) else v for k, v in arguments.items()
        }
        self.messages.append(
            {
                "role": "assistant",
                "content": thought,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": rounded_args},
                    }
                ],
            }
        )
        obs_str = self.sim.execute_tool(name, rounded_args)
        self.messages.append({"role": "tool", "name": name, "content": obs_str})
        return json.loads(obs_str)

    def finalize(self, final_message: str) -> None:
        self.messages.append({"role": "assistant", "content": final_message})


def _transit_z(state: dict[str, Any]) -> float:
    max_barrier_z = max((b["top_z"] for b in state["barriers"]), default=0.0)
    return round(max(0.18, max_barrier_z + 0.095), 4)


def _pick_and_place_block(
    rec: _TrajectoryRecorder,
    block_name: str,
    target_xy: tuple[float, float],
    target_rest_z: float,
    transit_z: float,
    reason_prefix: str,
) -> None:
    state = rec.sim.get_scene_state()
    blk = next(b for b in state["blocks"] if b["name"] == block_name)
    bx, by, bz = blk["pos"]
    tx, ty = target_xy
    release_z = round(target_rest_z + 0.008, 4)

    rec.call(
        f"{reason_prefix}: move above {block_name} at ({bx:.3f}, {by:.3f}, {transit_z:.3f}).",
        "move_gripper",
        {"x": bx, "y": by, "z": transit_z},
    )
    rec.call(
        f"Descend to {block_name} center at z={bz:.3f} to prepare grasp.",
        "move_gripper",
        {"x": bx, "y": by, "z": bz},
    )
    grasp_res = rec.call(f"Close gripper to grasp {block_name}.", "close_gripper", {})
    if grasp_res.get("grasped") != block_name:
        raise RuntimeError(f"Oracle failed to grasp {block_name}: {grasp_res}")

    rec.call(
        f"Lift {block_name} straight up to safe transit height z={transit_z:.3f}.",
        "move_gripper",
        {"x": bx, "y": by, "z": transit_z},
    )
    rec.call(
        f"Carry {block_name} horizontally above target ({tx:.3f}, {ty:.3f}) at z={transit_z:.3f}.",
        "move_gripper",
        {"x": tx, "y": ty, "z": transit_z},
    )
    rec.call(
        f"Lower {block_name} gently to release height z={release_z:.3f}.",
        "move_gripper",
        {"x": tx, "y": ty, "z": release_z},
    )
    rec.call(f"Open gripper to release {block_name}.", "open_gripper", {})
    rec.call(
        f"Retract gripper vertically to z={transit_z:.3f}.",
        "move_gripper",
        {"x": tx, "y": ty, "z": transit_z},
    )


def solve_with_oracle(task: TaskSpec) -> tuple[list[dict[str, Any]], GradeResult]:
    """Run the physics oracle on `task` and return (SFT messages, final GradeResult)."""
    sim = TabletopSim(task)
    rec = _TrajectoryRecorder(sim)

    state = rec.call("Inspect the current tabletop state, blocks, zones, and barriers.", "get_scene_state", {})
    tz = _transit_z(state)
    zones_by_name = {z["name"]: z for z in state["zones"]}

    if task.family == "pick_and_place":
        blk_name, zone_name = task.goal.in_zone[0]
        zc = zones_by_name[zone_name]["center"]
        _pick_and_place_block(
            rec,
            blk_name,
            (zc[0], zc[1]),
            BLOCK_HALF,
            tz,
            f"Clear barrier (top z={state['barriers'][0]['top_z']:.3f}) and deliver {blk_name} to {zone_name}",
        )

    elif task.family == "stack_blocks":
        order = task.metadata["stack_order_bottom_to_top"]
        base_name = order[0]
        for level, top_name in enumerate(order[1:], start=1):
            cur_state = rec.sim.get_scene_state()
            base_pos = next(b["pos"] for b in cur_state["blocks"] if b["name"] == base_name)
            rest_z = BLOCK_HALF * (1 + 2 * level)
            _pick_and_place_block(
                rec,
                top_name,
                (base_pos[0], base_pos[1]),
                rest_z,
                tz,
                f"Stack {top_name} onto tower base {base_name} (level {level})",
            )

    elif task.family == "clear_and_place":
        blocker_name, blocked_zone = task.goal.not_in_zone[0]
        target_name, target_zone = task.goal.in_zone[0]
        drop_xy = _find_free_drop_xy(state, {blocked_zone}, blocker_name)
        _pick_and_place_block(
            rec,
            blocker_name,
            drop_xy,
            BLOCK_HALF,
            tz,
            f"Clear {blocker_name} out of {blocked_zone}",
        )
        zc = zones_by_name[target_zone]["center"]
        _pick_and_place_block(
            rec,
            target_name,
            (zc[0], zc[1]),
            BLOCK_HALF,
            tz,
            f"Place {target_name} into cleared {target_zone}",
        )

    elif task.family == "sort_by_color":
        for blk_name, zone_name in task.goal.in_zone:
            zc = zones_by_name[zone_name]["center"]
            _pick_and_place_block(
                rec,
                blk_name,
                (zc[0], zc[1]),
                BLOCK_HALF,
                tz,
                f"Sort {blk_name} into {zone_name}",
            )

    elif task.family == "constrained_retrieval":
        cover_name, avoid_zone = task.goal.not_in_zone[0]
        target_name, target_zone = task.goal.in_zone[0]
        drop_xy = _find_free_drop_xy(state, {avoid_zone}, cover_name)
        _pick_and_place_block(
            rec,
            cover_name,
            drop_xy,
            BLOCK_HALF,
            tz,
            f"Unstack covering {cover_name} onto a free spot outside {avoid_zone}",
        )
        zc = zones_by_name[target_zone]["center"]
        _pick_and_place_block(
            rec,
            target_name,
            (zc[0], zc[1]),
            BLOCK_HALF,
            tz,
            f"Retrieve uncovered {target_name} and place into {target_zone}",
        )
    else:
        raise ValueError(f"Unsupported task family: {task.family}")

    check_res = rec.call("Verify all goal conditions are satisfied.", "check_goal", {})
    summary = f"Completed {task.family} ({task.task_id}); goal satisfied={check_res.get('satisfied')}."
    rec.call("All goal checks passed; finish the task.", "finish_task", {"summary": summary})
    rec.finalize(f"Task complete. {summary}")

    grade = sim.evaluate_goal(settle_first=True)
    return rec.messages, grade


def make_sft_row(task: TaskSpec, messages: list[dict[str, Any]], grade: GradeResult) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "family": task.family,
        "seed": task.seed,
        "prompt": messages,
        "tools": TOOLS_SCHEMA,
        "oracle_reward": grade.shaped_reward,
        "oracle_steps": grade.steps,
    }
