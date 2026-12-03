"""Headless MuJoCo tabletop simulator and 6-tool agent interface."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import mujoco
import numpy as np

from projects.gemma4_mujoco.tasks import (
    BLOCK_HALF,
    COLORS,
    TABLE_X_BOUNDS,
    TABLE_Y_BOUNDS,
    TaskSpec,
)

GRIPPER_Z_MIN = 0.020
GRIPPER_Z_MAX = 0.340
FINGER_OPEN = 0.042
FINGER_CLOSED = 0.018


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_scene_state",
            "description": (
                "Read the current 3D state of the tabletop: gripper (x, y, z), whether the gripper "
                "is open or holding an object, every block's 3D center and size, target zones, and barriers."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_gripper",
            "description": (
                "Smoothly move the gripper tip to target 3D coordinates (x, y, z) in meters. "
                "Table surface is z=0.0, block centers on the table sit at z=0.025 (height 0.05m). "
                "Workspace bounds: x in [-0.32, 0.32], y in [-0.26, 0.26], z in [0.02, 0.34]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Target X coordinate in meters [-0.32, 0.32]."},
                    "y": {"type": "number", "description": "Target Y coordinate in meters [-0.26, 0.26]."},
                    "z": {"type": "number", "description": "Target Z height in meters [0.02, 0.34]."},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_gripper",
            "description": (
                "Close the parallel-jaw gripper to grasp a block centered directly between the fingers "
                "(within ~2.2 cm horizontally and ~2.5 cm vertically of the block center)."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_gripper",
            "description": (
                "Open the gripper fingers to release any held block and let MuJoCo physics settle."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_goal",
            "description": (
                "Check whether the current physics state satisfies the task goal and see remaining subgoals."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "End the episode and trigger final physics settling and evaluation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of the completed actions."}
                },
                "required": ["summary"],
            },
        },
    },
]


SYSTEM_PROMPT = (
    "You are a precise robotic manipulation agent controlling a 3-axis parallel-jaw gripper on a "
    "MuJoCo tabletop. Use the provided tools to inspect the scene, plan collision-free 3D motions, "
    "grasp and place blocks stably, verify the goal with check_goal, and call finish_task when done.\n"
    "Key physics rules:\n"
    "- Table top is at z=0.0. Each cube has side length 0.05m (half-size 0.025m), so a cube on the "
    "table has center z=0.025, a second cube stacked on it has center z=0.075, and a third at z=0.125.\n"
    "- Always lift to a safe transit height (z >= 0.16m, or at least 0.07m above any barrier top) "
    "before moving laterally across the table or over obstacles.\n"
    "- To grasp a block, open the gripper, move above it, descend to its center (x, y, z), call "
    "close_gripper, then lift straight up.\n"
    "- To place or stack a block, move above the target (x, y), descend gently to ~0.008m above the "
    "resting center z (e.g., z=0.033 on table, z=0.083 on 1 block, z=0.133 on 2 blocks), call "
    "open_gripper, then lift straight up."
)


def _rgba_str(rgba: tuple[float, float, float, float]) -> str:
    return f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}"


def build_mjcf_xml(task: TaskSpec) -> str:
    """Build a self-contained MuJoCo MJCF XML string for the given TaskSpec."""
    zone_geoms: list[str] = []
    for z in task.zones:
        rgba = COLORS.get(z.color, (0.5, 0.5, 0.5, 1.0))
        zone_rgba = (rgba[0], rgba[1], rgba[2], 0.45)
        zone_geoms.append(
            f'    <geom name="zone_{z.name}" type="box" pos="{z.center[0]:.4f} {z.center[1]:.4f} 0.0005" '
            f'size="{z.half_size[0]:.4f} {z.half_size[1]:.4f} 0.0005" contype="0" conaffinity="0" '
            f'rgba="{_rgba_str(zone_rgba)}"/>'
        )

    barrier_geoms: list[str] = []
    for b in task.barriers:
        barrier_geoms.append(
            f'    <geom name="barrier_{b.name}" type="box" pos="{b.pos[0]:.4f} {b.pos[1]:.4f} {b.pos[2]:.4f}" '
            f'size="{b.half_size[0]:.4f} {b.half_size[1]:.4f} {b.half_size[2]:.4f}" '
            f'friction="0.8 0.005 0.0001" rgba="0.35 0.35 0.38 1.0"/>'
        )

    block_bodies: list[str] = []
    for blk in task.blocks:
        rgba = COLORS.get(blk.color, (0.6, 0.6, 0.6, 1.0))
        hx, hy, hz = blk.half_size
        block_bodies.append(
            f'    <body name="{blk.name}" pos="{blk.pos[0]:.4f} {blk.pos[1]:.4f} {blk.pos[2]:.4f}">\n'
            f'      <freejoint name="joint_{blk.name}"/>\n'
            f'      <geom name="geom_{blk.name}" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
            f'mass="0.12" friction="1.2 0.01 0.001" solref="0.015 1" solimp="0.95 0.99 0.001" '
            f'rgba="{_rgba_str(rgba)}"/>\n'
            f'    </body>'
        )

    gx, gy, gz = task.gripper_start
    return f"""<mujoco model="{task.task_id}">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <light pos="0 0 1.2" dir="0 0 -1"/>
    <geom name="table" type="box" pos="0 0 -0.025" size="0.45 0.40 0.025"
          friction="1.0 0.005 0.0001" rgba="0.82 0.80 0.76 1.0"/>
{chr(10).join(zone_geoms)}
{chr(10).join(barrier_geoms)}

    <body name="gripper_base" pos="{gx:.4f} {gy:.4f} {gz:.4f}">
      <joint name="grip_x" type="slide" axis="1 0 0" range="-0.40 0.40" damping="20"/>
      <joint name="grip_y" type="slide" axis="0 1 0" range="-0.35 0.35" damping="20"/>
      <joint name="grip_z" type="slide" axis="0 0 1" range="-0.35 0.35" damping="20"/>
      <geom name="gripper_palm" type="box" pos="0 0 0.045" size="0.045 0.014 0.012"
            mass="0.5" rgba="0.22 0.24 0.28 1.0"/>
      <body name="left_finger" pos="0 0 0">
        <joint name="finger_left" type="slide" axis="-1 0 0" range="0.010 0.050" damping="5"/>
        <geom name="geom_finger_left" type="box" pos="0 0 0.008" size="0.006 0.010 0.025"
              mass="0.08" friction="1.4 0.01 0.001" rgba="0.15 0.16 0.20 1.0"/>
      </body>
      <body name="right_finger" pos="0 0 0">
        <joint name="finger_right" type="slide" axis="1 0 0" range="0.010 0.050" damping="5"/>
        <geom name="geom_finger_right" type="box" pos="0 0 0.008" size="0.006 0.010 0.025"
              mass="0.08" friction="1.4 0.01 0.001" rgba="0.15 0.16 0.20 1.0"/>
      </body>
    </body>

{chr(10).join(block_bodies)}
  </worldbody>

  <actuator>
    <position name="act_x" joint="grip_x" kp="600" kv="50" forcerange="-80 80"/>
    <position name="act_y" joint="grip_y" kp="600" kv="50" forcerange="-80 80"/>
    <position name="act_z" joint="grip_z" kp="600" kv="50" forcerange="-80 80"/>
    <position name="act_fl" joint="finger_left" kp="120" kv="12" forcerange="-20 20"/>
    <position name="act_fr" joint="finger_right" kp="120" kv="12" forcerange="-20 20"/>
  </actuator>
</mujoco>
"""


@dataclass
class GradeResult:
    success: bool
    shaped_reward: float
    subgoals_completed: int
    total_subgoals: int
    violations: list[str]
    collisions: int
    invalid_calls: int
    steps: int


class TabletopSim:
    """Headless MuJoCo tabletop environment with tool-call execution and physics grading."""

    def __init__(self, task: TaskSpec) -> None:
        self.task = task
        self.xml = build_mjcf_xml(task)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        self._start = np.array(task.gripper_start, dtype=np.float64)
        self._target_pos = self._start.copy()
        self._finger_target = FINGER_OPEN
        self._is_open = True
        self._held_block: str | None = None
        self._held_offset: np.ndarray | None = None

        self.collisions = 0
        self.invalid_calls = 0
        self.steps = 0
        self.finished = False
        self.finish_summary = ""

        self._block_names = [b.name for b in task.blocks]
        self._barrier_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"barrier_{b.name}")
            for b in task.barriers
        }
        self._gripper_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("gripper_palm", "geom_finger_left", "geom_finger_right")
        }

        self._apply_ctrl()
        self._settle(120)

    def _apply_ctrl(self) -> None:
        rel = self._target_pos - self._start
        self.data.ctrl[0] = rel[0]
        self.data.ctrl[1] = rel[1]
        self.data.ctrl[2] = rel[2]
        self.data.ctrl[3] = self._finger_target
        self.data.ctrl[4] = self._finger_target

    def _gripper_world_pos(self) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_base")
        return self.data.xpos[bid].copy()

    def _block_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.data.xpos[bid].copy()

    def _block_qpos_addr(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{name}")
        return int(self.model.jnt_qposadr[jid])

    def _block_qvel_addr(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{name}")
        return int(self.model.jnt_dofadr[jid])

    def _sync_held_block(self) -> None:
        if self._held_block is None or self._held_offset is None:
            return
        gpos = self._gripper_world_pos()
        qadr = self._block_qpos_addr(self._held_block)
        vadr = self._block_qvel_addr(self._held_block)
        self.data.qpos[qadr : qadr + 3] = gpos + self._held_offset
        self.data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qvel[vadr : vadr + 6] = 0.0

    def _check_barrier_collision(self) -> str | None:
        held_geom = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{self._held_block}")
            if self._held_block
            else -1
        )
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            in_barrier = (g1 in self._barrier_geom_ids) or (g2 in self._barrier_geom_ids)
            if not in_barrier:
                continue
            other = g2 if g1 in self._barrier_geom_ids else g1
            if other in self._gripper_geom_ids or other == held_geom:
                b_gid = g1 if g1 in self._barrier_geom_ids else g2
                return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, b_gid) or "barrier"
        return None

    def _settle(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self._apply_ctrl()
            self._sync_held_block()
            mujoco.mj_step(self.model, self.data)
            self._sync_held_block()

    def get_scene_state(self) -> dict[str, Any]:
        gpos = self._gripper_world_pos()
        blocks_info = []
        for b in self.task.blocks:
            pos = self._block_pos(b.name)
            blocks_info.append(
                {
                    "name": b.name,
                    "color": b.color,
                    "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
                    "half_size": list(b.half_size),
                    "held": self._held_block == b.name,
                }
            )
        zones_info = [
            {
                "name": z.name,
                "color": z.color,
                "center": [round(z.center[0], 4), round(z.center[1], 4)],
                "half_size": list(z.half_size),
            }
            for z in self.task.zones
        ]
        barriers_info = [
            {
                "name": br.name,
                "pos": [round(br.pos[0], 4), round(br.pos[1], 4), round(br.pos[2], 4)],
                "half_size": list(br.half_size),
                "top_z": round(br.pos[2] + br.half_size[2], 4),
            }
            for br in self.task.barriers
        ]
        return {
            "gripper": {
                "pos": [round(float(gpos[0]), 4), round(float(gpos[1]), 4), round(float(gpos[2]), 4)],
                "is_open": self._is_open,
                "held_object": self._held_block,
            },
            "blocks": blocks_info,
            "zones": zones_info,
            "barriers": barriers_info,
        }

    def move_gripper(self, x: float, y: float, z: float) -> dict[str, Any]:
        if not (
            TABLE_X_BOUNDS[0] <= x <= TABLE_X_BOUNDS[1]
            and TABLE_Y_BOUNDS[0] <= y <= TABLE_Y_BOUNDS[1]
            and GRIPPER_Z_MIN <= z <= GRIPPER_Z_MAX
        ):
            self.invalid_calls += 1
            return {
                "ok": False,
                "error": (
                    f"Target ({x:.3f}, {y:.3f}, {z:.3f}) out of workspace bounds "
                    f"x in {TABLE_X_BOUNDS}, y in {TABLE_Y_BOUNDS}, z in ({GRIPPER_Z_MIN}, {GRIPPER_Z_MAX})."
                ),
            }

        start = self._target_pos.copy()
        goal = np.array([x, y, z], dtype=np.float64)
        dist = float(np.linalg.norm(goal - start))
        n_waypoints = max(15, int(math.ceil(dist / 0.008)))

        hit_barrier: str | None = None
        for i in range(1, n_waypoints + 1):
            alpha = i / n_waypoints
            self._target_pos = (1.0 - alpha) * start + alpha * goal
            self._settle(8)
            if hit_barrier is None:
                hit_barrier = self._check_barrier_collision()
                if hit_barrier is not None:
                    self.collisions += 1
                    # Drop held object if we slam it into a barrier
                    if self._held_block is not None:
                        self._held_block = None
                        self._held_offset = None
                        self._is_open = True
                        self._finger_target = FINGER_OPEN
                    break

        self._settle(40)
        gpos = self._gripper_world_pos()
        res: dict[str, Any] = {
            "ok": hit_barrier is None,
            "gripper_pos": [round(float(gpos[0]), 4), round(float(gpos[1]), 4), round(float(gpos[2]), 4)],
            "held_object": self._held_block,
        }
        if hit_barrier is not None:
            res["collision"] = f"Collided with {hit_barrier}; lift higher before crossing."
        return res

    def close_gripper(self) -> dict[str, Any]:
        self._is_open = False
        self._finger_target = FINGER_CLOSED
        self._settle(60)

        if self._held_block is not None:
            return {"ok": True, "grasped": self._held_block}

        gpos = self._gripper_world_pos()
        best_blk: str | None = None
        best_dist = 999.0
        for name in self._block_names:
            bpos = self._block_pos(name)
            xy_err = float(np.linalg.norm(gpos[:2] - bpos[:2]))
            z_err = abs(float(gpos[2] - bpos[2]))
            if xy_err <= 0.024 and z_err <= 0.026:
                d = xy_err + z_err
                if d < best_dist:
                    best_dist = d
                    best_blk = name

        if best_blk is not None:
            self._held_block = best_blk
            self._held_offset = self._block_pos(best_blk) - gpos
            self._sync_held_block()
            return {"ok": True, "grasped": best_blk}

        return {"ok": True, "grasped": None, "note": "No block centered between gripper fingers."}

    def open_gripper(self) -> dict[str, Any]:
        released = self._held_block
        self._held_block = None
        self._held_offset = None
        self._is_open = True
        self._finger_target = FINGER_OPEN
        self._settle(160)
        return {"ok": True, "released": released}

    def evaluate_goal(self, settle_first: bool = False) -> GradeResult:
        if settle_first:
            self._settle(200)

        zones_by_name = {z.name: z for z in self.task.zones}
        subgoals_done = 0
        total_subgoals = 0
        violations: list[str] = []

        for blk_name, zone_name in self.task.goal.in_zone:
            total_subgoals += 1
            pos = self._block_pos(blk_name)
            z = zones_by_name[zone_name]
            in_xy = (
                abs(float(pos[0]) - z.center[0]) <= (z.half_size[0] - 0.01)
                and abs(float(pos[1]) - z.center[1]) <= (z.half_size[1] - 0.01)
            )
            on_table = 0.012 <= float(pos[2]) <= 0.045
            not_held = self._held_block != blk_name
            if in_xy and on_table and not_held:
                subgoals_done += 1
            else:
                violations.append(
                    f"{blk_name} not resting inside {zone_name} "
                    f"(pos={[round(float(v), 3) for v in pos]}, held={not not_held})"
                )

        for blk_name, zone_name in self.task.goal.not_in_zone:
            total_subgoals += 1
            pos = self._block_pos(blk_name)
            z = zones_by_name[zone_name]
            outside_xy = (
                abs(float(pos[0]) - z.center[0]) > (z.half_size[0] + 0.015)
                or abs(float(pos[1]) - z.center[1]) > (z.half_size[1] + 0.015)
            )
            on_table = 0.012 <= float(pos[2]) <= 0.095
            not_held = self._held_block != blk_name
            if outside_xy and on_table and not_held:
                subgoals_done += 1
            else:
                violations.append(f"{blk_name} is still obstructing {zone_name}")

        for top_name, bot_name in self.task.goal.on_top_of:
            total_subgoals += 1
            tpos = self._block_pos(top_name)
            bpos = self._block_pos(bot_name)
            xy_align = float(np.linalg.norm(tpos[:2] - bpos[:2])) <= 0.022
            dz = float(tpos[2] - bpos[2])
            z_ok = abs(dz - (2.0 * BLOCK_HALF)) <= 0.012
            not_held = self._held_block not in (top_name, bot_name)
            if xy_align and z_ok and not_held:
                subgoals_done += 1
            else:
                violations.append(
                    f"{top_name} not stably stacked on {bot_name} "
                    f"(xy_err={float(np.linalg.norm(tpos[:2] - bpos[:2])):.3f}, dz={dz:.3f})"
                )

        success = (subgoals_done == total_subgoals) and (total_subgoals > 0) and (self.collisions == 0)
        progress_term = 0.5 * (subgoals_done / max(1, total_subgoals))
        success_term = 0.5 if success else 0.0
        penalty = 0.05 * self.collisions + 0.05 * self.invalid_calls + 0.005 * max(0, self.steps - 14)
        shaped = max(0.0, min(1.0, round(progress_term + success_term - penalty, 4)))

        return GradeResult(
            success=success,
            shaped_reward=shaped,
            subgoals_completed=subgoals_done,
            total_subgoals=total_subgoals,
            violations=violations,
            collisions=self.collisions,
            invalid_calls=self.invalid_calls,
            steps=self.steps,
        )

    def execute_tool(self, name: str, arguments: dict[str, Any] | str) -> str:
        """Execute a single tool call and return a JSON string observation."""
        self.steps += 1
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                self.invalid_calls += 1
                return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc}"})

        if not isinstance(arguments, dict):
            self.invalid_calls += 1
            return json.dumps({"ok": False, "error": "Tool arguments must be a JSON object."})

        if name == "get_scene_state":
            return json.dumps(self.get_scene_state())
        if name == "move_gripper":
            try:
                x = float(arguments["x"])
                y = float(arguments["y"])
                z = float(arguments["z"])
            except (KeyError, TypeError, ValueError) as exc:
                self.invalid_calls += 1
                return json.dumps({"ok": False, "error": f"move_gripper needs numeric x, y, z: {exc}"})
            return json.dumps(self.move_gripper(x, y, z))
        if name == "close_gripper":
            return json.dumps(self.close_gripper())
        if name == "open_gripper":
            return json.dumps(self.open_gripper())
        if name == "check_goal":
            g = self.evaluate_goal(settle_first=False)
            return json.dumps(
                {
                    "satisfied": g.success,
                    "subgoals_completed": g.subgoals_completed,
                    "total_subgoals": g.total_subgoals,
                    "violations": g.violations,
                    "collisions": g.collisions,
                }
            )
        if name == "finish_task":
            self.finished = True
            self.finish_summary = str(arguments.get("summary", ""))
            g = self.evaluate_goal(settle_first=True)
            return json.dumps(
                {
                    "finished": True,
                    "success": g.success,
                    "shaped_reward": g.shaped_reward,
                    "violations": g.violations,
                }
            )

        self.invalid_calls += 1
        return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
