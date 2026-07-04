from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


def load_position_file(path: str | Path) -> np.ndarray:
    position_path = Path(path).expanduser()
    if not position_path.exists():
        raise FileNotFoundError(f"position file not found: {position_path}")
    rows: list[list[float]] = []
    with position_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(
                    f"position file line {line_number} must contain at least 3 numbers: {line}"
                )
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    if not rows:
        raise ValueError(f"position file is empty: {position_path}")
    return np.asarray(rows, dtype=np.float32)


def resolve_goal_node(node_index: int, num_nodes: int) -> int:
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive.")
    if node_index < 0:
        return num_nodes - 1
    if node_index >= num_nodes:
        raise ValueError(f"goal_node out of range: {node_index} >= {num_nodes}")
    return int(node_index)


def resolve_init_node(node_index: int, num_nodes: int) -> int:
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive.")
    if node_index < 0:
        return 0
    if node_index >= num_nodes:
        raise ValueError(f"init_node out of range: {node_index} >= {num_nodes}")
    return int(node_index)


def world_delta_to_robot_xy(delta_world_xyz: np.ndarray, yaw_rad: float) -> np.ndarray:
    dx = float(delta_world_xyz[0])
    dy = float(delta_world_xyz[1])
    cos_yaw = math.cos(float(yaw_rad))
    sin_yaw = math.sin(float(yaw_rad))
    return np.asarray(
        [
            cos_yaw * dx + sin_yaw * dy,
            -sin_yaw * dx + cos_yaw * dy,
        ],
        dtype=np.float32,
    )


def select_point_goal_state(
    *,
    positions: np.ndarray,
    current_pose: dict[str, float],
    closest_node: int,
    goal_node: int,
    radius: int,
) -> dict[str, Any]:
    if positions.ndim != 2 or positions.shape[1] < 3:
        raise ValueError("positions must have shape [N, 3].")

    current_xyz = np.asarray(
        [
            float(current_pose["x_m"]),
            float(current_pose["y_m"]),
            float(current_pose.get("z_m", 0.0)),
        ],
        dtype=np.float32,
    )

    if goal_node >= closest_node:
        start = max(int(closest_node) - int(radius), 0)
        end = min(int(closest_node) + int(radius) + 1, int(goal_node))
    else:
        start = max(int(goal_node), int(closest_node) - int(radius) - 1)
        end = min(int(closest_node) + int(radius), int(positions.shape[0]) - 1)
    if end < start:
        start = min(int(closest_node), int(goal_node))
        end = max(int(closest_node), int(goal_node))

    candidate_positions = positions[start : end + 1]
    nearest_local_index = int(
        np.argmin(np.linalg.norm(candidate_positions[:, :2] - current_xyz[:2], axis=1))
    )
    nearest_node = int(start + nearest_local_index)
    goal_xyz = positions[int(goal_node)]
    goal_vector_world = goal_xyz - current_xyz
    goal_vector_robot = world_delta_to_robot_xy(goal_vector_world, float(current_pose["yaw_rad"]))
    return {
        "closest_node": nearest_node,
        "subgoal_node": nearest_node,
        "goal_node": int(goal_node),
        "goal_position_world": goal_xyz.astype(np.float32),
        "goal_vector_world": goal_vector_world.astype(np.float32),
        "goal_vector_robot": goal_vector_robot.astype(np.float32),
        "goal_world_distance_m": float(np.linalg.norm(goal_vector_world[:2])),
        "window_start": int(start),
        "window_end": int(end),
    }
