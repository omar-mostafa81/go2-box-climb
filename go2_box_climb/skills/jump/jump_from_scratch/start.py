"""Random start of an attempt within the shared ranges (common/constants.py), env frame, Isaac-free."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import go2_geometry

from .rotations import quat_from_yaw, quat_rotate

NOMINAL_START_DISTANCE = 0.45  # [m] where the TO reference of jump 1 starts, so both curricula begin alike


@dataclass
class StartConditions:
    box_pos: torch.Tensor
    box_quat: torch.Tensor
    box_gap: torch.Tensor
    box_offset_y: torch.Tensor
    box_yaw: torch.Tensor
    robot_pos: torch.Tensor
    robot_quat: torch.Tensor
    robot_yaw: torch.Tensor


@lru_cache(maxsize=1)
def standing_base_height() -> float:
    """Base height [m] at which the default pose puts the lowest foot on the ground (Go2 USD geometry, rule 13)."""
    g, q = go2_geometry(), C.DEFAULT_JOINT_POS
    heights = []
    for i, leg in enumerate(("FL", "FR", "RL", "RR")):
        hip, thigh, calf = q[i], q[4 + i], q[8 + i]
        drop = (g.thigh_length * np.cos(thigh) + g.calf_length * np.cos(thigh + calf)) * np.cos(hip)
        heights.append(drop - (g.hip_joint_pos[leg][2] + g.thigh_joint_offset[leg][2]) + g.foot_radius)
    return float(max(heights))


def _u(n: int, lo_hi, device) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(float(lo_hi[0]), float(lo_hi[1]))


def _scaled(lo_hi, nominal: float, scale: float) -> tuple[float, float]:
    """The range shrunk around ``nominal``: the curriculum's scale 0 is nominal only, 1 the full range."""
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    return nominal + scale * (lo - nominal), nominal + scale * (hi - nominal)


def box_half_extent_x(box_yaw: torch.Tensor, box_size: torch.Tensor) -> torch.Tensor:
    """How far a turned box (box_size (N, 3)) reaches along x from its center [m]."""
    return box_size[:, 0] / 2 * torch.cos(box_yaw).abs() + box_size[:, 1] / 2 * torch.sin(box_yaw).abs()


def sample_start(task: str, n: int, device, scale: float, box_size, start_distance=None, start_side=None) -> StartConditions:
    """The box pushed at the platform with placement errors; the robot on the ground before it, or (downbox) on the platform
    top facing it. start_distance and start_side (lo, hi) [m] change the ground start; its draws keep the nominal order."""
    gap = _u(n, _scaled(C.BOX_GAP_RANGE, 0.0, scale), device)  # platform face to the box's nearest corner
    offset_y = _u(n, _scaled(C.BOX_LATERAL_RANGE, 0.0, scale), device)
    turn = _u(n, _scaled(C.BOX_YAW_RANGE, 0.0, scale), device)
    lo, hi = _scaled(C.JUMP1_START_DISTANCE, NOMINAL_START_DISTANCE, scale)
    lo = max(lo, float(C.JUMP1_START_DISTANCE[0]))  # head never inside the box
    if start_distance is not None and task != "downbox":
        lo, hi = start_distance
    distance = _u(n, (lo, hi), device)
    yaw = _u(n, _scaled(C.JUMP_START_YAW, 0.0, scale), device)
    box_pos = torch.zeros(n, 3, device=device)
    box_pos[:, 0] = C.PLATFORM_FRONT_X - gap - box_half_extent_x(turn, box_size)
    box_pos[:, 1] = C.BOX_TARGET_POS[1] + offset_y
    box_pos[:, 2] = box_size[:, 2] / 2
    box_quat = quat_from_yaw(turn)
    robot_pos = torch.zeros(n, 3, device=device)
    if task == "downbox":  # behind the platform's front edge, in line with the box, facing it
        yaw = math.pi + yaw
        robot_pos[:, 0] = C.PLATFORM_FRONT_X + distance
        robot_pos[:, 1] = box_pos[:, 1]
        robot_pos[:, 2] = C.PLATFORM_SIZE[2] + standing_base_height()
    else:  # behind the middle of the box's front face
        back = torch.zeros(n, 3, device=device)
        back[:, 0] = -box_size[:, 0] / 2
        face = box_pos + quat_rotate(box_quat, back)
        robot_pos[:, 0] = face[:, 0] - distance
        robot_pos[:, 1] = face[:, 1]
        if start_side is not None:  # either side at random, drawn after the nominal draws
            size = _u(n, start_side, device)
            robot_pos[:, 1] += torch.where(_u(n, (0.0, 1.0), device) < 0.5, -size, size)
        robot_pos[:, 2] = standing_base_height()
    return StartConditions(box_pos, box_quat, gap, offset_y, turn, robot_pos, quat_from_yaw(yaw), yaw)
