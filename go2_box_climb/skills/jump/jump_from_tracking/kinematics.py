"""Foot and knee positions from joint angles (forward kinematics; Isaac-free, torch).

Used where the simulator's own positions are not available: building the
placeholder reference (feet exactly on the ground / box / platform), the
skill's success check from a TaskState (which has no foot positions), and the
reference's calf clearance at the box edge (scripts/jump_from_tracking/reference_clearance.py).
In the training environment the simulator's foot positions are used instead.

Leg geometry comes from the Go2 USD through ``go2_geometry()`` (rule 13). Same
joint conventions as envs/locomotion/standing_pose.py:
    * hip (ab/adduction) joint: rotation about the body x axis,
    * thigh and calf joints: rotation about the y axis; thigh angle t is measured from
      straight down (positive = knee moves back), calf angle c relative to the thigh,
      so the foot relative to the thigh joint (in the hip frame) is
          x = -L1 sin(t) - L2 sin(t + c),   z = -L1 cos(t) - L2 cos(t + c).
The joint frames in the Go2 USD are assumed to have no extra rotation; the replay
script (scripts/jump_from_tracking/play.py --open_loop) prints the difference
to the simulator's feet so this can be checked.
"""

import torch

from go2_box_climb.common.robot_geometry import LEGS, go2_geometry

from .jump_math import quat_rotate


def leg_points_base(joint_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Knee (calf joint) and foot CENTER positions in the base frame.

    Args:
        joint_pos: (N, 12) joint angles in JOINT_NAMES order (4 hips, 4 thighs, 4 calves).
    Returns:
        knees, feet: (N, 4, 3) each, legs in FL, FR, RL, RR order [m].
    """
    g = go2_geometry()
    L1, L2 = g.thigh_length, g.calf_length
    knees, feet = [], []
    for i, leg in enumerate(LEGS):
        hip, thigh, calf = joint_pos[:, i], joint_pos[:, 4 + i], joint_pos[:, 8 + i]
        off = torch.tensor(g.thigh_joint_offset[leg], dtype=joint_pos.dtype, device=joint_pos.device)
        hip_pos = torch.tensor(g.hip_joint_pos[leg], dtype=joint_pos.dtype, device=joint_pos.device)
        ch, sh = torch.cos(hip), torch.sin(hip)
        # knee and foot relative to the hip joint, in the hip frame (before the hip rotation)
        kx, kz = off[0] - L1 * torch.sin(thigh), off[2] - L1 * torch.cos(thigh)
        fx, fz = kx - L2 * torch.sin(thigh + calf), kz - L2 * torch.cos(thigh + calf)
        y = off[1].expand_as(kx)
        for x, z, out in ((kx, kz, knees), (fx, fz, feet)):  # hip rotation about x
            out.append(torch.stack((x, ch * y - sh * z, sh * y + ch * z), dim=-1) + hip_pos)
    return torch.stack(knees, dim=1), torch.stack(feet, dim=1)


def foot_positions_base(joint_pos: torch.Tensor) -> torch.Tensor:
    """Foot CENTER positions in the base frame: (N, 12) joint angles -> (N, 4, 3), FL FR RL RR [m]."""
    return leg_points_base(joint_pos)[1]


def _to_frame(base_pos: torch.Tensor, base_quat: torch.Tensor, p_b: torch.Tensor) -> torch.Tensor:
    q = base_quat.unsqueeze(1).expand(-1, p_b.shape[1], -1)
    return base_pos.unsqueeze(1) + quat_rotate(q, p_b)


def foot_positions(base_pos: torch.Tensor, base_quat: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
    """Foot centers in the same frame as ``base_pos`` (e.g. env frame). Shapes (N,3), (N,4), (N,12) -> (N,4,3)."""
    return _to_frame(base_pos, base_quat, foot_positions_base(joint_pos))


def knee_positions(base_pos: torch.Tensor, base_quat: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
    """Knees (calf joints) in the same frame as ``base_pos``. Shapes (N,3), (N,4), (N,12) -> (N,4,3)."""
    return _to_frame(base_pos, base_quat, leg_points_base(joint_pos)[0])


def head_positions(base_pos: torch.Tensor, base_quat: torch.Tensor) -> torch.Tensor:
    """The two head frames (Head_upper, Head_lower; go2_geometry) in the same frame as ``base_pos``.
    Shapes (N,3), (N,4) -> (N,2,3). Frame origins only: the head's collision shapes extend around them."""
    g = go2_geometry()
    p_b = torch.tensor([g.head_upper_pos, g.head_lower_pos], dtype=base_pos.dtype, device=base_pos.device)
    return _to_frame(base_pos, base_quat, p_b.expand(base_pos.shape[0], 2, 3))


def stance_height(joint_pos: torch.Tensor) -> torch.Tensor:
    """Base height above a flat surface when the body is level and the lowest foot touches it [m].

    Args:
        joint_pos: (N, 12) joint angles.
    Returns:
        (N,) height of the base origin above the surface (foot center is one foot radius above it).
    """
    lowest = foot_positions_base(joint_pos)[..., 2].min(dim=1).values
    return -lowest + go2_geometry().foot_radius
