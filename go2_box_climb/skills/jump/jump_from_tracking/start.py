"""Random start conditions of a jump attempt (Isaac-free, torch).

Drawn from the shared ranges in common/constants.py (the same ranges as the
box-placement study), in env frame:

    box     pushed against the platform with placement errors: sideways offset
            BOX_LATERAL_RANGE, and
                ground_to_box:   gap to the platform face drawn from BOX_GAP_RANGE,
                                 rotation from BOX_YAW_RANGE
                box_to_platform: gap always JUMP2_BOX_GAP, no rotation (square to the
                                 platform): the agreed start of jump 2, fixed
            The gap is measured from the platform face to the box's NEAREST corner, so a
            rotated box never overlaps the platform.
    robot   in the reference's first pose (joint angles, base height, body tilt), with a
            heading offset drawn from JUMP_START_YAW, placed
                ground_to_box:   JUMP1_START_DISTANCE behind the middle of the box's front
                                 face (along -x), centered on it sideways; heading
                                 relative to +x (the jump direction)
                box_to_platform: on the box, where the reference starts relative to the box
                                 it is planned with (reference.planned_box_pos): jump 1's
                                 final pose and landing spot. Moved along x by up to
                                 JUMP2_START_SHIFT, carried along with the box's sideways
                                 offset; heading relative to the box's (the same as to +x:
                                 the box is square)

``scale`` (0..1) narrows every range around its nominal value (box centered and square,
jump 1's box flush; robot at the reference's own start distance (jump 1: clipped to its
start range), heading straight): 0 = always nominal, 1 = the full shared ranges. Training
widens it gradually (a curriculum); evaluation always uses 1. The stress test
(envs/jump_from_tracking/stress.py) also uses ``scale`` > 1, ranges WIDER than the shared
ones; jump 2's gap and start shift stay within theirs (see JUMP2_START_SHIFT). The gap
never goes below 0 (the box would overlap the platform) and jump 1's start distance never
below JUMP1_START_DISTANCE[0] (the head would be inside the box).

``robot_lateral`` (stress test, jump 1 only) moves the robot sideways off the middle of
the box face by up to +-``robot_lateral`` [m], as after an imperfect push.

``jump2_shift`` (stress test, jump 2 only) moves jump 2's start along x by up to
+-``jump2_shift`` [m] instead of JUMP2_START_SHIFT, as after a jump 1 that lands short of
or past its planned spot.

``jump2_box`` (jump 1 only; the jump chain, scripts/jump_from_tracking/chain.py) places
jump 1's box where jump 2 needs it: JUMP2_BOX_GAP from the platform, square to it (its
sideways offset is drawn as usual), so that jump 2 can follow on the same box.

``reference_state`` gives the robot's state at any time of the (anchored) reference,
with velocities, for starting an attempt part-way through the jump ("reference state
initialization", used in training only).

The training environment applies them at every reset (envs/jump_from_tracking/mdp.py).
"""

from dataclasses import dataclass

import torch

from go2_box_climb.common import constants as C

from .jump_math import quat_conj, quat_from_yaw, quat_mul, quat_rotate
from .reference import Anchor, ReferenceTrack, check_jump, planned_box_pos, target_anchor


@dataclass
class StartConditions:
    box_pos: torch.Tensor  # (N, 3) box center [m]
    box_quat: torch.Tensor  # (N, 4)
    box_gap: torch.Tensor  # (N,) platform face -> nearest box corner [m]
    box_offset_y: torch.Tensor  # (N,) sideways offset [m]
    box_yaw: torch.Tensor  # (N,) [rad]
    robot_pos: torch.Tensor  # (N, 3) base position [m]
    robot_quat: torch.Tensor  # (N, 4) base orientation
    robot_yaw: torch.Tensor  # (N,) heading [rad] (relative to +x)
    joint_pos: torch.Tensor  # (N, 12) the reference's first joint angles
    start_distance: torch.Tensor  # (N,) base behind the box face (jump 1) / the platform face (jump 2) [m]
    anchor: Anchor  # where the reference is placed in this attempt (reference.py, "Anchoring")


def _u(n: int, lo_hi, device) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(float(lo_hi[0]), float(lo_hi[1]))


def _const(n: int, value: float, device) -> torch.Tensor:
    return torch.full((n,), float(value), device=device)


def _scaled(lo_hi, nominal: float, scale: float) -> tuple[float, float]:
    """The range ``lo_hi`` shrunk around ``nominal`` by ``scale`` (0 = just nominal, 1 = full range)."""
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    return nominal + scale * (lo - nominal), nominal + scale * (hi - nominal)


def box_half_extent_x(box_yaw: torch.Tensor) -> torch.Tensor:
    """How far a box rotated by ``box_yaw`` reaches along x from its center [m]."""
    return C.BOX_SIZE[0] / 2 * torch.cos(box_yaw).abs() + C.BOX_SIZE[1] / 2 * torch.sin(box_yaw).abs()


def reference_start_distance(track: ReferenceTrack, jump: str = "ground_to_box") -> float:
    """How far the reference's base starts behind the face the robot jumps onto [m]. Jump 1: behind the
    nominal box's front face, clipped to JUMP1_START_DISTANCE. Jump 2: behind the platform face, as planned
    (not clipped: jump 2 starts where its plan starts, moved by up to JUMP2_START_SHIFT)."""
    if check_jump(jump) == "box_to_platform":
        return C.PLATFORM_FRONT_X - float(track.start_pos[0])
    d = C.BOX_TARGET_POS[0] - C.BOX_SIZE[0] / 2 - float(track.start_pos[0])
    lo, hi = C.JUMP1_START_DISTANCE
    return min(max(d, float(lo)), float(hi))


def sample_start(
    jump: str,
    track: ReferenceTrack,
    n: int,
    device: str | torch.device = "cpu",
    scale: float = 1.0,
    robot_lateral: float = 0.0,
    jump2_box: bool = False,
    jump2_shift: float | None = None,
) -> StartConditions:
    """Draw ``n`` random start conditions for ``jump`` (env frame).

    ``scale`` narrows (< 1) or widens (> 1) the ranges, ``robot_lateral`` moves the robot
    sideways off the box face (jump 1 only), ``jump2_box`` places jump 1's box as jump 2
    needs it (the jump chain), ``jump2_shift`` widens jump 2's start shift (jump 2 only);
    see the module docstring.
    """
    check_jump(jump)
    if robot_lateral and jump != "ground_to_box":
        raise ValueError("robot_lateral is for ground_to_box only (on the box, jump 1's landing sets the start)")
    if jump2_box and jump != "ground_to_box":
        raise ValueError("jump2_box is for ground_to_box only (jump 2 always has its box there)")
    if jump2_shift is not None and jump != "box_to_platform":
        raise ValueError("jump2_shift is for box_to_platform only (it moves jump 2's start)")
    # jump 2 starts with the box where the team agreed: JUMP2_BOX_GAP from the platform, square to it
    random_box = jump == "ground_to_box" and not jump2_box
    gap = _u(n, _scaled(C.BOX_GAP_RANGE, 0.0, scale), device) if random_box else _const(n, C.JUMP2_BOX_GAP, device)
    offset_y = _u(n, _scaled(C.BOX_LATERAL_RANGE, 0.0, scale), device)
    box_yaw = _u(n, _scaled(C.BOX_YAW_RANGE, 0.0, scale), device) if random_box else _const(n, 0.0, device)
    box_pos = torch.zeros(n, 3, device=device)
    box_pos[:, 0] = C.PLATFORM_FRONT_X - gap - box_half_extent_x(box_yaw)
    box_pos[:, 1] = C.BOX_TARGET_POS[1] + offset_y
    box_pos[:, 2] = C.BOX_TARGET_POS[2]
    box_quat = quat_from_yaw(box_yaw)

    ref0 = track.at(torch.zeros(n, device=device))
    yaw = _u(n, _scaled(C.JUMP_START_YAW, 0.0, scale), device)
    robot_pos = torch.zeros(n, 3, device=device)
    distance = torch.zeros(n, device=device)
    if jump == "ground_to_box":
        back = torch.tensor([-C.BOX_SIZE[0] / 2, 0.0, 0.0], device=device).expand(n, 3)
        face = box_pos + quat_rotate(box_quat, back)  # middle of the box's front face
        lo, hi = _scaled(C.JUMP1_START_DISTANCE, reference_start_distance(track), scale)
        distance = _u(n, (max(lo, float(C.JUMP1_START_DISTANCE[0])), hi), device)  # head never inside the box
        robot_pos[:, 0] = face[:, 0] - distance
        robot_pos[:, 1] = face[:, 1]
        if robot_lateral:  # (drawn only when used, so normal runs keep the same random numbers)
            robot_pos[:, 1] += _u(n, (-robot_lateral, robot_lateral), device)
    else:  # on the box, where the plan starts: moved up to the shared shift (JUMP2_START_SHIFT; stress: jump2_shift)
        shift = C.JUMP2_START_SHIFT if jump2_shift is None else (-jump2_shift, jump2_shift)
        lo, hi = _scaled(shift, 0.0, min(scale, 1.0))
        distance = reference_start_distance(track, jump) + _u(n, (lo, hi), device)
        robot_pos[:, 0] = C.PLATFORM_FRONT_X - distance
        robot_pos[:, 1] = box_pos[:, 1] + (ref0.base_pos[:, 1] - planned_box_pos(jump)[1])  # moves with the box
        yaw = box_yaw + yaw  # heading relative to the box (see the module docstring)
    robot_pos[:, 2] = ref0.base_pos[:, 2]
    robot_quat = quat_mul(quat_from_yaw(yaw - track.start_yaw), ref0.base_quat)
    target_xy, target_yaw = target_anchor(jump, box_pos, box_quat)
    return StartConditions(
        box_pos=box_pos,
        box_quat=box_quat,
        box_gap=gap,
        box_offset_y=offset_y,
        box_yaw=box_yaw,
        robot_pos=robot_pos,
        robot_quat=robot_quat,
        robot_yaw=yaw,
        joint_pos=ref0.joint_pos,
        start_distance=distance,
        anchor=Anchor(start_xy=robot_pos[:, :2].clone(), start_yaw=yaw, target_xy=target_xy, target_yaw=target_yaw),
    )


@dataclass
class RefState:
    """The robot's state on the anchored reference at given times (batch of N, env frame)."""

    base_pos: torch.Tensor  # (N, 3) [m]
    base_quat: torch.Tensor  # (N, 4)
    lin_vel: torch.Tensor  # (N, 3) base linear velocity, world frame [m/s]
    ang_vel: torch.Tensor  # (N, 3) base angular velocity, world frame [rad/s]
    joint_pos: torch.Tensor  # (N, 12) [rad]
    joint_vel: torch.Tensor  # (N, 12) [rad/s]


def reference_state(track: ReferenceTrack, anchor: Anchor, t0: torch.Tensor, h: float = 0.01) -> RefState:
    """State on the anchored reference at times ``t0`` (N,), velocities by central differences (+-h).

    Where t0 = 0 (a normal start) the velocities are exactly zero: the robot starts standing still.
    """
    now = track.at_anchored(t0, anchor)
    a, b = track.at_anchored(t0 - h, anchor), track.at_anchored(t0 + h, anchor)
    span = ((t0 + h).clamp(max=track.duration) - (t0 - h).clamp(min=0.0)).clamp(min=1e-6).unsqueeze(-1)
    moving = (t0 > 0).float().unsqueeze(-1)
    dq = quat_mul(b.base_quat, quat_conj(a.base_quat))  # rotation from a to b, world frame
    dq = torch.where(dq[:, 3:4] < 0, -dq, dq)
    return RefState(
        base_pos=now.base_pos,
        base_quat=now.base_quat,
        lin_vel=moving * (b.base_pos - a.base_pos) / span,
        ang_vel=moving * 2.0 * dq[:, :3] / span,  # small-angle rotation vector / time
        joint_pos=now.joint_pos,
        joint_vel=moving * (b.joint_pos - a.joint_pos) / span,
    )
