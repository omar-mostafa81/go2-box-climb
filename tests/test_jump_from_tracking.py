"""Fast checks of the jump-from-tracking part (no Isaac Sim needed): run `pytest`.

Covers everything that does not need the simulator: rotation helpers, reference
lookup and anchoring, the placeholder references, foot kinematics, start conditions,
success checks, the observation layout and its mirror image, the calm front-leg landing,
the motion measures (eval.py --motion), the skill wrapper and the stress-test settings.
"""

import json
import math

import numpy as np
import pytest
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import JumpReference, append_trial_log
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.common.skill import SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.envs.jump_from_tracking.stress import (
    FACTOR_JUMP,
    STRESS_FACTORS,
    add_obs_noise,
    breakdown,
    check_factors,
    collect,
    is_nominal,
    parse_stress,
    plot_stress,
    stress_tag,
    sweep_plan,
)
from go2_box_climb.envs.locomotion.standing_pose import standing_joint_pos
from go2_box_climb.skills.jump.jump_from_tracking import JumpTrackingSkill
from go2_box_climb.skills.jump.jump_from_tracking import jump_math as M
from go2_box_climb.skills.jump.jump_from_tracking.checks import (
    feet_on_start,
    feet_on_target,
    settle_steps,
    success_now,
    tilted_over,
)
from go2_box_climb.skills.jump.jump_from_tracking.kinematics import (
    foot_positions,
    foot_positions_base,
    head_positions,
    knee_positions,
    leg_points_base,
    stance_height,
)
from go2_box_climb.skills.jump.jump_from_tracking.landing import (
    FRONT_LEFT_JOINTS,
    FRONT_LEG_JOINTS,
    FRONT_RIGHT_JOINTS,
    LANDING_WINDOW_S,
    MIN_FLIGHT_STEPS,
    RULES,
    JumpState,
    broke_feet_of,
    check_rules,
    flight_start_time,
    front_leg_errors,
    front_liftoff_time,
    jump_category,
    jump_summary,
    feet_moved_cost,
    landing_joint_targets,
    update_feet_down,
    update_front_landing,
    update_jump,
    update_rear_hop,
)
from go2_box_climb.skills.jump.jump_from_tracking.mirror import (
    augment_with_mirror,
    mirror_joints,
    mirror_obs,
    reference_is_mirror_symmetric,
)
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import (
    FLIGHT_MARGIN_S,
    LEG_BODIES,
    REAR_FEET,
    REAR_CALVES,
    REAR_THIGHS,
    FlightLog,
    MotionLog,
    TakeOffLog,
    calf_edge_clearance,
    end_pose,
    end_pose_summary,
    flight_pose,
    flight_pose_score,
    flight_summary,
    flight_window,
    target_block_clearance,
    forward_of,
    inside_near_edge,
    motion_summary,
    reference_flight,
    reference_take_off,
    take_off_summary,
)
from go2_box_climb.skills.jump.jump_from_tracking.observation import OBS_DIM, OBS_SLICES, jump_observation
from go2_box_climb.skills.jump.jump_from_tracking.reference import (
    JUMPS,
    Anchor,
    ReferenceTrack,
    jump_surfaces,
    nominal_target,
    placeholder_reference,
    planned_box_pos,
    target_anchor,
)
from go2_box_climb.skills.jump.jump_from_tracking.start import (
    box_half_extent_x,
    reference_start_distance,
    reference_state,
    sample_start,
)

IDENTITY = torch.tensor([[0.0, 0.0, 0.0, 1.0]])


def _yaw_quat(yaw: float) -> torch.Tensor:
    return M.quat_from_yaw(torch.tensor([yaw]))


def _pitch_quat(pitch: float) -> torch.Tensor:
    return torch.tensor([[0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)]])


def _simple_reference() -> JumpReference:
    """3 samples: base moves +0.2 m in x and up/down, joints 0 -> 1 -> 2, airborne in the middle."""
    return JumpReference(
        t=np.array([0.0, 0.1, 0.2]),
        base_pos=np.array([[0.0, 0.0, 0.3], [0.1, 0.0, 0.4], [0.2, 0.0, 0.3]]),
        base_quat=np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)),
        joint_pos=np.stack([np.full(12, v) for v in (0.0, 1.0, 2.0)]),
        foot_contact=np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=bool),
    )


def _feet_bottom(base_pos, base_quat, joint_pos) -> torch.Tensor:
    return foot_positions(base_pos, base_quat, joint_pos)[..., 2] - go2_geometry().foot_radius


# --- rotation helpers ---------------------------------------------------------------


def test_quaternion_helpers():
    q = M.quat_from_yaw(torch.tensor([0.7, -2.0]))
    v = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
    assert torch.allclose(M.quat_rotate_inverse(q, M.quat_rotate(q, v)), v, atol=1e-6)
    assert torch.allclose(M.yaw_of(q), torch.tensor([0.7, -2.0]), atol=1e-6)
    # 90 deg to the left turns +x into +y
    assert torch.allclose(M.quat_rotate(_yaw_quat(math.pi / 2), torch.tensor([[1.0, 0.0, 0.0]])),
                          torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6)  # fmt: skip
    assert torch.allclose(M.yaw_of(M.quat_mul(_yaw_quat(0.3), _yaw_quat(0.4))), torch.tensor([0.7]), atol=1e-6)
    assert M.quat_angle(_yaw_quat(0.3), _yaw_quat(-0.2)).item() == pytest.approx(0.5, abs=1e-4)
    assert M.tilt_of(_yaw_quat(1.0)).item() == pytest.approx(0.0, abs=1e-6)
    assert M.tilt_of(_pitch_quat(math.pi / 2)).item() == pytest.approx(math.pi / 2, abs=1e-5)


def test_tilt_between():
    nose_up, nose_down = _pitch_quat(math.radians(-34.0)), _pitch_quat(math.radians(20.0))
    assert M.tilt_between(nose_up, nose_down).item() == pytest.approx(math.radians(54.0), abs=1e-5)
    assert M.tilt_between(_yaw_quat(0.4), _yaw_quat(-0.3)).item() == pytest.approx(0.0, abs=1e-6)  # heading only
    turned = M.quat_mul(_yaw_quat(0.4), nose_down)  # the same tilt with another heading
    assert M.tilt_between(turned, nose_down).item() == pytest.approx(0.0, abs=1e-3)
    rolled = torch.tensor([[math.sin(0.1), 0.0, 0.0, math.cos(0.1)]])  # 0.2 rad about +x
    assert M.tilt_between(rolled, _pitch_quat(0.0)).item() == pytest.approx(0.2, abs=1e-5)


# --- reference lookup ----------------------------------------------------------------


def test_reference_lookup():
    track = ReferenceTrack(_simple_reference())
    s = track.at(torch.tensor([-1.0, 0.0, 0.04, 0.1, 0.16, 5.0]))
    # before the start: first sample; after the end: last sample; in between: linear
    assert torch.allclose(s.joint_pos[:, 0], torch.tensor([0.0, 0.0, 0.4, 1.0, 1.6, 2.0]), atol=1e-5)
    assert torch.allclose(s.base_pos[2], torch.tensor([0.04, 0.0, 0.34]), atol=1e-5)
    assert s.foot_contact[:, 0].tolist() == [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]  # nearest sample
    assert torch.allclose(torch.linalg.norm(s.base_quat, dim=-1), torch.ones(6))


def test_reference_must_be_valid():
    ref = _simple_reference()
    ref.t = np.array([0.05, 0.1, 0.2])
    with pytest.raises(ValueError):
        ReferenceTrack(ref)
    ref.t = np.array([0.0, 0.2, 0.1])
    with pytest.raises(ValueError):
        ReferenceTrack(ref)


def test_reference_anchoring():
    track = ReferenceTrack(_simple_reference())  # no jump given: nominal target point (0, 0)
    assert track.landing_time == pytest.approx(0.2)  # airborne at 0.1 s, all feet down again at 0.2 s
    # robot starts at (1, 2) facing +y; the landing target is at (5, 5), not rotated
    anchor = Anchor(
        start_xy=torch.tensor([[1.0, 2.0]]), start_yaw=torch.tensor([math.pi / 2]),
        target_xy=torch.tensor([[5.0, 5.0]]), target_yaw=torch.tensor([0.0]),
    )  # fmt: skip
    s0 = track.at_anchored(torch.tensor([0.0]), anchor)  # start: where the robot stands, its heading
    assert torch.allclose(s0.base_pos, torch.tensor([[1.0, 2.0, 0.3]]), atol=1e-6)
    assert M.yaw_of(s0.base_quat).item() == pytest.approx(math.pi / 2, abs=1e-6)
    # landing: placed relative to the target (planned 0.2 m from the nominal target point)
    s2 = track.at_anchored(torch.tensor([0.2]), anchor)
    assert torch.allclose(s2.base_pos, torch.tensor([[5.2, 5.0, 0.3]]), atol=1e-6)
    # half way to the landing: half from the start-anchored path (1, 2.1), half from the target one (5.1, 5)
    s1 = track.at_anchored(torch.tensor([0.1]), anchor)
    assert torch.allclose(s1.base_pos, torch.tensor([[3.05, 3.55, 0.4]]), atol=1e-5)
    # heading stays the robot's own all the way
    assert M.yaw_of(s2.base_quat).item() == pytest.approx(math.pi / 2, abs=1e-6)


def test_target_anchor():
    box_pos, box_quat = torch.tensor([[1.6, 0.1, 0.125]]), _yaw_quat(0.2)
    xy, yaw = target_anchor("ground_to_box", box_pos, box_quat)  # jump 1 lands relative to the actual box
    assert torch.allclose(xy, box_pos[:, :2]) and yaw.item() == pytest.approx(0.2, abs=1e-6)
    xy, yaw = target_anchor("box_to_platform", box_pos, box_quat)  # jump 2: the platform never moves
    assert torch.allclose(xy, torch.tensor([nominal_target("box_to_platform")])) and yaw.item() == 0.0
    # with the box exactly at its nominal place, target anchoring changes nothing at the landing
    track = ReferenceTrack(placeholder_reference("ground_to_box"), jump="ground_to_box")
    ref0 = track.at(torch.zeros(1))
    nominal = Anchor(ref0.base_pos[:, :2], M.yaw_of(ref0.base_quat), torch.tensor([nominal_target("ground_to_box")]),
                     torch.zeros(1))  # fmt: skip
    end = torch.tensor([track.duration])
    assert torch.allclose(track.at_anchored(end, nominal).base_pos, track.at(end).base_pos, atol=1e-6)


# --- kinematics ---------------------------------------------------------------------


def test_kinematics_matches_the_walking_standing_pose():
    q0 = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float64).unsqueeze(0)
    feet = foot_positions_base(q0)[0]
    assert feet[0, 0] > feet[2, 0] and feet[1, 0] > feet[3, 0]  # front feet ahead of rear feet
    assert feet[0, 1].item() == pytest.approx(-feet[1, 1].item(), abs=1e-4)  # left/right mirrored
    assert 0.25 < stance_height(q0).item() < 0.40
    # standing_pose.py (walking part) lowers every foot by the height change: same in our kinematics
    lower = standing_joint_pos(torch.tensor([0.30], dtype=torch.float64))
    assert (stance_height(lower) - stance_height(q0)).item() == pytest.approx(-0.02, abs=1e-3)


# --- placeholder references ------------------------------------------------------------


@pytest.mark.parametrize("jump", JUMPS)
def test_placeholder_reference(jump):
    ref = placeholder_reference(jump)
    track = ReferenceTrack(ref)
    assert ref.t[0] == 0.0 and np.allclose(np.diff(ref.t), C.POLICY_DT)
    assert ref.foot_contact[0].all() and ref.foot_contact[-1].all() and (~ref.foot_contact.any(axis=1)).any()
    s0, s1 = jump_surfaces(jump)
    ends = track.at(torch.tensor([0.0, track.duration]))
    bottom = _feet_bottom(ends.base_pos, ends.base_quat, ends.joint_pos)
    assert bottom[0].min().item() == pytest.approx(s0, abs=1e-4)  # lowest foot exactly on the start surface
    assert bottom[1].min().item() == pytest.approx(s1, abs=1e-4)  # ... and on the target surface at the end
    # the end pose counts as landed on the target (planned box), the start pose as standing on the start surface
    box_pos, box_quat = torch.tensor([planned_box_pos(jump)] * 2), IDENTITY.repeat(2, 1)
    feet = foot_positions(ends.base_pos, ends.base_quat, ends.joint_pos)
    r = go2_geometry().foot_radius
    assert feet_on_target(jump, feet, box_pos, box_quat, r)[1].all()
    if jump == "box_to_platform":
        assert feet_on_target("ground_to_box", feet, box_pos, box_quat, r)[0].all()


# --- start conditions ----------------------------------------------------------------


@pytest.mark.parametrize("jump", JUMPS)
def test_start_conditions(jump):
    torch.manual_seed(0)
    track = ReferenceTrack(placeholder_reference(jump))
    s = sample_start(jump, track, 512)
    # the box never overlaps the platform: its nearest corner is exactly `gap` in front of the face
    front = s.box_pos[:, 0] + box_half_extent_x(s.box_yaw)
    assert torch.allclose(C.PLATFORM_FRONT_X - front, s.box_gap, atol=1e-5)
    assert (s.box_gap >= C.BOX_GAP_RANGE[0] - 1e-6).all() and (s.box_gap <= C.BOX_GAP_RANGE[1] + 1e-6).all()  # both jumps
    assert (s.box_yaw.abs() <= C.BOX_YAW_RANGE[1] + 1e-6).all()
    heading = s.robot_yaw if jump == "ground_to_box" else s.robot_yaw - s.box_yaw  # jump 2: relative to the box
    assert (heading.abs() <= C.JUMP_START_YAW[1] + 1e-6).all()
    assert torch.allclose(M.yaw_of(s.robot_quat), s.robot_yaw, atol=1e-5)
    assert torch.allclose(s.robot_pos[:, 2], track.base_pos[0, 2].expand(512))
    # the reference is placed from the robot's start to the actual landing target
    assert torch.allclose(s.anchor.start_xy, s.robot_pos[:, :2]) and torch.allclose(s.anchor.start_yaw, s.robot_yaw)
    target_xy, target_yaw = target_anchor(jump, s.box_pos, s.box_quat)
    assert torch.allclose(s.anchor.target_xy, target_xy) and torch.allclose(s.anchor.target_yaw, target_yaw)
    if jump == "ground_to_box":
        face_x = s.box_pos[:, 0] - C.BOX_SIZE[0] / 2 * torch.cos(s.box_yaw)
        assert torch.allclose(face_x - s.robot_pos[:, 0], s.start_distance, atol=1e-5)
        assert (s.start_distance >= C.JUMP1_START_DISTANCE[0]).all()
        side = s.robot_pos[:, 1] - (s.box_pos[:, 1] - C.BOX_SIZE[0] / 2 * torch.sin(s.box_yaw))
        assert side.abs().max() <= C.JUMP1_START_LATERAL[1] + 1e-6 and side.abs().max() > 0.04  # drawn sideways
    else:  # the robot starts standing on the (displaced) box
        feet = foot_positions(s.robot_pos, s.robot_quat, s.joint_pos)
        on_box = feet_on_target("ground_to_box", feet, s.box_pos, s.box_quat, go2_geometry().foot_radius)
        assert on_box.all()
        lo, hi = C.JUMP2_START_SHIFT  # where the plan starts relative to the box, moved by the shift
        planned = planned_box_pos(jump)
        shift = (track.base_pos[0, 0] - planned[0]) - (s.robot_pos[:, 0] - s.box_pos[:, 0])
        assert (shift >= lo - 1e-6).all() and (shift <= hi + 1e-6).all() and shift.min() < lo / 2 < shift.max()
        assert torch.allclose(C.PLATFORM_FRONT_X - s.robot_pos[:, 0], s.start_distance, atol=1e-5)
        assert torch.allclose(s.robot_pos[:, 1] - s.box_pos[:, 1], track.base_pos[0, 1].expand(512), atol=1e-5)


def test_start_conditions_curriculum():
    track = ReferenceTrack(placeholder_reference("ground_to_box"), jump="ground_to_box")
    s = sample_start("ground_to_box", track, 64, scale=0.0)  # nominal: box at the push target, centered, square
    assert torch.allclose(s.box_gap, torch.full((64,), C.JUMP2_BOX_GAP)) and torch.allclose(s.box_offset_y, torch.zeros(64))
    assert torch.allclose(s.box_yaw, torch.zeros(64)) and torch.allclose(s.robot_yaw, torch.zeros(64))
    assert torch.allclose(s.start_distance, torch.full((64,), reference_start_distance(track)))
    assert torch.allclose(s.robot_pos[:, 1], torch.zeros(64), atol=1e-6)  # straight in front of the box
    half = sample_start("ground_to_box", track, 512, scale=0.5)
    mid = C.JUMP2_BOX_GAP
    assert (half.box_gap <= mid + (C.BOX_GAP_RANGE[1] - mid) / 2 + 1e-6).all()


def test_jump1_start_with_jump2_box():
    """The jump chain (chain.py): jump 1 starts with its box where jump 2 needs it; the robot as usual."""
    torch.manual_seed(0)
    track = ReferenceTrack(placeholder_reference("ground_to_box"), jump="ground_to_box")
    s = sample_start("ground_to_box", track, 512, jump2_box=True)
    assert torch.allclose(s.box_gap, torch.full((512,), C.JUMP2_BOX_GAP)) and (s.box_yaw == 0).all()
    assert torch.allclose(s.box_pos[:, 0], torch.full((512,), planned_box_pos("box_to_platform")[0]), atol=1e-6)
    lo, hi = C.BOX_LATERAL_RANGE  # the sideways offset is still drawn
    assert (s.box_offset_y >= lo).all() and (s.box_offset_y <= hi).all() and s.box_offset_y.abs().max() > 0.04
    # the robot still starts on the ground in front of the box face, as in jump 1
    face_x = s.box_pos[:, 0] - C.BOX_SIZE[0] / 2
    assert torch.allclose(face_x - s.robot_pos[:, 0], s.start_distance, atol=1e-5)
    assert (s.start_distance >= C.JUMP1_START_DISTANCE[0]).all() and (s.start_distance <= C.JUMP1_START_DISTANCE[1]).all()
    assert (s.robot_yaw.abs() <= C.JUMP_START_YAW[1] + 1e-6).all()
    with pytest.raises(ValueError):  # jump 2 always has its box there
        sample_start("box_to_platform", ReferenceTrack(placeholder_reference("box_to_platform")), 4, jump2_box=True)


def test_jump2_start_at_planned_box():
    """Jump 2 is planned with the box JUMP2_BOX_GAP from the platform, square to it; jump 1 with the box flush."""
    assert planned_box_pos("ground_to_box") == pytest.approx(C.BOX_TARGET_POS)
    x, y, z = planned_box_pos("box_to_platform")
    assert C.PLATFORM_FRONT_X - (x + C.BOX_SIZE[0] / 2) == pytest.approx(C.JUMP2_BOX_GAP)
    assert (y, z) == pytest.approx(C.BOX_TARGET_POS[1:])
    track = ReferenceTrack(placeholder_reference("box_to_platform"), jump="box_to_platform")
    # nominal start (box centered, square): the box is where the plan has it, the robot at the plan's own start
    s = sample_start("box_to_platform", track, 64, scale=0.0)
    assert torch.allclose(s.box_pos, torch.tensor([planned_box_pos("box_to_platform")]).expand(64, 3), atol=1e-6)
    assert torch.allclose(s.robot_pos[:, :2], track.base_pos[0, :2].expand(64, 2), atol=1e-5)
    # wider (stress) ranges widen the box, never the start shift
    wide = sample_start("box_to_platform", track, 256, scale=2.0)
    assert (wide.box_gap >= 0).all() and wide.box_gap.max() > C.BOX_GAP_RANGE[1]
    lo, hi = C.JUMP2_START_SHIFT
    shift = (track.base_pos[0, 0] - x) - (wide.robot_pos[:, 0] - wide.box_pos[:, 0])
    assert (shift >= lo - 1e-6).all() and (shift <= hi + 1e-6).all()
    own = reference_start_distance(track, "box_to_platform")
    # the plan's own start distance, not clipped to any range: jump 2 starts where its plan starts
    assert own == pytest.approx(C.PLATFORM_FRONT_X - float(track.base_pos[0, 0]), abs=1e-6)
    # the stress test moves the start farther (jump2_shift, jump 2 only)
    torch.manual_seed(0)
    m = sample_start("box_to_platform", track, 1024, jump2_shift=0.05)
    moved = (m.robot_pos[:, 0] - m.box_pos[:, 0]) - (track.base_pos[0, 0] - x)  # + = closer to the platform
    assert moved.abs().max() <= 0.05 + 1e-6 and moved.min() < -0.04 and moved.max() > 0.04
    with pytest.raises(ValueError):
        sample_start("ground_to_box", ReferenceTrack(placeholder_reference("ground_to_box")), 4, jump2_shift=0.05)


def test_head_positions_and_target_block_clearance():
    g = go2_geometry()
    head = head_positions(torch.zeros(1, 3), IDENTITY)
    assert torch.allclose(head[0], torch.tensor([g.head_upper_pos, g.head_lower_pos]))
    # side view to the platform (face at PLATFORM_FRONT_X, top PLATFORM_SIZE[2]): short of the face, beside its
    # top corner, inside it, and above its top
    f, top = C.PLATFORM_FRONT_X, C.PLATFORM_SIZE[2]
    pts = torch.tensor([[[f - 0.1, 0.0, top - 0.2], [f - 0.03, 0.0, top + 0.04], [f + 0.1, 0.0, top - 0.05],
                         [f + 0.5, 0.0, top + 0.1]]])  # fmt: skip
    d = target_block_clearance("box_to_platform", pts, torch.tensor([planned_box_pos("box_to_platform")]), IDENTITY)
    assert torch.allclose(d[0], torch.tensor([0.1, 0.05, -0.05, 0.1]), atol=1e-6)


def test_start_conditions_stress():
    """Stress test: ranges wider than the shared ones stay physical; the robot can start off-center."""
    torch.manual_seed(0)
    track = ReferenceTrack(placeholder_reference("ground_to_box"), jump="ground_to_box")
    wide = sample_start("ground_to_box", track, 2048, scale=2.0)
    assert (wide.box_gap >= 0).all() and wide.box_gap.max() > C.BOX_GAP_RANGE[1]  # wider, never overlapping
    assert wide.box_yaw.abs().max() > C.BOX_YAW_RANGE[1]
    assert (wide.start_distance >= C.JUMP1_START_DISTANCE[0]).all()  # the head never starts inside the box
    off = sample_start("ground_to_box", track, 512, robot_lateral=0.1)
    face_y = off.box_pos[:, 1] - C.BOX_SIZE[0] / 2 * torch.sin(off.box_yaw)  # middle of the box's front face
    side = off.robot_pos[:, 1] - face_y
    assert side.abs().max() <= 0.1 + 1e-6 and side.abs().max() > 0.05
    assert torch.allclose(off.anchor.start_xy, off.robot_pos[:, :2])  # the reference starts where the robot is
    with pytest.raises(ValueError):
        sample_start("box_to_platform", track, 4, robot_lateral=0.1)


def test_reference_state():
    track = ReferenceTrack(_simple_reference())
    zeros2, zero = torch.zeros(1, 2), torch.zeros(1)
    identity = Anchor(zeros2, zero, zeros2.clone(), zero.clone())  # places the reference exactly as planned
    s = reference_state(track, identity, torch.tensor([0.05]))
    # the reference moves 0.1 m forward and up in 0.1 s, joints 0 -> 1 rad in 0.1 s
    assert torch.allclose(s.lin_vel, torch.tensor([[1.0, 0.0, 1.0]]), atol=1e-4)
    assert torch.allclose(s.joint_vel, torch.full((1, 12), 10.0), atol=1e-3)
    assert torch.allclose(s.ang_vel, torch.zeros(1, 3), atol=1e-6)
    assert torch.allclose(s.base_pos, track.at(torch.tensor([0.05])).base_pos, atol=1e-6)
    still = reference_state(track, identity, torch.tensor([0.0]))  # a normal start: standing still
    assert still.lin_vel.abs().max() == 0 and still.joint_vel.abs().max() == 0


# --- success / fall checks -----------------------------------------------------------------


def test_success_checks():
    r = 0.02
    box_pos, top = torch.tensor([C.BOX_TARGET_POS]), C.BOX_SIZE[2]
    feet = torch.tensor([[[1.6, 0.1, top + r], [1.6, -0.1, top + r], [1.8, 0.1, top + r], [1.3, 0.0, top + r]]])
    assert feet_on_target("ground_to_box", feet, box_pos, IDENTITY, r).tolist() == [[True, True, True, False]]
    high = feet.clone()
    high[..., 2] += 0.05  # 5 cm above the box top: not standing on it
    assert not feet_on_target("ground_to_box", high, box_pos, IDENTITY, r).any()
    plat = torch.tensor([[[2.3, 0.0, 0.5 + r], [2.3, 0.2, 0.5 + r], [2.6, 0.0, 0.5 + r], [1.9, 0.0, 0.5 + r]]])
    assert feet_on_target("box_to_platform", plat, box_pos, IDENTITY, r).tolist() == [[True, True, True, False]]
    # start surfaces: the ground for jump 1 (a foot on the box top is not on it), the box top for jump 2
    ground = torch.tensor([[[0.5, 0.1, r], [0.5, -0.1, r + 0.02], [0.2, 0.1, r + 0.05], [1.6, 0.0, top + r]]])
    assert feet_on_start("ground_to_box", ground, box_pos, IDENTITY, r).tolist() == [[True, True, False, False]]
    assert feet_on_start("box_to_platform", feet, box_pos, IDENTITY, r).tolist() == [[True, True, True, False]]

    all_on, three_on = torch.ones(1, 4, dtype=torch.bool), torch.tensor([[True, True, True, False]])
    still, moving = torch.zeros(1, 3), torch.tensor([[0.5, 0.0, 0.0]])
    assert success_now(IDENTITY, still, all_on).item()
    assert not success_now(IDENTITY, moving, all_on).item()
    assert not success_now(IDENTITY, still, three_on).item()
    assert not success_now(_pitch_quat(math.radians(30)), still, all_on).item()
    assert tilted_over(_pitch_quat(math.radians(70))).item() and not tilted_over(_pitch_quat(math.radians(50))).item()
    assert settle_steps() == round(C.JUMP_SUCCESS_SETTLE_S / C.POLICY_DT)


# --- observation ---------------------------------------------------------------------------


def test_observation_layout():
    covered = sorted((s.start, s.stop) for s in OBS_SLICES.values())
    assert covered[0][0] == 0 and covered[-1][1] == OBS_DIM
    assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))  # no gaps, no overlaps

    track = ReferenceTrack(placeholder_reference("ground_to_box"), jump="ground_to_box")
    ref0 = track.at(torch.zeros(1))
    zeros3, zeros12 = torch.zeros(1, 3), torch.zeros(1, 12)
    box = torch.tensor([C.BOX_TARGET_POS])

    def obs(yaw: float) -> torch.Tensor:
        q = M.quat_mul(_yaw_quat(yaw), ref0.base_quat)
        target_xy, target_yaw = target_anchor("ground_to_box", box, IDENTITY)
        anchor = Anchor(ref0.base_pos[:, :2], M.yaw_of(q), target_xy, target_yaw)
        return jump_observation(
            track=track, time=torch.zeros(1), anchor=anchor,
            base_pos=ref0.base_pos, base_quat=q, base_lin_vel=zeros3, base_ang_vel=zeros3,
            joint_pos=ref0.joint_pos, joint_vel=zeros12, last_action=zeros12, box_pos=box, box_quat=IDENTITY,
        )[0]  # fmt: skip

    o = obs(0.0)
    assert o.shape == (OBS_DIM,)
    g = OBS_SLICES
    assert torch.allclose(o[g["gravity"]], torch.tensor([0.0, 0.0, -1.0]), atol=1e-6)
    assert o[g["phase"]].item() == 0.0
    assert torch.allclose(o[g["box_pos"]], box[0] - ref0.base_pos[0], atol=1e-6)
    assert torch.allclose(o[g["ref_orientation"]], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-6)
    q0 = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float32)
    assert torch.allclose(o[g["ref_joint_pos"]], track.at(torch.tensor([C.POLICY_DT])).joint_pos[0] - q0, atol=1e-6)
    assert torch.allclose(o[g["box_heading"]], torch.tensor([1.0, 0.0]), atol=1e-6)
    # turned 90 deg to the left: the box straight ahead in x now appears on the robot's right (-y)
    o90 = obs(math.pi / 2)
    assert o90[g["box_pos"]][1].item() == pytest.approx(-(box[0, 0] - ref0.base_pos[0, 0]).item(), abs=1e-5)
    assert torch.allclose(o90[g["box_heading"]], torch.tensor([0.0, -1.0]), atol=1e-5)


# --- stress test (envs/jump_from_tracking/stress.py) ----------------------------------------


def test_stress_settings():
    assert parse_stress(["push=0.5", "mass=1.25"]) == {"push": 0.5, "mass": 1.25}
    with pytest.raises(ValueError):
        parse_stress(["wind=3"])
    assert stress_tag({"push": 0.5, "mass": 1.25}) == "mass-1.25_push-0.5"
    for jump, other in (("ground_to_box", "jump2_shift"), ("box_to_platform", "robot_lateral")):
        plan = sweep_plan(jump)
        own = [name for name in STRESS_FACTORS if FACTOR_JUMP.get(name, jump) == jump]
        assert len(plan) == 1 + sum(len(STRESS_FACTORS[name][1]) for name in own)
        assert not any(p.startswith(other) for p in plan)  # the other jump's factor is left out
        check_factors(jump, parse_stress(plan[1:]))
        with pytest.raises(ValueError):
            check_factors(jump, {other: STRESS_FACTORS[other][1][0]})
    assert is_nominal(parse_stress([plan[0]])) and not is_nominal({"push": 0.25})  # first: the baseline
    assert is_nominal({"jump2_shift": C.JUMP2_START_SHIFT[1]})  # nominal = the shared start shift
    assert parse_stress(["box_friction=1"]) == {"box_friction": 1.0} and is_nominal({"box_friction": C.BOX_FRICTION})
    assert not any(p.startswith("box_friction") for p in plan)  # a realism check, not part of the sweep
    obs = torch.zeros(8, OBS_DIM)
    noisy = add_obs_noise(obs, {"joint_vel": 1.5, "box_pos": 0.02})
    expected = torch.zeros(OBS_DIM, dtype=torch.bool)
    expected[OBS_SLICES["joint_vel"]] = True
    expected[OBS_SLICES["box_pos"]] = True
    assert torch.equal((noisy != 0).any(dim=0), expected)  # only the named parts get noise
    assert noisy[:, OBS_SLICES["box_pos"]].abs().max() <= 0.02
    assert obs.abs().max() == 0  # the input is left unchanged


def test_stress_summary(tmp_path):
    def write(name, stress, success):
        outcomes = {"success": success, "fall_contact": 1 - success, "fall_tilt": 0.0, "time_out": 0.0}
        summary = {"stress": stress, "outcomes": outcomes, "attempts": 100}
        (tmp_path / f"{name}_summary.json").write_text(json.dumps(summary))

    write("m_ground_to_box_range_scale-1_2026-01-01_00-00-00", {"range_scale": 1.0}, 1.0)
    write("m_ground_to_box_push-0.5_2026-01-01_00-00-01", {"push": 0.5}, 0.6)
    write("m_ground_to_box_push-0.5_2026-01-01_00-00-02", {"push": 0.5}, 0.8)  # a newer run of the same setting
    write("m_ground_to_box_mass-1.25_push-0.5_2026-01-01_00-00-03", {"push": 0.5, "mass": 1.25}, 0.5)  # combined
    rows = collect(tmp_path)
    assert [(r["factor"], r["level"], r["success"]) for r in rows] == [("baseline", 0.0, 1.0), ("push", 0.5, 0.8)]
    assert plot_stress(rows, tmp_path / "stress.png").exists()
    # the same sweep on top of box friction 2.0: only those runs count, compared to their own baseline;
    # "box_friction-2" and "box_friction-2_range_scale-1" are the same setting (the newer one counts)
    write("m_ground_to_box_box_friction-2_range_scale-1_2026-01-02_00-00-00", {"box_friction": 2.0, "range_scale": 1.0}, 0.9)
    write("m_ground_to_box_box_friction-2_2026-01-02_00-00-01", {"box_friction": 2.0}, 0.95)
    write("m_ground_to_box_box_friction-2_push-0.5_2026-01-02_00-00-02", {"box_friction": 2.0, "push": 0.5}, 0.7)
    rows = collect(tmp_path, {"box_friction": 2.0})
    assert [(r["factor"], r["level"], r["success"]) for r in rows] == [("baseline", 0.0, 0.95), ("push", 0.5, 0.7)]
    assert plot_stress(rows, tmp_path / "stress_box_friction-2.png", note="box_friction 2").exists()
    rows = collect(tmp_path)  # without the base: friction 2.0 alone is a box_friction row, the combinations drop out
    assert [(r["factor"], r["level"]) for r in rows] == [("baseline", 0.0), ("push", 0.5), ("box_friction", 2.0)]


def test_stress_breakdown(tmp_path):
    """Success per start condition: here every attempt with the box 0.3 m from the platform fails."""
    path = tmp_path / "trials.csv"
    gaps = [0.0] * 10 + [0.15] * 10 + [0.3] * 10
    for i, gap in enumerate(gaps):
        face_x = C.PLATFORM_FRONT_X - gap - C.BOX_SIZE[0]  # square box: center half a box from the gap
        append_trial_log(
            str(path),
            {
                "skill": "jump_ground_box", "variant": "to_rl", "trial_id": i, "success": int(gap < 0.2),
                "duration_s": 2.0, "box_gap": gap, "box_offset_y": 0.0, "box_yaw": 0.0,
                "robot_x": face_x - 0.45, "robot_y": 0.0, "robot_yaw": 0.0, "failure_reason": "",
            },
        )  # fmt: skip
    table = breakdown(path, bins=3)
    gap_bins = table["box gap to platform [m]"]
    assert [s for _, _, _, s in gap_bins] == [1.0, 1.0, 0.0] and [n for _, _, n, _ in gap_bins] == [10, 10, 10]
    distance_bins = table["start distance to box face [m]"]  # 0.45 m in every row: all in the first bin
    assert distance_bins[0][0] == pytest.approx(0.45) and distance_bins[0][2] == 30
    # jump 2: its start distance is measured to the platform face
    path2 = tmp_path / "trials_jump2.csv"
    for i, distance in enumerate([0.36, 0.38, 0.40, 0.42]):
        append_trial_log(
            str(path2),
            {
                "skill": "jump_box_platform", "variant": "to_rl", "trial_id": i, "success": int(distance < 0.41),
                "duration_s": 2.0, "box_gap": C.JUMP2_BOX_GAP, "box_offset_y": 0.0, "box_yaw": 0.0,
                "robot_x": C.PLATFORM_FRONT_X - distance, "robot_y": 0.0, "robot_yaw": 0.0, "failure_reason": "",
            },
        )  # fmt: skip
    table2 = breakdown(path2, bins=2)
    assert "start distance to box face [m]" not in table2
    bins2 = table2["start distance to platform face [m]"]
    assert bins2[0][0] == pytest.approx(0.36) and [s for _, _, _, s in bins2] == [1.0, 0.5]


# --- calm front-leg landing (skills/jump/jump_from_tracking/landing.py) --------------------


def test_front_leg_joints():
    names = [C.JOINT_NAMES[i] for i in FRONT_LEG_JOINTS]
    assert names == [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in ("FL", "FR")]


def test_front_liftoff_time():
    t = np.arange(6) * 0.1
    contact = np.ones((6, 4), dtype=bool)
    assert front_liftoff_time(t, contact) == pytest.approx(0.5)  # front feet never lift: the end time
    contact[2:4, :2] = False  # front feet up from 0.2 s
    assert front_liftoff_time(t, contact) == pytest.approx(0.2)
    contact[2, 0] = True  # FL still down at 0.2 s: lift-off is when BOTH front feet are up
    assert front_liftoff_time(t, contact) == pytest.approx(0.3)


@pytest.mark.parametrize("jump", JUMPS)
def test_front_liftoff_before_landing(jump):
    track = ReferenceTrack(placeholder_reference(jump))
    assert 0.0 < track.front_liftoff_time <= track.flight_start_time < track.landing_time


def test_flight_start_time():
    t = np.arange(6) * 0.1
    contact = np.ones((6, 4), dtype=bool)
    assert flight_start_time(t, contact) == pytest.approx(0.5)  # never all off: the end time
    contact[2:4, :2] = False  # front feet up from 0.2 s
    contact[3:5, 2:] = False  # rear feet up from 0.3 s: all four off at 0.3 s
    assert flight_start_time(t, contact) == pytest.approx(0.3)


# Jump-rule scenarios (one robot, policy steps of 0.02 s; flight 0.5-0.8 s in the reference).
# A step: (time, feet[, leg touching[, fresh]]); feet: one letter per foot (FL FR RL RR):
# g on the start surface (ground), t on the target top, s touching something else (box side,
# edge, platform), - in the air.
TAKE_OFF = [(0.40, "gggg"), (0.48, "--gg"), (0.52, "----"), (0.54, "----"), (0.60, "----")]


def _jump(steps, t0=0.0):
    """(landed, real jump, reason) after each step."""
    return _run(steps, t0)[1]


def _run(steps, t0=0.0):
    """The final JumpState, and (landed, real jump, reason) after each step."""
    s = JumpState(1)
    s.reset(torch.tensor([0]), torch.tensor([t0]), flight_start=0.5, landing_time=0.8)
    out = []
    for time, feet, *rest in steps:
        leg = rest[0] if rest else False
        fresh = rest[1] if len(rest) > 1 else True

        def where(letters):
            return torch.tensor([[c in letters for c in feet]])

        contact, leg_touch = where("gts"), torch.tensor([leg])
        update_jump(s, torch.tensor([time]), contact, leg_touch, where("g"), where("t"), torch.tensor([fresh]))
        out.append((bool(s.landed[0]), bool(s.ok()[0]), int(s.reason[0])))
    return s, out


def _final(steps, t0=0.0):
    return _jump(steps, t0)[-1]


def test_real_jump():
    # front feet first (landed), all four down 0.06 s later (a real jump); RR slipping off later cancels nothing
    out = _jump(TAKE_OFF + [(0.80, "tt--"), (0.84, "tttt"), (1.00, "tttg")])
    assert [o[:2] for o in out[-3:]] == [(True, False), (True, True), (True, True)]
    assert all(o[2] == 0 for o in out)
    s = JumpState(1)  # the spread from the first touch to all four feet down
    s.reset(torch.tensor([0]), torch.tensor([0.0]), 0.5, 0.8)
    s.jumped[:], s.all_down[:], s.first_touch_t[:], s.all_down_t[:] = True, True, 0.80, 0.84
    assert float(s.landing_spread()[0]) == pytest.approx(0.04, abs=1e-6)
    # a one-step contact flicker on the ground is no flight: the real jump later still counts
    assert _final([(0.20, "gggg"), (0.22, "----"), (0.24, "gggg")] + TAKE_OFF + [(0.80, "tttt")]) == (True, True, 0)
    assert MIN_FLIGHT_STEPS == 2


@pytest.mark.parametrize(
    "steps, reason",
    [
        ([(0.40, "gggg"), (0.50, "ttgg"), (0.70, "tttg"), (0.80, "tttt")], 1),  # step-up: front feet on the box first
        # crawl: front feet on the box top, a front-foot hop off it during the rear push, then all down on the top
        ([(0.40, "gggg"), (0.50, "ttgg"), (0.54, "--gg"), (0.56, "----"), (0.58, "----"), (0.70, "tttt")], 1),
        ([(0.40, "gggg"), (0.46, "ssgg")] + TAKE_OFF[2:] + [(0.80, "tttt")], 1),  # front feet pushing on the box side
        ([(0.40, "gggg", True)] + TAKE_OFF[1:] + [(0.80, "tttt")], 2),  # kneeling / a leg on the box before take-off
        ([(0.40, "gggg"), (0.52, "----", True), (0.54, "----", True), (0.80, "tttt")], 2),  # "flight" on a knee
        # a hop on the ground first: it used up the one jump
        ([(0.20, "gggg"), (0.22, "----"), (0.24, "----"), (0.26, "gggg")] + TAKE_OFF + [(0.80, "tttt")], 3),
        (TAKE_OFF + [(0.80, "tt--"), (0.84, "ttgg")], 3),  # lunge: rear feet back on the ground
        (TAKE_OFF + [(0.80, "--s-"), (0.84, "tttt")], 3),  # a rear foot first on the box side
        (TAKE_OFF + [(0.70, "----", True), (0.80, "tttt")], 4),  # a calf on the edge during the flight
        (TAKE_OFF + [(0.80, "tt--", True), (0.84, "tttt")], 4),  # a rear calf on the edge at the landing
        (TAKE_OFF + [(0.80, "tt--"), (1.00, "tt--"), (1.20, "tttt")], 5),  # rear legs swung up much later
    ],
)
def test_no_real_jump(steps, reason):
    landed, ok, r = _final(steps)
    assert (landed, ok, r) == (False, False, reason)


def test_jump_rule_edge_cases():
    # the lunge counted as landed until the rear feet came down on the ground
    assert [o[0] for o in _jump(TAKE_OFF + [(0.80, "tt--"), (0.84, "ttgg")])[-2:]] == [True, False]
    # rear feet down just inside the window: still a real jump
    assert _final(TAKE_OFF + [(0.80, "tt--"), (0.80 + LANDING_WINDOW_S - 0.02, "tttt")]) == (True, True, 0)
    # contact data of the previous attempt (the step of a reset) is ignored
    assert _final([(0.0, "tttt", True, False)] + TAKE_OFF + [(0.80, "tttt")]) == (True, True, 0)
    # no flight at all (stands still): no rule broken, but no jump either
    assert _final([(0.40, "gggg"), (1.00, "gggg")]) == (False, False, 0)
    # starts part-way (training): the 2 cm drop at the start is no flight
    assert _final([(0.32, "----"), (0.34, "----"), (0.36, "gggg")] + TAKE_OFF + [(0.80, "tttt")], t0=0.3) == (
        True,
        True,
        0,
    )
    assert _final([(0.62, "----"), (0.80, "tttt")], t0=0.6) == (True, True, 0)  # starts inside the flight
    assert _final([(0.92, "----"), (0.94, "tttt")], t0=0.9) == (True, True, 0)  # starts after the landing
    assert _final([(0.62, "----"), (0.80, "tt--"), (0.82, "ttgg")], t0=0.6) == (False, False, 3)


def test_jump_rule_report():
    def feet(s):
        return broke_feet_of(s.bad_feet[0].tolist(), s.bad_on_start[0].tolist())

    # a hop on the ground: in the air from 0.22 s, three feet back on the ground at 0.26 s
    s, _ = _run([(0.20, "gggg"), (0.22, "----"), (0.24, "----"), (0.26, "g-gg")])
    assert float(s.flight_t[0]) == pytest.approx(0.22) and float(s.first_touch_t[0]) == pytest.approx(0.26)
    assert float(s.void_t[0]) == pytest.approx(0.26) and int(s.reason[0]) == 3
    assert feet(s) == ("FL+RL+RR", "start surface")
    s, _ = _run(TAKE_OFF + [(0.80, "-ts-")])  # FR on the top, RL first on the box side
    assert feet(s) == ("RL", "elsewhere")
    s, _ = _run([(0.40, "gggg"), (0.46, "tsgg")])  # before take-off: FL on the box top, FR on its side
    assert feet(s) == ("FL+FR", "elsewhere") and int(s.reason[0]) == 1
    assert broke_feet_of([True, False, True, False], [True, False, False, False]) == ("FL+RL", "both")
    assert broke_feet_of([False] * 4, [False] * 4) == ("", "")
    row = {"outcome": "success", "landing_spread_s": 0.0, "broke_feet": "RL+RR", "broke_where": "start surface"}
    rows = [
        {**row, "jump": "no_jump_3", "broke_at_s": 0.46, "flight_start_s": 0.40, "flight_end_s": 0.46},
        {**row, "jump": "no_jump_3", "broke_at_s": 0.50, "flight_start_s": 0.44, "flight_end_s": 0.50},
        {**row, "jump": "real_jump", "broke_at_s": -1.0, "flight_start_s": 0.54, "flight_end_s": 0.80,
         "landing_spread_s": 0.04, "broke_feet": "", "broke_where": ""},
    ]  # fmt: skip
    lines = jump_summary(rows, (0.48, 0.54, 0.82))
    assert lines[3] == "Reference: front feet up at 0.48 s, all four in the air 0.54-0.82 s (attempt times below are reference times too)"  # noqa: E501
    assert lines[4] == (
        "first touch after the flight off the target top (hop back, lunge, side) (2): broken at 0.48 s on average "
        "(0.46-0.50); that flight started at 0.42 s and ended at 0.48 s on average (2 attempts); "
        "feet RL+RR 2 (where: start surface 2)"
    )


def test_jump_category_and_summary():
    assert jump_category(True, True, False, 0) == "real_jump"
    assert jump_category(False, True, True, 3) == "no_jump_3"
    assert jump_category(False, False, False, 0) == "no_flight"
    assert jump_category(False, True, False, 0) == "unfinished"
    rows = [
        {"outcome": "success", "jump": "real_jump", "landing_spread_s": 0.04, "box_friction": 0.5},
        {"outcome": "success", "jump": "no_jump_1", "landing_spread_s": 0.0, "box_friction": 1.2},
        {"outcome": "fall_tilt", "jump": "real_jump", "landing_spread_s": 0.08, "box_friction": 1.7},
    ]
    lines = jump_summary(rows)
    assert "2/3" in lines[0] and "success after a real jump 1/3" in lines[0] and "success without one 1/3" in lines[0]
    assert lines[1] == "No real jump: foot off the start surface before take-off (step-up, crawl) 1"
    assert "mean 60 ms" in lines[2]
    assert len(lines) == 6 and lines[3].startswith("Box friction 0.00-0.75 (1 attempts): success 100.0%")
    assert lines[5].startswith("Box friction 1.50 and above (1 attempts): success 0.0%") and "falls 100.0%" in lines[5]
    assert jump_summary([]) == []


def _landing(steps, liftoff=0.3):
    """Rules "landing": ``landed`` after each step of one robot: steps of (time, feet down, feet on the target
    top[, fresh])."""
    flags = [torch.zeros(1, dtype=torch.bool) for _ in range(3)] + [torch.zeros(1, 4, dtype=torch.bool)]
    out = []
    for time, down, top, *fresh in steps:
        f = torch.tensor([fresh[0] if fresh else True])
        r = update_front_landing(*flags, torch.tensor([time]), liftoff, torch.tensor([down]), torch.tensor([top]), f)
        out.append(bool(r[0]))
    return out


def test_front_landing_flags():
    up = none = (False,) * 4
    every = (True,) * 4
    front, rear = (True, True, False, False), (False, False, True, True)
    rl, fl_rl = (False, False, True, False), (True, False, True, False)
    # a real jump: all four feet in the air, then every foot first on the top (RL first, then FL: landed);
    # RR slipping off onto the ground later cancels nothing
    jump = [(0.2, every, none), (0.35, rear, none), (0.5, up, none), (0.6, rl, rl), (0.62, fl_rl, fl_rl),
            (0.64, every, every), (0.8, every, (True, True, True, False))]  # fmt: skip
    assert _landing(jump) == [False, False, False, False, True, True, True]
    # tricks that are no jump onto the box: never landed
    assert not any(_landing([(0.1, up, none), (0.2, every, front)]))  # in the air before the planned lift-off
    assert not any(_landing([(0.35, rear, none), (0.38, every, front)]))  # a step-up: no flight
    assert not any(_landing([(0.4, up, none), (0.42, every, none), (0.44, every, front)]))  # ground hop, step-up
    assert not any(_landing([(0.5, up, none), (0.6, rl, none), (0.62, fl_rl, (True, False, False, False))]))  # side
    assert not any(_landing([(0.5, up, none, False), (0.6, front, front)]))  # contact data of the previous attempt
    # a lunge: the front feet reach the top (landed), then the rear feet come down on the ground (cancelled)
    assert _landing([(0.5, up, none), (0.6, front, front), (0.65, every, front)]) == [False, True, False]
    # not checked by these rules (the jump rule voids it): a hop back onto the ground, then a jump onto the top
    hop = [(0.2, every, none), (0.35, up, none), (0.4, up, none), (0.45, every, none),
           (0.55, up, none), (0.6, up, none), (0.7, every, every)]  # fmt: skip
    assert _landing(hop) == [False] * 6 + [True]


def test_training_rules():
    assert list(RULES) == ["jump", "landing"]
    assert check_rules("landing") == "landing"
    with pytest.raises(ValueError):
        check_rules("v7b")


def test_landing_joint_targets():
    ref = torch.zeros(2, 12)
    final = torch.arange(12, dtype=torch.float32)
    landed = torch.tensor([False, True])
    out = landing_joint_targets(ref, final, landed)
    front = list(FRONT_LEG_JOINTS)
    rear = [i for i in range(12) if i not in front]
    assert torch.equal(out[0], ref[0])  # not landed: the reference
    assert torch.equal(out[1, front], final[front])  # landed: front legs -> final pose
    assert torch.equal(out[1, rear], ref[1, rear])  # ... rear legs keep the reference
    assert torch.equal(ref, torch.zeros(2, 12))  # the input is not changed


def test_feet_stay_after_landing():
    """Feet are recorded where they first touch from the robot's front landing on; moving away costs."""
    down, down_xy = torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 4, 2)
    fresh, landed, not_landed = torch.tensor([True]), torch.tensor([True]), torch.tensor([False])
    xy = torch.tensor([[[0.5, 0.1], [0.5, -0.1], [0.1, 0.1], [0.1, -0.1]]])
    front_only = torch.tensor([[True, True, False, False]])
    # before the robot has landed nothing is recorded, even for feet that touch (on the start surface): no cost
    update_feet_down(down, down_xy, xy, front_only, not_landed, fresh)
    assert not down.any() and feet_moved_cost(down, down_xy, xy, 0.1).item() == 0.0
    # not fresh (contact data from the previous attempt): nothing either
    update_feet_down(down, down_xy, xy, front_only, landed, torch.tensor([False]))
    assert not down.any()
    # the front feet land: recorded where they are; standing still costs nothing
    update_feet_down(down, down_xy, xy, front_only, landed, fresh)
    assert down.tolist() == [[True, True, False, False]] and torch.equal(down_xy[0, :2], xy[0, :2])
    assert feet_moved_cost(down, down_xy, xy, 0.1).item() == 0.0
    # the rear feet come down later, the front feet already moved: their first spots stay recorded
    moved = xy.clone()
    moved[0, :2, 0] += 0.18  # both front feet stepped 18 cm forward
    update_feet_down(down, down_xy, moved, torch.ones(1, 4, dtype=torch.bool), landed, fresh)
    assert down.all() and torch.equal(down_xy[0, :2], xy[0, :2]) and torch.equal(down_xy[0, 2:], moved[0, 2:])
    step = 1.0 - math.exp(-(0.18**2) / 0.1**2)
    assert feet_moved_cost(down, down_xy, moved, 0.1).item() == pytest.approx(2 * step / 4, rel=1e-5)
    # "landed" cancelled later (a bad first touch): the recorded spots stay
    kept = down_xy.clone()
    update_feet_down(down, down_xy, moved + 1.0, torch.ones(1, 4, dtype=torch.bool), not_landed, fresh)
    assert down.all() and torch.equal(down_xy, kept)
    # a small slip costs little; the cost never goes above 1
    slip = xy.clone()
    slip[0, :, 0] += 0.03
    assert feet_moved_cost(down, down_xy, slip, 0.1).item() < 0.1
    assert feet_moved_cost(down, down_xy, xy + 10.0, 0.1).item() == pytest.approx(1.0)


def test_rear_hop():
    """Only both rear feet up while a front foot is down, before the flight, adds up (one row per case)."""
    dt = C.POLICY_DT
    contact = torch.tensor(
        [
            [True, True, False, False],  # rear hop
            [True, False, False, False],  # rear hop, one front foot down
            [True, True, True, False],  # one rear foot up: a step, not a hop
            [False, False, False, False],  # all four up: a flight, not a rear hop
            [True, True, False, False],  # rear hop, but not before the flight
        ]
    )
    before = torch.tensor([True, True, True, True, False])
    air = torch.zeros(5)
    for _ in range(3):
        update_rear_hop(air, before, contact, dt)
    assert air.tolist() == pytest.approx([3 * dt, 3 * dt, 0.0, 0.0, 0.0])


# --- motion measures (eval.py --motion) ------------------------------------------------------


def test_anchor_shift():
    track = ReferenceTrack(_simple_reference())  # planned: start (0, 0), landing at (0.2, 0), target point (0, 0)
    # robot starts 0.1 m farther back than planned, target where planned: 0.1 m more to travel, forward
    back = Anchor(torch.tensor([[-0.1, 0.0]]), torch.tensor([0.0]), torch.tensor([[0.0, 0.0]]), torch.tensor([0.0]))
    assert torch.allclose(track.anchor_shift(back), torch.tensor([[0.1, 0.0]]), atol=1e-6)
    # robot at (1, 2) facing +y, target at (5, 5): landing from the start (1, 2.2), from the target (5.2, 5);
    # the difference (4.2, 2.8) in the robot's frame is 2.8 m forward (+y) and 4.2 m to its right (+x)
    turned = Anchor(
        torch.tensor([[1.0, 2.0]]), torch.tensor([math.pi / 2]), torch.tensor([[5.0, 5.0]]), torch.tensor([0.0])
    )
    assert torch.allclose(track.anchor_shift(turned), torch.tensor([[2.8, -4.2]]), atol=1e-5)
    s2 = track.at_anchored(torch.tensor([0.2]), turned)  # unchanged by the refactor (test_reference_anchoring)
    assert torch.allclose(s2.base_pos, torch.tensor([[5.2, 5.0, 0.3]]), atol=1e-6)


def test_front_leg_errors():
    assert [C.JOINT_NAMES[i] for i in FRONT_LEFT_JOINTS] == ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"]
    assert [C.JOINT_NAMES[i] for i in FRONT_RIGHT_JOINTS] == ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]
    assert REAR_FEET == (2, 3)
    final = torch.zeros(12)
    final[FRONT_LEFT_JOINTS[1]], final[FRONT_LEFT_JOINTS[2]] = 3.0, 4.0  # left thigh and calf off
    final[C.JOINT_NAMES.index("RL_thigh_joint")] = 9.0  # a rear joint does not count
    err = front_leg_errors(torch.zeros(1, 12), final)
    assert torch.allclose(err, torch.tensor([[5.0, 0.0]]))
    assert forward_of(torch.tensor([[0.0, 1.0]]), torch.tensor([math.pi / 2])).item() == pytest.approx(1.0)


def test_motion_log():
    xy0 = torch.zeros(2, 2, 2)  # 2 robots, rear feet (RL, RR) at the origin, both facing +x
    log = MotionLog(xy0, torch.zeros(2), window_end=0.12, dt=0.05)

    def step(time, active, dx0, rear_down0, landed, err0, legs, edge0, top0, calf0, feet0=None, contact0=None):
        xy = xy0.clone()  # robot 1 stands still
        xy[0, :, 0] = dx0
        down = torch.tensor([[rear_down0, rear_down0], [True, True]])
        feet = torch.zeros(2, 4, 2)
        if feet0 is not None:
            feet[0] = torch.tensor(feet0)
        contact = torch.tensor([contact0 or [True] * 4, [True] * 4])
        log.update(
            torch.tensor(active), torch.full((2,), time), xy, down, torch.tensor(landed),
            torch.tensor([err0, [0.0, 0.0]]), leg_touch=torch.tensor(legs),
            rear_edge=torch.tensor([edge0, [0.0, 0.0]]), rear_on_top=torch.tensor([top0, [True, True]]),
            rear_calf_clear=torch.tensor([calf0, [0.0, 0.0]]), feet_xy=feet, feet_contact=contact,
        )  # fmt: skip

    no, near = [[False, False], [False, False]], [0.001, 0.001]  # calves near the edge before landing: not counted
    step(0.05, [True, True], 0.03, False, [False, False], [9.0, 9.0], no, [9.0, 9.0], [True, True], near)  # hop
    step(0.10, [True, True], 0.05, True, [False, False], [9.0, 9.0], no, [9.0, 9.0], [True, True], near)  # 5 cm on
    # after the window (travel is kept); robot 0's front feet land, its rear feet are down (recorded now:
    # RL short of the edge, RR on the top) and a rear calf touches
    # feet (FL, FR, RL, RR): FL, RL, RR touch now; FR is still in the air
    rear_calf = [[False, True], [False, False]]
    feet, contact = [[0.10, 0.0], [0.30, 0.0], [0.0, 0.0], [0.0, 0.0]], [True, False, True, True]
    step(0.15, [True, True], 0.50, True, [True, False], [0.4, 0.1], rear_calf, [-0.02, 0.04], [False, True],
         [0.06, 0.04], feet, contact)  # fmt: skip
    # robot 1 finished: not counted; robot 0's rear feet keep their first touch, calf clearances their minimum;
    # FL slides 3 cm while down, FR touches (first touch here), RL is lifted and moved 4 cm (a step, no slide)
    legs = [[False, True], [True, True]]
    feet, contact = [[0.13, 0.0], [0.30, 0.05], [0.04, 0.0], [0.0, 0.0]], [True, True, False, True]
    step(0.20, [True, False], 0.50, True, [True, True], [0.2, 0.1], legs, [0.05, 0.06], [True, True],
         [0.03, 0.05], feet, contact)  # fmt: skip
    r = {k: v.tolist() for k, v in log.results().items()}
    assert r["rear_air_s"] == pytest.approx([0.05, 0.0])
    assert r["rear_travel_m"] == pytest.approx([0.05, 0.0])
    assert r["landed"] == [1.0, 0.0]
    assert r["fl_err_mean"] == pytest.approx([0.3, 0.0]) and r["fr_err_mean"] == pytest.approx([0.1, 0.0])
    assert r["fl_err_max"] == pytest.approx([0.4, 0.0]) and r["fr_err_max"] == pytest.approx([0.1, 0.0])
    assert r["front_leg_touch_s"] == pytest.approx([0.0, 0.0])
    assert r["rear_leg_touch_s"] == pytest.approx([0.1, 0.0])
    assert r["rl_edge_m"] == pytest.approx([-0.02, math.nan], nan_ok=True)  # robot 1 never landed: nan
    assert r["rr_edge_m"] == pytest.approx([0.04, math.nan], nan_ok=True)
    assert r["rl_on_top"] == [0.0, 0.0] and r["rr_on_top"] == [1.0, 0.0]
    assert r["rl_calf_clear_m"] == pytest.approx([0.03, math.nan], nan_ok=True)
    assert r["rr_calf_clear_m"] == pytest.approx([0.04, math.nan], nan_ok=True)
    slid = [r[f"{f}_slide_m"][0] for f in ("fl", "fr", "rl", "rr")]
    moved = [r[f"{f}_net_m"][0] for f in ("fl", "fr", "rl", "rr")]
    assert slid == pytest.approx([0.03, 0.0, 0.0, 0.0], abs=1e-6)
    assert moved == pytest.approx([0.03, 0.0, 0.04, 0.0], abs=1e-6)
    assert all(math.isnan(r[f"{f}_slide_m"][1]) for f in ("fl", "fr", "rl", "rr"))  # robot 1 never landed


def test_take_off_log():
    log = TakeOffLog(torch.tensor([0.0, math.pi / 2]), until=0.32)  # robot 0 faces +x, robot 1 faces +y

    def step(time, active, z, vel, lift):
        log.update(torch.tensor(active), torch.full((2,), time), torch.tensor(z), torch.tensor(vel), torch.tensor(lift))

    step(0.1, [True, True], [0.30, 0.30], [[0.5, 0.0, 1.0], [0.0, 0.5, 0.5]], [[-0.3, -0.3], [-0.3, -0.3]])
    step(0.2, [True, True], [0.45, 0.40], [[1.5, 0.0, 2.0], [0.0, 1.0, 0.4]], [[0.05, -0.02], [-0.1, -0.1]])
    # robot 1 finished: not counted
    step(0.3, [True, False], [0.50, 0.90], [[1.4, 0.0, 1.0], [0.0, 9.0, 9.0]], [[0.08, 0.03], [0.5, 0.5]])
    # after `until`: not counted
    step(0.35, [True, True], [0.90, 0.90], [[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], [[0.5, 0.5], [0.5, 0.5]])
    r = {k: v.tolist() for k, v in log.results().items()}
    assert r["take_off_up_mps"] == pytest.approx([2.0, 0.5])
    assert r["take_off_forward_mps"] == pytest.approx([1.5, 0.5], abs=1e-6)  # along each start heading
    assert r["take_off_t_s"] == pytest.approx([0.2, 0.1])
    assert r["base_peak_m"] == pytest.approx([0.5, 0.4])
    assert r["rear_feet_peak_m"] == pytest.approx([0.03, -0.1])  # the lower rear foot counts
    never = TakeOffLog(torch.zeros(1), until=0.3).results()
    assert all(math.isnan(v.item()) for v in never.values())


def test_reference_take_off():
    t = np.round(np.arange(0.0, 1.0 + 1e-9, 0.02), 6)
    z = np.where(t <= 0.5, 0.3 + t, 0.8)  # up at 1 m/s until 0.5 s, then level at 0.8 m
    contact = np.ones((len(t), 4), dtype=bool)
    contact[(t > 0.2) & (t < 0.6)] = False  # flight 0.2-0.6 s: landing at 0.6 s, counted up to 0.7 s
    ref = JumpReference(
        t=t,
        base_pos=np.stack([2.0 * t, np.zeros_like(t), z], axis=1),  # forward at 2 m/s
        base_quat=np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1)),
        joint_pos=np.tile(C.DEFAULT_JOINT_POS, (len(t), 1)),
        foot_contact=contact,
    )
    r = reference_take_off(ReferenceTrack(ref, jump="ground_to_box"), "ground_to_box", foot_radius=0.02)
    assert r["take_off_up_mps"] == pytest.approx(1.0, abs=1e-4)
    assert r["take_off_forward_mps"] == pytest.approx(2.0, abs=1e-4)
    assert 0.0 <= r["take_off_t_s"] < 0.5
    assert r["base_peak_m"] == pytest.approx(0.8, abs=1e-6)
    # level body at the default pose: the lower rear foot is a fixed distance below the base
    q = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float64).unsqueeze(0)
    below = foot_positions_base(q)[0, list(REAR_FEET), 2].min().item()
    top = C.BOX_TARGET_POS[2] + C.BOX_SIZE[2] / 2
    assert r["rear_feet_peak_m"] == pytest.approx(0.8 + below - top - 0.02, abs=1e-5)


def test_take_off_summary():
    rows = [
        {"take_off_up_mps": up, "take_off_forward_mps": 1.0, "take_off_t_s": 0.5, "base_peak_m": 0.6,
         "rear_feet_peak_m": lift}
        for up, lift in ((1.5, -0.02), (1.7, 0.04), (math.nan, math.nan))
    ]  # fmt: skip
    plan = {"take_off_up_mps": 1.87, "take_off_forward_mps": 1.4, "take_off_t_s": 0.54, "base_peak_m": 0.65,
            "rear_feet_peak_m": 0.08}  # fmt: skip
    lines = take_off_summary(rows, plan)
    assert len(lines) == 2
    assert "(2 attempts" in lines[0]  # the nan row is skipped
    assert "largest upward base speed 1.60 m/s (1.50 to 1.70; plan 1.87)" in lines[0]
    assert "above the target top 1.00 cm (-2.00 to 4.00; plan 8.00)" in lines[1]
    assert lines[1].endswith("both rear feet above the top at once in 1/2")
    assert take_off_summary(rows[2:]) == []


def _pitch_xyzw(pitch: float) -> list[float]:
    """(x, y, z, w) of a rotation by pitch [rad] about +y (> 0: nose down)."""
    return [0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)]


def test_flight_pose():
    q = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float64).repeat(2, 1)
    q[1, list(REAR_THIGHS)] = torch.tensor([1.2, 1.4], dtype=torch.float64)
    p = flight_pose(torch.tensor([_pitch_xyzw(0.0), _pitch_xyzw(0.3)], dtype=torch.float64), q)
    assert p["pitch"].tolist() == pytest.approx([0.0, 0.3])
    assert p["rear_thigh"][1].item() == pytest.approx(1.3)  # mean of left and right
    assert p["rear_calf"][1].item() == pytest.approx(q[1, list(REAR_CALVES)].mean().item())
    assert p["rear_joints"].shape == (2, 4)
    # level body, default pose: the rear feet are as high as in the base frame, relative to the front feet
    feet_z = foot_positions_base(q[:1])[0, :, 2]
    assert p["rear_over_front"][0].item() == pytest.approx((feet_z[2:].mean() - feet_z[:2].mean()).item(), abs=1e-9)
    nose_down = flight_pose(torch.tensor([_pitch_xyzw(0.3)], dtype=torch.float64), q[:1])
    assert nose_down["rear_over_front"].item() > p["rear_over_front"][0].item() + 0.05  # the rear end goes up


def test_flight_log():
    log = FlightLog(2, start=0.2, end=0.4)

    def pose(pitch, over, thigh, calf):
        th, ca = torch.tensor(thigh), torch.tensor(calf)
        return {
            "pitch": torch.tensor(pitch),
            "rear_over_front": torch.tensor(over),
            "rear_thigh": th,
            "rear_calf": ca,
            "rear_joints": torch.stack((th, th, ca, ca), dim=-1),
        }

    def step(time, active, robot, plan):
        log.update(torch.tensor(active), torch.full((2,), time), pose(*robot), pose(*plan))

    big = ([9.0, 9.0], [9.0, 9.0], [9.0, 9.0], [9.0, 9.0])
    step(0.1, [True, True], big, big)  # before the window: not counted
    step(0.2, [True, True], ([0.1, -0.2], [0.05, -0.1], [1.0, 0.5], [-1.2, -1.0]),
         ([0.0, -0.1], [0.0, 0.0], [0.9, 0.5], [-1.2, -1.3]))  # fmt: skip
    # robot 1 finished: not counted
    step(0.3, [True, False], ([0.3, 9.0], [0.02, 9.0], [1.5, 9.0], [-1.0, 9.0]),
         ([0.1, 0.0], [0.0, 0.0], [1.0, 0.0], [-1.1, 0.0]))  # fmt: skip
    step(0.45, [True, True], big, big)  # after the window: not counted
    r = {k: v.tolist() for k, v in log.results().items()}
    deg = 180.0 / math.pi
    assert r["flight_pitch_max_deg"] == pytest.approx([0.3 * deg, -0.2 * deg])
    assert r["flight_pitch_min_deg"] == pytest.approx([0.1 * deg, -0.2 * deg])
    assert r["flight_rear_over_front_max_m"] == pytest.approx([0.05, -0.1])
    assert r["flight_rear_thigh_max_rad"] == pytest.approx([1.5, 0.5])
    assert r["flight_rear_thigh_min_rad"] == pytest.approx([1.0, 0.5])
    assert r["flight_rear_calf_max_rad"] == pytest.approx([-1.0, -1.0])
    assert r["flight_rear_calf_min_rad"] == pytest.approx([-1.2, -1.0])
    assert r["flight_pitch_err_mean_deg"] == pytest.approx([0.15 * deg, 0.1 * deg])
    assert r["flight_pitch_err_max_deg"] == pytest.approx([0.2 * deg, 0.1 * deg])
    assert r["flight_rear_joint_err_mean_rad"] == pytest.approx([0.3, 0.3])  # worst joint: (0.1 + 0.5) / 2; 0.3
    assert r["flight_rear_joint_err_max_rad"] == pytest.approx([0.5, 0.3])
    never = FlightLog(1, start=0.2, end=0.4).results()
    assert all(math.isnan(v.item()) for v in never.values())


def _flight_track() -> ReferenceTrack:
    """A plan with its flight from 0.22 s (all feet up) to the landing at 0.6 s, pitch = t - 0.4 [rad], default pose."""
    t = np.round(np.arange(0.0, 1.0 + 1e-9, 0.02), 6)
    contact = np.ones((len(t), 4), dtype=bool)
    contact[(t > 0.2) & (t < 0.6)] = False
    ref = JumpReference(
        t=t,
        base_pos=np.stack([t, np.zeros_like(t), np.full_like(t, 0.3)], axis=1),
        base_quat=np.array([_pitch_xyzw(x - 0.4) for x in t]),
        joint_pos=np.tile(C.DEFAULT_JOINT_POS, (len(t), 1)),
        foot_contact=contact,
    )
    return ReferenceTrack(ref, jump="ground_to_box")


def test_reference_flight():
    track = _flight_track()
    assert flight_window(track) == pytest.approx((0.22 - FLIGHT_MARGIN_S, 0.6 + FLIGHT_MARGIN_S))
    r = reference_flight(track)
    deg = 180.0 / math.pi
    # samples inside 0.17-0.65 s: 0.18 ... 0.64
    assert r["flight_pitch_max_deg"] == pytest.approx(0.24 * deg, abs=1e-3)
    assert r["flight_pitch_min_deg"] == pytest.approx(-0.22 * deg, abs=1e-3)
    thigh = float(np.mean([C.DEFAULT_JOINT_POS[i] for i in REAR_THIGHS]))
    assert r["flight_rear_thigh_max_rad"] == pytest.approx(thigh)
    assert r["flight_rear_thigh_min_rad"] == pytest.approx(thigh)
    assert not any("_err_" in key for key in r)


def test_flight_pose_score():
    track = _flight_track()  # at t = 0.4 s the plan is level (pitch 0) in the default pose
    q = torch.tensor(C.DEFAULT_JOINT_POS, dtype=torch.float32).repeat(5, 1)
    rear = list(REAR_THIGHS + REAR_CALVES)
    q[2, rear] += 1.0  # every rear thigh/calf 1 rad off
    q[3, :4] += 0.5  # the hips are not part of the score
    quat = torch.tensor([_pitch_xyzw(0.0), _pitch_xyzw(0.35), _pitch_xyzw(0.0), _pitch_xyzw(0.0), _pitch_xyzw(0.0)])
    time = torch.tensor([0.4, 0.4, 0.4, 0.4, 0.1])  # the last one is before the flight window
    s = flight_pose_score(time, track, quat, q, std_pitch=0.35, std_rear=1.0)
    e = math.exp(-1.0)
    assert s.tolist() == pytest.approx([1.0, 0.5 * e + 0.5, 0.5 + 0.5 * e, 1.0, 0.0], abs=1e-5)


def test_flight_summary():
    keys = ("flight_pitch_max_deg", "flight_pitch_min_deg", "flight_rear_over_front_max_m", "flight_rear_thigh_max_rad",
            "flight_rear_thigh_min_rad", "flight_rear_calf_max_rad", "flight_rear_calf_min_rad",
            "flight_pitch_err_mean_deg", "flight_pitch_err_max_deg", "flight_rear_joint_err_mean_rad",
            "flight_rear_joint_err_max_rad")  # fmt: skip
    rows = [dict.fromkeys(keys, 1.0), dict.fromkeys(keys, 3.0), dict.fromkeys(keys, math.nan)]
    plan = {k: 0.5 for k in keys if "_err_" not in k}
    lines = flight_summary(rows, plan)
    assert len(lines) == 3
    assert "(2 attempts" in lines[0]  # the nan row is skipped
    assert "most nose-down pitch 2.0 deg (1.0 to 3.0; plan 0.5)" in lines[0]
    assert "rear feet above the front feet at most 200.0 cm (100.0 to 300.0; plan 50.0)" in lines[0]
    assert "thigh highest 2.00 (1.00 to 3.00; plan 0.50)" in lines[1]
    assert "pitch mean 2.0 deg (1.0 to 3.0)" in lines[2]  # errors: no plan value
    assert flight_summary(rows[2:]) == []


def test_roll_pitch_of():
    roll, pitch = M.roll_pitch_of(torch.tensor([[0.0, math.sin(0.15), 0.0, math.cos(0.15)]]))  # 0.3 rad about +y
    assert pitch.item() == pytest.approx(0.3) and roll.item() == pytest.approx(0.0, abs=1e-7)
    roll, pitch = M.roll_pitch_of(torch.tensor([[math.sin(0.1), 0.0, 0.0, math.cos(0.1)]]))  # 0.2 rad about +x
    assert roll.item() == pytest.approx(0.2) and pitch.item() == pytest.approx(0.0, abs=1e-7)


def test_end_pose():
    # jump 1: box turned 30 deg; the robot 5 cm behind and 2 cm left of its center (box frame), turned 5 deg more
    yaw = torch.tensor([math.radians(30.0)])
    box_pos, box_quat = torch.tensor([[1.6, 0.1, C.BOX_SIZE[2] / 2]]), M.quat_from_yaw(yaw)
    base = box_pos + M.quat_rotate(box_quat, torch.tensor([[-0.05, 0.02, 0.0]]))
    base[:, 2] = C.BOX_SIZE[2] + 0.30
    q = torch.arange(12, dtype=torch.float32).unsqueeze(0)
    e = end_pose("ground_to_box", base, M.quat_from_yaw(yaw + math.radians(5.0)), q, box_pos, box_quat)
    assert e["end_x_m"].item() == pytest.approx(-0.05, abs=1e-5) and e["end_y_m"].item() == pytest.approx(0.02, abs=1e-5)
    assert e["end_z_m"].item() == pytest.approx(0.30, abs=1e-5) and e["end_yaw_deg"].item() == pytest.approx(5.0, abs=1e-3)
    assert e["end_pitch_deg"].item() == pytest.approx(0.0, abs=1e-4)
    assert [e[f"q_{n}"].item() for n in C.JOINT_NAMES] == list(range(12))
    # jump 2: measured from the middle of the platform's front edge, at its top, +x
    e = end_pose("box_to_platform", torch.tensor([[2.3, -0.1, 0.8]]), IDENTITY, q, box_pos, box_quat)
    assert e["end_x_m"].item() == pytest.approx(0.3, abs=1e-5) and e["end_y_m"].item() == pytest.approx(-0.1, abs=1e-5)
    assert e["end_z_m"].item() == pytest.approx(0.8 - C.PLATFORM_SIZE[2], abs=1e-5)


def test_end_pose_summary():
    def row(outcome, jump, x):
        return {"trial_id": 0, "outcome": outcome, "jump": jump, "end_x_m": x, "end_y_m": 0.0, "end_z_m": 0.3,
                "end_yaw_deg": 0.0, "end_roll_deg": 0.0, "end_pitch_deg": 0.0, "q_FL_hip_joint": 0.1}  # fmt: skip

    rows = [row("success", "real_jump", x) for x in (-0.1, 0.0, 0.1)]
    rows += [row("success", "no_jump_1", 0.5), row("fall_contact", "real_jump", 0.9)]  # not counted
    stats, lines = end_pose_summary(rows)
    assert stats["end_x_m"]["min"] == pytest.approx(-0.1) and stats["end_x_m"]["max"] == pytest.approx(0.1)
    assert stats["end_x_m"]["mean"] == pytest.approx(0.0) and stats["q_FL_hip_joint"]["mean"] == pytest.approx(0.1)
    assert "3 successes" in lines[0] and len(lines) == 4
    assert end_pose_summary(rows[3:]) == ({}, ["End pose: no success after a real jump"])


def test_knee_positions():
    q = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float64).unsqueeze(0)
    q = torch.cat([q, q + 0.3 * torch.randn(3, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(0))])
    knees, feet = leg_points_base(q)
    assert torch.allclose(feet, foot_positions_base(q))
    g = go2_geometry()
    assert torch.allclose(torch.linalg.norm(feet - knees, dim=-1), torch.full((4, 4), g.calf_length, dtype=q.dtype))
    # rear legs at the default pose: the knee points back, so it is behind and above the foot
    rl = C.JOINT_NAMES.index("RL_hip_joint")
    assert knees[0, rl, 0] < feet[0, rl, 0] and knees[0, rl, 2] > feet[0, rl, 2]
    pos, quat = torch.tensor([[1.0, 2.0, 0.3]], dtype=q.dtype), _yaw_quat(0.5).to(q.dtype)
    d_world = knee_positions(pos, quat, q[:1]) - foot_positions(pos, quat, q[:1])
    assert torch.allclose(torch.linalg.norm(d_world, dim=-1), torch.linalg.norm(knees[:1] - feet[:1], dim=-1))


def test_calf_edge_clearance():
    box = torch.tensor([[1.0, 0.0, 0.125]])  # near top edge at x = 0.7, z = 0.25
    knee = torch.tensor([[[0.6, 0.0, 0.30], [0.73, 0.0, 0.35]]])
    foot = torch.tensor([[[0.8, 0.0, 0.30], [0.73, 0.0, 0.29]]])
    # level calf 5 cm above the edge; upright calf 3 cm inside, its lowest point 4 cm above the top
    d = calf_edge_clearance("ground_to_box", knee, foot, box, _yaw_quat(0.0))
    assert torch.allclose(d, torch.tensor([[0.05, 0.05]]), atol=1e-6)
    x = C.PLATFORM_FRONT_X  # jump 2: the platform's front top edge (x, 0.5 m)
    knee, foot = torch.tensor([[[x - 0.03, 0.0, 0.6]]]), torch.tensor([[[x - 0.03, 0.0, 0.54]]])
    d = calf_edge_clearance("box_to_platform", knee, foot, box, _yaw_quat(0.0))
    assert d.item() == pytest.approx(0.05, abs=1e-6)


def test_inside_near_edge():
    assert LEG_BODIES[1] == ("RL_thigh", "RL_calf", "RR_thigh", "RR_calf")
    box = torch.tensor([[1.0, 0.0, 0.125]])  # near edge at x = 0.7
    feet = torch.tensor([[[0.75, 0.0, 0.3], [0.65, 0.1, 0.3]]])
    d = inside_near_edge("ground_to_box", feet, box, _yaw_quat(0.0))
    assert torch.allclose(d, torch.tensor([[0.05, -0.05]]), atol=1e-6)  # 5 cm inside, 5 cm short
    # box turned 90 deg: its forward axis is +y, so its near edge is at y = -0.3
    d = inside_near_edge("ground_to_box", torch.tensor([[[1.0, -0.2, 0.3]]]), box, _yaw_quat(math.pi / 2))
    assert d.item() == pytest.approx(0.1, abs=1e-6)
    foot = torch.tensor([[[C.PLATFORM_FRONT_X + 0.07, 0.0, 0.6]]])  # the platform face is fixed
    assert inside_near_edge("box_to_platform", foot, box, _yaw_quat(0.0)).item() == pytest.approx(0.07, abs=1e-6)


def test_motion_summary():
    nan = math.nan
    rows = [
        {"shift_forward_m": s, "rear_travel_m": 0.5 * s, "rear_air_s": 0.02, "landed": 1.0,
         "fl_err_mean": 0.6, "fr_err_mean": 0.2, "fl_err_max": 1.0, "fr_err_max": 0.3,
         "front_leg_touch_s": 0.0, "rear_leg_touch_s": 0.1 if s > 0 else 0.0,
         "rl_edge_m": s, "rr_edge_m": nan if s < 0 else 0.05, "rl_on_top": float(s > 0), "rr_on_top": 1.0,
         "rl_calf_clear_m": {-0.1: 0.06, 0.0: 0.05, 0.1: 0.02}[s], "rr_calf_clear_m": 0.08,
         "fl_slide_m": 0.01, "fr_slide_m": 0.01, "fl_net_m": 0.02, "fr_net_m": 0.02,
         "rl_slide_m": 0.03 if s > 0 else 0.01, "rr_slide_m": 0.03 if s > 0 else 0.01,
         "rl_net_m": 0.05 if s > 0 else 0.01, "rr_net_m": 0.05 if s > 0 else 0.01}
        for s in (-0.1, 0.0, 0.1)
    ]  # fmt: skip
    lines = motion_summary(rows)
    assert len(lines) == 10  # front legs, kicks, thigh/calf, rear feet, rear calves, feet, 3 shift groups, correlation
    assert "left mean 0.60, max 1.00 | right mean 0.20, max 0.30" in lines[0]
    assert lines[1].endswith("left 3/3, right 0/3, both 0/3")  # left peaks 1.0 > 0.8 rad, right 0.3
    assert lines[2].endswith("front 0/3, rear 1/3 (100 ms on average when it happens)")
    # 5 rear feet touched (one nan skipped): edges -10, 0, 5, 10, 5 cm
    assert lines[3].endswith(
        "(5 feet): inside the near edge mean 2.0 cm, lowest -10.0 cm, short of the edge 1/5, on the target top 3/5"
    )
    # closer rear calf per attempt: 6, 5, 2 cm; the 2 cm attempt is the one with a rear touch
    assert lines[4].endswith(
        "mean 4.3 cm, lowest 2.0 cm; attempts with a rear thigh/calf touch 2.0 cm (1/3), without 5.5 cm (2/3)"
    )
    assert lines[5].endswith(
        "front feet slid 1.0 cm (largest 1.0), moved 2.0 cm in all (largest 2.0); "
        "rear feet slid 1.7 cm (largest 3.0), moved 2.3 cm in all (largest 5.0)"
    )
    assert "moved forward 5.0 cm" in lines[8]
    assert lines[9].endswith("1.00")


# --- mirror image (training with mirrored samples) ----------------------------------------


def _mirror_quat(q: torch.Tensor) -> torch.Tensor:  # reflection y -> -y of an orientation
    return q * torch.tensor([-1.0, 1.0, -1.0, 1.0])


def test_mirror_joints():
    q0 = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float32)
    assert torch.allclose(mirror_joints(q0), q0)  # the default pose is its own mirror image
    x = torch.randn(5, 12)
    assert torch.allclose(mirror_joints(mirror_joints(x)), x)  # mirroring twice changes nothing
    m = mirror_joints(torch.arange(12, dtype=torch.float32).unsqueeze(0))[0]
    i = C.JOINT_NAMES.index
    assert m[i("FL_hip_joint")] == -i("FR_hip_joint")  # hips: other side, sign flipped
    assert m[i("RR_thigh_joint")] == i("RL_thigh_joint")  # thighs and calves: other side
    assert m[i("FR_calf_joint")] == i("FL_calf_joint")


def test_mirror_obs_matches_mirrored_scene():
    """The observation of the mirrored scene (everything reflected y -> -y) = mirror_obs of the original."""
    track = ReferenceTrack(placeholder_reference("ground_to_box"), jump="ground_to_box")
    g = torch.Generator().manual_seed(0)

    def rnd(*shape):
        return torch.randn(*shape, generator=g)

    def turn(yaw, pitch, roll):
        rq = torch.tensor([[math.sin(roll / 2), 0.0, 0.0, math.cos(roll / 2)]])
        return M.quat_mul(M.quat_mul(_yaw_quat(yaw), _pitch_quat(pitch)), rq)

    flip = torch.tensor([1.0, -1.0, 1.0])
    scene = dict(
        time=torch.tensor([0.45]),
        base_pos=torch.tensor([[0.9, 0.12, 0.35]]), base_quat=turn(0.3, -0.2, 0.15),
        base_lin_vel=rnd(1, 3), base_ang_vel=rnd(1, 3),
        joint_pos=torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float32) + 0.3 * rnd(1, 12),
        joint_vel=rnd(1, 12), last_action=rnd(1, 12),
        box_pos=torch.tensor([[1.6, -0.08, 0.125]]), box_quat=_yaw_quat(0.2),
    )  # fmt: skip
    anchor = Anchor(torch.tensor([[0.95, 0.1]]), torch.tensor([0.25]), torch.tensor([[1.65, -0.07]]), torch.tensor([0.2]))
    mirrored = dict(
        time=scene["time"],
        base_pos=scene["base_pos"] * flip, base_quat=_mirror_quat(scene["base_quat"]),
        base_lin_vel=scene["base_lin_vel"] * flip, base_ang_vel=-scene["base_ang_vel"] * flip,  # an axis
        joint_pos=mirror_joints(scene["joint_pos"]), joint_vel=mirror_joints(scene["joint_vel"]),
        last_action=mirror_joints(scene["last_action"]),
        box_pos=scene["box_pos"] * flip, box_quat=_mirror_quat(scene["box_quat"]),
    )  # fmt: skip
    anchor_m = Anchor(anchor.start_xy * flip[:2], -anchor.start_yaw, anchor.target_xy * flip[:2], -anchor.target_yaw)
    o = jump_observation(track=track, anchor=anchor, **scene)
    o_m = jump_observation(track=track, anchor=anchor_m, **mirrored)
    assert not torch.allclose(o, o_m, atol=1e-3)  # the scene is not symmetric itself
    assert torch.allclose(mirror_obs(o), o_m, atol=1e-5)
    assert torch.allclose(mirror_obs(mirror_obs(o)), o)


def test_augment_with_mirror():
    tensordict = pytest.importorskip("tensordict")  # installed with rsl_rl
    obs, act = torch.randn(3, OBS_DIM), torch.randn(3, 12)
    td = tensordict.TensorDict({"policy": obs}, batch_size=[3])
    out_obs, out_act = augment_with_mirror(env=None, obs=td, actions=act)
    assert out_obs.batch_size[0] == 6 and out_act.shape == (6, 12)
    assert torch.equal(out_obs["policy"][:3], obs) and torch.allclose(out_obs["policy"][3:], mirror_obs(obs))
    assert torch.equal(out_act[:3], act) and torch.allclose(out_act[3:], mirror_joints(act))
    assert augment_with_mirror(obs=None, actions=act)[0] is None  # rsl_rl's mirror loss passes one at a time
    assert augment_with_mirror(obs=td, actions=None)[1] is None
    assert torch.equal(td["policy"], obs)  # the input is not changed


@pytest.mark.parametrize("jump", JUMPS)
def test_reference_mirror_symmetric(jump):
    ref = placeholder_reference(jump)
    assert reference_is_mirror_symmetric(ref)
    sideways = placeholder_reference(jump)
    sideways.base_pos[:, 1] += 0.05  # body path off the middle
    assert not reference_is_mirror_symmetric(sideways)
    one_hip = placeholder_reference(jump)
    one_hip.joint_pos[:, C.JOINT_NAMES.index("FL_hip_joint")] += 0.2  # one leg spread out
    assert not reference_is_mirror_symmetric(one_hip)
    one_foot = placeholder_reference(jump)
    one_foot.foot_contact[5, 0] = not one_foot.foot_contact[5, 0]  # FL alone up or down
    assert not reference_is_mirror_symmetric(one_foot)


# --- skill wrapper -------------------------------------------------------------------------


def test_skill(tmp_path):
    ref_path = tmp_path / "reference.npz"
    placeholder_reference("ground_to_box").save(str(ref_path))
    net = torch.nn.Linear(OBS_DIM, C.NUM_JOINTS)
    torch.nn.init.zeros_(net.weight)
    torch.nn.init.zeros_(net.bias)
    policy_path = tmp_path / "policy.pt"
    torch.jit.script(net).save(str(policy_path))

    skill = JumpTrackingSkill("ground_to_box", policy_path=policy_path, reference_path=ref_path)
    assert skill.name == "jump_ground_box"
    track = skill.policy.track
    start, end = track.at(torch.zeros(1)), track.at(torch.tensor([track.duration]))

    def state(sample, time: float, quat=None) -> TaskState:
        return TaskState(
            base_pos=sample.base_pos[0].numpy().astype(float),
            base_quat=(sample.base_quat if quat is None else quat)[0].numpy().astype(float),
            joint_pos=sample.joint_pos[0].numpy().astype(float),
            box_pos=np.array(C.BOX_TARGET_POS, dtype=float),
            time=time,
        )

    skill.reset(state(start, 0.0))
    action = skill.act(state(start, 0.0))
    assert action.shape == (C.NUM_JOINTS,) and np.allclose(action, 0.0)
    assert skill.status(state(start, 0.0)) == SkillStatus.RUNNING
    assert skill.status(state(start, 0.1, quat=_pitch_quat(math.radians(70)))) == SkillStatus.FAILURE

    # landed on the box and still: SUCCESS exactly when the conditions have held long enough
    skill.reset(state(start, 0.0))
    results = [skill.status(state(end, track.duration + k * C.POLICY_DT)) for k in range(settle_steps())]
    assert results[-1] == SkillStatus.SUCCESS and all(r == SkillStatus.RUNNING for r in results[:-1])

    # not landed when the time limit is reached: FAILURE
    skill.reset(state(start, 0.0))
    assert skill.status(state(start, C.JUMP_TIME_LIMIT_S)) == SkillStatus.FAILURE


def test_box_yaw_folded_square_box():
    """A square box turned by 90 deg is the same box: the jump sees and targets the folded yaw."""
    from go2_box_climb.skills.jump.jump_from_tracking.jump_math import box_yaw_folded, quat_from_yaw

    yaws = torch.tensor([0.05, 0.05 + torch.pi / 2, 0.05 - torch.pi, -0.05 - torch.pi / 2])
    assert torch.allclose(box_yaw_folded(quat_from_yaw(yaws)), torch.tensor([0.05, 0.05, 0.05, -0.05]), atol=1e-5)
    xy, yaw = target_anchor("ground_to_box", torch.zeros(1, 3), quat_from_yaw(torch.tensor([torch.pi / 2 + 0.1])))
    assert yaw.item() == pytest.approx(0.1, abs=1e-5)
