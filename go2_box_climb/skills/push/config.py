"""All settings of the push skill, in one place, with where each number comes from.

Measured numbers come from scripts/push/sysid.py (the walking policy at push height, the
box at the shared BOX_FRICTION 0.5): see docs/PROJECT_REPORT.md, push section.
"""

from dataclasses import dataclass

import math

from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import go2_geometry

_G = go2_geometry()
# The head's front is 4.7 cm ahead of the head link origin: measured while pushing (sysid: base 0.34 m
# behind the box face, head link origin 0.293 m ahead of the base in the USD).
HEAD_SHAPE = 0.047  # [m]


@dataclass(frozen=True)
class PushParams:
    # ---- geometry (rule 13: from the Go2 USD) ----
    head_reach: float = _G.head_lower_pos[0] + HEAD_SHAPE  # base -> front of the head [m]
    body_front: float = _G.hip_joint_pos["FL"][0] + 0.05  # base -> front of the body rectangle [m]
    body_rear: float = _G.hip_joint_pos["FL"][0] + 0.20  # base -> rear of the body rectangle (legs) [m]
    body_half_width: float = abs(_G.hip_joint_pos["FL"][1]) + abs(_G.thigh_joint_offset["FL"][1]) + 0.05  # [m]
    box_half: float = C.BOX_SIZE[0] / 2  # the box is square [m]
    platform: bool = True  # model the platform (False: open floor)
    wall_x: float = C.PLATFORM_FRONT_X  # platform face [m]
    wall_half_y: float = C.PLATFORM_SIZE[1] / 2  # platform half width [m]
    # free floor the robot and the box must stay on (x min, x max, y min, y max), e.g. the platform top
    # for the top box (its edges are drops); None: no limit [m]
    area: tuple[float, float, float, float] | None = None

    # ---- push model (measured, sysid) ----
    # box speed vs robot speed into the face v (sysid, center pushes): sticks below ~0.25 m/s
    # (0.2: 0.01, 0.24: 0.02), then ~ v - 0.1 (0.28: 0.17, 0.3: 0.21, 0.35: 0.27, 0.4: 0.33).
    # Model: 0 below v_creep, a ramp up to v_full, then v - push_slip.
    v_creep: float = 0.20  # [m/s]
    v_full: float = 0.28  # [m/s]
    push_slip: float = 0.10  # [m/s]
    rot_gain: float = 0.7  # turning of off-center pushes: 10 cm -> 0.93 rad/m, 20 cm -> 1.45 rad/m (sysid) [-]

    # ---- MPPI ----
    dt: float = 0.1  # model step = replan period [s]
    horizon: int = 20  # steps (2 s)
    samples: int = 256  # rollouts per environment
    noise: tuple[float, float, float] = (0.2, 0.12, 0.35)  # std of (vx, vy, wz) noise [m/s, m/s, rad/s]
    temperature: float = 1.0  # lambda [cost units]: a plan 1 unit cheaper (~4 mm of box progress) weighs e x more
    walk_limits: tuple[tuple[float, float], ...] = ((-0.4, 0.6), (-0.4, 0.4), (-0.8, 0.8))  # (vx, vy, wz) walking
    push_limits: tuple[tuple[float, float], ...] = ((-0.2, 0.45), (-0.25, 0.25), (-0.5, 0.5))  # while pushing
    push_speed: float = 0.30  # the push starts from this forward command (above the sticking speed) [m/s]

    # ---- plan ----
    planner: bool = True  # False (ablation "MPPI only"): one straight push at the target, straight-line walking distance
    lane_tol: float = 0.03  # sideways offset from the lane below which no sideways leg is planned [m]
    turn_tol: float = 12.0  # box yaw error (mod 90) above which a turn leg comes first [deg]
    turn_done: float = 3.0  # a turn leg is done below this yaw error [deg]
    turn_rate: float = 1.35  # box turning per meter pushed off-center (sysid: 0.93 rad/m at 10 cm, 1.45 at 20 cm) [rad/m]
    stage_back: float = 0.4  # turn legs aim the box at the lane this far behind the target [m]
    turn_end_back: float = 0.15  # a turn leaves the box at least this far short of the target along the final push [m]:
    # a sideways leg next to the platform drifts the box 3-5 cm into it (push evaluation, boxes turned ~45 deg)
    box_wall_margin: float = 0.05  # a turn leg must keep the box this far from the platform face [m]
    standoff: float = 0.10  # head this far from the face at the push pose [m]

    # ---- walk to the push pose (cost weights) ----
    w_nav: float = 10.0  # per meter of walking distance (around the box) to the push pose
    w_face: float = 5.0  # (1 - cos(heading error)), weighted more near the push pose
    face_near: float = 0.5  # heading weight = exp(-distance / face_near) [m]
    clearance: float = 0.08  # keep the robot this far from the box while walking [m]
    nav_inflate: float = 0.30  # the walking route keeps the base this far from the box and platform [m]
    w_clear: float = 10000.0  # per m^2 of (clearance - distance) for each robot point too close (64 per step at contact)
    w_effort: float = 0.1  # (vx^2 + vy^2 + wz^2)
    w_smooth: float = 1.0  # |u_t - u_{t-1}|^2
    w_terminal: float = 5.0  # x the stage terms at the end of the plan
    at_pose: float = 0.04  # push pose reached: base within this [m]
    at_face: float = 6.0  # and heading within this [deg]

    # ---- push (cost weights; errors in meters or radians) ----
    w_remain: float = 10.0  # per meter left to the end of the leg
    w_over: float = 100.0  # per meter past the end of the leg (a push cannot pull the box back)
    w_lane: float = 10.0  # per meter of box offset from the leg's line
    w_yaw: float = 10.0  # per radian of box yaw error (1 deg ~ 1.7 cm of leg progress)
    w_turn: float = 40.0  # per radian of box yaw error, on turn legs (instead of the move terms)
    w_slow: float = 200.0  # per (m/s)^2 of box speed above v_ref = clip(remaining / slow_time, slow_min, slow_max)
    slow_time: float = 1.0  # [s]: the box slows down over its last ~slow_max * slow_time meters
    slow_min: float = 0.15  # the slowest steady push (sysid) [m/s]
    slow_max: float = 0.30  # [m/s]
    w_touch: float = 50.0  # per meter the head is off the pushed face (beyond touch_band from its center)
    touch_band: float = 0.15  # [m]
    touch_band_turn: float = 0.27  # on turn legs (the head may go near the corner to turn the box) [m]
    body_margin: float = 0.02  # body (not the head) keeps this off the box [m]
    platform_margin: float = 0.05  # robot keeps this off the platform [m]
    area_margin: float = 0.10  # robot points keep this inside the area (the box corners: just inside) [m]
    leg_end_tol: float = 0.02  # a leg is done when the box is this close to its end [m]

    # ---- leaving a push (re-plan) ----
    lost_lane: float = 0.15  # box this much farther off the line than at the push start [m]
    lost_yaw: float = 20.0  # or turned this much more away from the leg's yaw than at the push start [deg]
    lost_head: float = 0.15  # or the head this far from the face [m]
    lost_time: float = 1.0  # for this long [s]
    stuck_time: float = 3.0  # pushing but the box moved < 1 cm in this time -> re-approach [s]

    # ---- success / failure ----
    # tolerance = the jumps' box ranges (C.BOX_GAP_RANGE etc. around JUMP2_BOX_GAP), in the target's frame:
    # the box's nearest corner this far past (+) or short of (-) the target face, sideways, yaw (mod 90)
    tol_ahead: float = C.JUMP2_BOX_GAP - C.BOX_GAP_RANGE[0]  # [m] 0.02
    tol_short: float = C.BOX_GAP_RANGE[1] - C.JUMP2_BOX_GAP  # [m] 0.03
    tol_side: float = C.BOX_LATERAL_RANGE[1]  # [m] 0.05
    tol_yaw: float = math.degrees(C.BOX_YAW_RANGE[1])  # [deg] 5
    settle_time: float = 1.0  # in tolerance and still this long -> success [s]
    timeout: float = 60.0  # [s]

    @property
    def gyration_sq(self) -> float:
        """Radius of gyration squared of the square box footprint [m^2]."""
        return 2 * (2 * self.box_half) ** 2 / 12.0


# The top box (constants.TOP_BOX_*): pushed on the platform top, which has no wall to push against
# but drop edges, so the free platform floor (landing zone + free middle, not the storage row) is an
# area to stay in. Its target has no jump behind it, so the tolerances are looser than the jumps' ranges,
# and small sideways errors (< lane_tol) are corrected during the straight push instead of by a side leg.
TOP_BOX_PARAMS = PushParams(
    platform=False,
    area=(C.PLATFORM_FRONT_X, C.PLATFORM_FRONT_X + C.PLATFORM_SIZE[0] - C.PLATFORM_STORAGE_DEPTH,
          -C.PLATFORM_SIZE[1] / 2, C.PLATFORM_SIZE[1] / 2),
    lane_tol=0.08, tol_ahead=0.05, tol_short=0.05, tol_side=0.10, tol_yaw=10.0,
)
