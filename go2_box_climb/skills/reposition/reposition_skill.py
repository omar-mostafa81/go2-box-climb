"""Reposition: walk the robot to a start pose for the next skill (Isaac-free).

Only sends walking commands (vx, vy, wz) to the walking policy (WalkSkill); the policy moves
the legs. A short list of waypoints is followed in order; each one is a base pose (x, y, yaw)
in the env frame:
    * heading far off (more than TURN_FIRST): turn in place first (no stepping sideways off
      an edge while badly turned);
    * otherwise walk straight at the point (body-frame command, at least MIN_SPEED so the
      robot does not stall just short of it) while turning to the heading;
    * two latches, so the robot does not jitter on a tolerance edge (commands that small do not
      make the walking policy step or turn): position stops at ARRIVE x the tolerance and walks
      again past UNLATCH x the tolerance, or once stopped beyond SETTLE x the tolerance; heading
      stops turning inside TOL_YAW and turns again past UNLATCH x TOL_YAW;
    * the waypoint is reached after HOLD_S still (a sway spike pauses the count) with both latched
      and the position within SETTLE x the tolerance (a standing robot rocks a few cm).
Ends (``end_reason``): success (last waypoint reached), fell, timeout.

``back_off`` [m] (the jump start, right after the push): first walk straight backwards this far, without
turning and still at the push height, so the head leaves the box face before any turn or stand-up. The
waypoints are computed after that, from where the box really is. ``box_moved`` = (cm, deg) the box moved
from the reset to the end, to see whether the robot bumped it.

Start poses for the jumps (the ranges the jump policies were trained on, common/constants.py):
    jump_start_waypoints   on the ground, NOMINAL_START_DISTANCE straight behind (along x) the middle
                           of the box's back face, facing the platform (jump 1, double); from beside
                           the box, first straight back to that line, then sideways (no corner cutting)
    down_start_waypoints   on the platform, NOMINAL_START_DISTANCE behind its front edge, in line
                           with the box, facing it (way down); first a point farther from the
                           edge, so the 180 deg turn happens away from the drop
    top_start_waypoints    on the platform, TURN_AWAY_DISTANCE behind its front edge, facing +x (the top
                           box): away from the edge before the top box's push, which walks crouched at push
                           height (a climb that lands with a hind foot over the edge recovers at normal height)
"""

from collections.abc import Callable

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.skill import Skill, SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill, has_fallen

Pose = tuple[float, float, float]  # (x [m], y [m], yaw [rad]), env frame

NOMINAL_START_DISTANCE = 0.45  # [m] middle of C.JUMP1_START_DISTANCE (0.35-0.60): where both jump curricula start
TURN_AWAY_DISTANCE = 0.80  # [m] behind the platform edge: where the robot turns around before the way down
TOL_POS, TOL_YAW = 0.05, np.deg2rad(5.0)  # waypoint reached [m], [rad] (inside the jump start ranges: +-10 cm, +-10 deg)
TOL_POS_VIA = 0.08  # intermediate waypoints only need to be roughly reached [m]
TURN_FIRST = np.deg2rad(30.0)  # heading error above which the robot only turns [rad]
MAX_SPEED, MIN_SPEED, MAX_SIDE = 0.3, 0.25, 0.2  # forward / minimum (0.18 only rocks the robot in place, no step) / sideways [m/s]
MAX_TURN, MIN_TURN = 0.6, 0.3  # [rad/s] (0.15 does not turn the robot)
GAIN_POS, GAIN_YAW = 1.0, 1.5  # [1/s]
HOLD_S = 0.5  # inside the tolerance and still this long [s]
ARRIVE = 0.6  # walking stops at this many tolerances, so it has room to drift and rock
SETTLE = 1.5  # the hold counts within this many tolerances (jump start: 0.45 +- 0.075 m, inside the trained 0.35-0.60)
UNLATCH = 2.0  # walking resumes when the error grows past this many tolerances
STILL_SPEED = 0.15  # base speed below this = still [m/s] (a standing robot sways up to ~0.1 m/s)
BACK_OFF_DISTANCE = 0.15  # [m] off the box face after the push, before turning (head reach when turning ~0.35 m)
BACK_OFF_SPEED = 0.2  # [m/s] (above the walking policy's ~0.18 m/s stepping threshold)
TIMEOUT_S = 30.0  # [s] (the way-down start needs a 180 deg turn)


def yaw_of(q: np.ndarray) -> float:
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def box_heading(box_quat: np.ndarray) -> float:
    """The box's heading folded to [-45, 45) deg: the square box looks the same every 90 deg; the jump goes along +x."""
    return float((yaw_of(box_quat) + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def jump_start_waypoints(state: TaskState) -> list[Pose]:
    """As both jump trainings place the robot: straight behind the middle of the box's back face along x
    (not along the box's own turned axis, which puts the robot off to the side), facing the platform (+x)."""
    psi = box_heading(state.box_quat)
    face_x = state.box_pos[0] - C.BOX_SIZE[0] / 2 * np.cos(psi)
    face_y = state.box_pos[1] - C.BOX_SIZE[0] / 2 * np.sin(psi)
    start = (face_x - NOMINAL_START_DISTANCE, face_y, 0.0)
    if abs(state.base_pos[1] - face_y) > TOL_POS_VIA:  # beside the box (the push may end there): straight back to the
        return [(start[0], float(state.base_pos[1]), 0.0), start]  # start line first, then sideways; a diagonal clips its corner
    return [start]


def down_start_waypoints(state: TaskState) -> list[Pose]:
    y = float(state.box_pos[1])
    return [(C.PLATFORM_FRONT_X + TURN_AWAY_DISTANCE, y, yaw_of(state.base_quat)),
            (C.PLATFORM_FRONT_X + NOMINAL_START_DISTANCE, y, np.pi)]


def top_start_waypoints(state: TaskState) -> list[Pose]:
    return [(C.PLATFORM_FRONT_X + TURN_AWAY_DISTANCE, float(state.base_pos[1]), 0.0)]


def command_to(pose: Pose, state: TaskState) -> tuple[float, float, float, float, float]:
    """(vx, vy, wz) body-frame command toward ``pose``, and the (distance, heading) errors."""
    yaw = yaw_of(state.base_quat)
    dx, dy = pose[0] - state.base_pos[0], pose[1] - state.base_pos[1]
    c, s = np.cos(yaw), np.sin(yaw)
    bx, by = c * dx + s * dy, -s * dx + c * dy  # error in the body frame
    dist, e_yaw = float(np.hypot(dx, dy)), wrap(pose[2] - yaw)
    wz = float(np.sign(e_yaw) * np.clip(GAIN_YAW * abs(e_yaw), MIN_TURN, MAX_TURN)) if abs(e_yaw) > TOL_YAW else 0.0
    if abs(e_yaw) > TURN_FIRST or dist < 1e-3:  # (the skill decides when to stop; this only avoids 0/0)
        return 0.0, 0.0, wz, dist, e_yaw
    speed = np.clip(GAIN_POS * dist, MIN_SPEED, MAX_SPEED)
    vx, vy = speed * bx / dist, speed * by / dist
    return float(vx), float(np.clip(vy, -MAX_SIDE, MAX_SIDE)), wz, dist, e_yaw


class RepositionSkill(Skill):
    def __init__(self, walk: WalkSkill, waypoints: Callable[[TaskState], list[Pose]], name: str = "reposition",
                 back_off: float = 0.0):
        self.walk, self.waypoints_fn, self.name, self.back_off = walk, waypoints, name, back_off
        self.waypoints: list[Pose] = []
        self.end_reason = ""
        self.box_moved = (0.0, 0.0)

    def reset(self, state: TaskState) -> None:
        self.walk.reset(state)
        self.start_xy, self.box0 = state.base_pos[:2].copy(), (state.box_pos[:2].copy(), yaw_of(state.box_quat))
        self.backing = self.back_off > 0
        self.waypoints = [] if self.backing else self.waypoints_fn(state)
        self.index, self.hold, self.time, self.end_reason = 0, 0.0, 0.0, ""
        self.arrived = self.inside = self.heading_ok = False
        self.box_moved = (0.0, 0.0)

    def _tol(self) -> float:
        return TOL_POS if self.index == len(self.waypoints) - 1 else TOL_POS_VIA

    def act(self, state: TaskState) -> np.ndarray:
        if self.backing and np.linalg.norm(state.base_pos[:2] - self.start_xy) < self.back_off:
            self.walk.set_command(-BACK_OFF_SPEED, 0.0, 0.0, PUSH_BODY_HEIGHT)
            return self.walk.act(state)
        if self.backing:  # off the box: the start is computed from where the box is now
            self.backing, self.waypoints = False, self.waypoints_fn(state)
        vx, vy, wz, dist, e_yaw = command_to(self.waypoints[self.index], state)
        self.inside = dist <= SETTLE * self._tol()  # a standing robot rocks ~2.5 cm: the hold must not restart on that
        still = np.linalg.norm(state.base_lin_vel[:2]) < STILL_SPEED
        # two latches, so neither jitters on its edge: position and heading
        if dist <= ARRIVE * self._tol():  # stop well inside: room to drift after stopping
            self.arrived = True
        elif dist > UNLATCH * self._tol() or (still and not self.inside):  # drifted far, or stopped outside: walk back
            self.arrived = False
        if abs(e_yaw) <= TOL_YAW:
            self.heading_ok = True
        elif abs(e_yaw) > UNLATCH * TOL_YAW:
            self.heading_ok = False
        if self.arrived:
            vx = vy = 0.0
        if self.heading_ok:
            wz = 0.0
        self.walk.set_command(vx, vy, wz)  # default body height (normal walking)
        return self.walk.act(state)

    def status(self, state: TaskState) -> SkillStatus:
        self.time += C.POLICY_DT
        self.box_moved = (100 * float(np.linalg.norm(state.box_pos[:2] - self.box0[0])),
                          float(np.degrees(abs(wrap(yaw_of(state.box_quat) - self.box0[1])))))
        if has_fallen(state):
            self.end_reason = "fell"
            return SkillStatus.FAILURE
        still = np.linalg.norm(state.base_lin_vel[:2]) < STILL_SPEED
        if not (self.arrived and self.inside and self.heading_ok):  # position really inside, not just latched
            self.hold = 0.0
        elif still:  # a sway spike pauses the count, it does not restart it
            self.hold += C.POLICY_DT
        if self.hold >= HOLD_S:
            self.index, self.hold, self.arrived, self.heading_ok = self.index + 1, 0.0, False, False
            if self.index == len(self.waypoints):
                self.index -= 1
                self.end_reason = "success"
                return SkillStatus.SUCCESS
        if self.time >= TIMEOUT_S:
            self.end_reason = "timeout"
            return SkillStatus.FAILURE
        return SkillStatus.RUNNING
