"""The push skill: MPPI plans walking commands that push the box to a goal pose (x, y, yaw).

The default goal is flush against the platform, centered and square. Any other goal can be
given with ``PushConfig.goal`` or ``set_target()``. ``PushConfig.platform`` turns the
platform wall in the planner's model (and its cost term) on or off; use off on open floor.

Per policy step (POLICY_DT = 0.02 s):
    every ``replan_every`` steps: state -> planar state -> MPPI -> (vx, vy, wz)
    (vx, vy, wz, h = PUSH_BODY_HEIGHT) -> WalkSkill (the walking policy) -> 12 joint actions
The body height is the push height (0.25 m, the lowest trained) for the whole skill.

Errors vs the goal: position error = |box xy - goal xy|, x / y error = box - goal,
yaw error = wrap90(box yaw - goal yaw) (the box is square, so mod 90 deg).

Tolerance (tol_pos, tol_yaw): ONE limit used both for hold mode and for success.
Hold mode: while the box is within the tolerance, MPPI stops and the robot is commanded to
stand still (zero velocity, push height). If the box leaves the tolerance, MPPI takes over
again (fresh plan).

"Still" = box speed < still_box_speed, robot base speed < still_robot_speed and
|yaw rate| < still_yaw_rate. End of the skill (``status``; the reason is kept in ``end_reason``):
    fell        the robot fell
    success     box within tolerance and everything still, for success_time in a row
    stuck       box NOT within tolerance and everything still, for stuck_time in a row
    no_contact  the head never touched the box within contact_timeout
    timeout     none of the above within timeout
Robot orientation does not matter for success. The rules live in ``PushMonitor`` (plain
numbers), so they are easy to unit-test.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.common.skill import Skill, SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill, has_fallen

from .model import DEFAULT_GOAL, SIDE_NAMES, face_gap, nearest_side, side_direction, wrap_angle, wrap_yaw90
from .cost import CostWeights
from .mppi import MPPIConfig, MPPIPlanner
from .distance_field import BoxFieldBuilder, FieldBuilder, StraightGuideBuilder
from .path_planner import PathTracker, Wall


@dataclass
class PushConfig:
    """Push skill settings. The defaults are the preset "mppi_planner" (see PRESETS below): walking-distance
    field + Dubins box path, gated push with near-goal relax, route heading, strong approach weights."""

    mppi: MPPIConfig = field(default_factory=MPPIConfig)
    goal: tuple[float, float, float] = DEFAULT_GOAL  # goal box pose (x [m], y [m], yaw [rad]), env frame
    platform: bool = True  # planner models the platform wall (False on open floor)
    # Half-width of the modeled wall along y: inf = endless wall (default); 1.5 = the real platform
    # (C.PLATFORM_SIZE[1] / 2), so a box beside the platform is not treated as stopped by it [m].
    wall_half_y: float = float("inf")
    # Head contact point = head_lower frame x (from the Go2 USD) + this margin. The USD gives
    # the frame, not the head's collision size, so the margin is tuned in simulation
    # (0.05 m: the real head touches the box ~5 cm before the frame; 0 m left the box 4-6 cm off center).
    contact_margin: float = 0.045  # [m]
    # Robot body rectangle for the body cost (from go2_geometry(), see body_box), base frame:
    #   front edge at  +(hip x + body_front_margin)
    #   rear edge at   -(hip x + body_rear_margin)
    #   side edges at  +-(hip y + thigh offset + body_side_margin)
    body_front_margin: float = 0.05  # [m] guess, may be replaced by measured foot reach
    body_rear_margin: float = 0.2  # [m] guess, may be replaced by measured foot reach
    body_side_margin: float = 0.05  # [m] widen the rectangle so it covers the legs / feet
    # Tolerance: box within this -> hold mode (stop MPPI, stand still), and the success limit.
    # Provisional, until the box-placement study gives what the jumps really need.
    tol_pos: float = 0.05  # |box xy - goal xy| [m]
    # 7 deg (was 5): turning a box by the last 1-2 deg is the hardest part of a push (pushes got stuck at 6-7 deg
    # with the box in place); the jumps train with the box turned up to +-15 deg (TO jump 2: square).
    tol_yaw: float = np.deg2rad(7.0)  # |wrap90(box yaw - goal yaw)| [rad]
    # "Still": all three below their limit
    still_box_speed: float = 0.01  # box xy speed [m/s]
    still_robot_speed: float = 0.05  # robot base xy speed [m/s]
    still_yaw_rate: float = 0.1  # |robot yaw rate| [rad/s]
    success_time: float = 1.0  # within tolerance and still this long -> success [s]
    stuck_time: float = 3.0  # outside tolerance and still this long -> stuck [s]
    # Failure checks
    contact_gap: float = 0.01  # head within this of the nearest box side counts as contact [m]
    contact_timeout: float = 40.0  # no contact by then -> no_contact [s]
    timeout: float = 40.0  # [s]
    # Box path. "dubins" (default, path_planner.py): a Dubins path for the box is planned and MPPI aims
    # at a carrot on it; settings below. "direct": MPPI aims at the goal.
    path_mode: str = "dubins"
    rho: float = 0.59  # box turning radius = 1.2 x 0.49 m (tightest turn measured on the planar model) [m]
    lookahead: float = 0.4  # carrot this far along the path ahead of the box's closest point [m]
    waypoint_spacing: float = 0.2  # [m]
    replan_dist: float = 0.10  # replan when the box is farther than this from the path [m]
    beta: float = 1.0  # candidate score = path length + beta * head distance to the first push point [-]
    hysteresis: float = 0.2  # switch candidate only if its score is >= 20 % lower [-]
    final_zone: float = 0.5  # box within this of the goal: aim at the goal, no replanning [m]
    # Heading term (cost.py). "route" (default): face the walking route while walking, d once ready;
    # "always": the robot must face the push direction everywhere; "near" (for experiments): only near
    # the push point, weight exp(-walk / heading_length).
    heading_mode: str = "route"
    heading_length: float = 0.5  # L_h [m]
    # Route settings (cost.py). Readiness g = clip((gate_far - walk) / (gate_far - gate_near), 0, 1),
    # walk = the approach term's head -> push point distance.
    # push_mode "gated" (default): no reward for moving the box closer while not ready; "blended": no gate.
    push_mode: str = "gated"
    gate_near: float = 0.20  # [m]
    gate_far: float = 0.40  # [m]
    # Approach weight [1/m] (copied into mppi.weights.approach by the skill; CostWeights.approach = 5 is the
    # plain-cost value that relax_weights fades back to).
    approach_weight: float = 15.0
    walk_terminal_mult: float = 50.0  # terminal += this x approach term at the last state (0 = off) [-]
    route_min_grad: float = 0.1  # route direction: |field gradient| below this -> straight to p_pre [-]
    # route(): where the bilinear average of the 4 cell directions is shorter than this (they point
    # very differently, a ridge between two routes), use the nearest cell's direction [-]
    route_cancel: float = 0.5
    # Body clearance while walking (0 = off): the body cost uses the box grown by
    # walk_clearance x (1 - g), so the body keeps this much extra room until the robot is ready.
    walk_clearance: float = 0.10  # [m]
    # Gap term (cost.py, platform on): the box's corner must stay this far off the platform, at most at
    # the goal's front face. Without a box path (mppi_only) the box arrives turned more, so it needs the
    # full 6 cm; with the Dubins path 2 cm leaves room to fix the last few degrees.
    gap_clearance: float = 0.02  # [m]
    # Final approach (cost.py, 0 = off): box_slow slows the box within the last slow_zone; push_steady keeps
    # the push straight (no sideways speed or turning while touching the box near the goal).
    box_slow: float = 50.0  # [s^2/m^2]
    push_steady: float = 5.0  # [s^2/m^2, s^2/rad^2]
    # Heading weight in heading_mode "route" (None = CostWeights.heading, the same as the other modes).
    route_heading_weight: float | None = 15.0
    # Near-goal relax (False = off): n = clip((relax_far - e_box) / (relax_far - relax_near), 0, 1),
    # e_box = box distance to the target; the gate term is x (1 - n) and the route heading blend uses
    # max(g, n). The route weights stay; relax_weights (below) fades them too.
    near_goal_relax: bool = True
    relax_near: float = 0.15  # [m]
    relax_far: float = 0.40  # [m]
    # With near_goal_relax: also fade the route weights back to the plain cost (CostWeights defaults) as n -> 1 (approach weight
    # to relax_approach_base, walk_terminal_mult to 0, route heading weight to the heading weight,
    # walk_clearance to 0), so at the goal the cost is the plain cost (False = off).
    relax_weights: bool = True
    relax_approach_base: float = CostWeights.approach  # the plain-cost (CostWeights default) approach weight [1/m]
    # Box path (EXPERIMENTAL; cost.py). "direct" (default): box distance and push direction straight to the
    # goal. "field": from a distance field for the box center to the pre-goal point goal - pre_goal_dist *
    # lane, around the platform grown by the box half-size + box_field_margin (distance_field.build_box_field).
    box_path_mode: str = "direct"
    pre_goal_dist: float = 0.5  # [m]
    box_field_margin: float = 0.10  # [m]
    box_field_pad: float = 1.0  # box field grid: box-goal rectangle + this on every side [m]
    # Approach cost: walking distance around the box (and the platform) on a grid (distance_field.py).
    # approach_mode "straight" (preset mppi_only): straight distance head -> push point instead, and
    # the route direction is the unit vector head -> p_pre (cost.py); no field is built then
    # (distance_field.StraightGuide). Default "field".
    approach_mode: str = "field"
    field_size: float = 6.0  # square grid side, centered between the head and the box [m]
    field_cell: float = 0.05  # [m]
    # Obstacles grown by the body half-width + this [m]. Negative: grown by less than the body
    # half-width (0.19 m -> 0.12 m), so the walking route stays close to the box.
    field_margin: float = -0.07
    field_standoff: float = 0.15  # s: the field's target p_pre = push point - s d [m]
    field_lane_half: float = 0.10  # half-width of the free push lane from p_pre to the push point [m]
    field_switch: float = 0.20  # head within this of the push point -> straight distance (pushing) [m]

    @property
    def replan_every(self) -> int:
        """Policy steps between replans (MPPI dt / POLICY_DT, e.g. 0.1 / 0.02 = 5)."""
        return max(1, round(self.mppi.dt / C.POLICY_DT))


# Named settings (run_push.py --preset). Every preset lists all the settings it sets, so a preset does
# not depend on the PushConfig defaults; "mppi_planner" is also the default.
PRESETS: dict[str, dict] = {
    # walking-distance field + Dubins box path, strong pull along the route (the default)
    "mppi_planner": dict(approach_mode="field", path_mode="dubins", box_path_mode="direct", push_mode="gated",
                         near_goal_relax=True, heading_mode="route", approach_weight=15.0, walk_terminal_mult=50.0,
                         walk_clearance=0.10, route_heading_weight=15.0, relax_weights=True, field_margin=-0.07,
                         gap_clearance=0.02, box_slow=50.0, push_steady=5.0),
    # no planner: straight distance to the push point, box pushed straight at the goal, weak pull
    "mppi_only": dict(approach_mode="straight", path_mode="direct", box_path_mode="direct", push_mode="gated",
                      near_goal_relax=True, heading_mode="route", approach_weight=5.0, walk_terminal_mult=0.0,
                      walk_clearance=0.08, route_heading_weight=None, relax_weights=False, field_margin=-0.07,
                      gap_clearance=0.06, box_slow=0.0, push_steady=0.0),
}


def preset_config(name: str, **kw) -> PushConfig:
    """PushConfig with the settings of preset ``name`` (PRESETS); keyword arguments override them."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r} ({' | '.join(PRESETS)})")
    return PushConfig(**{**PRESETS[name], **kw})


def yaw_of(q_xyzw: np.ndarray) -> float:
    """Heading (rotation about z) of a quaternion (x, y, z, w)."""
    x, y, z, w = q_xyzw
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def planar_state(state: TaskState) -> np.ndarray:
    """TaskState -> [rx, ry, ryaw, bx, by, byaw] used by the planar model."""
    return np.array(
        [*state.base_pos[:2], yaw_of(state.base_quat), *state.box_pos[:2], yaw_of(state.box_quat)], dtype=float
    )


def box_errors_planar(x: np.ndarray, goal=DEFAULT_GOAL) -> tuple[float, float, float, float]:
    """(pos, x, y, yaw) errors of the box vs the goal pose, from a planar state (6,).

    pos: |box xy - goal xy| [m]; x, y: box minus goal [m];
    yaw: wrap90(box yaw - goal yaw), in [-45, 45) deg [rad].
    """
    ex, ey = float(x[3] - goal[0]), float(x[4] - goal[1])
    return float(np.hypot(ex, ey)), ex, ey, float(wrap_yaw90(x[5] - goal[2]))


def box_errors(state: TaskState, goal=DEFAULT_GOAL) -> tuple[float, float, float, float]:
    """box_errors_planar for a TaskState."""
    return box_errors_planar(planar_state(state), goal)


def robot_vs_box(x: np.ndarray, p) -> tuple[str, float, float]:
    """Robot pose relative to the box, for one planar state (6,), for logging:
    (side nearest to the head (box frame), head offset from that side's center to the left of
    the push direction [m], heading error = robot yaw - push direction into that side [rad])."""
    ns = nearest_side(x[None], p)
    side = int(ns["side"][0])
    return SIDE_NAMES[side], float(ns["lateral"][0]), float(wrap_angle(x[2] - side_direction(x[5], side)))


def make_tracker(cfg: PushConfig, head_x: float):
    """PathTracker for path_mode="dubins" (experimental), None for "direct"."""
    if cfg.path_mode == "direct":
        return None
    if cfg.path_mode != "dubins":
        raise ValueError(f"unknown path_mode {cfg.path_mode!r} (direct | dubins)")
    wall = Wall(C.PLATFORM_FRONT_X, cfg.wall_half_y, head_x) if cfg.platform else None
    return PathTracker(cfg.rho, cfg.lookahead, cfg.waypoint_spacing, cfg.replan_dist, cfg.beta, cfg.hysteresis,
                       head_x, C.BOX_SIZE[0] / 2, cfg.goal, final_zone=cfg.final_zone, wall=wall)  # fmt: skip


def make_field_builder(cfg: PushConfig) -> FieldBuilder | StraightGuideBuilder:
    """Builder of the approach guide the planner makes each replan: the walking-distance field
    (approach_mode "field"), or for "straight" (preset mppi_only) only the straight line to p_pre
    (StraightGuideBuilder: no grid, no Dijkstra)."""
    if cfg.approach_mode == "straight":
        return StraightGuideBuilder(standoff=cfg.field_standoff, switch=cfg.field_switch)
    if cfg.approach_mode != "field":
        raise ValueError(f"unknown approach_mode {cfg.approach_mode!r} (field | straight)")
    return FieldBuilder(half_len=C.BOX_SIZE[0] / 2, half_wid=C.BOX_SIZE[1] / 2, inflate=body_box(cfg)[1] + cfg.field_margin,
                        standoff=cfg.field_standoff, lane_half=cfg.field_lane_half, size=cfg.field_size,
                        cell=cfg.field_cell, switch=cfg.field_switch, route_min_grad=cfg.route_min_grad,
                        route_cancel=cfg.route_cancel)  # fmt: skip


def make_box_field_builder(cfg: PushConfig) -> BoxFieldBuilder | None:
    """BoxFieldBuilder for box_path_mode="field", None for "direct"."""
    if cfg.box_path_mode == "direct":
        return None
    if cfg.box_path_mode != "field":
        raise ValueError(f"unknown box_path_mode {cfg.box_path_mode!r} (direct | field)")
    return BoxFieldBuilder(pre_goal_dist=cfg.pre_goal_dist, inflate=C.BOX_SIZE[0] / 2 + cfg.box_field_margin,
                           cell=cfg.field_cell, pad=cfg.box_field_pad, route_min_grad=cfg.route_min_grad,
                           route_cancel=cfg.route_cancel)  # fmt: skip


def body_box(cfg: PushConfig) -> tuple[float, float, float]:
    """(half-length, half-width, center offset ahead of the base) of the robot body rectangle [m],
    from the Go2 USD (rule 13) and the PushConfig margins."""
    g = go2_geometry()
    hip = g.hip_joint_pos["FL"]
    front, rear = hip[0] + cfg.body_front_margin, hip[0] + cfg.body_rear_margin  # base -> front / rear edge
    half_wid = abs(hip[1]) + abs(g.thigh_joint_offset["FL"][1]) + cfg.body_side_margin
    return (front + rear) / 2, half_wid, (front - rear) / 2


class PushMonitor:
    """Hold mode and the end-of-skill rules, on plain numbers (see the module docstring).

    Call ``update`` once per control step with the current planar state and speeds, then
    ``end_reason``. The skill uses it; plain numbers keep it easy to unit-test.
    """

    def __init__(self, cfg: PushConfig, params):
        self.cfg, self.params = cfg, params
        self.t = 0.0  # time since the start [s]
        self.hold = False  # hold mode: no MPPI, stand still
        self.hold_time = 0.0  # total time spent in hold mode [s]
        self.contact = False  # the head has touched the box
        self._success_t = 0.0  # within tolerance and still, in a row [s]
        self._stuck_t = 0.0  # outside tolerance and still, in a row [s]

    def within_tol(self, x) -> bool:
        pos, _, _, yaw = box_errors_planar(x, self.params.goal)
        return pos <= self.cfg.tol_pos and abs(yaw) <= self.cfg.tol_yaw

    def update(self, x: np.ndarray, box_speed: float, robot_speed: float, yaw_rate: float, dt: float) -> bool:
        """Advance by dt; returns True when hold mode was just LEFT (the planner should restart)."""
        cfg = self.cfg
        within = self.within_tol(x)
        left = self.hold and not within
        self.hold = within  # hold mode exactly while the box is within the tolerance
        self.contact |= bool(face_gap(x[None], self.params)[0][0] <= cfg.contact_gap)
        still = box_speed < cfg.still_box_speed and robot_speed < cfg.still_robot_speed and abs(yaw_rate) < cfg.still_yaw_rate
        self._success_t = self._success_t + dt if (within and still) else 0.0
        self._stuck_t = self._stuck_t + dt if (not within and still) else 0.0
        self.hold_time += dt if self.hold else 0.0
        self.t += dt
        return left

    def end_reason(self, fell: bool = False) -> str | None:
        cfg, eps = self.cfg, 1e-9
        if fell:
            return "fell"
        if self._success_t >= cfg.success_time - eps:
            return "success"
        if self._stuck_t >= cfg.stuck_time - eps:
            return "stuck"
        if not self.contact and self.t >= cfg.contact_timeout - eps:
            return "no_contact"
        if self.t > cfg.timeout + eps:
            return "timeout"
        return None


class PushMPPISkill(Skill):
    name = "push"

    def __init__(self, walk: WalkSkill | None = None, config: PushConfig | None = None, head_x: float | None = None):
        """``walk``: the walking skill to drive (default: the released walking policy).
        ``head_x``: head contact point ahead of the base [m]; default from the Go2 USD (rule 13)."""
        self.cfg = config or PushConfig()
        # the cost reads the heading and route settings from its weights
        c = self.cfg
        self.cfg.mppi.weights = replace(c.mppi.weights, approach=c.approach_weight, heading_mode=c.heading_mode, heading_length=c.heading_length,
                                        push_mode=c.push_mode, gate_near=c.gate_near, gate_far=c.gate_far,
                                        walk_terminal_mult=c.walk_terminal_mult, walk_clearance=c.walk_clearance, gap_clearance=c.gap_clearance,
                                        box_slow=c.box_slow, push_steady=c.push_steady,
                                        route_heading=c.route_heading_weight, near_goal_relax=c.near_goal_relax,
                                        relax_near=c.relax_near, relax_far=c.relax_far,
                                        relax_weights=c.relax_weights, approach_base=c.relax_approach_base,
                                        box_path_mode=c.box_path_mode, approach_mode=c.approach_mode)  # fmt: skip
        self.walk = walk or WalkSkill()
        if head_x is None:
            head_x = go2_geometry().head_lower_pos[0] + self.cfg.contact_margin
        self.planner = MPPIPlanner(head_x, make_field_builder(self.cfg), self.cfg.mppi, goal=self.cfg.goal,
                                   platform=self.cfg.platform, body=body_box(self.cfg),
                                   tracker=make_tracker(self.cfg, head_x), wall_half_y=self.cfg.wall_half_y,
                                   box_field_builder=make_box_field_builder(self.cfg))  # fmt: skip
        self.command = np.zeros(4)  # last (vx, vy, wz, h) sent to the walking policy
        self.monitor = PushMonitor(self.cfg, self.planner.params)  # hold mode and end rules
        self._steps = 0
        self.end_reason: str | None = None  # set by status() once the skill ends

    @property
    def goal(self) -> tuple[float, float, float]:
        """Goal box pose (x [m], y [m], yaw [rad]) in the env frame."""
        return self.planner.params.goal

    def set_target(self, goal) -> None:
        """Set the goal box pose (x [m], y [m], yaw [rad]). Call reset() before the next push."""
        self.cfg.goal = tuple(map(float, goal))
        self.planner.set_goal(self.cfg.goal)
        self.monitor = PushMonitor(self.cfg, self.planner.params)

    @property
    def last_cost_terms(self) -> dict[str, float]:
        """Cost breakdown of the plan being followed (for logging and tuning)."""
        return self.planner.last_terms

    def reset(self, state: TaskState) -> None:
        self.walk.reset(state)
        self.planner.reset()
        self.planner.field_builder.build_times.clear()  # build times per push (for logging)
        self.command = np.array([0.0, 0.0, 0.0, PUSH_BODY_HEIGHT])
        self.monitor = PushMonitor(self.cfg, self.planner.params)
        self._steps = 0
        self.end_reason = None

    @property
    def hold(self) -> bool:
        """Hold mode: box within the tolerance, MPPI off, robot standing still."""
        return self.monitor.hold

    def act(self, state: TaskState) -> np.ndarray:
        x = planar_state(state)
        left_hold = self.monitor.update(x, float(np.linalg.norm(state.box_lin_vel[:2])),
                                        float(np.linalg.norm(state.base_lin_vel[:2])), float(state.base_ang_vel[2]),
                                        C.POLICY_DT)  # fmt: skip
        if left_hold:
            self.planner.reset()  # the old plan is stale
        if self.monitor.hold:
            vel = np.zeros(3)  # box within the tolerance: stand still
        elif left_hold or self._steps % self.cfg.replan_every == 0:
            vel = self.planner.plan(x)
        else:
            vel = self.command[:3]  # hold the command between replans
        self.command = self.walk.set_command(*vel, PUSH_BODY_HEIGHT)
        self._steps += 1
        return self.walk.act(state)

    def status(self, state: TaskState) -> SkillStatus:
        self.end_reason = self.monitor.end_reason(fell=has_fallen(state))
        if self.end_reason is None:
            return SkillStatus.RUNNING
        return SkillStatus.SUCCESS if self.end_reason == "success" else SkillStatus.FAILURE
