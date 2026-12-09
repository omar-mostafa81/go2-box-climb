"""Fast tests of the MPPI push skill (planar model, cost, push point, planner, skill). No simulator."""

import numpy as np
import pytest

from go2_box_climb.common import constants as C
from go2_box_climb.common.skill import SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill
from go2_box_climb.skills.push_mppi import (
    DEFAULT_GOAL,
    PRESETS,
    CostWeights,
    MPPIConfig,
    MPPIPlanner,
    PlanarParams,
    PushConfig,
    PushMPPISkill,
    make_field_builder,
    preset_config,
)
from go2_box_climb.skills.push_mppi.cost import (
    goal_costs,
    goal_frame,
    push_direction,
    push_point,
    running_cost,
    terminal_cost,
)
from go2_box_climb.skills.push_mppi.mppi import with_field
from go2_box_climb.skills.push_mppi.model import body_overlap, face_gap, nearest_side, step, wrap_yaw90
from go2_box_climb.skills.push_mppi.push_skill import box_errors_planar

GOAL = DEFAULT_GOAL
HEAD_X = 0.3  # a plausible head offset; the skill reads the real one from the Go2 USD
P = PlanarParams(dt=0.1, head_x=HEAD_X)
BOX = (C.BOX_START_POS[0], 0.0, 0.0)
HALF = C.BOX_SIZE[0] / 2
W = CostWeights()
SIDE_OUT = {0: 0.0, 1: np.pi / 2, 2: np.pi, 3: -np.pi / 2}  # outward normal angle of each side (box frame)
FB = make_field_builder(PushConfig())  # the skill's distance-field builder (default settings)


def _planner(cfg=None, **kw):
    """MPPIPlanner with the default distance-field builder."""
    return MPPIPlanner(HEAD_X, make_field_builder(PushConfig()), cfg, **kw)


def _fp(x, p=P):
    """p with the distance field built for the first state of x (as the planner does each replan)."""
    return with_field(p, np.asarray(x).reshape(-1, 6)[0], W, FB)


def _touching(side=2, lateral=0.0, box=BOX, depth=0.0):
    """Robot facing into `side` (0 front, 1 left, 2 back, 3 right), head `depth` m inside it,
    `lateral` m to the left of the push direction. Returns a planar state (1, 6)."""
    bx, by, byaw = box
    out = byaw + SIDE_OUT[side]
    n = np.array([np.cos(out), np.sin(out)])
    left = np.array([n[1], -n[0]])  # left of the push direction -n
    head = np.array([bx, by]) + (HALF - depth) * n + lateral * left
    ryaw = np.arctan2(np.sin(out + np.pi), np.cos(out + np.pi))
    base = head - HEAD_X * np.array([np.cos(ryaw), np.sin(ryaw)])
    return np.array([[*base, ryaw, bx, by, byaw]])


def _forward(v=0.3):
    return np.array([[v, 0.0, 0.0]])


# ---------------- model ----------------
@pytest.mark.parametrize("deg, expected", [(0, 0), (90, 0), (-90, 0), (180, 0), (44, 44), (46, -44), (-46, 44)])
def test_yaw_wrap(deg, expected):
    assert np.isclose(np.degrees(wrap_yaw90(np.deg2rad(deg))), expected, atol=1e-9)


def test_box_still_without_contact():
    x = np.array([[0.0, 0.0, 0.0, *BOX]])
    x1, info = step(x, _forward(), P)
    assert np.allclose(x1[0, 3:], x[0, 3:])
    assert not info["contact"][0]
    assert np.isclose(x1[0, 0], 0.03)


@pytest.mark.parametrize("side, direction", [(0, (-1, 0)), (1, (0, -1)), (2, (1, 0)), (3, (0, 1))])
def test_push_each_side_moves_box_inward(side, direction):
    x1, info = step(_touching(side), _forward(0.3), P)
    assert info["contact"][0] and nearest_side(_touching(side, depth=0.01), P)["side"][0] == side
    assert np.allclose(x1[0, 3:5] - BOX[:2], 0.03 * np.array(direction), atol=1e-9)
    assert np.isclose(x1[0, 5], 0.0)  # centered push: no rotation


@pytest.mark.parametrize("side", [0, 1, 2, 3])
def test_off_center_push_rotation_sign(side):
    # pushing left of the push direction turns the box clockwise (negative yaw), and vice versa
    xl, _ = step(_touching(side, lateral=+0.2), _forward(), P)
    xr, _ = step(_touching(side, lateral=-0.2), _forward(), P)
    assert xl[0, 5] < 0 < xr[0, 5]


@pytest.mark.parametrize("side", [0, 1, 2, 3])
def test_no_pass_through_any_side(side):
    x = _touching(side, box=(1.0, 0.0, np.deg2rad(20.0)))
    for _ in range(20):
        x, info = step(x, _forward(0.4), P)
        assert info["gap"][0] >= -1e-9  # head never left inside the box


def test_box_stops_at_wall():
    x = _touching(box=(GOAL[0] - 0.01, 0.0, 0.0))
    for _ in range(5):
        x, _ = step(x, _forward(0.4), P)
    assert np.isclose(x[0, 3], GOAL[0])  # flush, not past the platform face
    assert face_gap(x, P)[0][0] >= -1e-9  # head not inside the box


@pytest.mark.parametrize("start_deg, square_deg", [(5.0, 0.0), (85.0, 90.0)])
def test_wall_squares_to_nearest_90(start_deg, square_deg):
    x = _touching(box=(GOAL[0] - 0.01, 0.0, np.deg2rad(start_deg)))
    for _ in range(10):
        x, _ = step(x, _forward(0.3), P)
    assert abs(np.degrees(x[0, 5]) - square_deg) < abs(start_deg - square_deg)


# ---------------- push point ----------------


def _pp(box, p=P):
    pp, d = push_point(np.array([[0.0, 0.0, 0.0, *box]]), p, W)
    return pp[0], d[0]


def test_push_point_normal_start_is_back_center():
    pp, d = _pp((1.0, 0.0, 0.0))
    assert np.allclose(pp, (0.7, 0.0)) and np.allclose(d, (1.0, 0.0))


def test_push_point_flush_off_center_is_left_side():
    # on the goal's y axis: lane = -y, so push from the +y side
    pp, d = _pp((GOAL[0], 0.10, 0.0))
    assert np.allclose(d, (0.0, -1.0)) and np.allclose(pp, (GOAL[0], 0.40))


def test_push_point_rotated_45_is_back_corner():
    pp, _ = _pp((1.0, 0.0, np.deg2rad(45.0)))
    assert np.allclose(pp, (1.0 - 0.3 * np.sqrt(2), 0.0))


def test_push_point_exists_at_the_goal():
    # no cutoff any more: at the goal d = the lane (+goal x), approach and heading stay on
    pp, d = _pp((GOAL[0], 0.0, 0.0))
    assert np.allclose(d, (1.0, 0.0)) and np.allclose(pp, (GOAL[0] - 0.3, 0.0))
    _, terms = _cost(np.array([[0.5, 0.3, 1.0, GOAL[0], 0.0, 0.0]]))
    assert terms["approach"][0] > 0 and terms["heading"][0] > 0


# ---------------- goal frame, blend s, lane, push direction d ----------------
def _gf(box, goal):
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=goal, platform=False)
    x = np.array([[0.0, 0.0, 0.0, *box]])
    gf = goal_frame(x, p, W)
    return gf, push_direction(x, p, W, gf)[0], p


def test_blend_s_is_1_at_goal_and_0_far_away():
    goal = (1.0, 0.5, np.deg2rad(30.0))
    assert np.isclose(_gf((1.0, 0.5, 0.0), goal)[0]["s"][0], 1.0)
    assert _gf((1.0 + 12 * W.blend_length, -4.0, 0.0), goal)[0]["s"][0] < 1e-4  # far = many blend lengths away
    s_mid = _gf((1.5, 0.5, 0.0), goal)[0]["s"][0]
    assert 0 < s_mid < 1


@pytest.mark.parametrize("gyaw", [0.0, 30.0, -60.0])
@pytest.mark.parametrize("t", [-2.0, -0.3, 0.4, 1.5])
@pytest.mark.parametrize("axis", [0, 1])
def test_e_lat_zero_on_goal_lane(gyaw, t, axis):
    g = (1.0, -0.5, np.deg2rad(gyaw))
    ax = np.array([np.cos(g[2]), np.sin(g[2])]) if axis == 0 else np.array([-np.sin(g[2]), np.cos(g[2])])
    box = (g[0] + t * ax[0], g[1] + t * ax[1], 0.2)
    gf, d, _ = _gf(box, g)
    assert gf["e_lat"][0] < 1e-9 and np.isclose(gf["e_long"][0], abs(t))
    assert np.allclose(gf["lane"][0], -np.sign(t) * ax)  # lane points toward the goal
    assert np.allclose(d, -np.sign(t) * ax)  # on the lane: u = a, so d = a


def test_d_is_lane_at_goal_and_toward_goal_far_away():
    goal = (0.0, 0.0, np.deg2rad(30.0))
    _, d_at, _ = _gf((0.0, 0.0, 0.0), goal)
    assert np.allclose(d_at, (np.cos(goal[2]), np.sin(goal[2])))  # at the goal: +goal x axis
    _, d_far, _ = _gf((-8.0, 5.0, 0.0), goal)
    assert np.allclose(d_far, np.array([8.0, -5.0]) / np.hypot(8.0, 5.0), atol=1e-3)


def test_d_never_undefined():
    rng = np.random.default_rng(1)
    goal = (0.3, -0.2, 0.4)
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=goal, platform=False)
    x = np.zeros((400, 6))
    x[:, 3:5] = goal[:2] + rng.normal(scale=[[0.5, 0.5]], size=(400, 2)) * rng.choice([0, 1e-6, 1e-3, 1], (400, 1))
    x[:, 5] = rng.uniform(-np.pi, np.pi, 400)
    d = push_direction(x, p, W)
    assert np.isfinite(d).all() and np.allclose(np.linalg.norm(d, axis=1), 1.0)
    pp, _ = push_point(x, p, W)
    assert np.isfinite(pp).all()


@pytest.mark.parametrize("gyaw", [0.0, 30.0, 40.0])
@pytest.mark.parametrize("k", [0, 1, -1, 2])
def test_goal_terms_zero_at_goal_pose(gyaw, k):
    goal = (1.2, -0.4, np.deg2rad(gyaw))
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=goal, platform=False)
    x = np.array([[-1.0, 2.0, 0.3, goal[0], goal[1], goal[2] + k * np.pi / 2]])
    terms = goal_costs(x, p, W)
    for name in ("box_pos", "aim", "yaw", "line"):
        assert terms[name][0] < 1e-12, name
    assert terminal_cost(x, p, W)[0] < 1e-12


def test_gap_term_keeps_the_box_off_the_platform():
    goal = (C.PLATFORM_FRONT_X - 0.06 - HALF, 0.0, 0.0)  # 6 cm gap, as in the full task
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=goal)
    gap = lambda bx, yaw_deg=0.0: goal_costs(np.array([[0.0, 0.0, 0.0, bx, 0.0, np.deg2rad(yaw_deg)]]), p, W)["gap"][0]  # noqa: E731
    assert gap(goal[0]) == 0.0 and gap(goal[0] - 0.2, 15.0) == 0.0  # at the goal; turned but far back
    assert gap(goal[0], 5.0) == 0.0  # at the goal, a little turned: the corner stays off the platform
    assert gap(goal[0], 15.0) > 0.5  # turned 15 deg: the corner reaches the platform
    assert gap(goal[0] + 0.06) == pytest.approx(W.gap * W.gap_clearance**2)  # flush against the platform
    flush = PlanarParams(dt=0.1, head_x=HEAD_X)  # flush goal: no extra limit
    assert goal_costs(np.array([[0.0, 0.0, 0.0, *flush.goal]]), flush, W)["gap"][0] == 0.0
    off = PlanarParams(dt=0.1, head_x=HEAD_X, goal=goal, platform=False)
    assert goal_costs(np.array([[0.0, 0.0, 0.0, goal[0] + 0.06, 0.0, 0.0]]), off, W)["gap"][0] == 0.0


# ---------------- cost ----------------
def _cost(x, u=None, x_prev=None, p=P):
    u = np.zeros((len(x), 3)) if u is None else u
    x_prev = x if x_prev is None else x_prev
    return running_cost(x, x_prev, u, u, _fp(x, p), CostWeights())


def test_terms_sum_to_total_and_are_nonnegative():
    x = np.array([[0.0, 0.1, 0.2, 1.2, -0.1, 0.1], [0.5, 0.0, 0.0, 1.5, 0.0, 0.0]])
    total, terms = _cost(x, u=np.array([[0.3, 0.1, 0.2], [0.0, 0.0, 0.0]]))
    assert np.allclose(total, sum(terms.values()))
    assert all((v >= 0).all() for v in terms.values())


def test_approach_and_heading_zero_at_push_point():
    _, terms = _cost(_touching(2))  # head on the back side center facing +x: the normal-start push point
    assert terms["approach"][0] < 1e-9 and terms["heading"][0] < 1e-9


def test_cost_is_symmetric_under_90_deg_box_rotation():
    # a square box turned by 90 deg is the same box: same push point, same wrapped yaw, same cost
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(-0.2, 0.8, 50), rng.uniform(-0.8, 0.8, 50), rng.uniform(-np.pi, np.pi, 50),
                         rng.uniform(0.9, 1.6, 50), rng.uniform(-0.3, 0.3, 50), rng.uniform(-0.5, 0.5, 50)])  # fmt: skip
    u = rng.uniform(-0.3, 0.3, (50, 3))
    total, terms = _cost(x, u)
    for k in (1, 2, 3):
        xr = x.copy()
        xr[:, 5] += k * np.pi / 2
        total_r, terms_r = _cost(xr, u)
        for name in terms:
            assert np.allclose(terms[name], terms_r[name]), name
        assert np.allclose(total, total_r)


def test_platform_penalty_only_past_face():
    w = CostWeights()
    at = np.array([[C.PLATFORM_FRONT_X - HEAD_X + 0.01, 0.0, 0.0, GOAL[0], 0.0, 0.0]])
    before = at.copy()
    before[0, 0] -= 0.05
    assert _cost(at)[1]["platform"][0] == w.platform
    assert _cost(before)[1]["platform"][0] == 0


def test_forward_effort_not_dearer_than_sideways():
    _, terms = _cost(np.zeros((2, 6)), u=np.array([[0.3, 0.0, 0.0], [0.0, 0.3, 0.0]]))
    assert terms["effort"][0] <= terms["effort"][1]


def test_box_speed_only_near_goal_in_xy():
    # flush (x at the goal) but 10 cm off center, sliding sideways: not "near the goal", no box_speed cost
    x_prev = np.array([[1.0, 1.0, 0.0, GOAL[0], 0.10, 0.0]])
    x = x_prev.copy()
    x[0, 4] -= 0.02
    assert _cost(x, x_prev=x_prev)[1]["box_speed"][0] == 0
    at = np.array([[1.0, 1.0, 0.0, GOAL[0], 0.0, 0.0]])
    assert _cost(at, x_prev=at - np.array([[0, 0, 0, 0.005, 0, 0]]))[1]["box_speed"][0] > 0


# ---------------- planner ----------------
def test_commands_stay_in_limits_and_plan_shifts():
    cfg = MPPIConfig(num_samples=64, horizon=10)
    pl = _planner(cfg)
    lo, hi = cfg.bounds()
    u = pl.plan(np.array([0.0, 0.0, 0.0, *BOX]))
    assert (u >= lo - 1e-12).all() and (u <= hi + 1e-12).all()
    assert hi[0] <= 0.6  # push speed cap
    assert np.allclose(pl.U[-1], pl.U[-2])  # warm start: last step repeated after the shift
    assert set(pl.last_terms) >= {"box_pos", "approach", "terminal"}


def test_closed_loop_pushes_box_to_goal():
    pl = _planner(MPPIConfig(num_samples=256))
    x = np.array([[0.0, 0.0, 0.0, *BOX]])
    for _ in range(60):  # 6 s
        x, _ = step(x, pl.plan(x[0])[None], P)
    assert abs(x[0, 3] - GOAL[0]) < 0.02
    assert abs(x[0, 4]) < 0.03
    assert abs(wrap_yaw90(x[0, 5])) < np.deg2rad(3.0)


def test_closed_loop_rotated_90_matches_normal():
    # a square box turned 90 deg is the same box: the planar push should be identical
    def run(byaw):
        pl = _planner(MPPIConfig(num_samples=128))
        x = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, byaw]])
        for _ in range(40):
            x, _ = step(x, pl.plan(x[0])[None], P)
        return x[0]

    a, b = run(0.0), run(np.pi / 2)
    assert np.allclose(a[:5], b[:5], atol=1e-6)


# ---------------- skill ----------------
def _yaw_quat(yaw):
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


def _state(robot=(0.0, 0.0, 0.0), box=BOX, box_vel=(0.0, 0.0), base_z=0.32):
    return TaskState(
        base_pos=np.array([robot[0], robot[1], base_z]),
        base_quat=_yaw_quat(robot[2]),
        joint_pos=C.DEFAULT_JOINT_POS.copy(),
        box_pos=np.array([box[0], box[1], C.BOX_SIZE[2] / 2]),
        box_quat=_yaw_quat(box[2]),
        box_lin_vel=np.array([*box_vel, 0.0]),
    )


def _state_from(x, box_vel=(0.0, 0.0)):
    """TaskState from a planar state (1, 6) or (6,)."""
    x = np.asarray(x).reshape(-1)
    return _state(robot=tuple(x[:3]), box=tuple(x[3:6]), box_vel=box_vel)


@pytest.fixture(scope="module")
def walk():
    return WalkSkill()  # the released walking policy (policies/walking/policy.pt)


def _skill(walk, **cfg):
    return PushMPPISkill(walk=walk, config=PushConfig(mppi=MPPIConfig(num_samples=64), **cfg), head_x=HEAD_X)


def _run(sk, s, seconds):
    """Call act() for this long on a fixed state; return the status after."""
    for _ in range(round(seconds / C.POLICY_DT)):
        sk.act(s)
    return sk.status(s)


def test_body_height_is_push_height_from_the_start(walk):
    sk = _skill(walk)
    sk.reset(_state())
    for robot in [(-2.0, 0.0, 0.0), (0.0, 0.0, 0.0)]:  # far from and near the box
        sk.act(_state(robot=robot))
        assert sk.command[3] == PUSH_BODY_HEIGHT


def test_act_returns_12_actions_and_replans_every_0p1s(walk):
    sk = _skill(walk)
    s = _state()
    sk.reset(s)
    a = sk.act(s)
    assert a.shape == (C.NUM_JOINTS,)
    assert sk.cfg.replan_every == 5
    first = sk.command.copy()
    for _ in range(4):
        sk.act(s)
        assert np.allclose(sk.command, first)  # held between replans


def _mon(**cfg):
    from go2_box_climb.skills.push_mppi import PushMonitor

    return PushMonitor(PushConfig(**cfg), P)


def _run_mon(mon, x, seconds, box_speed=0.0, robot_speed=0.0, yaw_rate=0.0, dt=0.1):
    for _ in range(round(seconds / dt)):
        mon.update(np.asarray(x, dtype=float).reshape(-1), box_speed, robot_speed, yaw_rate, dt)
    return mon.end_reason()


def _at(dx=0.0, dyaw_deg=0.0):
    """Planar state with the box dx from the default goal (in x) and turned dyaw; robot behind it."""
    return _touching(box=(GOAL[0] - dx, 0.0, np.deg2rad(dyaw_deg)))[0]


def test_default_tolerance():
    cfg = PushConfig()
    assert np.isclose(cfg.tol_pos, 0.05) and np.isclose(cfg.tol_yaw, np.deg2rad(7.0))
    assert not hasattr(cfg, "hold_pos") and not hasattr(cfg, "hold_yaw")  # one tolerance for hold and success
    assert (cfg.success_time, cfg.stuck_time, cfg.timeout) == (1.0, 3.0, 40.0)


def test_hold_mode_exactly_while_within_tolerance():
    mon = _mon()
    assert not mon.update(_at(0.06), 0.0, 0.1, 0.0, 0.1) and not mon.hold  # outside: MPPI
    mon.update(_at(0.04), 0.0, 0.1, 0.0, 0.1)
    assert mon.hold
    mon.update(_at(0.0, 4.0), 0.0, 0.1, 0.0, 0.1)
    assert mon.hold
    assert mon.update(_at(0.0, 8.0), 0.0, 0.1, 0.0, 0.1) and not mon.hold  # yaw left the tolerance: back to MPPI
    assert np.isclose(mon.hold_time, 0.2)


def test_hold_mode_commands_zero_velocity_at_push_height(walk):
    sk = _skill(walk)
    s = _state_from(_at(0.01))
    sk.reset(s)
    sk.act(s)
    assert sk.hold and np.allclose(sk.command, [0.0, 0.0, 0.0, PUSH_BODY_HEIGHT])


def test_success_needs_tolerance_and_everything_still_for_1s():
    assert _run_mon(_mon(), _at(0.04, 4.0), 0.9) is None
    assert _run_mon(_mon(), _at(0.04, 4.0), 1.0) == "success"  # within 5 cm / 7 deg, all still
    for moving in [dict(box_speed=0.02), dict(robot_speed=0.06), dict(yaw_rate=0.15)]:
        assert _run_mon(_mon(), _at(0.04), 2.0, **moving) is None, moving
    assert _run_mon(_mon(), _at(0.0, 8.0), 2.0) is None  # yaw outside the tolerance: no success


def test_stuck_when_outside_tolerance_and_still_for_3s():
    assert _run_mon(_mon(), _at(0.30), 2.9) is None
    assert _run_mon(_mon(), _at(0.30), 3.0) == "stuck"
    assert _run_mon(_mon(), _at(0.30), 5.0, robot_speed=0.1) is None  # robot still moving: not stuck


def test_robot_vs_box_side_offset_heading():
    from go2_box_climb.skills.push_mppi import robot_vs_box

    side, off, head = robot_vs_box(_touching(2, lateral=0.1)[0], P)
    assert side == "back" and np.isclose(off, 0.1) and np.isclose(head, 0.0, atol=1e-9)


def test_no_contact_and_timeout(walk):
    sk = _skill(walk, contact_timeout=0.5, timeout=1.0)
    sk.reset(_state())
    assert _run(sk, _state(), 0.6) == SkillStatus.FAILURE  # robot never reaches the box
    assert sk.end_reason == "no_contact"
    sk = _skill(walk, contact_timeout=0.5, timeout=1.0)
    s = _state_from(_touching())  # touching, box far from the goal (the policy moves: not "still" in reality)
    sk.reset(s)
    sk.monitor.cfg.stuck_time = 10.0  # a fixed fake state counts as still; isolate the timeout
    assert _run(sk, s, 0.6) == SkillStatus.RUNNING
    assert _run(sk, s, 0.5) == SkillStatus.FAILURE
    assert sk.end_reason == "timeout"


def test_fall_ends_skill(walk):
    sk = _skill(walk)
    sk.reset(_state())
    assert sk.status(_state(base_z=0.1)) == SkillStatus.FAILURE
    assert sk.end_reason == "fell"


def test_default_config():
    cfg = PushConfig()
    assert (cfg.contact_timeout, cfg.timeout) == (40.0, 40.0)
    assert cfg.platform and cfg.goal == DEFAULT_GOAL == (C.BOX_TARGET_POS[0], C.BOX_TARGET_POS[1], 0.0)
    assert (cfg.heading_mode, cfg.path_mode, cfg.field_margin) == ("route", "dubins", -0.07)  # preset mppi_planner
    assert cfg.approach_mode == "field"  # the walking-distance field (straight: only the preset mppi_only)
    assert not hasattr(W, "corner") and "corner" not in _cost(np.zeros((1, 6)) + [0, 0, 0, *BOX])[1]


# ---------------- goal-relative cost and the platform switch ----------------
GOALS = [DEFAULT_GOAL, (0.0, 0.0, 0.0), (-2.3, 0.3, np.deg2rad(30.0)), (1.0, 0.8, -1.2), (0.4, -0.5, np.pi)]


@pytest.mark.parametrize("goal", GOALS)
def test_box_at_goal_has_zero_goal_error(goal):
    x = np.array([goal[0] - 1.5, goal[1] + 1.0, 0.3, goal[0], goal[1], goal[2] + np.pi / 2])
    pos, ex, ey, eyaw = box_errors_planar(x, goal)
    assert max(pos, abs(ex), abs(ey), abs(eyaw)) < 1e-9


def test_box_pos_is_euclidean():
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=(1.0, 0.0, 0.0))
    w = CostWeights()
    x = np.array([[0.0, 0.0, 0.0, 1.3, 0.4, 0.0]])  # 0.5 m from the goal
    assert np.isclose(_cost(x, p=p)[1]["box_pos"][0], w.box_pos * 0.25 + w.box_lin * 0.5)


@pytest.mark.parametrize("goal_deg, box_deg, err_deg", [(30, 30, 0), (30, 120, 0), (30, -60, 0), (30, 40, 10),
                                                        (30, 80, -40), (30, 76, 46 - 90)])  # fmt: skip
def test_yaw_error_wrap90_vs_goal_yaw(goal_deg, box_deg, err_deg):
    goal = (1.7, 0.0, np.deg2rad(goal_deg))
    _, _, _, eyaw = box_errors_planar(np.array([0.0, 0.0, 0.0, 1.7, 0.0, np.deg2rad(box_deg)]), goal)
    assert np.isclose(np.degrees(eyaw), err_deg)
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=goal)
    x = np.array([[0.0, 0.0, 0.0, 1.7, 0.0, np.deg2rad(box_deg)]])  # at the goal position: s = 1
    assert np.isclose(_cost(x, p=p)[1]["yaw"][0], CostWeights().yaw * np.deg2rad(err_deg) ** 2)


def test_aim_and_yaw_blend_smoothly():
    # far: mostly aim; near: mostly yaw; no jump anywhere along the way
    p = PlanarParams(dt=0.1, head_x=HEAD_X, goal=(1.7, 0.0, 0.0))
    far = 6.0 * W.blend_length  # far enough that the blend s is small
    xs = np.array([[0.0, 0.0, 0.0, 1.7 - t, 0.3 * t, 0.3] for t in np.linspace(far, 0.0, 601)])
    terms = goal_costs(xs, p, W)
    assert terms["aim"][0] > 50 * terms["yaw"][0] and terms["yaw"][-1] > 0 and terms["aim"][-1] < 1e-12
    for k in ("aim", "yaw", "line"):
        assert np.abs(np.diff(terms[k])).max() < 0.1, k  # small steps only


def test_platform_off_no_wall_cap():
    on, off = P, PlanarParams(dt=0.1, head_x=HEAD_X, platform=False)
    x = _touching(box=(GOAL[0] - 0.01, 0.0, 0.0))
    x_on, x_off = x, x
    for _ in range(5):
        x_on, _ = step(x_on, _forward(0.4), on)
        x_off, _ = step(x_off, _forward(0.4), off)
    assert np.isclose(x_on[0, 3], GOAL[0])  # capped at the platform face
    assert x_off[0, 3] > GOAL[0] + 0.1  # free to slide past it


def test_platform_off_no_platform_term():
    at = np.array([[C.PLATFORM_FRONT_X - HEAD_X + 0.01, 0.0, 0.0, GOAL[0], 0.0, 0.0]])
    assert _cost(at, p=PlanarParams(dt=0.1, head_x=HEAD_X, platform=False))[1]["platform"][0] == 0


def test_set_target_changes_goal(walk):
    sk = _skill(walk, platform=False)
    assert sk.goal == DEFAULT_GOAL
    sk.set_target((-1.0, 0.5, 0.2))
    assert sk.goal == (-1.0, 0.5, 0.2) and sk.planner.params.goal == (-1.0, 0.5, 0.2)
    assert not sk.planner.params.platform


def test_closed_loop_open_floor_goal():
    # open floor, goal off to the side and turned: box reaches it
    goal = (1.7, 0.3, np.deg2rad(30.0))
    pl = _planner(MPPIConfig(num_samples=256), goal=goal, platform=False)
    x = np.array([[0.0, 0.0, 0.0, *BOX]])
    for _ in range(150):
        x, _ = step(x, pl.plan(x[0])[None], pl.params)
    pos, _, _, eyaw = box_errors_planar(x[0], goal)
    assert pos < 0.05 and abs(eyaw) < np.deg2rad(5.0)


# ---------------- body cost ----------------
def _body_params(cfg=None):
    from go2_box_climb.common.robot_geometry import go2_geometry
    from go2_box_climb.skills.push_mppi import body_box

    cfg = cfg or PushConfig()
    head_x = go2_geometry().head_lower_pos[0] + cfg.contact_margin  # the real head point
    L, Wd, off = body_box(cfg)
    return PlanarParams(dt=0.1, head_x=head_x, body_half_len=L, body_half_wid=Wd, body_offset_x=off, platform=False)


def test_body_size_from_geometry_and_head_outside():
    p = _body_params()
    c = PushConfig()
    assert np.isclose(p.body_half_len + p.body_offset_x, 0.1934 + c.body_front_margin, atol=1e-3)  # front edge
    assert np.isclose(p.body_half_len - p.body_offset_x, 0.1934 + c.body_rear_margin, atol=1e-3)  # rear edge
    assert np.isclose(p.body_half_wid, 0.0465 + 0.0955 + c.body_side_margin, atol=1e-3)
    assert p.head_x > p.body_half_len + p.body_offset_x  # the head point is ahead of the body's front edge


def test_body_front_rear_side_margins():
    # front 0.10, rear 0.02, side 0.03: edges at +0.2934 / -0.2134 / +-0.172 from the base
    p = _body_params(PushConfig(body_front_margin=0.10, body_rear_margin=0.02, body_side_margin=0.03))
    assert np.isclose(p.body_half_len + p.body_offset_x, 0.1934 + 0.10, atol=1e-3)
    assert np.isclose(p.body_half_len - p.body_offset_x, 0.1934 + 0.02, atol=1e-3)
    assert np.isclose(p.body_half_wid, 0.0465 + 0.0955 + 0.03, atol=1e-3)
    # box face 1 cm inside the rear edge -> overlap 1 cm; 1 cm outside the front edge -> none
    rear = p.body_half_len - p.body_offset_x
    x = np.array([[0.0, 0.0, 0.0, -rear - HALF + 0.01, 0.0, 0.0]])
    assert np.isclose(body_overlap(x, p)[0], 0.01)
    front = p.body_half_len + p.body_offset_x
    assert body_overlap(np.array([[0.0, 0.0, 0.0, front + HALF + 0.01, 0.0, 0.0]]), p)[0] == 0


@pytest.mark.parametrize("side", [0, 1, 2, 3])
@pytest.mark.parametrize("lateral", [0.0, 0.15])
@pytest.mark.parametrize("byaw", [0.0, 0.5])
def test_body_zero_when_pushing_with_the_head(side, lateral, byaw):
    p = _body_params()
    box = (1.0, 0.2, byaw)
    out = byaw + SIDE_OUT[side]
    n = np.array([np.cos(out), np.sin(out)])
    head = np.array(box[:2]) + (HALF - 0.01) * n + lateral * np.array([n[1], -n[0]])  # head 1 cm into the side
    ryaw = out + np.pi
    base = head - p.head_x * np.array([np.cos(ryaw), np.sin(ryaw)])
    x = np.array([[*base, ryaw, *box]])
    assert body_overlap(x, p)[0] == 0
    _, terms = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), _fp(x, p), W)
    assert terms["body"][0] == 0


def test_body_positive_when_body_overlaps_box():
    p = _body_params()
    # robot standing right next to the box, its side 5 cm into the box's +y side
    x = np.array([[1.0, HALF + p.body_half_wid - 0.05, 0.0, 1.0, 0.0, 0.0]])
    assert np.isclose(body_overlap(x, p)[0], 0.05)
    _, terms = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), _fp(x, p), W)
    assert np.isclose(terms["body"][0], W.body * 0.05**2)
    # apart -> 0; rotated overlap -> > 0
    assert body_overlap(np.array([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0]]), p)[0] == 0
    assert body_overlap(np.array([[1.0, 0.4, 0.7, 1.0, 0.0, 0.3]]), p)[0] > 0


def test_no_body_when_size_zero():
    assert body_overlap(np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]), P)[0] == 0  # P has no body size


# ---------------------------------------------------------------- path planner (path_mode="dubins")
from go2_box_climb.skills.push_mppi.path_planner import (  # noqa: E402
    PathTracker,
    SideStepPath,
    Wall,
    crosses_wall,
    dubins_shortest,
    path_end,
    plan_box_path,
    sample_path,
)

RHO = 0.59


def test_dubins_straight_length_is_distance():
    p = dubins_shortest((1.0, 0.0, 0.0), (3.0, 0.0, 0.0), RHO)
    assert np.isclose(p.length, 2.0)


def test_dubins_quarter_turn_length():
    p = dubins_shortest((0.0, 0.0, 0.0), (RHO, RHO, np.pi / 2), RHO)  # pure left 90 deg turn
    assert np.isclose(p.length, RHO * np.pi / 2)


def test_dubins_paths_end_on_goal():
    rng = np.random.default_rng(1)
    for _ in range(300):
        s = (*rng.uniform(-2, 2, 2), rng.uniform(-np.pi, np.pi))
        g = (*rng.uniform(-2, 2, 2), rng.uniform(-np.pi, np.pi))
        e = path_end(dubins_shortest(s, g, RHO))
        assert np.hypot(e[0] - g[0], e[1] - g[1]) < 1e-6
        assert abs(np.angle(np.exp(1j * (e[2] - g[2])))) < 1e-6


def test_any_side_box_at_90_equals_box_at_0():
    goal, head = (3.0, 1.0, 0.3), (0.34, 0.0)
    a = plan_box_path((1.0, 0.0, 0.0), goal, head, RHO, 1.0, 0.3)
    b = plan_box_path((1.0, 0.0, np.pi / 2), goal, head, RHO, 1.0, 0.3)
    assert np.isclose(a.score, b.score) and np.isclose(a.path.length, b.path.length)
    assert np.allclose(a.push_point, b.push_point)


def test_waypoints_spacing_and_continuous_heading():
    p = dubins_shortest((0.0, 0.0, 0.0), (1.0, 1.5, np.pi), RHO)
    W = sample_path(p, 0.2)
    step = np.hypot(*np.diff(W[:, :2], axis=0).T)
    assert np.allclose(W[0], p.start) and np.allclose(W[-1, :2], (1.0, 1.5))
    assert np.all(step <= 0.2 + 1e-9) and np.all(step > 0.15)  # arcs: chord slightly < arc length
    dh = np.abs(np.angle(np.exp(1j * np.diff(W[:, 2]))))
    assert np.all(dh <= 0.2 / RHO + 1e-9)  # at most one waypoint step of turning


def test_tracker_carrot_and_end():
    tr = PathTracker(RHO, 0.4, 0.2, 0.10, 1.0, 0.2, head_x=0.34, half_size=0.3, goal=(3.0, 0.0, 0.0))
    x = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    c = tr.target(x)
    assert np.allclose(c, (1.4, 0.0, 0.0), atol=1e-6)  # 0.4 m ahead on the straight path
    x[4] = 0.3  # box 0.3 m off the path, but the head has not touched it yet -> no replan
    tr.target(x)
    assert tr.replans == 0 and not tr.touched
    x[:3] = (1.0 - 0.3 - 0.34, 0.3, 0.0)  # head on the box's back side -> contact, then replan
    tr.target(x)
    assert tr.touched and tr.replans == 1
    x[3:5] = (2.7, 0.3)  # within final_zone (0.5 m) of the goal: carrot = goal, no replan
    assert tr.target(x) == (3.0, 0.0, 0.0)
    assert tr.replans == 1


TASK_GOAL = (C.PLATFORM_FRONT_X - 0.06 - 0.3, 0.0, 0.0)  # the full task's target (6 cm gap)
WALL = Wall(C.PLATFORM_FRONT_X, float("inf"), 0.3)


def test_close_box_gets_a_side_step_not_a_loop():
    box, head = (1.35, -0.213, np.deg2rad(12.4)), (0.29, 0.40)  # full-task seed 9: 36 cm from the goal
    p = plan_box_path(box, TASK_GOAL, head, RHO, 1.0, 0.3, WALL)
    assert p.kind == "side-step" and p.path.length == pytest.approx(0.213 + TASK_GOAL[0] - 1.35)
    (x0, y0, x1, y1, h1), (_, _, x2, y2, h2) = p.path.legs
    assert (x1, y1, h1) == pytest.approx((1.35, 0.0, np.pi / 2))  # leg 1: sideways onto the lane
    assert (x2, y2, h2) == pytest.approx((TASK_GOAL[0], 0.0, 0.0))  # leg 2: straight in, toward the platform
    assert p.push_point == pytest.approx((1.35, -0.213 - 0.3))  # first push on the side facing away from the lane


def test_full_task_starts_never_loop_or_cross_the_platform():
    rng = np.random.default_rng(0)
    for _ in range(100):
        box = (rng.uniform(1.0, 1.4), rng.uniform(-0.5, 0.5), np.deg2rad(rng.uniform(-60, 60)))
        p = plan_box_path(box, TASK_GOAL, (rng.uniform(-0.3, 0.5), rng.uniform(-0.5, 0.5)), RHO, 1.0, 0.3, WALL)
        assert p.path.length < np.hypot(TASK_GOAL[0] - box[0], TASK_GOAL[1] - box[1]) + 0.5
        assert not crosses_wall(p.path, WALL, 0.3)


def test_far_box_keeps_the_dubins_path():
    p = plan_box_path((-0.5, 1.4, 0.2), TASK_GOAL, (-1.1, 0.0), RHO, 1.0, 0.3, WALL)  # warehouse start
    assert p.kind == "dubins"


def test_crosses_wall_sees_box_and_robot():
    into = SideStepPath(((1.0, 0.0, 1.9, 0.0, 0.0),))  # box pushed 20 cm into the platform face
    assert crosses_wall(into, WALL, 0.3) and not crosses_wall(SideStepPath(((1.0, 0.0, 1.64, 0.0, 0.0),)), WALL, 0.3)
    back = SideStepPath(((1.6, 0.0, 1.4, 0.0, np.pi),))  # pushed away from the platform: the robot stands in it
    assert crosses_wall(back, WALL, 0.3)


def test_tracker_follows_side_step_legs_without_cutting_the_corner():
    tr = PathTracker(RHO, 0.4, 0.2, 0.10, 1.0, 0.2, head_x=0.3, half_size=0.3, goal=TASK_GOAL, wall=WALL)
    x = np.array([1.35 - 0.6, -0.213 - 0.1, np.pi / 2, 1.35, -0.213, 0.0])  # robot beside the box
    tr.target(x)
    assert tr.plan.kind == "side-step" and tr.leg == 0
    x[4] = -0.1  # halfway sideways: the carrot is the leg's end on the lane, not a point toward the goal
    assert tr.target(x)[:2] == pytest.approx((1.35, 0.0))
    x[4] = -0.02  # within leg_tol of the corner: leg 2, the carrot moves along the lane
    c = tr.target(x)
    assert tr.leg == 1 and c[1] == pytest.approx(0.0) and c[0] > 1.35
    x[3] = TASK_GOAL[0] - 0.1
    assert tr.target(x) == TASK_GOAL  # near the end: the goal itself


def test_slow_approach_and_steady_push_terms():
    from dataclasses import replace

    w = replace(W, box_slow=50.0, push_steady=5.0)
    p = replace(P, goal=TASK_GOAL)
    gx = TASK_GOAL[0]
    zero, side = np.zeros((1, 3)), np.array([[0.3, 0.2, 0.5]])

    def terms(bx, u=zero, moved=0.05):
        x = _touching(box=(bx, 0.0, 0.0))  # head on the back side
        prev = x.copy()
        prev[0, 3] -= moved
        return running_cost(x, prev, u, u, _fp(x, p), w)[1]

    assert terms(gx - 0.5)["box_slow"][0] == 0.0  # outside the slow zone
    assert terms(gx - 0.05)["box_slow"][0] > terms(gx - 0.2)["box_slow"][0] > 0.0  # stronger closer to the goal
    assert terms(gx - 0.2, side)["push_steady"][0] == pytest.approx(5.0 * (0.2**2 + 0.5**2))
    assert terms(gx - 0.8, side)["push_steady"][0] == 0.0  # far from the goal: free to steer
    x = _touching(box=(gx - 0.2, 0.0, 0.0))
    off = running_cost(x, x, side, side, _fp(x, p), W)[1]
    assert off["box_slow"][0] == 0.0 and off["push_steady"][0] == 0.0  # default weights: off


def test_direct_mode_has_no_tracker_and_no_target():
    from go2_box_climb.skills.push_mppi import PushConfig, make_tracker

    cfg = PushConfig(path_mode="direct")
    assert make_tracker(cfg, 0.34) is None and make_tracker(PushConfig(), 0.34) is not None  # default dubins
    pl = _planner(MPPIConfig(horizon=5, num_samples=8))
    pl.plan(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    assert pl.params.target is None


# ---------------- walking-distance field (the approach cost) ----------------
from go2_box_climb.skills.push_mppi.distance_field import build_field  # noqa: E402

FIELD_KW = dict(half_len=HALF, half_wid=C.BOX_SIZE[1] / 2, inflate=0.22, standoff=0.15, lane_half=0.10, size=6.0,
                cell=0.05, platform=False, wall_x=99.0, switch=0.20, route_min_grad=0.1, route_cancel=0.5)  # fmt: skip


def _field(box=(1.0, 0.0, 0.0), d=(-1.0, 0.0), head=(0.33, 0.0)):
    """Field for pushing the box along d; push point on the outline opposite d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    pp = np.asarray(box[:2]) - HALF * d  # side-center push (box at yaw 0, d along an axis)
    return build_field(box, pp, d, head, **FIELD_KW)


def test_field_equals_straight_distance_with_a_clear_line():
    F = _field(d=(1.0, 0.0))  # push toward +x: push point on the near (-x) side, p_pre at x = 0.55
    for q in [(0.0, 0.0), (-0.5, 0.3), (0.2, -0.4)]:
        straight = np.hypot(q[0] - F.p_pre[0], q[1] - F.p_pre[1])
        assert F.lookup(np.array(q)) == pytest.approx(straight, rel=0.09, abs=0.03)  # 8-connected grid: <= 8 % longer


def test_field_walks_around_the_box_without_local_minimum():
    F = _field(d=(-1.0, 0.0))  # push toward -x: push point on the far (+x) side, robot at -x
    head = np.array([0.33, 0.0])
    assert F.lookup(head) > np.hypot(*(head - F.p_pre)) + 0.5  # the walk goes around the box
    # steepest descent over grid neighbours from the head's cell must reach p_pre: no local minimum
    V = F.values
    iy, ix = np.round((head[::-1] - F.origin[::-1]) / F.cell).astype(int)
    path = [V[iy, ix]]
    for _ in range(500):
        nb = [(iy + a, ix + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
        iy, ix = min(nb, key=lambda c: V[c])
        px, py = F.origin + F.cell * np.array([ix, iy])
        assert not (abs(px - 1.0) < HALF and abs(py) < HALF)  # never through the box itself (band is fine)
        path.append(V[iy, ix])
        if V[iy, ix] == 0.0:
            break
    assert path[-1] == 0.0
    assert np.all(np.diff(path) < 0)  # strictly decreasing along the route


def test_field_blocked_cells_are_never_reachable():
    F = _field(d=(-1.0, 0.0))
    assert not F.free[np.round((np.array([0.0, 1.0]) - F.origin[::-1]) / F.cell).astype(int)[0],
                      np.round((1.0 - F.origin[0]) / F.cell).astype(int)]  # box center is blocked
    # soft band: a blocked cell = its nearest free cell's value + the distance, so always above
    # the smallest free value around it and never 0 (never mistaken for the target)
    assert np.all(F.values[~F.free] > 0)
    assert np.all(np.isfinite(F.values)) and np.all(F.values < F.blocked)
    # no shortcut through the box: touching the robot-side face costs more than the walk around
    head = np.array([1.0 - HALF - 0.01, 0.0])
    assert F.lookup(head) > np.hypot(*(head - F.p_pre)) + 0.5


def test_field_soft_band_smooth_along_box_side_and_corner():
    F = _field(d=(-1.0, 0.0))  # push point on the +x side, robot side is -x
    # head touching the box: slide along the -x side, around the (-x, +y) corner, along the +y side
    a = HALF + 0.01
    pts = [(-a, y) for y in np.linspace(-0.2, a, 25)] + [(x, a) for x in np.linspace(-a, a, 25)[1:]]
    v = F.lookup(np.array(pts) + np.array([1.0, 0.0]))
    assert np.all(np.isfinite(v)) and np.all(v < F.blocked)
    steps = np.abs(np.diff(v))
    assert steps.max() < 0.1  # 2.5 cm apart -> no jump (the old version jumped to the 20 m block value)
    assert v[-1] < v[24] < v[0] + 0.1  # along the +y side the walk to the far (+x) side gets shorter


def _with_field(x, field):
    from dataclasses import replace

    return replace(P, goal=(-1.0, 0.0, 0.0), platform=False, field=field)


def test_field_approach_uses_straight_distance_at_the_push_point():
    F = _field(d=(-1.0, 0.0))
    # robot facing -x with its head on the push point (1.3, 0): pushing
    x = np.array([[1.3 + HEAD_X, 0.0, np.pi, 1.0, 0.0, 0.0]])
    w = CostWeights()
    p = _with_field(x, F)
    _, terms = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), p, w)
    pp, _ = push_point(x, p, w)
    head = x[:, :2] + HEAD_X * np.c_[np.cos(x[:, 2]), np.sin(x[:, 2])]
    assert terms["approach"][0] == pytest.approx(w.approach * np.linalg.norm(head - pp))


def test_field_approach_larger_behind_the_box():
    F = _field(d=(-1.0, 0.0))
    x = np.array([[0.33 - HEAD_X, 0.0, 0.0, 1.0, 0.0, 0.0]])  # robot at -x facing the box, push point at +x
    w = CostWeights()
    p = _with_field(x, F)
    _, terms = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), p, w)
    pp, _ = push_point(x, p, w)
    straight = np.linalg.norm(x[:, :2] + [HEAD_X, 0.0] - pp, axis=1)[0]  # through the box
    assert terms["approach"][0] > w.approach * (straight + 0.5)  # the walk goes around the box


def test_cost_needs_the_field():
    x = np.array([[0.0, 0.0, 0.0, *BOX]])
    with pytest.raises(ValueError):
        running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), P, W)  # P has no field


def test_finite_wall_only_stops_a_box_in_front_of_the_platform():
    from dataclasses import replace

    from go2_box_climb.skills.push_mppi.model import box_front_extent

    p = replace(P, wall_half_y=C.PLATFORM_SIZE[1] / 2)
    # robot pushing a box toward +x so that it would pass the wall: in front of the platform (y 0)
    # it is stopped at the face; beside it (y 2.4) it moves on.
    for y, stopped in ((0.0, True), (2.4, False)):
        box_x = p.wall_x - box_front_extent(0.0, p) - 0.01
        x = np.array([[box_x - HALF - HEAD_X, y, 0.0, box_x, y, 0.0]])
        x2, _ = step(x, np.array([[0.5, 0.0, 0.0]]), p)
        assert (x2[0, 3] <= p.wall_x - HALF + 1e-9) == stopped
    # endless wall (default): stopped in both places
    x = np.array([[1.0, 2.4, 0.0, P.wall_x - HALF - 0.01 + 0.0, 2.4, 0.0]])
    x[0, 0] = x[0, 3] - HALF - HEAD_X
    x2, _ = step(x, np.array([[0.5, 0.0, 0.0]]), P)
    assert x2[0, 3] <= P.wall_x - HALF + 1e-9


# ---------------- heading_mode (always | near) ----------------
from go2_box_climb.skills.push_mppi.cost import heading_closeness  # noqa: E402


def test_heading_closeness_one_at_push_point_zero_far_away():
    from dataclasses import replace

    w = replace(CostWeights(), heading_mode="near", heading_length=0.5)
    c = heading_closeness(np.array([0.0, 0.05, 0.5, 3.0, 6.0]), w)
    assert c[0] == pytest.approx(1.0) and c[1] > 0.9  # at / next to the push point
    assert c[2] == pytest.approx(np.exp(-1))  # one length away
    assert c[3] < 0.01 and c[4] < 1e-4  # far away: free to turn
    assert np.all(np.diff(c) < 0)


def test_heading_near_scales_the_term_with_walking_distance():
    from dataclasses import replace

    from go2_box_climb.skills.push_mppi.cost import approach_distance

    w_always = W  # the default
    w_near = replace(W, heading_mode="near")
    for x in (np.array([[0.33 - HEAD_X, 0.0, 1.0, 1.0, 0.0, 0.0]]),   # far from the push point, turned
              np.array([[-3.0, 2.0, 2.0, 1.0, 0.0, 0.0]])):           # farther
        p = _fp(x)
        _, t_always = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), p, w_always)
        _, t_near = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), p, w_near)
        pp, _ = push_point(x, p, W)
        walk = approach_distance(x[:, :2] + HEAD_X * np.c_[np.cos(x[:, 2]), np.sin(x[:, 2])], pp, p.field)
        assert t_near["heading"][0] == pytest.approx(t_always["heading"][0] * np.exp(-walk[0] / 0.5))
        assert t_near["approach"][0] == t_always["approach"][0]  # nothing else changes


def test_heading_mode_always_is_the_full_term():
    from dataclasses import replace

    rng = np.random.default_rng(1)
    x = np.c_[rng.uniform(-1, 1, (64, 2)), rng.uniform(-3, 3, 64), 1.0 + rng.uniform(-0.2, 0.2, (64, 2)),
              rng.uniform(-0.5, 0.5, 64)]  # fmt: skip
    u = rng.normal(size=(64, 3))
    assert W.heading_mode == "always"  # the default
    w = replace(W, heading_length=0.1)  # heading_length does not matter in "always"
    p = _fp(x)
    _, t = running_cost(x, x, u, u, p, w)
    d = push_direction(x, p, w)
    full = w.heading * ((x[:, 2] - np.arctan2(d[:, 1], d[:, 0]) + np.pi) % (2 * np.pi) - np.pi) ** 2
    assert np.allclose(t["heading"], full, rtol=0, atol=1e-12)


def test_skill_copies_heading_settings_into_the_cost_weights(walk):
    assert PushMPPISkill(walk=walk, config=PushConfig()).planner.cfg.weights.heading_mode == "route"
    cfg = PushConfig(heading_mode="near", heading_length=0.8)
    w = PushMPPISkill(walk=walk, config=cfg).planner.cfg.weights
    assert w.heading_mode == "near" and w.heading_length == 0.8


# ---------------- route experiment (push_mode, heading_mode "route", walk_terminal_mult) ----------------
from dataclasses import replace as _replace  # noqa: E402

from go2_box_climb.skills.push_mppi.cost import box_cost, readiness  # noqa: E402
from go2_box_climb.skills.push_mppi.mppi import evaluate  # noqa: E402


def _route_field(box=(1.0, 0.0, 0.0), d=(-1.0, 0.0), head=(0.33, 0.0)):
    """Field with the skill's own settings (inflate 0.12 m), open floor."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    return build_field(box, np.asarray(box[:2]) - HALF * d, d, head, **{**FB.kw, "platform": False, "wall_x": 99.0})


def _samples(n=64, seed=2):
    pl = _planner()
    return np.random.default_rng(seed).uniform(pl.lo, pl.hi, size=(n, pl.cfg.horizon, 3))


X0S = (np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),  # robot behind the box: pushes at once
       np.array([2.4, 0.3, np.pi, 1.0, 0.0, 0.3]))  # robot beyond the box: must walk around it


def test_route_switches_are_off_in_the_plain_cost_weights(walk):
    assert (W.push_mode, W.heading_mode, W.walk_terminal_mult) == ("blended", "always", 0.0)  # the plain cost
    x = X0S[1][None]
    p = _fp(x)
    _, t = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), p, W)
    assert "gate" not in t
    assert terminal_cost(x, p, W)[0] == W.terminal_scale * box_cost(x, p, W)[0]
    w = PushMPPISkill(walk=walk, config=PushConfig(push_mode="gated", gate_near=0.1, gate_far=0.5,
                                                   walk_terminal_mult=7.0)).planner.cfg.weights  # fmt: skip
    assert (w.push_mode, w.gate_near, w.gate_far, w.walk_terminal_mult) == ("gated", 0.1, 0.5, 7.0)


def test_readiness_ramps_from_gate_far_to_gate_near():
    g = readiness(np.array([0.0, 0.2, 0.3, 0.4, 2.0]), W)  # defaults 0.20 / 0.40 m
    assert np.allclose(g, [1.0, 1.0, 0.5, 0.0, 0.0])


def test_gated_with_g_one_everywhere_equals_blended():
    w = _replace(W, push_mode="gated", gate_near=1e3, gate_far=1e3 + 1)  # every walk < 1 km -> g = 1
    U = _samples()
    for x0 in X0S:
        p = _fp(x0[None])
        cb, _, _ = evaluate(x0, U, np.zeros(3), p, W)
        cg, tg, _ = evaluate(x0, U, np.zeros(3), p, w)
        assert np.allclose(cg, cb, rtol=0, atol=1e-9) and np.all(tg["gate"] == 0)


def test_gated_with_g_zero_gives_no_reward_for_moving_the_box_closer():
    w = _replace(W, push_mode="gated", gate_near=-2.0, gate_far=-1.0)  # walk >= 0 > gate_far -> g = 0
    x0 = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    p = _fp(x0)
    c0 = float(box_cost(x0, p, w)[0])
    untouched, closer, away = x0.copy(), x0.copy(), x0.copy()
    closer[0, 3] += 0.3  # box 0.3 m closer to the goal (1.7, 0)
    away[0, 3] -= 0.3
    zero = np.zeros((1, 3))

    def box_part(x):
        _, t = running_cost(x, x0, zero, zero, p, w, c0)
        return sum(t[k][0] for k in ("box_pos", "aim", "yaw", "line", "gate"))

    assert box_part(closer) == pytest.approx(box_part(untouched)) == pytest.approx(c0)
    assert box_part(away) > c0 + 1.0  # moving it away still costs
    # terminal: the same
    t_c, t_u = terminal_cost(closer, p, w, c0)[0], terminal_cost(untouched, p, w, c0)[0]
    assert t_c == pytest.approx(t_u) == pytest.approx(W.terminal_scale * c0)
    with pytest.raises(ValueError):
        running_cost(x0, x0, zero, zero, p, w)  # gated needs c0


def test_walk_terminal_mult_adds_the_approach_term_at_the_last_state():
    from go2_box_climb.skills.push_mppi.cost import walk_distance

    x = X0S[1][None]
    p = _fp(x)
    w = _replace(W, walk_terminal_mult=50.0)
    extra = terminal_cost(x, p, w)[0] - terminal_cost(x, p, W)[0]
    assert extra == pytest.approx(50.0 * W.approach * walk_distance(x, p, W)[0]) and extra > 0


def test_route_dir_leads_around_the_box_never_through_it():
    F = _route_field()  # push toward -x: push point on the far (+x) side; robot in front at -x
    inside = lambda q: abs(q[0] - 1.0) < HALF and abs(q[1]) < HALF  # noqa: E731
    starts = [(0.33, 0.0), (0.33, 0.05), (0.33, -0.2), (1.0, 0.6), (1.0, -0.6), (0.4, 0.4), (-1.0, 0.0)]
    for s in starts:
        path = F.trace(s)
        assert not any(inside(q) for q in path), s  # never through the box itself
        assert np.linalg.norm(path[-1] - F.p_pre) < 1e-9, s  # reaches p_pre
        length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
        assert length < 1.3 * F.lookup(np.array(s)) + 0.1, s  # about the field's walking distance
    r = F.route(np.array([[0.33, 0.0], [0.33, 0.05]]))
    assert np.allclose(np.linalg.norm(r, axis=1), 1.0)


def test_route_heading_faces_d_once_ready_and_the_route_while_walking():
    w_route = _replace(W, heading_mode="route")
    zero = np.zeros((1, 3))
    # ready: head on the push point (back side center), facing d = +x -> no heading cost in both modes
    x = np.array([[1.0 - HALF - HEAD_X, 0.0, 0.0, 1.0, 0.0, 0.0]])
    p = _fp(x)
    _, ta = running_cost(x, x, zero, zero, p, W)
    _, tr = running_cost(x, x, zero, zero, p, w_route)
    assert tr["heading"][0] == pytest.approx(ta["heading"][0], abs=1e-9)
    # walking: robot beyond the box (push point on the near side), facing along the route at its head
    x = np.array([[2.4, 0.0, np.pi, 1.0, 0.0, 0.0]])
    p = _fp(x)
    head = x[0, :2] + HEAD_X * np.array([np.cos(x[0, 2]), np.sin(x[0, 2])])
    r = p.field.route(head)
    x_r = x.copy()
    x_r[0, 2] = np.arctan2(r[1], r[0])
    p = _fp(x_r)
    _, tr = running_cost(x_r, x_r, zero, zero, p, w_route)
    _, ta = running_cost(x_r, x_r, zero, zero, p, W)
    assert tr["heading"][0] < 0.2 * ta["heading"][0]  # route: small; always: faces the wrong way


# ---------------- route v2 / v3: walk_clearance, route_heading_weight, near-goal relax ----------------
from go2_box_climb.skills.push_mppi.cost import goal_relax  # noqa: E402
from go2_box_climb.skills.push_mppi.model import body_separation  # noqa: E402


def test_new_route_switches_are_off_in_the_plain_cost_weights(walk):
    assert (W.walk_clearance, W.route_heading, W.near_goal_relax, W.relax_weights) == (0.0, None, False, False)
    cfg = PushConfig()
    assert cfg.route_cancel == 0.5 and FB.kw["route_cancel"] == 0.5
    w = PushMPPISkill(walk=walk, config=PushConfig(walk_clearance=0.08, route_heading_weight=15.0,
                                                   near_goal_relax=True, relax_near=0.1, relax_far=0.3)).planner.cfg.weights
    assert (w.walk_clearance, w.route_heading, w.near_goal_relax, w.relax_near, w.relax_far) == (0.08, 15.0, True, 0.1, 0.3)


def test_body_separation_is_signed_overlap_and_grows_with_the_box():
    p = PlanarParams(dt=0.1, head_x=HEAD_X, body_half_len=0.3, body_half_wid=0.2)
    x = np.array([[1.0, 0.6, 0.0, 1.0, 0.0, 0.0]])  # body side 0.4 m from the box center: 0.1 m gap to the box face
    assert body_separation(x, p)[0] == pytest.approx(-0.1)
    assert body_overlap(x, p)[0] == 0.0
    assert body_overlap(x, p, 0.15)[0] == pytest.approx(0.05)  # box grown by 0.15 m: 5 cm overlap


def test_walk_clearance_grows_the_box_only_while_not_ready():
    zero = np.zeros((1, 3))
    w = _replace(W, walk_clearance=0.08)
    pb = _replace(P, body_half_len=0.32, body_half_wid=0.19)  # a body rectangle like the Go2's
    # robot beside the box, body side 4 cm from the box side, head far from the push point (g = 0)
    x = np.array([[1.0, HALF + 0.19 + 0.04, 0.0, 1.0, 0.0, 0.0]])
    p = _fp(x, pb)
    _, t0 = running_cost(x, x, zero, zero, p, W)
    _, t1 = running_cost(x, x, zero, zero, p, w)
    assert t0["body"][0] == 0.0 and t1["body"][0] > 0.0
    # ready (head on the push point): the clearance is gone, the body term is the default one
    x = np.array([[1.0 - HALF - HEAD_X, 0.0, 0.0, 1.0, 0.0, 0.0]])
    p = _fp(x, pb)
    assert running_cost(x, x, zero, zero, p, w)[1]["body"][0] == running_cost(x, x, zero, zero, p, W)[1]["body"][0]


def test_route_heading_weight_scales_only_the_route_heading():
    zero = np.zeros((1, 3))
    x = np.array([[2.4, 0.3, np.pi, 1.0, 0.0, 0.0]])  # walking around, facing away from the route
    p = _fp(x)
    h5 = running_cost(x, x, zero, zero, p, _replace(W, heading_mode="route"))[1]["heading"][0]
    h15 = running_cost(x, x, zero, zero, p, _replace(W, heading_mode="route", route_heading=15.0))[1]["heading"][0]
    assert h15 == pytest.approx(3 * h5) and h5 > 0
    a = running_cost(x, x, zero, zero, p, _replace(W, route_heading=15.0))[1]["heading"][0]  # "always": unchanged
    assert a == running_cost(x, x, zero, zero, p, W)[1]["heading"][0]


def test_near_goal_relax_gives_the_baseline_cost_near_the_goal():
    w_relax = _replace(W, push_mode="gated", heading_mode="route", near_goal_relax=True)
    n = goal_relax(np.array([[0, 0, 0, 1.7, 0, 0], [0, 0, 0, 1.7 - 0.275, 0, 0], [0, 0, 0, 1.0, 0, 0]], float), P, w_relax)
    assert np.allclose(n, [1.0, 0.5, 0.0])  # 0 / 0.275 / 0.7 m from the goal (relax 0.15-0.40 m)
    # box 10 cm from the goal (n = 1), robot not ready: gate term 0, heading = d (as "always")
    x0 = np.array([[0.0, 0.8, 0.0, 1.6, 0.0, 0.0]])
    p = _fp(x0)
    c0 = float(box_cost(x0, p, W)[0])
    x = x0.copy()
    x[0, 3] += 0.05  # moved closer while not ready
    zero = np.zeros((1, 3))
    _, tr = running_cost(x, x0, zero, zero, p, w_relax, c0)
    _, tb = running_cost(x, x0, zero, zero, p, W)
    assert tr["gate"][0] == 0.0 and tr["heading"][0] == pytest.approx(tb["heading"][0])
    assert terminal_cost(x, p, w_relax, c0)[0] == pytest.approx(terminal_cost(x, p, W)[0])


def test_planner_logs_the_effective_sample_size():
    pl = _planner(goal=(3.0, 0.0, 0.0), platform=False)
    assert np.isnan(pl.last_ess)
    pl.plan(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    assert 1.0 <= pl.last_ess <= pl.cfg.num_samples


def test_relax_weights_gives_exactly_the_baseline_cost_at_the_goal():
    """route_v4 (route + walk clearance + route heading 15 + near-goal relax + relax_weights): with the box
    within relax_near of the target (n = 1), running and terminal cost equal the baseline, for robots
    anywhere (walking, g = 0, or ready)."""
    pb = _replace(P, body_half_len=0.32, body_half_wid=0.19)
    v4 = _replace(W, push_mode="gated", heading_mode="route", approach=15.0, walk_terminal_mult=50.0,
                  walk_clearance=0.08, route_heading=15.0, near_goal_relax=True, relax_weights=True)  # fmt: skip
    v3 = _replace(v4, relax_weights=False)
    rng = np.random.default_rng(3)
    gx, gy, _ = pb.goal
    K = 64
    box = np.c_[gx + rng.uniform(-0.08, 0.08, K), gy + rng.uniform(-0.08, 0.08, K), rng.uniform(-0.1, 0.1, K)]
    robot = np.c_[gx + rng.uniform(-2.0, -0.3, K), gy + rng.uniform(-1.0, 1.0, K), rng.uniform(-3, 3, K)]
    x = np.c_[robot, box]
    x0 = x[:1]
    p = _fp(x0, pb)
    c0 = float(box_cost(x0, p, W)[0])
    zero = np.zeros((K, 3))
    u = rng.normal(size=(K, 3)) * 0.2
    assert np.all(goal_relax(x, p, v4) == 1.0)
    cb, tb = running_cost(x, x, u, zero, p, W)
    c4, t4 = running_cost(x, x, u, zero, p, v4, c0)
    assert np.allclose(c4, cb, rtol=0, atol=1e-9)
    assert np.allclose(terminal_cost(x, p, v4, c0), terminal_cost(x, p, W), rtol=0, atol=1e-9)
    c3, _ = running_cost(x, x, u, zero, p, v3, c0)
    assert not np.allclose(c3, cb)  # route_v3 (no relax_weights) is not the baseline at the goal
    # far from the goal (n = 0) relax_weights changes nothing
    far = x.copy()
    far[:, 3] -= 1.0
    pf = _fp(far[:1], pb)
    c0f = float(box_cost(far[:1], pf, W)[0])
    assert np.allclose(running_cost(far, far, u, zero, pf, v4, c0f)[0], running_cost(far, far, u, zero, pf, v3, c0f)[0])
    assert np.allclose(terminal_cost(far, pf, v4, c0f), terminal_cost(far, pf, v3, c0f))


# ---------------- box_path_mode (direct | field) ----------------
from go2_box_climb.skills.push_mppi.cost import box_distance  # noqa: E402
from go2_box_climb.skills.push_mppi.distance_field import build_box_field  # noqa: E402
from go2_box_climb.skills.push_mppi.mppi import with_box_field  # noqa: E402
from go2_box_climb.skills.push_mppi.push_skill import make_box_field_builder  # noqa: E402


def test_box_path_mode_direct_is_the_default_and_unchanged(walk):
    assert PushConfig().box_path_mode == "direct" and W.box_path_mode == "direct"
    assert make_box_field_builder(PushConfig()) is None
    pl = PushMPPISkill(walk=walk, config=PushConfig()).planner
    assert pl.box_field_builder is None
    # direct mode ignores a box field even if one is set: cost identical with and without it
    x0 = X0S[1]
    p = _fp(x0[None])
    pf = with_box_field(p, x0, W, make_box_field_builder(PushConfig(box_path_mode="field")))
    U = _samples()
    c, _, _ = evaluate(x0, U, np.zeros(3), p, W)
    cf, _, _ = evaluate(x0, U, np.zeros(3), pf, W)
    assert pf.box_field is not None and np.array_equal(c, cf)


def test_box_field_on_open_floor_is_the_straight_distance_via_the_pre_goal_point():
    cfg = PushConfig(box_path_mode="field")
    goal, lane = np.array([3.0, 0.5]), np.array([1.0, 0.0])
    F = build_box_field(goal, lane, (-1.0, -0.5), platform=False, wall_x=99.0, **make_box_field_builder(cfg).kw)
    p_pre = goal - cfg.pre_goal_dist * lane
    for b in [(-1.0, -0.5), (0.0, 1.5), (2.0, -0.4), (2.4, 0.5)]:
        straight = np.linalg.norm(np.asarray(b) - p_pre) + cfg.pre_goal_dist
        D = F.lookup(np.asarray(b)) + F.standoff
        assert D == pytest.approx(straight, rel=0.09, abs=0.05), b  # 8-connected grid: <= 8 % longer
    assert F.values.shape[1] * F.cell >= 4.0 + 2 * cfg.box_field_pad - F.cell  # covers box ... goal + padding


@pytest.mark.parametrize("box", [(1.4, 0.0), (1.1, 2.4), (0.0, -1.0)])  # B, E, and a box off to the side
def test_box_field_route_never_enters_the_platform_and_reaches_the_goal(box):
    cfg = PushConfig(box_path_mode="field")
    pb = make_box_field_builder(cfg)
    x0 = np.array([0.0, 0.0, 0.0, *box, 0.0])
    p = with_box_field(_planner().params, x0, W, pb)  # platform on, default goal (1.7, 0)
    F = p.box_field
    path = F.trace(np.asarray(box))
    # reaches the pre-goal point, or, if p_pre lies in the grown band (E: sideways lane along the platform
    # face), the nearest free cell, where the search starts (value 0)
    end = path[-1]
    assert np.linalg.norm(end - F.p_pre) < 1e-9 or (F.lookup(end) < F.cell
                                                    and np.linalg.norm(end - F.p_pre) <= cfg.box_field_margin + 2 * F.cell)
    assert np.all(path[:, 0] <= C.PLATFORM_FRONT_X - C.BOX_SIZE[0] / 2 + 1e-9)  # ... with the box never in the platform
    assert F.lookup(np.asarray(p.goal[:2])) < 1.0  # the goal (inside the grown band) is reachable


# ---------------- push study: mppi_only vs mppi_planner ----------------
from go2_box_climb.skills.push_mppi import cost as _cost_mod  # noqa: E402
from go2_box_climb.skills.push_mppi.cost import approach_distance, route_direction  # noqa: E402
from go2_box_climb.skills.push_mppi.model import head_point  # noqa: E402


def _study_options(name):
    """run_study.py config -> {option: value} (flags: True)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "push_mppi"))
    import run_study

    opts, toks = {}, list(run_study.ALL_CONFIGS[name])
    while toks:
        k = toks.pop(0)
        opts[k] = toks.pop(0) if toks and not toks[0].startswith("--") else True
    return opts


def test_study_configs_use_the_presets():
    assert _study_options("mppi_planner") == {"--preset": "mppi_planner"}
    assert _study_options("mppi_only") == {"--preset": "mppi_only"}
    assert set(PRESETS) == {"mppi_planner", "mppi_only"}


def test_presets_hold_the_chosen_values_and_mppi_planner_is_the_default():
    assert PushConfig() == preset_config("mppi_planner")
    assert PRESETS["mppi_planner"] == dict(
        approach_mode="field", path_mode="dubins", box_path_mode="direct", push_mode="gated", near_goal_relax=True,
        heading_mode="route", approach_weight=15.0, walk_terminal_mult=50.0, walk_clearance=0.10,
        route_heading_weight=15.0, relax_weights=True, field_margin=-0.07, gap_clearance=0.02,
        box_slow=50.0, push_steady=5.0)
    assert PRESETS["mppi_only"] == dict(
        approach_mode="straight", path_mode="direct", box_path_mode="direct", push_mode="gated", near_goal_relax=True,
        heading_mode="route", approach_weight=5.0, walk_terminal_mult=0.0, walk_clearance=0.08,
        route_heading_weight=None, relax_weights=False, field_margin=-0.07, gap_clearance=0.06,
        box_slow=0.0, push_steady=0.0)
    assert all(p.keys() == PRESETS["mppi_planner"].keys() for p in PRESETS.values())  # every preset sets everything
    only = preset_config("mppi_only", walk_clearance=0.2)  # keyword arguments override the preset
    assert only.approach_mode == "straight" and only.walk_clearance == 0.2
    with pytest.raises(ValueError):
        preset_config("nope")


def test_skill_copies_the_preset_approach_weight(walk):
    assert PushMPPISkill(walk=walk, config=PushConfig()).planner.cfg.weights.approach == 15.0
    w = PushMPPISkill(walk=walk, config=preset_config("mppi_only")).planner.cfg.weights
    assert (w.approach, w.approach_base, w.approach_mode) == (5.0, CostWeights.approach, "straight")
    assert w.gap_clearance == 0.06


def test_study_skills_differ_only_in_approach_mode_weights_and_the_dubins_tracker(walk):
    shared = dict(push_mode="gated", near_goal_relax=True, heading_mode="route", walk_clearance=0.08)
    only = PushMPPISkill(walk=walk, config=PushConfig(approach_mode="straight", path_mode="direct", **shared)).planner
    plan = PushMPPISkill(walk=walk, config=PushConfig(approach_mode="field", path_mode="dubins", **shared)).planner
    assert _replace(only.cfg.weights, approach_mode="field") == plan.cfg.weights  # W and route_dir only
    assert only.tracker is None and plan.tracker is not None  # d_far: the dubins carrot (target) vs the goal


def test_straight_differs_from_field_only_in_W_and_route_dir(monkeypatch):
    w_f = _replace(W, push_mode="gated", near_goal_relax=True, heading_mode="route", walk_clearance=0.08)
    w_s = _replace(w_f, approach_mode="straight")
    for x0 in X0S:
        p = _fp(x0[None])
        U = _samples()
        # straight: W = |head - p*|, r = unit(p_pre - head)
        x = np.array([x0])
        pp, _ = push_point(x, p, w_s)
        head = head_point(x, p.head_x)
        assert approach_distance(head, pp, p.field, "straight")[0] == pytest.approx(np.linalg.norm(head - pp))
        r = route_direction(head, p.field, w_s)[0]
        assert np.allclose(r, (p.field.p_pre - head[0]) / np.linalg.norm(p.field.p_pre - head[0]))
        c_f, _, _ = evaluate(x0, U, np.zeros(3), p, w_f)
        c_s, _, _ = evaluate(x0, U, np.zeros(3), p, w_s)
        if x0 is X0S[1]:
            assert not np.allclose(c_f, c_s)  # walking around the box: the two modes differ
        # with W and route_dir forced to the field's, straight gives exactly the field cost
        orig = _cost_mod.approach_distance
        monkeypatch.setattr(_cost_mod, "approach_distance", lambda h, q, f, mode="field": orig(h, q, f, "field"))
        monkeypatch.setattr(_cost_mod, "route_direction", lambda h, f, w: f.route(h))
        c_s2, _, _ = evaluate(x0, U, np.zeros(3), p, w_s)
        monkeypatch.undo()
        assert np.array_equal(c_f, c_s2)


def test_mppi_only_builds_no_field_and_gives_the_same_cost(walk):
    from go2_box_climb.skills.push_mppi.distance_field import DistanceField, FieldBuilder, StraightGuide, StraightGuideBuilder

    only = PushMPPISkill(walk=walk, config=preset_config("mppi_only")).planner
    plan = PushMPPISkill(walk=walk, config=preset_config("mppi_planner")).planner
    assert isinstance(only.field_builder, StraightGuideBuilder) and isinstance(plan.field_builder, FieldBuilder)
    x0 = X0S[1]
    only.plan(x0)
    assert isinstance(only.params.field, StraightGuide) and not isinstance(only.params.field, DistanceField)
    # same cost as with the old field-based p_pre (the field's target is the same point)
    w = only.cfg.weights
    p_guide = with_field(only.params, x0, w, only.field_builder)
    p_field = with_field(only.params, x0, w, make_field_builder(PushConfig()))
    assert np.allclose(p_guide.field.p_pre, p_field.field.p_pre)
    U = _samples()
    c_g, _, _ = evaluate(x0, U, np.zeros(3), p_guide, w)
    c_f, _, _ = evaluate(x0, U, np.zeros(3), p_field, w)
    assert np.array_equal(c_g, c_f)
    path = p_guide.field.trace(x0[:2])  # debug view: straight segment to p_pre
    assert np.allclose(path[0], x0[:2]) and np.allclose(path[-1], p_guide.field.p_pre)


def test_temperature_hits_the_target_ess():
    from go2_box_climb.skills.push_mppi.mppi import temperature_for_ess

    costs = np.random.default_rng(0).gamma(2.0, 500.0, size=512)  # spread like the push costs (1e2-1e4)
    lam = temperature_for_ess(costs, 0.1)
    w = np.exp(-(costs - costs.min()) / lam)
    w /= w.sum()
    assert 1.0 / np.sum(w**2) == pytest.approx(51.2, rel=0.05)
    assert temperature_for_ess(np.full(8, 3.0), 0.1) == 1.0


def test_body_at_the_platform_face_costs():
    from go2_box_climb.skills.push_mppi.model import body_at_wall

    p = PlanarParams(dt=0.1, head_x=HEAD_X, body_half_len=0.3, body_half_wid=0.15)
    wall = p.wall_x
    # robot turned sideways (yaw 90 deg) next to the platform: head far from the face, body side on it
    x = np.array([[wall - 0.1, 0.5, np.pi / 2, 0, 0, 0], [wall - 0.5, 0.5, np.pi / 2, 0, 0, 0]])
    assert body_at_wall(x, p).tolist() == [True, False]
    assert not body_at_wall(x, PlanarParams(dt=0.1, head_x=HEAD_X, body_half_len=0.3, body_half_wid=0.15, platform=False)).any()
