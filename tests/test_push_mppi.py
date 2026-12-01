"""Fast tests of the MPPI push skill (planar model, cost, push point, planner, skill). No simulator."""

import numpy as np
import pytest

from go2_box_climb.common import constants as C
from go2_box_climb.common.skill import SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill
from go2_box_climb.skills.push_mppi import (
    DEFAULT_GOAL,
    CostWeights,
    MPPIConfig,
    MPPIPlanner,
    PlanarParams,
    PushConfig,
    PushMPPISkill,
)
from go2_box_climb.skills.push_mppi.cost import (
    goal_costs,
    goal_frame,
    push_direction,
    push_point,
    running_cost,
    terminal_cost,
)
from go2_box_climb.skills.push_mppi.model import body_overlap, face_gap, nearest_side, step, wrap_yaw90
from go2_box_climb.skills.push_mppi.push_skill import box_errors_planar

GOAL = DEFAULT_GOAL
HEAD_X = 0.3  # a plausible head offset; the skill reads the real one from the Go2 USD
P = PlanarParams(dt=0.1, head_x=HEAD_X)
BOX = (C.BOX_START_POS[0], 0.0, 0.0)
HALF = C.BOX_SIZE[0] / 2
SIDE_OUT = {0: 0.0, 1: np.pi / 2, 2: np.pi, 3: -np.pi / 2}  # outward normal angle of each side (box frame)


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
W = CostWeights()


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
    assert _gf((6.0, -4.0, 0.0), goal)[0]["s"][0] < 1e-4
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


# ---------------- cost ----------------
def _cost(x, u=None, x_prev=None, p=P):
    u = np.zeros((len(x), 3)) if u is None else u
    x_prev = x if x_prev is None else x_prev
    _, info = step(x, np.zeros((len(x), 3)), PlanarParams(dt=0.0, head_x=HEAD_X))  # info without moving
    return running_cost(x, x_prev, u, u, info, p, CostWeights())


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
    pl = MPPIPlanner(HEAD_X, cfg)
    lo, hi = cfg.bounds()
    u = pl.plan(np.array([0.0, 0.0, 0.0, *BOX]))
    assert (u >= lo - 1e-12).all() and (u <= hi + 1e-12).all()
    assert hi[0] <= 0.4  # slow push
    assert np.allclose(pl.U[-1], pl.U[-2])  # warm start: last step repeated after the shift
    assert set(pl.last_terms) >= {"box_pos", "approach", "terminal"}


def test_closed_loop_pushes_box_to_goal():
    pl = MPPIPlanner(HEAD_X, MPPIConfig(num_samples=256))
    x = np.array([[0.0, 0.0, 0.0, *BOX]])
    for _ in range(60):  # 6 s
        x, _ = step(x, pl.plan(x[0])[None], P)
    assert abs(x[0, 3] - GOAL[0]) < 0.02
    assert abs(x[0, 4]) < 0.03
    assert abs(wrap_yaw90(x[0, 5])) < np.deg2rad(3.0)


def test_closed_loop_rotated_90_matches_normal():
    # a square box turned 90 deg is the same box: the planar push should be identical
    def run(byaw):
        pl = MPPIPlanner(HEAD_X, MPPIConfig(num_samples=128))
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
    assert np.isclose(cfg.tol_pos, 0.05) and np.isclose(cfg.tol_yaw, np.deg2rad(5.0))
    assert not hasattr(cfg, "hold_pos") and not hasattr(cfg, "hold_yaw")  # one tolerance for hold and success
    assert (cfg.success_time, cfg.stuck_time, cfg.timeout, cfg.timeout_open) == (1.0, 3.0, 40.0, 45.0)


def test_hold_mode_exactly_while_within_tolerance():
    mon = _mon()
    assert not mon.update(_at(0.06), 0.0, 0.1, 0.0, 0.1) and not mon.hold  # outside: MPPI
    mon.update(_at(0.04), 0.0, 0.1, 0.0, 0.1)
    assert mon.hold
    mon.update(_at(0.0, 4.0), 0.0, 0.1, 0.0, 0.1)
    assert mon.hold
    assert mon.update(_at(0.0, 6.0), 0.0, 0.1, 0.0, 0.1) and not mon.hold  # yaw left the tolerance: back to MPPI
    assert np.isclose(mon.hold_time, 0.2)


def test_hold_mode_commands_zero_velocity_at_push_height(walk):
    sk = _skill(walk)
    s = _state_from(_at(0.01))
    sk.reset(s)
    sk.act(s)
    assert sk.hold and np.allclose(sk.command, [0.0, 0.0, 0.0, PUSH_BODY_HEIGHT])


def test_success_needs_tolerance_and_everything_still_for_1s():
    assert _run_mon(_mon(), _at(0.04, 4.0), 0.9) is None
    assert _run_mon(_mon(), _at(0.04, 4.0), 1.0) == "success"  # within 5 cm / 5 deg, all still
    for moving in [dict(box_speed=0.02), dict(robot_speed=0.06), dict(yaw_rate=0.15)]:
        assert _run_mon(_mon(), _at(0.04), 2.0, **moving) is None, moving
    assert _run_mon(_mon(), _at(0.0, 6.0), 2.0) is None  # yaw outside the tolerance: no success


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
    xs = np.array([[0.0, 0.0, 0.0, 1.7 - t, 0.3 * t, 0.3] for t in np.linspace(3.0, 0.0, 301)])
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
    pl = MPPIPlanner(HEAD_X, MPPIConfig(num_samples=256), goal=goal, platform=False)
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
    _, terms = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), step(x, np.zeros((1, 3)), p)[1], p, W)
    assert terms["body"][0] == 0


def test_body_positive_when_body_overlaps_box():
    p = _body_params()
    # robot standing right next to the box, its side 5 cm into the box's +y side
    x = np.array([[1.0, HALF + p.body_half_wid - 0.05, 0.0, 1.0, 0.0, 0.0]])
    assert np.isclose(body_overlap(x, p)[0], 0.05)
    _, terms = running_cost(x, x, np.zeros((1, 3)), np.zeros((1, 3)), step(x, np.zeros((1, 3)), p)[1], p, W)
    assert np.isclose(terms["body"][0], W.body * 0.05**2)
    # apart -> 0; rotated overlap -> > 0
    assert body_overlap(np.array([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0]]), p)[0] == 0
    assert body_overlap(np.array([[1.0, 0.4, 0.7, 1.0, 0.0, 0.3]]), p)[0] > 0


def test_no_body_when_size_zero():
    assert body_overlap(np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]), P)[0] == 0  # P has no body size
