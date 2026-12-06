"""Jump trajectory optimization: leg math, scene, reference format, and one full solve."""

import copy

import numpy as np
import pytest

pytest.importorskip("casadi", reason="trajectory optimization needs the \"to\" extra: pip install -e \".[to]\"")

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.formats import JumpReference  # noqa: E402
from go2_box_climb.skills.jump.to import planar_model as pm  # noqa: E402
from go2_box_climb.skills.jump.to.reference import joints_12  # noqa: E402

# Made-up link lengths: these tests check the math, not the Go2's measurements.
L1, L2 = 0.2, 0.25


def test_ik_inverts_fk():
    rng = np.random.default_rng(0)
    t = rng.uniform(-1.0, 2.0, 200)
    c = rng.uniform(-2.6, -0.3, 200)  # knee bent backward, as on the Go2
    x, z = pm.leg_fk(t, c, L1, L2)
    t2, c2 = pm.leg_ik(x, z, L1, L2)
    np.testing.assert_allclose(t2, t, atol=1e-9)
    np.testing.assert_allclose(c2, c, atol=1e-9)


def test_jacobian_matches_finite_differences():
    t, c, h = 0.7, -1.4, 1e-6
    (dx_dt, dx_dc), (dz_dt, dz_dc) = pm.leg_jacobian(t, c, L1, L2)
    x0, z0 = pm.leg_fk(t, c, L1, L2)
    xt, zt = pm.leg_fk(t + h, c, L1, L2)
    xc, zc = pm.leg_fk(t, c + h, L1, L2)
    np.testing.assert_allclose([dx_dt, dz_dt], [(xt - x0) / h, (zt - z0) / h], atol=1e-5)
    np.testing.assert_allclose([dx_dc, dz_dc], [(xc - x0) / h, (zc - z0) / h], atol=1e-5)


def test_torques_balance_the_foot_force():
    """Virtual work: motor power tau . qdot equals minus the force's power on the foot."""
    t, c, theta, fx, fz = 0.8, -1.5, 0.2, 30.0, 120.0
    tau = np.array(pm.leg_torques(t, c, theta, fx, fz, L1, L2))
    qdot = np.array([0.3, -0.7])
    (a, b), (d, e) = pm.leg_jacobian(t, c, L1, L2)
    foot_vel_body = np.array([[a, b], [d, e]]) @ qdot
    foot_vel_world = np.array(pm.body_to_world(*foot_vel_body, theta))
    assert tau @ qdot == pytest.approx(-np.array([fx, fz]) @ foot_vel_world)


def test_rotations_and_quaternion():
    theta = 0.3
    v = np.array(pm.body_to_world(1.0, 0.0, theta))
    np.testing.assert_allclose(pm.world_to_body(*v, theta), [1.0, 0.0], atol=1e-12)
    assert v[1] < 0  # positive pitch = nose down
    qx, qy, qz, qw = pm.pitch_to_quat(theta)
    assert (qx, qz) == (0.0, 0.0) and qy == pytest.approx(np.sin(theta / 2)) and qw == pytest.approx(np.cos(theta / 2))


def test_joints_12_uses_the_contract_order():
    q = C.DEFAULT_JOINT_POS
    side = np.array([[q[4], q[8], q[6], q[10]]])  # front thigh, front calf, rear thigh, rear calf
    np.testing.assert_allclose(joints_12(side)[0], q)


def test_scene_height_profile():
    """Ground, box top and platform top, with each step almost fully up at its edge."""
    from go2_box_climb.skills.jump.to.optimizer import ground_to_box_task, terrain_height

    task = ground_to_box_task()
    box_front, box_top = task.steps[0]
    platform_front, platform_top = task.steps[1]
    assert (box_front, box_top) == (1.4, C.BOX_SIZE[2]) and (platform_front, platform_top) == (2.0, C.PLATFORM_SIZE[2])
    h = lambda x: float(terrain_height(x, task, xp=np))  # noqa: E731
    assert h(1.0) == pytest.approx(0.0, abs=1e-6)
    assert h(box_front) > 0.95 * box_top  # already 95.8% up at the box edge
    assert h(1.7) == pytest.approx(box_top, abs=1e-6)
    assert h(platform_front) > box_top + 0.95 * (platform_top - box_top)


# ---------------------------------------------------------------------------------------
# Tests that need the Go2 USD (pxr; internet the first time) and one full solve (~30 s)
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def robot():
    pytest.importorskip("pxr")
    from go2_box_climb.skills.jump.to.robot_params import jump_robot_params

    return jump_robot_params()


@pytest.fixture(scope="module")
def solution(robot):
    pytest.importorskip("casadi")
    from go2_box_climb.skills.jump.to.optimizer import ground_to_box_task, solve_jump

    return solve_jump(ground_to_box_task(), robot)


def test_robot_numbers_come_from_the_usd(robot):
    assert robot.mass == pytest.approx(15.019, abs=1e-3)  # sum of all 17 links in the USD
    assert robot.trunk_half_size == pytest.approx((0.3762 / 2, 0.114 / 2), abs=1e-4)  # trunk collision box
    assert robot.head_lower[2] == pytest.approx(0.047, abs=1e-4)  # lower head collision sphere
    assert robot.thigh_half_thickness == pytest.approx(0.017, abs=1e-4)
    assert abs(robot.com_offset[0]) < 0.02 and -0.04 < robot.com_offset[1] < 0.0  # COM just below the base origin
    assert 0.3 < robot.pitch_inertia < 0.7


def test_ground_to_box_jump_is_physical(robot, solution):
    from go2_box_climb.skills.jump.to.physics_check import check_jump

    sol = solution
    task = sol.task
    assert sol.status == "solved"
    # ends standing still on the box, all feet on its top surface and inside its edges
    np.testing.assert_allclose(sol.com_vel[-1], 0.0, atol=1e-6)
    np.testing.assert_allclose(sol.feet[-1, :, 1], task.target_height + robot.foot_radius, atol=1e-6)
    assert np.all((sol.feet[-1, :, 0] > task.target_x[0]) & (sol.feet[-1, :, 0] < task.target_x[1]))
    # independent check with the exact scene and robot shapes
    report = check_jump(sol, robot)
    assert report.worst_overlap <= 0.0, report.worst_overlap_part  # never inside the ground, box or platform
    assert report.torque_curve_use <= 0.9 + 1e-3, report.torque_curve_where  # inside the DC-motor curve
    assert report.max_joint_speed < C.VELOCITY_LIMIT
    assert report.friction_use <= 0.8 + 1e-3


def test_physics_check_catches_a_collision(robot, solution):
    from go2_box_climb.skills.jump.to.physics_check import check_jump

    bad = copy.deepcopy(solution)
    bad.base[:, 1] -= 0.15  # sink the whole robot 15 cm
    assert check_jump(bad, robot).worst_overlap > 0.05


@pytest.fixture(scope="module")
def edge_solution(robot):
    pytest.importorskip("casadi")
    from go2_box_climb.skills.jump.to.optimizer import EDGE_CLEARANCE_SETTINGS, ground_to_box_task, solve_jump

    return solve_jump(ground_to_box_task(), robot, EDGE_CLEARANCE_SETTINGS)


def test_edge_clearance_plan_keeps_its_room(robot, edge_solution):
    """Rear calves 5 cm from the box edge, head 3 cm from the platform (box flush), and still physical."""
    from go2_box_climb.skills.jump.to.physics_check import check_edges, check_jump

    assert edge_solution.status == "solved"
    edges = check_edges(edge_solution, robot)
    assert min(edges.calf_flight, edges.calf_landing) >= 0.05
    assert min(edges.head_wall, edges.head_any) >= 0.03
    report = check_jump(edge_solution, robot)
    assert report.worst_overlap <= 0.0, report.worst_overlap_part
    assert report.torque_curve_use <= 0.9 + 1e-3 and report.friction_use <= 0.8 + 1e-3


def test_edge_clearance_lands_with_a_gap_to_the_platform(robot, edge_solution):
    pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.mujoco_model import load_scene
    from go2_box_climb.skills.jump.to.mujoco_sim import simulate_jump
    from go2_box_climb.skills.jump.to.optimizer import place_on_box

    for gap in C.BOX_GAP_RANGE:
        result = simulate_jump(*load_scene(box_gap=gap), place_on_box(edge_solution, gap), mode="feedback")
        assert result.success, (gap, result.reason)
        edge = np.array([C.BOX_TARGET_POS[0] - gap - C.BOX_SIZE[0] / 2, C.BOX_SIZE[2]])
        room = np.linalg.norm(result.feet[:, :, [0, 2]] - edge, axis=2).min() - robot.foot_radius
        assert room > 0.02, (gap, room)  # no foot clips the box's near edge


def test_foot_friction_reaches_the_simulation(robot):
    """The friction of every contact is the product of the two surfaces, as in Isaac Lab."""
    mujoco = pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.mujoco_model import load_scene
    from go2_box_climb.skills.jump.to.mujoco_sim import set_robot_state

    model, data = load_scene(foot_friction=0.4)
    set_robot_state(model, data, (0.0, 0.0, 0.27), (0.0, 0.0, 0.0, 1.0), C.DEFAULT_JOINT_POS)
    found = {}
    for c in data.contact[: data.ncon]:
        names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in (c.geom1, c.geom2)}
        kind = "box" if "box" in names else "foot"
        if "ground" in names:
            found[kind] = c.friction[0]
    assert found["foot"] == pytest.approx(0.4 * C.GROUND_FRICTION)
    assert found["box"] == pytest.approx(C.BOX_FRICTION * C.GROUND_FRICTION)


def test_dc_motor_limit_matches_isaac_lab():
    from go2_box_climb.skills.jump.to.mujoco_sim import motor_torque

    big = np.full(12, 10.0)  # a target far away: the motor asks for 250 N m and gets clipped
    assert motor_torque(big, np.zeros(12), np.zeros(12))[0] == pytest.approx(C.EFFORT_LIMIT)  # standing still: 23.5
    assert motor_torque(big, np.zeros(12), np.full(12, 15.0))[0] == pytest.approx(11.75)  # half speed: half torque
    assert motor_torque(-big, np.zeros(12), np.full(12, 15.0))[0] == pytest.approx(-C.EFFORT_LIMIT)  # braking: full


@pytest.fixture(scope="module")
def mujoco_scene(robot):
    pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.mujoco_model import load_scene

    return load_scene()


def test_mujoco_model_comes_from_the_usd(mujoco_scene):
    import mujoco

    model, _ = mujoco_scene
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    assert float(model.body_mass[base:].sum()) == pytest.approx(15.019, abs=1e-3)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    assert names == list(C.JOINT_NAMES)  # motors in the contract's joint order
    calf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "FL_calf_joint")
    np.testing.assert_allclose(model.jnt_range[calf], np.radians([-156.0, -48.0]), atol=1e-3)  # USD limits, radians
    assert model.opt.timestep == C.SIM_DT


def test_mujoco_standing_matches_isaac(mujoco_scene):
    """Holding the default pose, Isaac Sim's Go2 settles at about 0.28 m (report 4.1)."""
    from go2_box_climb.skills.jump.to.mujoco_sim import stand_test

    assert stand_test(*mujoco_scene) == pytest.approx(0.28, abs=0.01)


def test_mujoco_feedback_lands_the_jump(mujoco_scene, solution):
    from go2_box_climb.skills.jump.to.mujoco_sim import simulate_jump

    result = simulate_jump(*mujoco_scene, solution, mode="feedback")
    assert result.success, result.reason


@pytest.fixture(scope="module")
def replay_scene(robot):
    pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.mujoco_replay import load_replay_scene

    return load_replay_scene()


def test_replay_uses_the_isaac_sim_meshes(replay_scene):
    model, _ = replay_scene
    assert model.nmesh == 33  # every link's visual mesh from the USD, split by material
    assert int(model.mesh_facenum.sum()) > 300_000  # the detailed Isaac Sim meshes, not simple shapes


def test_replayed_plan_fits_the_3d_robot(replay_scene, solution):
    """Kinematic replay with the 3D Go2: stance feet on their surfaces, nothing inside the scene."""
    from go2_box_climb.skills.jump.to.mujoco_replay import check_replay

    check = check_replay(*replay_scene, solution)
    assert check.stance_foot_error < 0.002, check.lines()  # within 2 mm (the side-view plan includes the hip tilt)
    assert check.min_clearance > 0.0, check.min_clearance_where


def test_reference_has_the_shared_format(solution):
    from go2_box_climb.skills.jump.to.reference import to_jump_reference

    ref = to_jump_reference(solution)
    assert isinstance(ref, JumpReference)
    np.testing.assert_allclose(np.diff(ref.t)[:-1], C.POLICY_DT)
    assert ref.foot_contact[0].all() and ref.foot_contact[-1].all()
    np.testing.assert_allclose(ref.joint_pos[0], C.DEFAULT_JOINT_POS, atol=1e-9)  # starts in the default pose


# ---------------------------------------------------------------------------------------
# Jump 2 (box -> platform): scene with a gap behind the box, start where jump 1 ends
# ---------------------------------------------------------------------------------------

JUMP1_FILE = "references/jump_ground_to_box_edge_clearance.npz"


def test_jump2_starts_where_jump1_ends():
    from go2_box_climb.common.formats import JumpReference
    from go2_box_climb.skills.jump.to.optimizer import box_to_platform_task, jump1_end_pose

    pose = jump1_end_pose(JUMP1_FILE)
    ref = JumpReference.load(JUMP1_FILE)
    for gap in (0.0, 0.10):
        task = box_to_platform_task(gap, pose)
        box_front = C.PLATFORM_FRONT_X - gap - C.BOX_SIZE[0]
        assert task.start_x == pytest.approx((box_front, box_front + C.BOX_SIZE[0]))
        # the robot stands on the box where jump 1 left it, carried along with the box
        assert task.start_base_x == pytest.approx(ref.base_pos[-1, 0] - gap)
        np.testing.assert_allclose(task.start_joints, ref.joint_pos[-1, [4, 8, 6, 10]])


def test_jump2_checks_use_the_real_gap():
    """The optimizer may fill the gap (it only makes it more careful), the exact check must not."""
    from go2_box_climb.skills.jump.to.optimizer import box_to_platform_task, jump1_end_pose
    from go2_box_climb.skills.jump.to.physics_check import _rectangles

    task = box_to_platform_task(0.10, jump1_end_pose(JUMP1_FILE))
    rects = {name: (x0, x1, top) for name, x0, x1, top in _rectangles(type("Sol", (), {"task": task})())}
    assert rects["box"] == pytest.approx((1.30, 1.90, C.BOX_SIZE[2]))  # ends at its back face: a 10 cm gap follows
    assert rects["platform"][0] == C.PLATFORM_FRONT_X and rects["ground"][2] == 0.0


@pytest.fixture(scope="module")
def jump2_solution(robot):
    pytest.importorskip("casadi")
    from go2_box_climb.skills.jump.to.optimizer import (BOX_TO_PLATFORM_SETTINGS, JUMP2_BOX_GAP, box_to_platform_task,
                                                        jump1_end_pose, solve_jump)  # fmt: skip

    return solve_jump(box_to_platform_task(JUMP2_BOX_GAP, jump1_end_pose(JUMP1_FILE)), robot, BOX_TO_PLATFORM_SETTINGS)


def test_jump2_plan_keeps_its_room(robot, jump2_solution):
    """Jump 2 at its planned box gap: physical, room at every edge, steep calves while landing."""
    from go2_box_climb.skills.jump.to.box_gap import edge_clearances
    from go2_box_climb.skills.jump.to.optimizer import BOX_TO_PLATFORM_SETTINGS
    from go2_box_climb.skills.jump.to.physics_check import check_jump

    sol = jump2_solution
    assert sol.status == "solved"
    report = check_jump(sol, robot, BOX_TO_PLATFORM_SETTINGS)
    assert report.worst_overlap <= 0.0, report.worst_overlap_part
    assert report.torque_curve_use <= 0.9 + 1e-3 and report.friction_use <= 0.7 + 1e-3
    room = edge_clearances(sol, robot)
    assert room[("head/trunk", "platform")] >= 0.02  # the head, in front of the platform face in the crouch
    assert room[("rear legs", "platform")] >= 0.09  # rear_calf_edge_clearance
    assert min(room[("front legs", "box back")], room[("front legs", "platform")]) >= 0.06
    landing = sol.phase == 3
    assert (sol.knees[landing, :, 1] - sol.feet[landing, :, 1]).min() >= 0.13 - 1e-4  # no calf lies flat
    assert sol.durations[3] >= 0.6 - 1e-4


def test_released_jump2_reference_is_this_plan(jump2_solution):
    """references/jump_box_to_platform.npz is the plan above, in the shared format."""
    from go2_box_climb.common.formats import REFERENCE_FILES
    from go2_box_climb.skills.jump.to.reference import to_jump_reference

    released, fresh = JumpReference.load(REFERENCE_FILES["box_to_platform"]), to_jump_reference(jump2_solution)
    assert released.t.shape == fresh.t.shape
    for name in ("base_pos", "base_quat", "joint_pos"):
        np.testing.assert_allclose(getattr(released, name), getattr(fresh, name), atol=2e-3, err_msg=name)
    assert released.foot_contact[0].all() and released.foot_contact[-1].all()  # standing at both ends
    assert released.base_pos[-1, 0] > C.PLATFORM_FRONT_X + 0.2 and released.base_pos[-1, 2] > C.PLATFORM_SIZE[2]


def test_distance_to_an_edge_running_sideways():
    """Side-view distance from MuJoCo shapes (sphere, cylinder, box) to a long edge along y."""
    from types import SimpleNamespace

    from go2_box_climb.skills.jump.to.box_gap import distance_to_edge

    edge = np.array([2.0, 0.5])
    tilt = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # local z along -y: a cylinder lying sideways
    model = SimpleNamespace(geom_size=np.array([[0.02, 0, 0], [0.01, 0.3, 0], [0.1, 0.1, 0.05]]), geom_type=np.array([2, 5, 6]))
    data = SimpleNamespace(geom_xpos=np.array([[2.0, 0.0, 0.6], [1.9, 0.4, 0.5], [2.0, 0.0, 0.5]]),
                           geom_xmat=np.stack([np.eye(3).ravel(), tilt.ravel(), np.eye(3).ravel()]))  # fmt: skip
    assert distance_to_edge(model, data, 0, edge) == pytest.approx(0.08)  # sphere 10 cm above the edge
    assert distance_to_edge(model, data, 1, edge) == pytest.approx(0.09)  # sideways cylinder 10 cm before it
    assert distance_to_edge(model, data, 2, edge) == 0.0  # a box around the edge


def test_released_jump2_is_clean_in_mujoco(jump2_solution):
    """Nominal MuJoCo run: lands without a bounce, nothing but feet on tops touches, room at the edge."""
    pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.box_gap import simulate_with_contacts
    from go2_box_climb.skills.jump.to.optimizer import JUMP2_BOX_GAP

    check = simulate_with_contacts(jump2_solution, JUMP2_BOX_GAP)
    assert check.clean, (check.reason, check.clips)
    assert min(check.edge.values()) >= 0.03, check.edge


def test_jump2_lands_on_time(jump2_solution):
    """In MuJoCo the front feet touch the platform within 30 ms of the planned landing, where it is planned."""
    pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.mujoco_model import load_scene
    from go2_box_climb.skills.jump.to.mujoco_sim import simulate_jump
    from go2_box_climb.skills.jump.to.optimizer import JUMP2_BOX_GAP
    from go2_box_climb.skills.jump.to.robot_params import jump_robot_params

    model, data = load_scene(box_gap=JUMP2_BOX_GAP)
    run = simulate_jump(model, data, jump2_solution, "feedback")
    sol, r = jump2_solution, jump_robot_params().foot_radius
    front = run.feet[:, :2]
    down = (front[:, :, 0] > C.PLATFORM_FRONT_X) & (front[:, :, 2] < C.PLATFORM_SIZE[2] + r + 0.01)
    first = int(np.argmax(down.any(axis=1)))
    landing = int(np.argmax(sol.phase == 3))
    assert run.success
    assert abs(run.t[first] - sol.t[landing]) <= 0.03, (run.t[first], sol.t[landing])
    assert abs(front[first, :, 0].mean() - sol.feet[landing, 0, 0]) <= 0.05


def test_jump2_lands_without_a_bounce_under_disturbances(jump2_solution):
    """Every disturbance case lands and no landed foot leaves the platform again (touches are allowed, and named)."""
    pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.box_gap import BOUNCE_TIME, CASES, simulate_with_contacts
    from go2_box_climb.skills.jump.to.optimizer import JUMP2_BOX_GAP

    for case, kw in CASES.items():
        check = simulate_with_contacts(jump2_solution, JUMP2_BOX_GAP, **kw)
        assert check.no_bounce, (case, check.reason, check.feet_off)
        assert check.feet_off < BOUNCE_TIME / 2, (case, check.feet_off)


def test_feet_off_platform_counts_time_after_landing():
    """A foot over the gap before landing does not count; lifting off again after landing does."""
    from go2_box_climb.skills.jump.to.box_gap import feet_off_platform

    t = np.arange(10) * 0.01
    top = C.PLATFORM_SIZE[2] + 0.02
    feet = np.zeros((10, 4, 3))
    feet[:, :, 0] = C.PLATFORM_FRONT_X + 0.3
    feet[:, :, 2] = top
    feet[:3, :, 2] = top + 0.2  # still flying in: not a bounce
    assert feet_off_platform(t, feet, 0.02) == 0.0
    feet[5:8, 0, 2] = top + 0.05  # FL hops for 3 steps
    assert feet_off_platform(t, feet, 0.02) == pytest.approx(0.03)


def test_a_foot_on_the_edge_counts_as_a_touch(jump2_solution):
    """Standing on the platform: fine 22 cm in from its edge, a touch with the rear feet 1 cm in."""
    mujoco = pytest.importorskip("mujoco")
    from go2_box_climb.skills.jump.to.box_gap import touch_name
    from go2_box_climb.skills.jump.to.mujoco_model import load_scene
    from go2_box_climb.skills.jump.to.mujoco_sim import set_robot_state
    from go2_box_climb.skills.jump.to.reference import to_jump_reference

    from go2_box_climb.skills.jump.to.optimizer import JUMP2_BOX_GAP

    model, data = load_scene(box_gap=JUMP2_BOX_GAP)
    ref = to_jump_reference(jump2_solution)
    rear_foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "RL_foot_center")

    def touches(shift_x):
        set_robot_state(model, data, ref.base_pos[-1] + [shift_x, 0, -0.003], ref.base_quat[-1], ref.joint_pos[-1])
        mujoco.mj_forward(model, data)
        return {w for c in range(data.ncon) for g in (data.contact[c].geom1, data.contact[c].geom2)
                if (w := touch_name(model, data, c, g))}  # fmt: skip

    assert touches(0.0) == set()
    mujoco.mj_forward(model, data)
    back = C.PLATFORM_FRONT_X + 0.01 - data.site_xpos[rear_foot][0]  # rear feet 1 cm inside the edge
    assert {"RL foot on the platform edge", "RR foot on the platform edge"} <= touches(back)
