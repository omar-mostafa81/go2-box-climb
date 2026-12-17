"""Fast tests of the MuJoCo full-task scene (no Isaac)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.sim2sim.mujoco_env import MujocoTaskEnv  # noqa: E402

FAR_BOX = (5.0, 5.0, 0.0)  # out of the way


@pytest.fixture(scope="module")
def env():
    return MujocoTaskEnv()


def test_stands_like_isaac(env):
    env.reset((0.0, 0.0, 0.3), FAR_BOX)
    for _ in range(100):  # 2 s with zero actions (the default pose): the feet have settled...
        env.step(np.zeros(12))
    feet = env.state().foot_pos.copy()
    for _ in range(200):  # ...and stay put while the body stops rocking on the soft PD motors
        env.step(np.zeros(12))
    s = env.state()
    assert s.base_pos[2] == pytest.approx(0.28, abs=0.01)  # Isaac: ~0.28 m
    assert s.foot_contact.all() and np.abs(s.base_lin_vel).max() < 0.02
    assert np.abs(s.foot_pos - feet).max() < 0.005 and s.foot_pos[:, 2].max() < 0.04
    m = env.model
    weight = 9.81 * sum(m.body_mass[b] for b in range(m.nbody) if b not in (0, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")))
    assert weight <= env.foot_force.sum() <= 1.1 * weight  # the feet carry the robot (norms: a little friction on top)


def test_joint_order_matches_actions(env):
    env.reset((0.0, 0.0, 0.0), FAR_BOX)
    env.data.qpos[env.rq + 2] = 3.0  # in the air: only the commanded joint moves
    mujoco.mj_forward(env.model, env.data)
    q0 = env.state().joint_pos
    a = np.zeros(12)
    k = list(C.JOINT_NAMES).index("FL_thigh_joint")
    a[k] = 1.0
    for _ in range(5):
        env.step(a)
    dq = env.state().joint_pos - q0
    assert np.argmax(np.abs(dq)) == k and dq[k] > 0.1


def test_velocities_in_world_frame(env):
    env.reset((0.0, 0.0, np.pi / 2), FAR_BOX)
    env.data.qvel[env.rv + 3:env.rv + 6] = (1.0, 0.0, 0.0)  # spin about the body's x axis, which points along world +y
    mujoco.mj_forward(env.model, env.data)
    assert env.state().base_ang_vel == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)
    assert env.state().base_quat == pytest.approx([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])


@pytest.mark.parametrize("rigid", [False, True])
def test_box_slides_with_isaac_friction(rigid):
    env = MujocoTaskEnv(rigid_contact=rigid)
    env.reset((-3.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    for _ in range(10):
        env.step(np.zeros(12))
    env.data.qvel[env.bv] = 1.0  # 1 m/s: with mu = 1 it stops after v^2 / (2 mu g) = 5.1 cm
    x0 = env.state().box_pos[0]
    for _ in range(50):
        env.step(np.zeros(12))
    assert env.state().box_pos[0] - x0 == pytest.approx(0.051, abs=0.01)


@pytest.mark.parametrize("rigid", [False, True])
def test_box_does_not_creep_below_its_sliding_force(rigid):
    env = MujocoTaskEnv(rigid_contact=rigid)
    env.reset((-3.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    m = env.model
    box = m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "box_root")]
    x0 = env.state().box_pos[0]
    env.data.xfrc_applied[box, 0] = 0.6 * C.BOX_FRICTION * m.body_mass[box] * 9.81  # 60 % of the force that slides it
    for _ in range(100):
        env.step(np.zeros(12))
    assert abs(env.state().box_pos[0] - x0) < 1e-3


def test_rigid_contact_feet_do_not_sink():
    env = MujocoTaskEnv(rigid_contact=True)
    env.reset((0.0, 0.0, 0.0), (5.0, 5.0, 0.0))
    for _ in range(200):
        env.step(np.zeros(12))
    m, d = env.model, env.data
    g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == env.foot_body[0] and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE][0]
    assert d.geom_xpos[g][2] > m.geom_size[g][0] - 2e-4  # the foot sphere sinks less than 0.2 mm


def test_self_collision_switch():
    on = MujocoTaskEnv(self_collision=True).model
    off = MujocoTaskEnv(self_collision=False).model
    base = mujoco.mj_name2id(on, mujoco.mjtObj.mjOBJ_BODY, "FL_calf")
    g = [i for i in range(on.ngeom) if on.geom_bodyid[i] == base][0]
    assert on.geom_conaffinity[g] == 1 and off.geom_conaffinity[g] == 0
