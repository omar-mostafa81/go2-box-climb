"""The full-task scene in MuJoCo: the same interface the skills see in Isaac Lab (TaskState in, 12 actions out).

The scene is the TO part's MuJoCo model (skills/jump/to/mujoco_model.py): the Go2 read from the same USD Isaac Sim
loads, the box and platform from common/constants.py, friction combined as PhysX does, a 5 ms physics step. On top:
    * the robot and the box are placed anywhere (reset), as run_task.py places them in Isaac,
    * the legs collide with each other when ``self_collision`` (the full task turns this on for --jump rl);
      MuJoCo skips parent-child pairs, as PhysX skips jointed links,
    * one ``step`` is one policy step (POLICY_DT = 4 x SIM_DT): joint target = default pose + ACTION_SCALE * action,
      and at every physics step the Isaac Lab DCMotor torque (PD, clipped by the torque-speed curve),
    * ``state`` fills a TaskState like run_task.py: world-frame velocities, (x, y, z, w) quaternions, foot centers and
      foot contact (> 1 N, the largest force over the last policy step, as Isaac's contact sensor history is read).
No top box (the study runs use --no-top_box).
"""

import mujoco
import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.jump.to.mujoco_model import export_visual_meshes, go2_scene_xml
from go2_box_climb.skills.jump.to.mujoco_sim import motor_torque

FEET = ("FL", "FR", "RL", "RR")
CONTACT_THRESHOLD = 1.0  # [N], as run_task.py


def _xyzw(wxyz) -> np.ndarray:
    return np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])


def _rotmat(wxyz) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(wxyz, float))
    return R.reshape(3, 3)


def _wxyz_yaw(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def scene_xml(self_collision: bool, robot_friction: float = C.ROBOT_FRICTION, real_meshes: bool = False) -> str:
    xml = go2_scene_xml(robot_friction, visual_meshes=export_visual_meshes() if real_meshes else None)
    if self_collision:
        old = '<geom contype="1" conaffinity="0"'
        assert old in xml, "the robot geom class changed in mujoco_model.py"
        xml = xml.replace(old, '<geom contype="1" conaffinity="1"', 1)
    return xml


class MujocoTaskEnv:
    def __init__(self, self_collision: bool = False, robot_friction: float = C.ROBOT_FRICTION, real_meshes: bool = False,
                 rigid_contact: bool = False, contact_timeconst: float = 0.002):
        """rigid_contact: contacts like PhysX's. Default MuJoCo contacts are soft (a jumping foot sinks ~1.4 cm into
        the floor and springs back); PhysX contacts are rigid. A MuJoCo contact cannot be stiffer than its time step
        allows (time constant >= 2 steps), so this integrates at 1 ms with a ``contact_timeconst`` (s) contact
        time constant. The motor torque is still computed once per 5 ms physics step, as in Isaac. Friction keeps
        the elliptic cone (a pyramidal cone with impratio 1 lets a pushed box creep below its sliding force)."""
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self_collision, robot_friction, real_meshes))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.substeps = 1
        if rigid_contact:
            self.substeps = 5
            m.opt.timestep = C.SIM_DT / self.substeps
            m.geom_solref[:, 0] = contact_timeconst
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.JOINT_NAMES]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in C.JOINT_NAMES])
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")
        box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "box_root")
        self.rq, self.rv = m.jnt_qposadr[root], m.jnt_dofadr[root]
        self.bq, self.bv = m.jnt_qposadr[box], m.jnt_dofadr[box]
        self.foot_site = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{f}_foot_center") for f in FEET]
        self.foot_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{f}_foot") for f in FEET]
        self.default_q = np.asarray(C.DEFAULT_JOINT_POS, float)
        self.foot_force = np.zeros(4)

    def reset(self, robot: tuple[float, float, float], box: tuple[float, float, float], robot_z: float | None = None) -> None:
        """Robot (x, y, yaw) in its default pose, box (x, y, yaw) on the ground; both at rest. ``robot_z``: base
        height (default: the standing start height on the ground; add the platform height to start on top)."""
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.rq:self.rq + 3] = (robot[0], robot[1], C.ROBOT_START_POS[2] if robot_z is None else robot_z)
        d.qpos[self.rq + 3:self.rq + 7] = _wxyz_yaw(robot[2])
        d.qpos[self.qadr] = self.default_q
        d.qpos[self.bq:self.bq + 3] = (box[0], box[1], C.BOX_SIZE[2] / 2)
        d.qpos[self.bq + 3:self.bq + 7] = _wxyz_yaw(box[2])
        mujoco.mj_forward(self.model, d)
        self.foot_force[:] = 0.0

    def step(self, action: np.ndarray) -> None:
        """One policy step: hold the joint target for DECIMATION physics steps, the DC-motor torque at each."""
        target = self.default_q + C.ACTION_SCALE * np.asarray(action, float)
        d, force = self.data, np.zeros(4)
        for _ in range(C.DECIMATION):
            self.physics_step(target)
            force = np.maximum(force, self._foot_forces())
        self.foot_force = force

    def physics_step(self, target: np.ndarray) -> None:
        """One SIM_DT physics step towards the joint target (the DC-motor torque is held for the whole step)."""
        d = self.data
        d.ctrl[self.act] = motor_torque(target, d.qpos[self.qadr], d.qvel[self.vadr])
        mujoco.mj_step(self.model, d, nstep=self.substeps)

    def _foot_forces(self) -> np.ndarray:
        """Norm of the net contact force on each foot body [N]."""
        return np.linalg.norm(self.foot_force_vectors(), axis=1)

    def foot_force_vectors(self) -> np.ndarray:
        """(4, 3) net contact force on each foot body, world frame [N] (as Isaac's contact sensor net_forces_w)."""
        m, d = self.model, self.data
        net, f6 = np.zeros((4, 3)), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 not in self.foot_body and b2 not in self.foot_body:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]  # contact frame -> world; the force acts on geom2, -force on geom1
            for k, b in enumerate(self.foot_body):
                if b == b2:
                    net[k] += fw
                if b == b1:
                    net[k] -= fw
        return net

    def state(self, time: float = 0.0) -> TaskState:
        d = self.data
        rquat, bquat = d.qpos[self.rq + 3:self.rq + 7], d.qpos[self.bq + 3:self.bq + 7]
        return TaskState(
            base_pos=d.qpos[self.rq:self.rq + 3].copy(), base_quat=_xyzw(rquat),
            base_lin_vel=d.qvel[self.rv:self.rv + 3].copy(),
            base_ang_vel=_rotmat(rquat) @ d.qvel[self.rv + 3:self.rv + 6],  # MuJoCo gives the free body's spin in its own frame
            joint_pos=d.qpos[self.qadr].copy(), joint_vel=d.qvel[self.vadr].copy(),
            box_pos=d.qpos[self.bq:self.bq + 3].copy(), box_quat=_xyzw(bquat),
            box_lin_vel=d.qvel[self.bv:self.bv + 3].copy(), box_ang_vel=_rotmat(bquat) @ d.qvel[self.bv + 3:self.bv + 6],
            foot_pos=d.site_xpos[self.foot_site].copy(), foot_contact=self.foot_force > CONTACT_THRESHOLD, time=time)
