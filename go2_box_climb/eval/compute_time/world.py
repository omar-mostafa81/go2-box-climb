"""Synthetic inputs for timing only. None of these state updates are timed."""

import numpy as np

import torch
from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import LEGS, go2_geometry
from go2_box_climb.common.state import TaskState
from go2_box_climb.sequencer import BOX_TARGET
from go2_box_climb.skills.locomotion import DEFAULT_BODY_HEIGHT
from go2_box_climb.skills.push import model
from go2_box_climb.skills.reposition.reposition_skill import NOMINAL_START_DISTANCE, TURN_AWAY_DISTANCE, wrap


def quat(yaw, pitch=0.0, roll=0.0):
    cy, cp, cr = np.cos(np.array([yaw, pitch, roll]) / 2)
    sy, sp, sr = np.sin(np.array([yaw, pitch, roll]) / 2)
    return np.array(
        [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]
    )


def sample_start(rng):
    """Same poses and clearance as scripts/full_task/run_task.py, without launching Isaac."""
    while True:
        box = np.array([rng.uniform(1, 1.4), rng.uniform(-0.5, 0.5), np.deg2rad(rng.uniform(-60, 60))])
        robot = np.array([rng.uniform(-0.5, 0.2), rng.uniform(-0.5, 0.5), np.deg2rad(rng.uniform(-45, 45))])
        c, s = np.cos(box[2]), np.sin(box[2])
        xy = np.array([[c, s], [-s, c]]) @ (robot[:2] - box[:2])
        if np.linalg.norm(np.maximum(np.abs(xy) - np.array(C.BOX_SIZE[:2]) / 2, 0)) >= 0.45:
            return robot, box


class World:
    def __init__(self, rng, top=False):
        self.rng = rng
        self.t = self.wz = 0.0
        self.vel = np.zeros(2)
        self.previous = np.zeros(3)
        self.z = DEFAULT_BODY_HEIGHT
        self.top_box = np.array(C.TOP_BOX_START)
        if top:
            self.box = np.array(BOX_TARGET)
            self.robot = np.array([C.PLATFORM_FRONT_X + TURN_AWAY_DISTANCE, rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2)])
            self.z += C.PLATFORM_SIZE[2]
        else:
            self.robot, self.box = sample_start(rng)

    def state(self):
        return TaskState(
            base_pos=np.array([*self.robot[:2], self.z]),
            base_quat=quat(self.robot[2]),
            base_lin_vel=np.array([*self.vel, 0.0]),
            base_ang_vel=np.array([0.0, 0.0, self.wz]),
            joint_pos=C.DEFAULT_JOINT_POS + self.rng.normal(0, 0.05, C.NUM_JOINTS),
            joint_vel=self.rng.normal(0, 1.0, C.NUM_JOINTS),
            time=self.t,
            box_pos=np.array([*self.box[:2], C.BOX_SIZE[2] / 2]),
            box_quat=quat(self.box[2]),
            top_box_pos=np.array([*self.top_box[:2], C.PLATFORM_SIZE[2] + C.BOX_SIZE[2] / 2]),
            top_box_quat=quat(self.top_box[2]),
        )

    def walk(self, command):
        c, s = np.cos(self.robot[2]), np.sin(self.robot[2])
        self.vel = np.array([[c, -s], [s, c]]) @ command[:2]
        self.wz = command[2]
        self.robot += C.POLICY_DT * np.array([*self.vel, self.wz])

    def push(self, skill, delayed=False):
        # One planar update per planning window, using the last command available at its end.
        if skill.steps % skill.every:
            return
        command = np.zeros(3) if skill.ctl.env[0].result else skill.cmd
        if delayed:
            command, self.previous = self.previous, command
        state = torch.tensor(np.concatenate([self.robot, getattr(self, skill.box)]), dtype=torch.float32)
        prm = skill.ctl.prm
        new = model.step(state, torch.as_tensor(command, dtype=torch.float32), prm).numpy().astype(float)
        self.vel = (new[:2] - self.robot[:2]) / prm.dt
        self.wz = wrap(new[2] - self.robot[2]) / prm.dt
        self.robot = new[:3]
        setattr(self, skill.box, new[3:])


def jump_arcs(rng):
    """Replay noisy parabolic arcs to exercise the networks and landing checks, not to score jumps."""
    g = go2_geometry()
    feet = np.array([np.add(g.hip_joint_pos[leg], g.thigh_joint_offset[leg])[:2] for leg in LEGS])
    box_x = BOX_TARGET[0]
    box_h = C.BOX_SIZE[2]
    ground = np.array([box_x - C.BOX_SIZE[0] / 2 - NOMINAL_START_DISTANCE, 0, DEFAULT_BODY_HEIGHT])
    box = np.array([box_x, 0, DEFAULT_BODY_HEIGHT + box_h])
    top = np.array([C.PLATFORM_FRONT_X + C.BOX_SIZE[0] / 2, 0, DEFAULT_BODY_HEIGHT + C.PLATFORM_SIZE[2]])

    def arc(n, start, end, lift):
        phase = rng.uniform(0, 2 * np.pi, C.NUM_JOINTS)
        states = []
        for t in np.linspace(0, 1, n):
            pos = start + (end - start) * t
            pos[2] += 4 * lift * t * (1 - t)
            vel = (end - start + [0, 0, 4 * lift * (1 - 2 * t)]) / (n * C.POLICY_DT)
            air = 0.2 < t < 0.85
            height = g.foot_radius + (0.15 * np.sin(np.pi * t) if air else 0.0)
            angle = 2 * np.pi * t
            states.append(
                TaskState(
                    base_pos=pos + rng.normal(0, 0.003, 3),
                    base_quat=quat(rng.normal(0, 0.03), -0.4 * np.sin(angle), rng.normal(0, 0.03)),
                    base_lin_vel=vel + rng.normal(0, 0.1, 3),
                    base_ang_vel=np.array([rng.normal(0, 0.3), -2 * np.cos(angle), rng.normal(0, 0.3)]),
                    joint_pos=C.DEFAULT_JOINT_POS + 0.5 * np.sin(angle + phase) + rng.normal(0, 0.02, C.NUM_JOINTS),
                    joint_vel=3 * np.cos(angle + phase) + rng.normal(0, 0.5, C.NUM_JOINTS),
                    box_pos=np.array([box_x, 0, box_h / 2]),
                    time=len(states) * C.POLICY_DT,
                    foot_pos=np.column_stack([feet + pos[:2], np.full(len(LEGS), height)]),
                    foot_contact=np.logical_or(not air, rng.random(len(LEGS)) < 0.2),
                )
            )
        return states

    return {
        "jump_ground_box": arc(60, ground, box, box_h),
        "jump_box_platform": arc(60, box, top, 0.3),
        "jump_double": arc(150, ground, top, C.PLATFORM_SIZE[2]),
        "jump_down": arc(150, top + [0.15, 0, 0], ground + [0.15, 0, 0], 0.4),
    }
