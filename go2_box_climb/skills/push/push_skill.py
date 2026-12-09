"""The push as a Skill (common/skill.py): one environment, a PushController with one env inside.

Every policy step: every dt (0.1 s) the controller replans and gives a walking command
(vx, vy, wz); the walking policy turns it into joint actions at push height.
Status: SUCCESS when the controller says success; FAILURE when it says timeout / overshoot or
the robot fell (end_reason holds which).
"""

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.skill import Skill, SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill, has_fallen

from .config import PushParams
from .controller import PushController


def _yaw(q) -> float:
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class PushSkill(Skill):
    name = "push"

    def __init__(self, target, walk: WalkSkill | None = None, params: PushParams | None = None, device: str = "cpu", seed: int = 0,
                 box: str = "box", name: str = "push"):
        """box: which box of the TaskState to push: "box" (the step) or "top_box" (the parcel on the platform)."""
        self.name, self.box = name, box
        self.walk = walk or WalkSkill()
        self.ctl = PushController(1, target, params, device=device, seed=seed)
        self.every = int(round(self.ctl.prm.dt / C.POLICY_DT))  # policy steps per replan
        self.end_reason: str | None = None

    def reset(self, state: TaskState) -> None:
        self.walk.reset(state)
        self.ctl.reset()
        self.steps, self.cmd, self.end_reason = 0, np.zeros(3), None

    def act(self, state: TaskState) -> np.ndarray:
        if self.steps % self.every == 0:
            robot = np.array([[state.base_pos[0], state.base_pos[1], _yaw(state.base_quat)]])
            pos, quat = getattr(state, f"{self.box}_pos"), getattr(state, f"{self.box}_quat")
            box = np.array([[pos[0], pos[1], _yaw(quat)]])
            self.cmd = self.ctl.update(robot, box)[0]
        self.steps += 1
        cmd = np.zeros(3) if self.ctl.env[0].result else self.cmd
        self.walk.set_command(*cmd, PUSH_BODY_HEIGHT)
        return self.walk.act(state)

    def status(self, state: TaskState) -> SkillStatus:
        result = "fell" if has_fallen(state) else self.ctl.env[0].result
        if not result:
            return SkillStatus.RUNNING
        self.end_reason = result
        return SkillStatus.SUCCESS if result == "success" else SkillStatus.FAILURE
