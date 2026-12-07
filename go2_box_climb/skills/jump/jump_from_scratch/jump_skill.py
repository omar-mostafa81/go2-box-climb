"""The from-scratch jumps as a Skill (Isaac-free): what the sequencer calls.

    double   ground -> box -> platform in one attempt (policies/jump_from_scratch/double.pt)
    downbox  platform -> box -> ground (policies/jump_from_scratch/downbox.pt)

Each policy does two jumps; one input tells it it is past the first landing. The training
environment detects that landing with the feet's contact sensors, so this skill needs
``TaskState.foot_pos`` and ``TaskState.foot_contact`` (filled by the code that runs the
simulator). Everything else is rebuilt exactly as in training, with the same helpers:
the 108 inputs (observation.py + the s2r.InputHistory inputs), the 6 pair actions expanded
to 12 joint actions, and the landing / success rules (checks.py). No command delay, input
noise or misread poses: those are training conditions only.

    reset(state)   the attempt starts from the current pose
    act(state)     12 joint actions (once per POLICY_DT)
    status(state)  RUNNING / SUCCESS / FAILURE; call once per policy step, after the step
"""

from pathlib import Path

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.common.skill import Skill, SkillStatus
from go2_box_climb.common.state import TaskState

from .checks import SETTLE_STEPS, Attempt, feet_raised, on_box, on_platform, success_now, time_limit
from .observation import OBS_DIM, expand_pair_actions, scratch_observation
from .rotations import tilt_of
from .s2r import InputHistory

POLICY_DIR = Path(__file__).resolve().parents[4] / "policies" / "jump_from_scratch"
TASKS = ("double", "downbox")
SKILL_NAMES = {"double": "jump_double", "downbox": "jump_down"}
# The way down's stand bar, as its evaluation uses it (README "evaluating downbox.pt"): base height and tilt.
# Its calf-margin part needs the joint limits, which a TaskState does not have, so it is left out here.
DOWN_STAND_Z = (0.24, 0.34)  # [m]
DOWN_STAND_MAX_TILT = np.deg2rad(8.0)


def load_actor(path: str | Path) -> torch.nn.Sequential:
    """The actor of an rsl_rl training checkpoint (mlp.0, mlp.2, ... Linear layers, ELU between), mean action only."""
    actor = torch.load(path, weights_only=False, map_location="cpu")["actor_state_dict"]
    ids = sorted({int(k.split(".")[1]) for k in actor if k.startswith("mlp.") and k.endswith(".weight")})
    layers: list[torch.nn.Module] = []
    for n, i in enumerate(ids):
        w = actor[f"mlp.{i}.weight"]
        layers.append(torch.nn.Linear(w.shape[1], w.shape[0]))
        if n < len(ids) - 1:
            layers.append(torch.nn.ELU())
    net = torch.nn.Sequential(*layers)
    net.load_state_dict({f"{n * 2}.{p}": actor[f"mlp.{i}.{p}"] for n, i in enumerate(ids) for p in ("weight", "bias")})
    return net.eval()


def _t(x, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype).unsqueeze(0)


class JumpScratchSkill(Skill):
    def __init__(self, task: str, policy_path: str | Path | None = None):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r} ({' | '.join(TASKS)})")
        self.task, self.name, self.down = task, SKILL_NAMES[task], task == "downbox"
        self.net = load_actor(policy_path or POLICY_DIR / f"{task}.pt")
        self.foot_radius = go2_geometry().foot_radius
        self.box_size = torch.tensor([C.BOX_SIZE], dtype=torch.float32)
        self.end_reason = ""
        self.reset(None)

    def reset(self, state: TaskState | None) -> None:
        self.attempt = Attempt.zeros(1, "cpu")
        self.history = InputHistory(1)
        self.last_action = torch.zeros(1, len(C.JOINT_NAMES))
        self.steps = 0  # policy steps since the attempt started (the training env's episode length)
        self.ok_steps = 0
        self.end_reason = ""

    def _past_landing(self) -> torch.Tensor:
        return self.attempt.jump1.jumped

    def observation(self, state: TaskState) -> torch.Tensor:
        """The 108 inputs, as the training environment builds them."""
        past = self._past_landing()
        since = torch.where(past, self.attempt.landing1_steps.float() * C.POLICY_DT, 0.0)
        obs = scratch_observation(
            time=(torch.tensor([self.steps * C.POLICY_DT]) - since).clamp(min=0.0),
            base_pos=_t(state.base_pos),
            base_quat=_t(state.base_quat),
            base_lin_vel=_t(state.base_lin_vel),
            base_ang_vel=_t(state.base_ang_vel),
            joint_pos=_t(state.joint_pos),
            joint_vel=_t(state.joint_vel),
            last_action=self.last_action,
            box_pos=_t(state.box_pos),
            box_quat=_t(state.box_quat),
            jump2=None if self.down else past,
            flag=past if self.down else None,
            down=self.down,
            width=OBS_DIM,
        )
        self.history.read(obs[:, 9:21])  # the joint angles as read now
        return torch.cat((obs, self.history.inputs()), dim=-1)

    @torch.inference_mode()
    def act(self, state: TaskState) -> np.ndarray:
        actions = expand_pair_actions(self.net(self.observation(state)))  # 6 pair actions -> 12 joint actions
        self.history.push(actions)
        self.last_action = actions
        return actions[0].numpy().astype(float)

    def _feet(self, state: TaskState):
        if state.foot_pos is None or state.foot_contact is None:
            raise ValueError("JumpScratchSkill needs TaskState.foot_pos and foot_contact (filled from the simulator)")
        return _t(state.foot_pos), _t(state.foot_contact, torch.bool)

    def status(self, state: TaskState) -> SkillStatus:
        """Advance the landing rule by one step (as the training env does after each step) and judge the attempt."""
        feet, contact = self._feet(state)
        box_pos, box_quat = _t(state.box_pos), _t(state.box_quat)
        raised = feet_raised(feet, self.foot_radius)
        top_box = on_box(feet, box_pos, box_quat, self.foot_radius, self.box_size)
        top_platform = on_platform(feet, self.foot_radius)
        # the env's platform sensors: a foot touching the platform (its top or its face)
        x, y = feet[..., 0], feet[..., 1]
        near = (x >= C.PLATFORM_FRONT_X - self.foot_radius) & ((y - C.PLATFORM_POS[1]).abs() <= C.PLATFORM_SIZE[1] / 2)
        platform_touch = contact & near & raised
        self.attempt.update(self.task, contact, raised, top_box, top_platform, platform_touch)
        self.steps += 1

        quat, vel = _t(state.base_quat), _t(state.base_lin_vel)
        if bool(tilt_of(quat)[0] > C.JUMP_MAX_TILT):
            self.end_reason = "fell"
            return SkillStatus.FAILURE
        final = ~raised if self.down else top_platform
        ok = bool((success_now(quat, vel, final) & self.attempt.jump2.jumped)[0])
        if ok and self.down:
            ok = DOWN_STAND_Z[0] <= state.base_pos[2] <= DOWN_STAND_Z[1] and float(tilt_of(quat)[0]) <= DOWN_STAND_MAX_TILT
        self.ok_steps = self.ok_steps + 1 if ok else 0
        if self.ok_steps >= SETTLE_STEPS:
            self.end_reason = "success"
            return SkillStatus.SUCCESS
        if self.steps * C.POLICY_DT >= time_limit(self.task) - 1e-9:
            self.end_reason = "timeout"
            return SkillStatus.FAILURE
        return SkillStatus.RUNNING
