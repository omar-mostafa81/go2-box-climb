"""The real-jump rule of the from-scratch tasks on the shared jump limits (common/constants.py), Isaac-free for the tests."""

from dataclasses import dataclass

import torch

from go2_box_climb.common import constants as C

from .rotations import quat_rotate_inverse, tilt_of

# ground_to_box is jump 1 alone (stages 1 to 3); double (ground, box, platform) and downbox (platform, box, ground) are two jumps
TASKS = ("ground_to_box", "double", "downbox")
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")  # common/formats.py order
MIN_FLIGHT_STEPS = round(0.10 / C.POLICY_DT)  # all four feet in the air together at least 0.1 s
SETTLE_STEPS = round(2.0 / C.POLICY_DT)  # standing still 2 s after the final landing
CONTACT_FORCE = 1.0  # [N]
# events of an attempt, each a termination in some task or training variant, kept per attempt for eval.py
EVENTS = ("early_touch", "early_platform", "obstacle_contact", "face_touch", "platform_face", "box_touch", "ground_touch",
          "back_up", "early_down")  # fmt: skip


def time_limit(task: str) -> float:
    return 4.0 if task == "ground_to_box" else 8.0


def on_box(feet, box_pos, box_quat, foot_radius: float, box_size) -> torch.Tensor:
    """(N, 4) bool: feet (N, 4, 3 centers, env frame) on the top of the box (box_size (N, 3))."""
    bottom = feet[..., 2] - foot_radius
    surface = box_pos[:, 2:3] + box_size[:, 2].unsqueeze(-1) / 2
    rel = quat_rotate_inverse(box_quat.unsqueeze(1).expand(-1, 4, -1), feet - box_pos.unsqueeze(1))
    inside = (rel[..., 0].abs() <= box_size[:, 0:1] / 2) & (rel[..., 1].abs() <= box_size[:, 1:2] / 2)
    return inside & ((bottom - surface).abs() <= C.JUMP_FOOT_ON_SURFACE_TOL)


def on_platform(feet, foot_radius: float) -> torch.Tensor:
    """(N, 4) bool: feet on the platform top."""
    bottom = feet[..., 2] - foot_radius
    x, y = feet[..., 0], feet[..., 1]
    inside = (x >= C.PLATFORM_FRONT_X) & (x <= C.PLATFORM_FRONT_X + C.PLATFORM_SIZE[0])
    inside &= (y - C.PLATFORM_POS[1]).abs() <= C.PLATFORM_SIZE[1] / 2
    return inside & ((bottom - C.PLATFORM_SIZE[2]).abs() <= C.JUMP_FOOT_ON_SURFACE_TOL)


def feet_raised(feet, foot_radius: float) -> torch.Tensor:
    """(N, 4) bool: the foot is above the ground's touch tolerance (ground z = 0)."""
    return feet[..., 2] - foot_radius > C.JUMP_FOOT_ON_SURFACE_TOL


def success_now(base_quat, base_lin_vel, on: torch.Tensor) -> torch.Tensor:
    """(N,) bool: upright, still, all four feet on the final surface; the TO-guided policy's reading of the shared rule."""
    upright = tilt_of(base_quat) < C.JUMP_SUCCESS_MAX_TILT
    settled = torch.linalg.norm(base_lin_vel, dim=-1) < C.JUMP_SUCCESS_MAX_SPEED
    return upright & settled & (on.sum(dim=-1) >= 4)


@dataclass
class JumpPhase:
    """One jump per robot: a flight of MIN_FLIGHT_STEPS whose first touch puts every touching foot on its top."""

    flight_steps: torch.Tensor
    jumped: torch.Tensor

    @classmethod
    def zeros(cls, n: int, device) -> "JumpPhase":
        return cls(torch.zeros(n, dtype=torch.long, device=device), torch.zeros(n, dtype=torch.bool, device=device))

    def reset(self, ids) -> None:
        self.flight_steps[ids] = 0
        self.jumped[ids] = False

    def update(self, contact, raised, on_top, active=None) -> torch.Tensor:
        """One step, (N, 4) per foot; returns (N,) a raised touch before the landing, which spoils the attempt."""
        touching = contact.any(dim=-1)
        new = touching & (self.flight_steps >= MIN_FLIGHT_STEPS) & ~self.jumped & ~(contact & ~on_top).any(dim=-1)
        steps = torch.where(touching, torch.zeros_like(self.flight_steps), self.flight_steps + 1)
        if active is not None:  # the second jump counts from the first landing on
            new &= active
            steps = torch.where(active, steps, self.flight_steps)
        self.jumped.logical_or_(new)
        self.flight_steps.copy_(steps)
        early = ~self.jumped & (contact & raised).any(dim=-1)
        return early if active is None else early & active


@dataclass
class Attempt:
    """Rule state of one attempt per robot: both jumps and the step of the first landing (the second jump's clock)."""

    jump1: JumpPhase
    jump2: JumpPhase
    landing1_steps: torch.Tensor
    steps: torch.Tensor

    @classmethod
    def zeros(cls, n: int, device) -> "Attempt":
        z = lambda: torch.zeros(n, dtype=torch.long, device=device)  # noqa: E731
        return cls(JumpPhase.zeros(n, device), JumpPhase.zeros(n, device), z(), z())

    def reset(self, ids) -> None:
        self.jump1.reset(ids)
        self.jump2.reset(ids)
        self.landing1_steps[ids] = 0
        self.steps[ids] = 0

    def update(self, task: str, contact, raised, on_box_top, on_platform_top, platform_touch) -> dict[str, torch.Tensor]:
        """One step, (N, 4) bool per foot (platform_touch: the platform's own sensors); returns this step's EVENTS."""
        landed1, landed2 = self.jump1.jumped.clone(), self.jump2.jumped.clone()
        if task == "downbox":  # off the platform top onto the box top, then onto the ground
            ev = {"early_touch": self.jump1.update(contact, ~on_platform_top, on_box_top)}
            self._mark_landing(landed1)
            ev["early_down"] = self.jump2.update(contact, ~on_box_top, ~raised, active=self.jump1.jumped)
            ev["back_up"] = landed2 & ((contact & raised) | platform_touch).any(dim=-1)
        else:  # onto the box top, then (double) onto the platform top
            ev = {"early_touch": self.jump1.update(contact, raised, on_box_top)}
            self._mark_landing(landed1)
            ev["early_platform"] = self.jump2.update(contact, platform_touch, on_platform_top, active=self.jump1.jumped)
            ev["ground_touch"] = landed1 & (contact & ~raised).any(dim=-1)
            ev["face_touch"] = landed1 & (contact & raised & ~on_box_top & ~platform_touch).any(dim=-1)
            ev["platform_face"] = landed2 & (platform_touch & ~on_platform_top).any(dim=-1)
            ev["box_touch"] = landed2 & (contact & raised & ~platform_touch).any(dim=-1)
        self.steps.add_(1)
        return ev

    def _mark_landing(self, landed1) -> None:
        self.landing1_steps.copy_(torch.where(self.jump1.jumped & ~landed1, self.steps + 1, self.landing1_steps))
