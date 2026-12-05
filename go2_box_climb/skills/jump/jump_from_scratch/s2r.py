"""Sim-to-real training conditions, Isaac-free: command delay, input noise, misread box and platform poses, input history."""

import math

import torch

from .observation import OBS_SLICES

# uniform noise half-widths of Isaac Lab's legged-locomotion levels; the action, clock, flags and poses stay exact
NOISE = {"base_lin_vel": 0.1, "base_ang_vel": 0.2, "gravity": 0.05, "joint_pos": 0.01, "joint_vel": 1.5}
BIAS_SHIFT, BIAS_YAW = 0.02, math.radians(3.0)  # [m], [rad] how far off the box and platform poses read


def add_input_noise(obs: torch.Tensor, gen=None) -> torch.Tensor:
    h = torch.zeros(obs.shape[-1], device=obs.device, dtype=obs.dtype)
    for name, v in NOISE.items():
        h[OBS_SLICES[name]] = v
    u = torch.rand(obs.shape, device=obs.device, dtype=obs.dtype, generator=gen)
    return obs + (2 * u - 1) * h


def draw_pose_bias(n: int, device=None, gen=None):
    """Per attempt: box (n, 3) = (dx, dy, dyaw), platform (n, 2) = (dx, dy), shifts up to BIAS_SHIFT in uniform directions."""
    r = torch.rand(n, 5, device=device, generator=gen)
    a_box, a_plat = r[:, 0] * 2 * math.pi, r[:, 1] * 2 * math.pi
    s_box, s_plat, yaw = r[:, 3] * BIAS_SHIFT, r[:, 4] * BIAS_SHIFT, (2 * r[:, 2] - 1) * BIAS_YAW
    box = torch.stack((s_box * torch.cos(a_box), s_box * torch.sin(a_box), yaw), dim=-1)
    return box, torch.stack((s_plat * torch.cos(a_plat), s_plat * torch.sin(a_plat)), dim=-1)


class ActionDelay:
    """Joint targets reach the motors ``delay`` steps late, one delay per robot and attempt, the default pose until then."""

    def __init__(self, zero: torch.Tensor, delay_range=(0, 0), gen=None):
        self.zero, self.gen = zero.clone(), gen
        self.lo, self.hi = int(delay_range[0]), int(delay_range[1])
        n = zero.shape[0]
        self.rows = torch.arange(n, device=zero.device)
        self.delay = torch.full((n,), self.lo, dtype=torch.long, device=zero.device)
        self.buf = self.zero.unsqueeze(0).repeat(self.hi + 1, 1, 1)  # buf[k]: the target sent k steps ago

    def reset(self, ids=None, hi: int | None = None) -> None:
        """New attempts for ``ids`` (None = all), delays uniform in lo to hi (at most the buffer's)."""
        hi = self.hi if hi is None else min(int(hi), self.hi)
        mask = torch.zeros(self.rows.shape[0], dtype=torch.bool, device=self.zero.device)
        mask[self.rows if ids is None else torch.as_tensor(ids, dtype=torch.long, device=self.zero.device)] = True
        # out of place: the buffer is an inference tensor once a step ran inside torch.inference_mode
        self.buf = torch.where(mask.view(1, -1, 1), self.zero.unsqueeze(0), self.buf)
        if self.hi > self.lo:
            d = torch.randint(self.lo, max(hi, self.lo) + 1, mask.shape, device=self.zero.device, generator=self.gen)
            self.delay = torch.where(mask, d, self.delay)

    def __call__(self, target: torch.Tensor) -> torch.Tensor:
        self.buf = torch.cat((target.unsqueeze(0), self.buf[:-1]), dim=0)
        return self.buf[self.delay, self.rows]


def parse_delay_schedule(text: str) -> tuple[tuple[int, int], ...]:
    """"0:0,50:1,150:2": from each iteration of this process on, delays up to D steps."""
    pairs = tuple(sorted((int(a), int(b)) for a, b in (item.split(":") for item in text.split(","))))
    if pairs[0][0] != 0 or any(b < 0 for _, b in pairs) or len({a for a, _ in pairs}) != len(pairs):
        raise ValueError(f"delay schedule {text!r}: ITERATION:D pairs, the first at iteration 0, D >= 0")
    return pairs


def delay_max(schedule, iteration: int) -> int:
    return [d for start, d in schedule if start <= iteration][-1]


class InputHistory:
    """The _hist inputs: the commands two and three steps back and the joint angles of the two reads before, noise included."""

    def __init__(self, n: int, device=None, dim: int = 12):
        self.cmds = torch.zeros(3, n, dim, device=device)  # [0]: the latest command (the observation's last_action)
        self.reads = torch.zeros(2, n, dim, device=device)  # [0]: the angles the latest command was chosen from
        self.latest = torch.zeros(n, dim, device=device)

    def read(self, joint_pos: torch.Tensor) -> None:
        self.latest = joint_pos.clone()

    def push(self, command: torch.Tensor) -> None:
        self.cmds = torch.cat((command.unsqueeze(0), self.cmds[:-1]), dim=0)
        self.reads = torch.cat((self.latest.unsqueeze(0), self.reads[:-1]), dim=0)

    def reset(self, ids=None) -> None:
        mask = torch.zeros(self.latest.shape[0], dtype=torch.bool, device=self.latest.device)
        mask[slice(None) if ids is None else torch.as_tensor(ids, dtype=torch.long, device=self.latest.device)] = True
        self.cmds = torch.where(mask.view(1, -1, 1), torch.zeros_like(self.cmds), self.cmds)
        self.reads = torch.where(mask.view(1, -1, 1), torch.zeros_like(self.reads), self.reads)
        self.latest = torch.where(mask.view(-1, 1), torch.zeros_like(self.latest), self.latest)

    def inputs(self) -> torch.Tensor:
        return torch.cat((self.cmds[1], self.cmds[2], self.reads[0], self.reads[1]), dim=-1)
