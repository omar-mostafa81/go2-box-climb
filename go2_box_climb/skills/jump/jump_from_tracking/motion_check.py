"""Per-attempt measures of two motions seen in the videos (Isaac-free; ``eval.py --motion``).

1. Front legs after landing. Once a front foot is down, the calm landing (landing.py) asks
   both front legs for the reference's final pose. The reference is planned in a side view,
   so it always gives the left and right legs the same angles: any difference between them
   comes from the policy. Measured: each front leg's joint-angle error to the final pose
   (norm over hip, thigh and calf [rad]), mean and maximum over the time after landing.
   An attempt counts as a kick of a leg when that leg's maximum is above KICK_THRESHOLD.

2. Rear feet before take-off. The reference keeps the rear feet on the start surface until
   the flight. But the anchoring (reference.py) moves the body's path from the robot's
   actual start toward the actual box from t = 0 on, while all feet are still planned to be
   down. Measured up to the reference's front lift-off: the time both rear feet are in the
   air [s] and how far they moved forward along the robot's start heading [m]. eval.py
   writes them next to the path's shift (``ReferenceTrack.anchor_shift``) so the two can be
   compared.
"""

import numpy as np
import torch

from go2_box_climb.common.formats import FEET

#: Indices of the rear feet (RL, RR) in FEET order.
REAR_FEET = (FEET.index("RL"), FEET.index("RR"))

#: Groups of the forward path shift in the printed summary [m]: below, between, above.
SHIFT_GROUPS = (-0.05, 0.05)

#: A front leg's maximum error to the final pose after landing above this counts as a kick [rad].
#: Between the calm leg (about 0.4 rad, mostly the touch-down itself) and the kicking leg (about
#: 1.2 rad) of the policy that showed the one-sided kick.
KICK_THRESHOLD = 0.8


def forward_of(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """(N,) component of the horizontal vectors xy (N, 2) along the headings yaw (N,) [rad]."""
    return xy[:, 0] * torch.cos(yaw) + xy[:, 1] * torch.sin(yaw)


class MotionLog:
    """Adds up the two measures for N robots, one attempt each (one eval round).

    Only new tensors are made (no in-place changes), so it works inside and outside
    torch.inference_mode.
    """

    def __init__(self, rear_feet_xy: torch.Tensor, start_yaw: torch.Tensor, window_end: float, dt: float):
        """rear_feet_xy: (N, 2, 2) rear feet (RL, RR) horizontal positions at the start [m];
        start_yaw: (N,) robot heading at the start [rad]; window_end: the reference's front
        lift-off time [s]; dt: control time step [s]."""
        n, dev = rear_feet_xy.shape[0], rear_feet_xy.device
        self.start_rear = rear_feet_xy.mean(dim=1)
        self.start_yaw = start_yaw
        self.window_end = window_end
        self.dt = dt
        self.rear_air_s = torch.zeros(n, device=dev)
        self.rear_travel = torch.zeros(n, device=dev)
        self.landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.err_sum = torch.zeros(n, 2, device=dev)
        self.err_max = torch.zeros(n, 2, device=dev)
        self.err_steps = torch.zeros(n, device=dev)

    def update(
        self,
        active: torch.Tensor,
        time: torch.Tensor,
        rear_feet_xy: torch.Tensor,
        rear_contact: torch.Tensor,
        landed: torch.Tensor,
        front_err: torch.Tensor,
    ) -> None:
        """One control step.

        active: (N,) bool, the robot is still in its counted attempt; time: (N,) reference time [s];
        rear_feet_xy: (N, 2, 2) [m]; rear_contact: (N, 2) bool; landed: (N,) bool (landing.py);
        front_err: (N, 2) from ``landing.front_leg_errors``.
        """
        early = active & (time <= self.window_end)
        both_up = ~rear_contact.any(dim=-1)
        self.rear_air_s = self.rear_air_s + (early & both_up).float() * self.dt
        travel = forward_of(rear_feet_xy.mean(dim=1) - self.start_rear, self.start_yaw)
        self.rear_travel = torch.where(early, travel, self.rear_travel)  # last value inside the window
        after = active & landed
        self.landed = self.landed | after
        err = torch.where(after.unsqueeze(-1), front_err, torch.zeros_like(front_err))
        self.err_sum = self.err_sum + err
        self.err_max = torch.maximum(self.err_max, err)
        self.err_steps = self.err_steps + after.float()

    def results(self) -> dict[str, torch.Tensor]:
        """(N,) per-robot values, named like the columns of the motion log."""
        mean = self.err_sum / self.err_steps.clamp(min=1.0).unsqueeze(-1)
        return {
            "rear_air_s": self.rear_air_s,
            "rear_travel_m": self.rear_travel,
            "landed": self.landed.float(),
            "fl_err_mean": mean[:, 0],
            "fr_err_mean": mean[:, 1],
            "fl_err_max": self.err_max[:, 0],
            "fr_err_max": self.err_max[:, 1],
        }


def motion_summary(rows: list[dict]) -> list[str]:
    """Printable lines from the motion-log rows (dicts with shift_forward_m and the results() names)."""
    lines = []
    landed = [r for r in rows if r["landed"]]
    if landed:

        def avg(key: str) -> float:
            return sum(r[key] for r in landed) / len(landed)

        lines.append(
            f"Front legs after landing ({len(landed)} attempts), error to the final pose [rad]: "
            f"left mean {avg('fl_err_mean'):.2f}, max {avg('fl_err_max'):.2f} | "
            f"right mean {avg('fr_err_mean'):.2f}, max {avg('fr_err_max'):.2f}"
        )
        left = [r["fl_err_max"] > KICK_THRESHOLD for r in landed]
        right = [r["fr_err_max"] > KICK_THRESHOLD for r in landed]
        both = sum(a and b for a, b in zip(left, right))
        k = len(landed)
        lines.append(
            f"Kicks (a front leg > {KICK_THRESHOLD} rad from the final pose after landing): "
            f"left {sum(left)}/{k}, right {sum(right)}/{k}, both {both}/{k}"
        )
    lo, hi = SHIFT_GROUPS
    groups = (
        (f"< {lo * 100:.0f} cm", lambda s: s < lo),
        (f"{lo * 100:.0f} to {hi * 100:.0f} cm", lambda s: lo <= s <= hi),
        (f"> {hi * 100:.0f} cm", lambda s: s > hi),
    )
    for name, keep in groups:
        g = [r for r in rows if keep(r["shift_forward_m"])]
        if g:
            air = sum(r["rear_air_s"] for r in g) / len(g)
            travel = sum(r["rear_travel_m"] for r in g) / len(g)
            lines.append(
                f"Path shift {name} ({len(g)} attempts): rear feet both in the air {air * 1000:.0f} ms, "
                f"moved forward {travel * 100:.1f} cm before the front lift-off"
            )
    shift = np.array([r["shift_forward_m"] for r in rows])
    travel = np.array([r["rear_travel_m"] for r in rows])
    if len(rows) > 1 and shift.std() > 0 and travel.std() > 0:
        lines.append(f"Correlation of path shift and rear-feet travel: {np.corrcoef(shift, travel)[0, 1]:.2f}")
    return lines
