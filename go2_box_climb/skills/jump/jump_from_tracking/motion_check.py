"""Per-attempt measures of motions seen in the videos (Isaac-free; ``eval.py --motion``).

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

3. Legs touching with the thigh or calf. Only the feet are meant to touch the ground or the
   box. A thigh or calf touching (contact force above the foot-contact threshold) is not a
   fall in the shared rules (only the trunk and head are), so training neither forbids nor
   counts it. Measured over the whole attempt, for the front and the rear legs: how long a
   thigh or calf of that pair touches anything [s].

4. Rear feet at the landing. The plan puts the rear feet only a few cm inside the near edge
   of the target surface (the edge the robot jumps over). Measured for each rear foot, at its
   first step touching something after the front feet landed: how far its center is inside
   that edge along the target's forward axis [m] (negative: short of the edge), and whether
   it stands on the target top (checks.py ``feet_on_target``).

5. Rear calves at the edge. In the side view, the shortest distance from the near top edge
   of the target to each rear calf's center line (knee to foot center), smallest value after
   the front feet landed [m]. The calf's own thickness is not subtracted (it is not in
   go2_geometry), so a calf touches the edge somewhat above 0; comparing attempts with and
   without a rear thigh/calf touch shows where. scripts/jump_from_tracking/reference_clearance.py
   computes the same distance for the reference itself.

6. Feet after the landing (slip). For each foot, from its first step touching something after
   the front feet landed to the end of the attempt: how far it slid while it stayed down (the
   horizontal path between consecutive steps with the foot down) [m], and how far it ended up
   from where it first touched (straight line) [m]. Moving more in all than it slid means the
   foot was lifted and set down again (a step), not that it slipped.
"""

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET

from .jump_math import quat_rotate_inverse
from .reference import check_jump

#: Indices of the rear feet (RL, RR) in FEET order.
REAR_FEET = (FEET.index("RL"), FEET.index("RR"))

#: Groups of the forward path shift in the printed summary [m]: below, between, above.
SHIFT_GROUPS = (-0.05, 0.05)

#: A front leg's maximum error to the final pose after landing above this counts as a kick [rad].
#: Between the calm leg (about 0.4 rad, mostly the touch-down itself) and the kicking leg (about
#: 1.2 rad) of the policy that showed the one-sided kick.
KICK_THRESHOLD = 0.8

#: The legs above the feet (Go2 body names): (front pair, rear pair), thigh and calf of each leg.
LEG_BODIES = (("FL_thigh", "FL_calf", "FR_thigh", "FR_calf"), ("RL_thigh", "RL_calf", "RR_thigh", "RR_calf"))


def inside_near_edge(jump: str, feet_pos: torch.Tensor, box_pos: torch.Tensor, box_quat: torch.Tensor) -> torch.Tensor:
    """(N, K) how far the feet centers feet_pos (N, K, 3) [m] are inside the near edge of the jump's
    target surface, along its forward axis [m]; negative = short of the edge.

    ground_to_box: the box's edge facing the start (box frame x = -BOX_SIZE[0] / 2); box_pos (N, 3)
    and box_quat (N, 4; x, y, z, w) in env frame. box_to_platform: the platform face (x = PLATFORM_FRONT_X).
    """
    check_jump(jump)
    if jump == "box_to_platform":
        return feet_pos[..., 0] - C.PLATFORM_FRONT_X
    q = box_quat.unsqueeze(1).expand(-1, feet_pos.shape[1], -1)
    rel = quat_rotate_inverse(q, feet_pos - box_pos.unsqueeze(1))
    return rel[..., 0] + C.BOX_SIZE[0] / 2


def target_top(jump: str, box_pos: torch.Tensor) -> torch.Tensor:
    """(N, 1) height of the jump's target surface [m]: box top (box_pos (N, 3), env frame) or platform top."""
    if check_jump(jump) == "box_to_platform":
        return torch.full_like(box_pos[:, 2:3], C.PLATFORM_SIZE[2])
    return box_pos[:, 2:3] + C.BOX_SIZE[2] / 2


def calf_edge_clearance(
    jump: str, knee: torch.Tensor, foot: torch.Tensor, box_pos: torch.Tensor, box_quat: torch.Tensor
) -> torch.Tensor:
    """(N, K) shortest distance [m], in the side view (forward along the target, up), from the
    target's near top edge to each calf's center line, the segment from knee to foot center.

    knee, foot: (N, K, 3) in env frame; box_pos, box_quat as in ``inside_near_edge``. The calf's
    thickness is not subtracted. Works for points on either side of the edge.
    """
    top = target_top(jump, box_pos)
    uk, uf = inside_near_edge(jump, knee, box_pos, box_quat), inside_near_edge(jump, foot, box_pos, box_quat)
    vk, vf = knee[..., 2] - top, foot[..., 2] - top
    du, dv = uf - uk, vf - vk
    s = (-(uk * du + vk * dv) / (du**2 + dv**2).clamp(min=1e-12)).clamp(0.0, 1.0)  # closest point on the segment
    return torch.hypot(uk + s * du, vk + s * dv)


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
        self.leg_touch_s = torch.zeros(n, 2, device=dev)
        self.rear_down = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.rear_edge = torch.full((n, 2), float("nan"), device=dev)
        self.rear_on_top = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.calf_clear = torch.full((n, 2), float("inf"), device=dev)
        self.feet_down = torch.zeros(n, 4, dtype=torch.bool, device=dev)  # touched after the front landing
        self.touch_xy = torch.zeros(n, 4, 2, device=dev)
        self.last_xy = torch.zeros(n, 4, 2, device=dev)
        self.prev_xy = torch.zeros(n, 4, 2, device=dev)
        self.prev_contact = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        self.slide = torch.zeros(n, 4, device=dev)

    def update(
        self,
        active: torch.Tensor,
        time: torch.Tensor,
        rear_feet_xy: torch.Tensor,
        rear_contact: torch.Tensor,
        landed: torch.Tensor,
        front_err: torch.Tensor,
        leg_touch: torch.Tensor,
        rear_edge: torch.Tensor,
        rear_on_top: torch.Tensor,
        rear_calf_clear: torch.Tensor,
        feet_xy: torch.Tensor,
        feet_contact: torch.Tensor,
    ) -> None:
        """One control step.

        active: (N,) bool, the robot is still in its counted attempt; time: (N,) reference time [s];
        rear_feet_xy: (N, 2, 2) [m]; rear_contact: (N, 2) bool; landed: (N,) bool (landing.py);
        front_err: (N, 2) from ``landing.front_leg_errors``; leg_touch: (N, 2) bool, a thigh or calf
        of the (front, rear) pair touches something; rear_edge: (N, 2) [m] from ``inside_near_edge``;
        rear_on_top: (N, 2) bool, the rear foot stands on the target top (checks.feet_on_target);
        rear_calf_clear: (N, 2) [m] from ``calf_edge_clearance`` (RL, RR); feet_xy: (N, 4, 2) all
        feet's horizontal positions [m] and feet_contact: (N, 4) bool, FEET order.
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
        self.leg_touch_s = self.leg_touch_s + (active.unsqueeze(-1) & leg_touch).float() * self.dt
        first = after.unsqueeze(-1) & rear_contact & ~self.rear_down  # first touch after the front landing
        self.rear_edge = torch.where(first, rear_edge, self.rear_edge)
        self.rear_on_top = torch.where(first, rear_on_top, self.rear_on_top)
        self.rear_down = self.rear_down | first
        clear = torch.where(after.unsqueeze(-1), rear_calf_clear, torch.full_like(rear_calf_clear, float("inf")))
        self.calf_clear = torch.minimum(self.calf_clear, clear)
        # feet after the landing: where each first touched, how far it slid while down, where it is now
        first4 = after.unsqueeze(-1) & feet_contact & ~self.feet_down
        self.touch_xy = torch.where(first4.unsqueeze(-1), feet_xy, self.touch_xy)
        self.feet_down = self.feet_down | first4
        down = after.unsqueeze(-1) & self.feet_down & feet_contact & self.prev_contact & ~first4
        step = torch.linalg.norm(feet_xy - self.prev_xy, dim=-1)
        self.slide = self.slide + torch.where(down, step, torch.zeros_like(step))
        self.last_xy = torch.where(active.view(-1, 1, 1), feet_xy, self.last_xy)
        self.prev_xy = feet_xy
        self.prev_contact = feet_contact

    def results(self) -> dict[str, torch.Tensor]:
        """(N,) per-robot values, named like the columns of the motion log."""
        mean = self.err_sum / self.err_steps.clamp(min=1.0).unsqueeze(-1)
        clear = torch.where(torch.isinf(self.calf_clear), torch.full_like(self.calf_clear, float("nan")), self.calf_clear)
        nan4 = torch.full_like(self.slide, float("nan"))  # nan: the foot touched nothing after the front landing
        slide = torch.where(self.feet_down, self.slide, nan4)
        net = torch.where(self.feet_down, torch.linalg.norm(self.last_xy - self.touch_xy, dim=-1), nan4)
        feet = {
            f"{name.lower()}_{kind}_m": v[:, i] for i, name in enumerate(FEET) for kind, v in (("slide", slide), ("net", net))
        }
        return {
            "rear_air_s": self.rear_air_s,
            "rear_travel_m": self.rear_travel,
            "landed": self.landed.float(),
            "fl_err_mean": mean[:, 0],
            "fr_err_mean": mean[:, 1],
            "fl_err_max": self.err_max[:, 0],
            "fr_err_max": self.err_max[:, 1],
            "front_leg_touch_s": self.leg_touch_s[:, 0],
            "rear_leg_touch_s": self.leg_touch_s[:, 1],
            "rl_edge_m": self.rear_edge[:, 0],  # nan: the foot touched nothing after the front landing
            "rr_edge_m": self.rear_edge[:, 1],
            "rl_on_top": self.rear_on_top[:, 0].float(),
            "rr_on_top": self.rear_on_top[:, 1].float(),
            "rl_calf_clear_m": clear[:, 0],  # nan: no front landing
            "rr_calf_clear_m": clear[:, 1],
            **feet,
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
    k = len(rows)
    parts = []
    for pair in ("front", "rear"):
        t = [r[f"{pair}_leg_touch_s"] for r in rows if r[f"{pair}_leg_touch_s"] > 0]
        when = f" ({sum(t) / len(t) * 1000:.0f} ms on average when it happens)" if t else ""
        parts.append(f"{pair} {len(t)}/{k}{when}")
    lines.append("Thigh or calf touching anything during the attempt: " + ", ".join(parts))
    feet = [(r[f"{f}_edge_m"], r[f"{f}_on_top"]) for r in rows for f in ("rl", "rr")]
    feet = [(e, o) for e, o in feet if not np.isnan(e)]  # nan: the foot touched nothing after the front landing
    if feet:
        edge = [e for e, _ in feet]
        lines.append(
            f"Rear feet at their first touch after the front landing ({len(feet)} feet): inside the near edge "
            f"mean {sum(edge) / len(edge) * 100:.1f} cm, lowest {min(edge) * 100:.1f} cm, "
            f"short of the edge {sum(e < 0 for e in edge)}/{len(feet)}, "
            f"on the target top {sum(o > 0 for _, o in feet)}/{len(feet)}"
        )
    calves = [(min(r["rl_calf_clear_m"], r["rr_calf_clear_m"]), r["rear_leg_touch_s"] > 0) for r in rows]
    calves = [(c, t) for c, t in calves if not np.isnan(c)]  # per attempt: the closer of the two rear calves
    if calves:
        c = [v for v, _ in calves]
        touch = [v for v, t in calves if t]
        free = [v for v, t in calves if not t]

        def group(name: str, g: list[float]) -> str:
            return f"{name} {sum(g) / len(g) * 100:.1f} cm ({len(g)}/{len(calves)})" if g else f"{name} none"

        lines.append(
            "Rear calves after the front landing, closest to the near edge (calf center line, thickness not "
            f"subtracted): mean {sum(c) / len(c) * 100:.1f} cm, lowest {min(c) * 100:.1f} cm; "
            f"{group('attempts with a rear thigh/calf touch', touch)}, {group('without', free)}"
        )
    parts = []
    for pair, keys in (("front", ("fl", "fr")), ("rear", ("rl", "rr"))):

        def touched(kind: str) -> list[float]:  # the pair's feet that touched after the front landing
            return [r[f"{f}_{kind}_m"] for r in rows for f in keys if not np.isnan(r[f"{f}_{kind}_m"])]

        slid, moved = touched("slide"), touched("net")
        if slid:
            parts.append(
                f"{pair} feet slid {sum(slid) / len(slid) * 100:.1f} cm (largest {max(slid) * 100:.1f}), "
                f"moved {sum(moved) / len(moved) * 100:.1f} cm in all (largest {max(moved) * 100:.1f})"
            )
    if parts:
        lines.append("Feet from their first touch after the front landing to the end of the attempt: " + "; ".join(parts))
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
