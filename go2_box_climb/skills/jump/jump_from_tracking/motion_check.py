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

7. Take-off and flight height (TakeOffLog). Is the jump as strong as the plan's? Measured up
   to TAKE_OFF_MARGIN_S after the reference's landing: the largest upward base speed [m/s]
   (a jump's upward speed is largest at take-off), the forward base speed at that moment
   along the start heading [m/s] and when it happened [s], the highest base height [m], and
   the highest point of the LOWER rear foot's bottom above the target top [m] (above 0: both
   rear feet were above the top at the same moment, which a landing on the top needs).
   ``reference_take_off`` measures the same for the plan itself, so the two can be compared.

8. Where the attempt ends (``end_pose``; every evaluation, not only --motion). Jump 2 starts
   wherever jump 1 leaves the robot, so jump 2 must be trained for the spread of jump 1's end
   poses. Measured in the robot's last step before the attempt finished (a success has stood
   still for JUMP_SUCCESS_SETTLE_S by then), in the target's frame (``target_frame``: the box
   center and heading for jump 1, as the box stands then; the middle of the platform's front
   edge, +x, for jump 2), at the target top: the base position along and across the target's
   heading and its height above the top [m], the heading relative to the target's, roll and
   pitch [deg], and the 12 joint angles [rad]. ``end_pose_summary`` gives the spread over the
   successes after a real jump.

9. Body and rear legs in the flight (FlightLog). How the jump looks in the air: does the body
   tip nose-down more than planned, do the rear legs swing up higher? Measured from
   FLIGHT_MARGIN_S before the plan's flight start to FLIGHT_MARGIN_S after its landing
   (reference time, so a jump that comes a little early or late is still seen whole): the
   most nose-down and most nose-up body pitch [deg]; how much higher the rear feet come than
   the front feet at most [m]; the highest and lowest rear thigh and calf angles [rad]; and the
   error to the plan at the same time, for the pitch [deg] and the rear thigh/calf angles
   [rad], mean and largest. ``reference_flight`` measures the same peaks for the plan itself.
   ``flight_pose_score`` is the matching training reward (train.py --flight_pose), over the same
   window.
"""

import math

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET

from .jump_math import quat_from_yaw, quat_rotate_inverse, roll_pitch_of, wrap_angle, yaw_of
from .kinematics import foot_positions
from .reference import ReferenceTrack, check_jump, planned_box_pos

#: Indices of the rear feet (RL, RR) in FEET order.
REAR_FEET = (FEET.index("RL"), FEET.index("RR"))

#: Groups of the forward path shift in the printed summary [m]: below, between, above.
SHIFT_GROUPS = (-0.05, 0.05)

#: A front leg's maximum error to the final pose after landing above this counts as a kick [rad].
#: Between the calm leg (about 0.4 rad, mostly the touch-down itself) and the kicking leg (about
#: 1.2 rad) of the policy that showed the one-sided kick.
KICK_THRESHOLD = 0.8

#: Take-off and flight height count up to this long after the reference's landing [s], so a
#: jump that comes a little late still counts, but later climbing moves do not.
TAKE_OFF_MARGIN_S = 0.1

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


def target_block_clearance(
    jump: str, points: torch.Tensor, box_pos: torch.Tensor, box_quat: torch.Tensor
) -> torch.Tensor:
    """(N, K) side-view distance [m] from points (N, K, 3) to the jump's target block (the box, the
    platform), from its near face and its top (forward along the target, and up); negative = inside it.
    The box's far end and sides are not looked at: the robot comes from the near side."""
    inside = inside_near_edge(jump, points, box_pos, box_quat)  # > 0: over the block
    above = points[..., 2] - target_top(jump, box_pos)  # > 0: above its top
    outside = torch.hypot((-inside).clamp(min=0.0), above.clamp(min=0.0))
    return torch.where((inside > 0) & (above < 0), -torch.minimum(inside, -above), outside)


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


class TakeOffLog:
    """7. Take-off and flight height for N robots, one attempt each, up to ``until`` (reference time).

    Only new tensors are made (no in-place changes), like MotionLog.
    """

    def __init__(self, start_yaw: torch.Tensor, until: float):
        """start_yaw: (N,) robot heading at the start [rad]; until: last reference time that counts [s]."""
        low = torch.full_like(start_yaw, -math.inf)
        nan = torch.full_like(start_yaw, math.nan)
        self.start_yaw, self.until = start_yaw, until
        self.up_speed, self.height, self.rear_lift = low, low, low
        self.forward_speed, self.when = nan, nan

    def update(
        self,
        active: torch.Tensor,
        time: torch.Tensor,
        base_z: torch.Tensor,
        base_vel: torch.Tensor,
        rear_lift: torch.Tensor,
    ) -> None:
        """One control step. active: (N,) bool, the robot is still in its counted attempt; time: (N,)
        reference time [s]; base_z: (N,) base height [m]; base_vel: (N, 3) base velocity [m/s], z up;
        rear_lift: (N, 2) bottom of each rear foot (RL, RR) above the target top [m]."""
        now = active & (time <= self.until)
        up = base_vel[:, 2]
        faster = now & (up > self.up_speed)
        self.up_speed = torch.where(faster, up, self.up_speed)
        self.forward_speed = torch.where(faster, forward_of(base_vel[:, :2], self.start_yaw), self.forward_speed)
        self.when = torch.where(faster, time, self.when)
        self.height = torch.where(now, torch.maximum(self.height, base_z), self.height)
        lower = rear_lift.min(dim=-1).values  # both rear feet are at least this high
        self.rear_lift = torch.where(now, torch.maximum(self.rear_lift, lower), self.rear_lift)

    def results(self) -> dict[str, torch.Tensor]:
        """(N,) per-robot values, named like the columns of the motion log (nan: never counted)."""

        def finite(x: torch.Tensor) -> torch.Tensor:
            return torch.where(torch.isinf(x), torch.full_like(x, math.nan), x)

        return {
            "take_off_up_mps": finite(self.up_speed),
            "take_off_forward_mps": self.forward_speed,
            "take_off_t_s": self.when,
            "base_peak_m": finite(self.height),
            "rear_feet_peak_m": finite(self.rear_lift),
        }


def reference_take_off(track: ReferenceTrack, jump: str, foot_radius: float) -> dict[str, float]:
    """The TakeOffLog measures of the plan itself, in the nominal scene it is planned for (box at
    reference.planned_box_pos, centered, square). The plan has no velocities: its base velocity is the time derivative of its
    path (numpy.gradient); the rear feet come from forward kinematics (kinematics.py)."""

    def cpu(x: torch.Tensor) -> torch.Tensor:
        return x.detach().cpu().double()

    t, pos = cpu(track.t), cpu(track.base_pos)
    vel = torch.as_tensor(np.gradient(pos.numpy(), t.numpy(), axis=0))
    feet = foot_positions(pos, cpu(track.base_quat), cpu(track.joint_pos))
    box = torch.tensor([planned_box_pos(jump)], dtype=torch.float64).expand(len(t), 3)
    lift = feet[:, list(REAR_FEET), 2] - target_top(jump, box) - foot_radius
    log = TakeOffLog(cpu(track.start_yaw).reshape(1), until=track.landing_time + TAKE_OFF_MARGIN_S)
    on = torch.ones(1, dtype=torch.bool)
    for k in range(len(t)):
        log.update(on, t[k : k + 1], pos[k : k + 1, 2], vel[k : k + 1], lift[k : k + 1])
    return {key: float(v[0]) for key, v in log.results().items()}


def take_off_summary(rows: list[dict], reference: dict[str, float] | None = None) -> list[str]:
    """Printable lines from the TakeOffLog columns of the motion-log rows; reference: ``reference_take_off``."""
    rows = [r for r in rows if not np.isnan(r["take_off_up_mps"])]
    if not rows:
        return []

    def stat(key: str, unit: str, scale: float = 1.0) -> str:
        v = np.array([r[key] for r in rows], dtype=float) * scale
        plan = f"; plan {reference[key] * scale:.2f}" if reference else ""
        return f"{v.mean():.2f} {unit} ({v.min():.2f} to {v.max():.2f}{plan})"

    above = sum(r["rear_feet_peak_m"] > 0 for r in rows)
    return [
        f"Take-off ({len(rows)} attempts, up to {TAKE_OFF_MARGIN_S} s after the planned landing), mean (lowest "
        f"to highest; plan): largest upward base speed {stat('take_off_up_mps', 'm/s')}, forward speed then "
        f"{stat('take_off_forward_mps', 'm/s')}, at {stat('take_off_t_s', 's')}",
        f"Flight height, mean (lowest to highest; plan): highest base {stat('base_peak_m', 'm')}, highest "
        f"point of the lower rear foot above the target top {stat('rear_feet_peak_m', 'cm', 100.0)}; "
        f"both rear feet above the top at once in {above}/{len(rows)}",
    ]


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


# =============================================================================
# 8. Where the attempt ends (end_pose)
# =============================================================================

#: The end-pose values besides the joint angles, in the order end_pose returns them.
END_POSE_KEYS = ("end_x_m", "end_y_m", "end_z_m", "end_yaw_deg", "end_roll_deg", "end_pitch_deg")


def target_frame(jump: str, box_pos: torch.Tensor, box_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Origin (N, 3) and heading (N,) [rad] of the frame the end pose is measured in (env frame).

    ground_to_box: the box center at the box top, the box's heading (box_pos, box_quat as the box stands now).
    box_to_platform: the middle of the platform's front edge at the platform top, +x.
    """
    origin = torch.zeros_like(box_pos)
    if check_jump(jump) == "ground_to_box":
        origin[:, :2] = box_pos[:, :2]
        heading = yaw_of(box_quat)
    else:
        origin[:, 0], origin[:, 1] = C.PLATFORM_FRONT_X, C.PLATFORM_POS[1]
        heading = torch.zeros_like(box_pos[:, 0])
    origin[:, 2:3] = target_top(jump, box_pos)
    return origin, heading


def end_pose(
    jump: str,
    base_pos: torch.Tensor,
    base_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    box_pos: torch.Tensor,
    box_quat: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Where the robot stands, in the target's frame (target_frame), per env: (N,) each.

    end_x_m, end_y_m: base position along / across the target's heading (+y = left) [m]; end_z_m: base
    height above the target top [m]; end_yaw_deg: heading relative to the target's; end_roll_deg,
    end_pitch_deg: body tilt (jump_math.roll_pitch_of, pitch > 0 = nose down); q_<joint>: joint angles
    [rad]. Inputs in env frame; joint_pos (N, 12) in JOINT_NAMES order.
    """
    origin, heading = target_frame(jump, box_pos, box_quat)
    rel = quat_rotate_inverse(quat_from_yaw(heading), base_pos - origin)
    roll, pitch = roll_pitch_of(base_quat)
    values = (rel[:, 0], rel[:, 1], rel[:, 2], wrap_angle(yaw_of(base_quat) - heading), roll, pitch)
    out = {key: v if key.endswith("_m") else torch.rad2deg(v) for key, v in zip(END_POSE_KEYS, values)}
    for i, name in enumerate(C.JOINT_NAMES):
        out[f"q_{name}"] = joint_pos[:, i]
    return out


def end_pose_summary(rows: list[dict]) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Spread of the end pose over the successes after a real jump: ({key: {min, p5, mean, p95, max}}, printable lines).

    rows: one dict per attempt with "outcome", "jump" and the end_pose keys (eval.py's end-pose rows).
    """
    ok = [r for r in rows if r["outcome"] == "success" and r["jump"] == "real_jump"]
    if not ok:
        return {}, ["End pose: no success after a real jump"]
    keys = [k for k in ok[0] if k in END_POSE_KEYS or k.startswith("q_")]
    stats = {}
    for key in keys:
        v = np.array([r[key] for r in ok], dtype=float)
        p5, p95 = np.percentile(v, [5, 95])
        stats[key] = {"min": v.min(), "p5": p5, "mean": v.mean(), "p95": p95, "max": v.max()}
        stats[key] = {k: round(float(x), 4) for k, x in stats[key].items()}

    def span(key: str, scale: float = 1.0, unit: str = "") -> str:
        s = stats[key]
        return (f"{s['mean'] * scale:.1f}{unit} (5-95%: {s['p5'] * scale:.1f} to {s['p95'] * scale:.1f}; "
                f"all: {s['min'] * scale:.1f} to {s['max'] * scale:.1f})")

    lines = [
        f"End pose of the {len(ok)} successes after a real jump, in the target's frame, mean (5-95%; all):",
        f"  base along the target {span('end_x_m', 100, ' cm')}, across {span('end_y_m', 100, ' cm')}, "
        f"height above its top {span('end_z_m', 100, ' cm')}",
        f"  heading vs the target {span('end_yaw_deg', unit=' deg')}, roll {span('end_roll_deg', unit=' deg')}, "
        f"pitch {span('end_pitch_deg', unit=' deg')} (> 0: nose down)",
    ]
    joints = [k for k in keys if k.startswith("q_")]
    lines.append("  joints [rad], mean (all): " + ", ".join(
        f"{k[2:]} {stats[k]['mean']:.2f} ({stats[k]['min']:.2f} to {stats[k]['max']:.2f})" for k in joints
    ))
    return stats, lines


# =============================================================================
# 9. Body and rear legs in the flight (FlightLog)
# =============================================================================

#: The flight measures count from this long before the plan's flight start to this long after
#: its landing (reference time) [s], so a jump that comes a little early or late is still seen whole.
FLIGHT_MARGIN_S = 0.05

#: Indices of the front feet (FL, FR) in FEET order.
FRONT_FEET = (FEET.index("FL"), FEET.index("FR"))

#: The rear thigh and calf joints (RL, RR each), as indices in JOINT_NAMES order.
REAR_THIGHS = tuple(C.JOINT_NAMES.index(f"{leg}_thigh_joint") for leg in ("RL", "RR"))
REAR_CALVES = tuple(C.JOINT_NAMES.index(f"{leg}_calf_joint") for leg in ("RL", "RR"))


def flight_window(track: ReferenceTrack) -> tuple[float, float]:
    """(start, end) reference time [s] in which FlightLog counts: the plan's flight +- FLIGHT_MARGIN_S."""
    return track.flight_start_time - FLIGHT_MARGIN_S, track.landing_time + FLIGHT_MARGIN_S


def flight_pose(base_quat: torch.Tensor, joint_pos: torch.Tensor) -> dict[str, torch.Tensor]:
    """The pose values FlightLog follows, from the body orientation base_quat (N, 4; x, y, z, w; z-up
    frame) and the joint angles joint_pos (N, 12; JOINT_NAMES order). (N,) each, unless noted:

    pitch: body pitch [rad] (> 0: nose down); rear_over_front: how much higher the rear feet are than
    the front feet (mean of each pair's foot centers, along z) [m], from forward kinematics
    (kinematics.py), so the robot and the plan are measured the same way; rear_thigh, rear_calf: the
    rear legs' joint angles, mean of left and right [rad] (thigh > 0: knee back); rear_joints: (N, 4)
    the four rear thigh and calf angles.
    """
    _, pitch = roll_pitch_of(base_quat)
    feet_z = foot_positions(torch.zeros_like(base_quat[:, :3]), base_quat, joint_pos)[..., 2]
    thighs, calves = joint_pos[:, list(REAR_THIGHS)], joint_pos[:, list(REAR_CALVES)]
    return {
        "pitch": pitch,
        "rear_over_front": feet_z[:, list(REAR_FEET)].mean(dim=-1) - feet_z[:, list(FRONT_FEET)].mean(dim=-1),
        "rear_thigh": thighs.mean(dim=-1),
        "rear_calf": calves.mean(dim=-1),
        "rear_joints": torch.cat((thighs, calves), dim=-1),
    }


class FlightLog:
    """9. Body pitch and rear legs in the flight for N robots, one attempt each, between ``start``
    and ``end`` (reference time; ``flight_window``).

    Only new tensors are made (no in-place changes), like MotionLog.
    """

    #: The peaks followed: result name -> (flight_pose key, True = largest, False = smallest).
    PEAKS = {
        "pitch_max": ("pitch", True),
        "pitch_min": ("pitch", False),
        "rear_over_front_max": ("rear_over_front", True),
        "rear_thigh_max": ("rear_thigh", True),
        "rear_thigh_min": ("rear_thigh", False),
        "rear_calf_max": ("rear_calf", True),
        "rear_calf_min": ("rear_calf", False),
    }

    def __init__(self, n: int, start: float, end: float, device: str | torch.device = "cpu"):
        self.start, self.end = start, end
        self.peak = {
            name: torch.full((n,), -math.inf if high else math.inf, device=device)
            for name, (_, high) in self.PEAKS.items()
        }
        zeros = torch.zeros(n, device=device)
        self.steps = zeros
        self.pitch_err_sum, self.pitch_err_max = zeros, zeros
        self.joint_err_sum, self.joint_err_max = zeros, zeros

    def update(
        self, active: torch.Tensor, time: torch.Tensor, pose: dict[str, torch.Tensor], plan: dict[str, torch.Tensor]
    ) -> None:
        """One control step. active: (N,) bool, the robot is still in its counted attempt; time: (N,)
        reference time [s]; pose, plan: ``flight_pose`` of the robot and of the plan at that time."""
        now = active & (time >= self.start) & (time <= self.end)
        for name, (key, high) in self.PEAKS.items():
            better = torch.maximum if high else torch.minimum
            self.peak[name] = torch.where(now, better(self.peak[name], pose[key]), self.peak[name])
        pitch_err = (pose["pitch"] - plan["pitch"]).abs()
        joint_err = (pose["rear_joints"] - plan["rear_joints"]).abs().max(dim=-1).values  # the worst of the four
        zero = torch.zeros_like(pitch_err)
        self.pitch_err_sum = self.pitch_err_sum + torch.where(now, pitch_err, zero)
        self.joint_err_sum = self.joint_err_sum + torch.where(now, joint_err, zero)
        self.pitch_err_max = torch.where(now, torch.maximum(self.pitch_err_max, pitch_err), self.pitch_err_max)
        self.joint_err_max = torch.where(now, torch.maximum(self.joint_err_max, joint_err), self.joint_err_max)
        self.steps = self.steps + now.float()

    def results(self) -> dict[str, torch.Tensor]:
        """(N,) per-robot values, named like the columns of the motion log (nan: never counted)."""
        never = self.steps == 0
        deg = 180.0 / math.pi

        def counted(x: torch.Tensor) -> torch.Tensor:
            return torch.where(never, torch.full_like(x, math.nan), x)

        out = {}
        for name, v in self.peak.items():
            scale, unit = (deg, "deg") if name.startswith("pitch") else (1.0, "m" if "over" in name else "rad")
            out[f"flight_{name}_{unit}"] = counted(v * scale)
        steps = self.steps.clamp(min=1.0)
        out["flight_pitch_err_mean_deg"] = counted(self.pitch_err_sum / steps * deg)
        out["flight_pitch_err_max_deg"] = counted(self.pitch_err_max * deg)
        out["flight_rear_joint_err_mean_rad"] = counted(self.joint_err_sum / steps)
        out["flight_rear_joint_err_max_rad"] = counted(self.joint_err_max)
        return out


def flight_pose_score(
    time: torch.Tensor,
    track: ReferenceTrack,
    base_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    std_pitch: float,
    std_rear: float,
) -> torch.Tensor:
    """(N,) in [0, 1], the training reward for the flight look (mdp.track_flight_pose_exp, train.py
    --flight_pose): 0 outside ``flight_window``; inside it, the mean of exp(-e^2 / std_pitch^2), e = the
    body pitch error to the plan at the same time [rad], and exp(-m / std_rear^2), m = the mean squared
    error of the four rear thigh and calf angles to the plan's [rad^2].

    time: (N,) reference time [s]; base_quat: (N, 4) (x, y, z, w); joint_pos: (N, 12) JOINT_NAMES order.
    The plan is looked up unanchored (ReferenceTrack.at): anchoring only turns the heading, so the pitch
    and the joint angles are the same.
    """
    start, end = flight_window(track)
    plan = track.at(time)
    _, pitch = roll_pitch_of(base_quat)
    _, plan_pitch = roll_pitch_of(plan.base_quat)
    rear = list(REAR_THIGHS + REAR_CALVES)
    m = torch.square(joint_pos[:, rear] - plan.joint_pos[:, rear]).mean(dim=-1)
    score = 0.5 * torch.exp(-torch.square(pitch - plan_pitch) / std_pitch**2) + 0.5 * torch.exp(-m / std_rear**2)
    inside = (time >= start) & (time <= end)
    return torch.where(inside, score, torch.zeros_like(score))


def reference_flight(track: ReferenceTrack) -> dict[str, float]:
    """The FlightLog peaks of the plan itself, in the same window (``flight_window``); its errors to
    itself are 0, so they are left out."""
    t = track.t.detach().cpu().double()
    pose = flight_pose(track.base_quat.detach().cpu().double(), track.joint_pos.detach().cpu().double())
    log = FlightLog(1, *flight_window(track))
    on = torch.ones(1, dtype=torch.bool)
    for k in range(len(t)):
        now = {key: v[k : k + 1] for key, v in pose.items()}
        log.update(on, t[k : k + 1], now, now)
    return {key: float(v[0]) for key, v in log.results().items() if "_err_" not in key}


def flight_summary(rows: list[dict], reference: dict[str, float] | None = None) -> list[str]:
    """Printable lines from the FlightLog columns of the motion-log rows; reference: ``reference_flight``."""
    rows = [r for r in rows if not np.isnan(r["flight_pitch_max_deg"])]
    if not rows:
        return []

    def stat(key: str, unit: str, scale: float = 1.0, digits: int = 2) -> str:
        v = np.array([r[key] for r in rows], dtype=float) * scale
        plan = f"; plan {reference[key] * scale:.{digits}f}" if reference and key in reference else ""
        return f"{v.mean():.{digits}f}{unit} ({v.min():.{digits}f} to {v.max():.{digits}f}{plan})"

    return [
        f"Flight ({len(rows)} attempts, the plan's flight +- {FLIGHT_MARGIN_S} s), mean (lowest to highest; "
        f"plan): most nose-down pitch {stat('flight_pitch_max_deg', ' deg', digits=1)}, most nose-up "
        f"{stat('flight_pitch_min_deg', ' deg', digits=1)}, rear feet above the front feet at most "
        f"{stat('flight_rear_over_front_max_m', ' cm', 100.0, 1)}",
        f"Flight rear legs [rad], mean (lowest to highest; plan): thigh highest "
        f"{stat('flight_rear_thigh_max_rad', '')}, lowest {stat('flight_rear_thigh_min_rad', '')}; "
        f"calf highest {stat('flight_rear_calf_max_rad', '')}, lowest {stat('flight_rear_calf_min_rad', '')}",
        f"Flight error to the plan at the same time, mean (lowest to highest): pitch mean "
        f"{stat('flight_pitch_err_mean_deg', ' deg', digits=1)}, "
        f"largest {stat('flight_pitch_err_max_deg', ' deg', digits=1)}; "
        f"rear thigh/calf (worst of the four) mean {stat('flight_rear_joint_err_mean_rad', ' rad')}, "
        f"largest {stat('flight_rear_joint_err_max_rad', ' rad')}",
    ]
