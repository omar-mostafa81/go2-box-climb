"""The one real jump of an attempt, and the calm front-leg landing after it (Isaac-free).

The jump rule. A robot can end up on the target without jumping: it can put its front feet
on the box and walk or crawl the rear legs up after them, or hop and lunge in ways that end
on the box. Only a real jump earns the landing rewards below and the success bonus
(envs/jump_from_tracking: success_after_jump). A real jump is ONE flight from the start
surface straight onto the target top:

    before the flight  only the feet touch anything, and only the start surface (the ground
                       for jump 1, the box top for jump 2). A foot on the box (top, side or
                       edge) or a leg or body part touching anything ends the chance of a jump.
    the flight         nothing of the robot touches anything for at least MIN_FLIGHT_STEPS
                       policy steps in a row (one step can be a contact flicker), after the
                       robot has stood on something since the reset. Only the FIRST flight
                       counts: a hop that comes back down on the ground uses up the jump.
    the landing        from the end of the flight until all four feet are down: every foot's
                       first touch is on the target top (checks.feet_on_target), no leg or
                       body part touches anything, and all four feet are down within
                       LANDING_WINDOW_S of the first touch (the plan lands them together).
    after that         slips, bounces or a later hop cancel nothing; the success rule judges
                       the rest (all four feet on the target, upright and still for 1 s).

``JumpState.reason`` records the first rule an attempt broke (NO_JUMP_REASONS), so the
evaluation can report crawls, hops and touches separately. Time in the air is never
rewarded by itself: that would pay for extra hops.

Two training rule sets (RULES; train.py --rules) decide what the landing rewards and the
success bonus need. "jump" (the default) is the jump rule above: it gates both, and in
training an attempt that breaks it ends at once (envs/jump_from_tracking: jump_rule_broken).
"landing" checks the landing only (``update_front_landing``): a moment with all four feet
off every surface after the reference's front lift-off, then every foot first down on the
target top. Hops before it, leg touches and a slow landing are not checked, the success
bonus is paid for any success, and no attempt ends early for breaking a rule. The
evaluation judges both the same way (the shared success rule) and reports the jump rule.

Attempts that start part-way through the jump (training only) are placed 2 cm up and drop
a little at the start; that drop is no flight. An attempt that starts inside the
reference's flight starts in its flight, and one that starts after the reference's
landing counts as having jumped.

Calm front-leg landing. At the end of the flight the reference reaches far forward with
the front legs (so the front feet come onto the target from above) and swings them back
under the body right after the planned touch-down. The tracking policy follows the
reference on a clock: when its front feet touch down a little early, or the soft motors
lag behind, the rest of that forward reach happens with the feet already down and looks
like a kick. So once a front foot is down on the target top after a real jump ("landed"),
the front legs (FL, FR: hip, thigh, calf) are asked for the reference's FINAL pose
(standing on the target) instead of the rest of its sweep; the rear legs keep following
the reference. Each front leg is also scored on its own after landing
(``front_leg_errors``, reward front_legs_hold): one score over all 12 joints barely
changes when a single leg swings forward, a score per leg drops.

A cost that only starts once the robot has landed must be one the robot can always bring to
zero after landing, or it teaches the robot not to land (with a front-leg speed penalty after
landing, which the landing impact itself triggers, the policy kept its front feet down and
never jumped).

Feet stay where they land. Rewarding the base for reaching the reference's final position
also pays for stepping there: a robot that lands a little short (a higher, shorter flight)
lifts its front feet and steps them forward. From the robot's own front landing on (the
"landed" above, the moment eval.py --motion measures from), each foot is recorded where it
first touches something (``update_feet_down``; a foot already down then is recorded where it
stands), and a foot that has moved away from that spot since, by stepping or by sliding,
costs (``feet_moved_cost``, reward feet_moved). It starts at the robot's landing and not on
the reference's clock because the front feet come down before the planned touch-down: a cost
that starts at the planned touch-down misses a step made in between. A foot that stays where
it came down costs nothing, so landing and standing still is always free.
"""

from collections import Counter

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET

#: Indices of the front legs' joints (FL and FR: hip, thigh, calf) in JOINT_NAMES order.
FRONT_LEG_JOINTS = tuple(i for i, name in enumerate(C.JOINT_NAMES) if name.startswith(("FL_", "FR_")))

#: Joint indices (hip, thigh, calf) of the front-left and of the front-right leg, in JOINT_NAMES order.
FRONT_LEFT_JOINTS = tuple(i for i, name in enumerate(C.JOINT_NAMES) if name.startswith("FL_"))
FRONT_RIGHT_JOINTS = tuple(i for i, name in enumerate(C.JOINT_NAMES) if name.startswith("FR_"))

#: Indices of the front feet and of the rear feet in FEET order.
FRONT_FEET = (FEET.index("FL"), FEET.index("FR"))
REAR_FEET = (FEET.index("RL"), FEET.index("RR"))

#: A flight needs nothing touching for this many policy steps in a row (one step can be a contact flicker).
MIN_FLIGHT_STEPS = 2

#: All four feet must be down on the target top within this time of the first touch after the flight [s].
LANDING_WINDOW_S = 0.3

#: Why an attempt has no real jump (JumpState.reason; 0 = no rule broken).
NO_JUMP_REASONS = {
    1: "a foot touched something other than the start surface before the flight (step-up, crawl)",
    2: "a leg or body part touched something before the flight",
    3: "after the flight a foot first touched something other than the target top",
    4: "a leg or body part touched something before all four feet were down",
    5: f"the four feet were not all down on the target top within {LANDING_WINDOW_S} s",
}

#: Training rule sets (see the module docstring; train.py --rules): what the landing rewards and the success bonus need.
RULES = {
    "jump": "one real jump (the jump rule); breaking it ends the attempt",
    "landing": "a landing after a flight, every foot first on the target top; success bonus for any success",
}


def check_rules(rules: str) -> str:
    """``rules`` if it names a training rule set (RULES), else ValueError."""
    if rules not in RULES:
        raise ValueError(f"Unknown training rules {rules!r}; known: {list(RULES)}")
    return rules


def front_leg_errors(joint_pos: torch.Tensor, final_joint_pos: torch.Tensor) -> torch.Tensor:
    """(N, 2) joint-angle error of the FL and FR legs to the final pose (norm over hip, thigh, calf) [rad]."""
    d = joint_pos - final_joint_pos.to(joint_pos)
    legs = (list(FRONT_LEFT_JOINTS), list(FRONT_RIGHT_JOINTS))
    return torch.stack([torch.linalg.norm(d[:, idx], dim=-1) for idx in legs], dim=-1)


def front_liftoff_time(t, foot_contact) -> float:
    """First time both front feet of the reference are off every surface [s] (end time if never)."""
    t = np.asarray(t, dtype=np.float64)
    up = ~np.asarray(foot_contact, dtype=bool)[:, list(FRONT_FEET)].any(axis=1)
    return float(t[int(np.argmax(up))]) if up.any() else float(t[-1])


def flight_start_time(t, foot_contact) -> float:
    """First time all four feet of the reference are off every surface [s] (end time if never)."""
    t = np.asarray(t, dtype=np.float64)
    up = ~np.asarray(foot_contact, dtype=bool).any(axis=1)
    return float(t[int(np.argmax(up))]) if up.any() else float(t[-1])


class JumpState:
    """Per-robot state of the attempt's one jump (see the module docstring). All (N,) unless noted:

    grounded       the robot has touched something since the reset (the start drop is no flight)
    air_steps      policy steps in a row with nothing touching
    used           the one flight has started
    in_flight      in that flight now
    jumped         that flight has ended
    touched        (N, 4) the foot has touched something since the flight ended
    all_down       all four feet have touched (on the target top) since the flight ended
    first_touch_t  reference time of the first touch after the flight [s]
    all_down_t     reference time when the last of the four feet came down [s]
    void           a rule was broken: no real jump in this attempt
    reason         the first rule broken (NO_JUMP_REASONS), 0 = none
    landed         a real jump so far and a front foot down on the target top
    For the evaluation's report (they change no reward):
    air_t          reference time when the current spell with nothing touching began [s]
    flight_t       reference time when the one flight began [s]
    void_t         reference time when the first rule was broken [s]
    bad_feet       (N, 4) the feet whose touch broke rule 1 or 3
    bad_on_start   (N, 4) ... and that stood on the start surface when they did (e.g. back on the ground)
    """

    def __init__(self, n: int, device: str | torch.device = "cpu"):
        def flag(*shape):
            return torch.zeros(n, *shape, dtype=torch.bool, device=device)

        def time():
            return torch.zeros(n, device=device)

        self.grounded, self.used, self.in_flight, self.jumped = flag(), flag(), flag(), flag()
        self.all_down, self.void, self.landed = flag(), flag(), flag()
        self.air_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.reason = torch.zeros(n, dtype=torch.long, device=device)
        self.touched, self.bad_feet, self.bad_on_start = flag(4), flag(4), flag(4)
        self.first_touch_t, self.all_down_t, self.air_t, self.flight_t, self.void_t = (time() for _ in range(5))

    def reset(self, ids: torch.Tensor, t0: torch.Tensor, flight_start: float, landing_time: float) -> None:
        """New attempts in envs ``ids`` that start at reference time ``t0`` (N_ids,): everything back to
        False / 0, except for attempts that start inside the reference's flight (they start in their
        flight) or after its landing (they count as having jumped)."""
        for x in (self.grounded, self.used, self.in_flight, self.jumped, self.all_down, self.void, self.landed):
            x[ids] = False
        for x in (self.air_steps, self.reason, self.touched, self.bad_feet, self.bad_on_start):
            x[ids] = 0
        for x in (self.first_touch_t, self.all_down_t, self.air_t, self.flight_t, self.void_t):
            x[ids] = 0.0
        in_air = (t0 >= flight_start) & (t0 < landing_time)
        after = t0 >= landing_time
        self.used[ids] = in_air | after
        self.in_flight[ids] = in_air
        self.jumped[ids] = after
        self.all_down[ids] = after
        self.flight_t[ids] = torch.where(in_air, t0, torch.zeros_like(t0))

    def ok(self) -> torch.Tensor:
        """(N,) bool: a real jump, finished (all four feet came down on the target top)."""
        return self.jumped & self.all_down & ~self.void

    def landing_spread(self) -> torch.Tensor:
        """(N,) time from the first touch after the flight until all four feet were down [s] (0 if not)."""
        return torch.where(self.all_down, self.all_down_t - self.first_touch_t, torch.zeros_like(self.all_down_t))


def update_jump(
    s: JumpState,
    time: torch.Tensor,
    foot_contact: torch.Tensor,
    other_contact: torch.Tensor,
    on_start: torch.Tensor,
    on_top: torch.Tensor,
    fresh: torch.Tensor,
    window: float = LANDING_WINDOW_S,
) -> torch.Tensor:
    """Advance the jump state by one policy step (call exactly once per step) and return ``s.landed``.

    time: (N,) reference time [s]; foot_contact: (N, 4) the feet touching something; other_contact:
    (N,) a leg or body part (anything but the feet) touching something; on_start / on_top: (N, 4) the
    foot is on the start surface / on the target's top surface (checks.py); all FEET order. fresh:
    (N,) False where the contact data is not from this attempt yet (the step of a reset).
    """

    def void(mask: torch.Tensor, code: int, feet: torch.Tensor | None = None) -> None:
        new = mask & ~s.void
        s.reason.copy_(torch.where(new, torch.full_like(s.reason, code), s.reason))
        s.void_t.copy_(torch.where(new, time, s.void_t))
        if feet is not None:  # which feet broke the rule, and whether they stood on the start surface
            s.bad_feet.copy_(torch.where(new.unsqueeze(-1), feet, s.bad_feet))
            s.bad_on_start.copy_(torch.where(new.unsqueeze(-1), feet & on_start, s.bad_on_start))
        s.void.logical_or_(mask)

    touching = foot_contact.any(dim=-1) | other_contact
    # before the flight: only feet on the start surface may touch anything
    before = fresh & ~s.used
    off_start = foot_contact & ~on_start
    void(before & off_start.any(dim=-1), 1, off_start)
    void(before & other_contact, 2)
    s.grounded.logical_or_(fresh & touching)
    # the flight: nothing touches for MIN_FLIGHT_STEPS steps in a row; only the first one counts
    up = fresh & ~touching
    s.air_t.copy_(torch.where(up & (s.air_steps == 0), time, s.air_t))
    s.air_steps.copy_(torch.where(up, s.air_steps + 1, torch.zeros_like(s.air_steps)))
    start = s.grounded & ~s.used & (s.air_steps >= MIN_FLIGHT_STEPS)
    s.used.logical_or_(start)
    s.in_flight.logical_or_(start)
    s.flight_t.copy_(torch.where(start, s.air_t, s.flight_t))
    # it ends at the first touch of anything
    end = s.in_flight & fresh & touching
    s.in_flight.logical_and_(~end)
    s.jumped.logical_or_(end)
    s.first_touch_t.copy_(torch.where(end, time, s.first_touch_t))
    # from then until all four feet are down: each foot first on the target top, nothing else touching, in time
    landing = s.jumped & fresh & ~s.all_down
    first = landing.unsqueeze(-1) & foot_contact & ~s.touched
    off_top = first & ~on_top
    void(landing & off_top.any(dim=-1), 3, off_top)
    void(landing & other_contact, 4)
    void(landing & (time - s.first_touch_t > window), 5)
    s.touched.logical_or_(first)
    done = landing & s.touched.all(dim=-1)
    s.all_down.logical_or_(done)
    s.all_down_t.copy_(torch.where(done, time, s.all_down_t))
    # landed: a front foot down on the target top after a real jump
    s.landed.logical_or_(s.jumped & fresh & (foot_contact & on_top)[:, list(FRONT_FEET)].any(dim=-1))
    s.landed.logical_and_(~s.void)
    return s.landed


def update_front_landing(
    in_flight: torch.Tensor,
    jumped: torch.Tensor,
    landed: torch.Tensor,
    touched: torch.Tensor,
    time: torch.Tensor,
    liftoff_time: float,
    feet_contact: torch.Tensor,
    on_top: torch.Tensor,
    fresh: torch.Tensor,
) -> torch.Tensor:
    """Training rules "landing" (RULES): update the per-robot landing flags IN PLACE and return ``landed`` (N,) bool.

    Flags, kept from step to step and False at a reset:
        in_flight  (N,)    all four feet are off every surface now, after the reference's front lift-off
        jumped     (N,)    a flight has ended, and every foot that touched since then touched the target top
        landed     (N,)    jumped, and a front foot is down on the target top
        touched    (N, 4)  the foot has touched something since the flight ended
    A foot whose FIRST touch after the flight is anywhere else (the ground, the box's side) cancels
    jumped and landed: that was no jump onto the target. A foot that later slips off the top
    after its first touch on it cancels nothing (the robot landed; success judges the rest).
    time: (N,) reference time [s]; feet_contact: (N, 4) bool, the feet touching a surface;
    on_top: (N, 4) bool, the foot is on the target's top surface (checks.feet_on_target), both
    FEET order; fresh: (N,) bool, False where the contact data is not from this attempt yet.
    """
    down = feet_contact.any(dim=-1)
    jumped.logical_or_(in_flight & fresh & down)  # a flight ended: a jump, if every foot comes down on the top
    first = (jumped & fresh).unsqueeze(-1) & feet_contact & ~touched  # feet touching for the first time since
    bad = (first & ~on_top).any(dim=-1)  # ... anywhere but the target top
    touched.logical_or_(first)
    jumped.logical_and_(~bad)
    landed.logical_and_(~bad)
    touched.logical_and_(~bad.unsqueeze(-1))
    landed.logical_or_(jumped & fresh & (feet_contact & on_top)[:, list(FRONT_FEET)].any(dim=-1))
    in_flight.copy_((in_flight & ~down) | (fresh & (time > liftoff_time) & ~down))
    return landed


#: Short names of an attempt's jump outcome, as the evaluation reports them (jump_category).
JUMP_LABELS = {
    "real_jump": "real jump",
    "no_jump_1": "foot off the start surface before take-off (step-up, crawl)",
    "no_jump_2": "leg or body touching before take-off",
    "no_jump_3": "first touch after the flight off the target top (hop back, lunge, side)",
    "no_jump_4": "leg or body touching before all four feet were down",
    "no_jump_5": f"feet not all down within {LANDING_WINDOW_S} s",
    "no_flight": "no flight",
    "unfinished": "flight not finished (fell, or time ran out)",
}


def jump_category(ok: bool, used: bool, void: bool, reason: int) -> str:
    """One attempt's jump outcome (a JUMP_LABELS key) from its final JumpState values."""
    if ok:
        return "real_jump"
    if void:
        return f"no_jump_{reason}"
    return "unfinished" if used else "no_flight"


def broke_feet_of(bad_feet, bad_on_start) -> tuple[str, str]:
    """One attempt's ("RL+RR", "start surface" / "elsewhere" / "both" / ""): the feet that broke the
    jump rule (JumpState.bad_feet, 4 bools in FEET order) and where they touched (bad_on_start)."""
    feet = [name for name, bad in zip(FEET, bad_feet) if bad]
    on = [bool(o) for o, bad in zip(bad_on_start, bad_feet) if bad]
    if not feet:
        return "", ""
    where = "start surface" if all(on) else ("elsewhere" if not any(on) else "both")
    return "+".join(feet), where


def jump_summary(rows: list[dict], reference: tuple[float, float, float] | None = None) -> list[str]:
    """Printable lines over the attempts of an evaluation.

    Each row: "jump" (jump_category), "outcome" ("success", ...), "landing_spread_s"; optionally
    "broke_at_s", "flight_start_s", "flight_end_s" (< 0: none), "broke_feet" (e.g. "RL+RR"),
    "broke_where" (where those feet touched: "start surface", "elsewhere", "both" or ""): when
    and how the rule was broken (broke_feet_of);
    and "box_friction" (success per friction band). ``reference``: (front lift-off, flight start,
    landing) times of the reference [s], printed next to those details.
    """
    n = len(rows)
    if n == 0:
        return []

    def count(rs, key, value):
        return sum(1 for r in rs if r[key] == value)

    def mean(xs):
        return sum(xs) / len(xs)

    real = [r for r in rows if r["jump"] == "real_jump"]
    ok_success = sum(1 for r in real if r["outcome"] == "success")
    other_success = count(rows, "outcome", "success") - ok_success
    lines = [
        f"Real jumps (one flight from the start surface, every foot first down on the target top, all four within "
        f"{LANDING_WINDOW_S} s, no leg touching): {len(real)}/{n}; success after a real jump {ok_success}/{n} "
        f"({ok_success / n:.1%}), success without one {other_success}/{n}"
    ]
    misses = [(k, count(rows, "jump", k)) for k in JUMP_LABELS if k != "real_jump"]
    misses = [f"{JUMP_LABELS[k]} {c}" for k, c in misses if c > 0]
    lines.append("No real jump: " + (", ".join(misses) if misses else "none"))
    if real:
        spread = sorted(r["landing_spread_s"] for r in real)
        lines.append(
            f"Real jumps, first touch to all four feet down: mean {1000 * sum(spread) / len(spread):.0f} ms, "
            f"95% within {1000 * spread[int(0.95 * (len(spread) - 1))]:.0f} ms, max {1000 * spread[-1]:.0f} ms"
        )
    if "broke_at_s" in rows[0]:  # when and how each broken rule was broken
        if reference is not None:
            lines.append(
                f"Reference: front feet up at {reference[0]:.2f} s, all four in the air {reference[1]:.2f}-"
                f"{reference[2]:.2f} s (attempt times below are reference times too)"
            )
        for key in JUMP_LABELS:
            broken = [r for r in rows if r["jump"] == key and key.startswith("no_jump")]
            if not broken:
                continue
            at = [r["broke_at_s"] for r in broken]
            text = f"{JUMP_LABELS[key]} ({len(broken)}): broken at {mean(at):.2f} s on average"
            text += f" ({min(at):.2f}-{max(at):.2f})"
            flown = [r for r in broken if 0 <= r["flight_start_s"] <= r["broke_at_s"]]
            if flown:
                ended = [r["flight_end_s"] for r in flown if r["flight_end_s"] >= 0]
                text += f"; that flight started at {mean([r['flight_start_s'] for r in flown]):.2f} s"
                text += f" and ended at {mean(ended):.2f} s" if ended else ""
                text += f" on average ({len(flown)} attempts)"
            feet = Counter(r["broke_feet"] for r in broken if r["broke_feet"])
            if feet:
                text += "; feet " + ", ".join(f"{f} {c}" for f, c in feet.most_common(4))
                where = Counter(r["broke_where"] for r in broken if r["broke_where"])
                text += " (where: " + ", ".join(f"{w} {c}" for w, c in where.most_common()) + ")"
            lines.append(text)
    if "box_friction" in rows[0]:
        edges = (0.0, 0.75, 1.0, 1.5, float("inf"))
        for lo, hi in zip(edges[:-1], edges[1:]):
            band = [r for r in rows if lo <= r["box_friction"] < hi]
            if band:
                s = count(band, "outcome", "success") / len(band)
                j = sum(1 for r in band if r["outcome"] == "success" and r["jump"] == "real_jump") / len(band)
                f = sum(1 for r in band if r["outcome"].startswith("fall")) / len(band)
                name = f"{lo:.2f}-{hi:.2f}" if hi < float("inf") else f"{lo:.2f} and above"
                lines.append(
                    f"Box friction {name} ({len(band)} attempts): success {s:.1%}, "
                    f"after a real jump {j:.1%}, falls {f:.1%}"
                )
    return lines


def landing_joint_targets(
    ref_joint_pos: torch.Tensor, final_joint_pos: torch.Tensor, landed: torch.Tensor
) -> torch.Tensor:
    """(N, 12) the reference's joint angles, with the front legs set to the final pose where ``landed``."""
    out = ref_joint_pos.clone()
    idx = list(FRONT_LEG_JOINTS)
    final = final_joint_pos[idx].to(out).expand(out.shape[0], -1)
    out[:, idx] = torch.where(landed.unsqueeze(-1), final, out[:, idx])
    return out


def update_feet_down(
    down: torch.Tensor,
    down_xy: torch.Tensor,
    feet_xy: torch.Tensor,
    feet_contact: torch.Tensor,
    landed: torch.Tensor,
    fresh: torch.Tensor,
) -> None:
    """Feet stay where they land (module docstring): record IN PLACE where each foot first touches
    something from the robot's own front landing on.

    down: (N, 4) bool, the foot is recorded (False at a reset); down_xy: (N, 4, 2) where [m];
    feet_xy: (N, 4, 2) foot centers now, horizontal [m]; feet_contact: (N, 4) bool; landed: (N,)
    bool, a front foot is down on the target top after the flight (the training rules' "landed",
    JumpReferenceCommand.front_landed); fresh: (N,) bool, False where the contact data is not from
    this attempt yet. FEET order. A foot stays recorded if ``landed`` is cancelled later.
    """
    new = (fresh & landed).unsqueeze(-1) & feet_contact & ~down
    down_xy[new] = feet_xy[new]
    down.logical_or_(new)


def feet_moved_cost(down: torch.Tensor, down_xy: torch.Tensor, feet_xy: torch.Tensor, std: float) -> torch.Tensor:
    """(N,) in [0, 1]: over the recorded feet (update_feet_down), the mean of 1 - exp(-d^2 / std^2), d the
    foot's horizontal distance from where it was recorded [m]; 0 when no foot is recorded. A step and a
    slide both count; a foot in the air counts by where it is."""
    cost = 1.0 - torch.exp(-torch.sum(torch.square(feet_xy - down_xy), dim=-1) / std**2)
    n = down.float().sum(dim=-1)
    return torch.where(down, cost, torch.zeros_like(cost)).sum(dim=-1) / n.clamp(min=1.0)


def update_rear_hop(air: torch.Tensor, before: torch.Tensor, foot_contact: torch.Tensor, dt: float) -> None:
    """Add up, in place, the time with both rear feet in the air while a front foot is down, before the
    flight: a rear hop (the plan keeps its rear feet down until its flight; training stop
    jump_env_cfg.add_rear_hop_stop). All four feet up is a flight (the jump rule judges it), not a rear hop.

    air: (N,) [s], changed in place; before: (N,) bool, the robot has stood on something since the reset
    and its one flight has not started (JumpState.grounded & ~used, contact data from this attempt);
    foot_contact: (N, 4) bool, FEET order; dt: policy time step [s].
    """
    rear_up = ~foot_contact[:, list(REAR_FEET)].any(dim=-1)
    front_down = foot_contact[:, list(FRONT_FEET)].any(dim=-1)
    air.add_((before & rear_up & front_down).float() * dt)
