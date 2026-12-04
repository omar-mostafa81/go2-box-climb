"""Hesitation diagnosis for run_push.py (logging only: it never changes what the skill does).

A hesitation window is open while all of these hold (real robot, every control step):
    - the box is not within the tolerance (not in hold mode),
    - the head is within NEAR_PUSH of the push point (straight distance),
    - and either the box (< STILL_BOX) and the robot (< STILL_ROBOT) have been still for more than
      STILL_TIME, or the vx command changed sign more than FLIP_COUNT times in the last FLIP_TIME.
Once per window (when it opens), the cost of the MPPI plan is compared with simple scripted
alternatives, all rolled out on the planner's own model, from the current state, with the
planner's current cost (same field, same weights):
    plan        the plan MPPI is following (last command sent + the rest of the plan)
    push        push straight along the push direction d at PUSH_SPEED for PUSH_TIME
    back_push   step back BACK_DIST along -d, then push as above
    side_left / side_right   sidestep SIDE_DIST to the left / right of d, then push as above
(then stand still for the rest of the horizon; robot yaw unchanged). For each alternative, the
terms that make it more expensive than the plan are listed. The effective sample size (ESS) of
the MPPI weights, 1 / sum(w_k^2) out of K samples, is logged over the window: a small ESS means
a few samples dominate the update.
"""

import numpy as np

NEAR_PUSH = 0.4  # head within this of the push point [m]
STILL_BOX = 0.02  # box speed below this counts as still [m/s]
STILL_ROBOT = 0.05  # robot speed below this counts as still [m/s]
STILL_TIME = 1.0  # still for longer than this [s]
FLIP_TIME = 2.0  # vx sign changes are counted over this window [s]
FLIP_COUNT = 3  # more sign changes than this -> back and forth
FLIP_DEADBAND = 0.02  # |vx| below this has no sign [m/s]
PUSH_SPEED, PUSH_TIME = 0.2, 1.0  # [m/s], [s]
BACK_DIST = 0.2  # [m]
SIDE_DIST = 0.15  # [m]
CANDIDATES = ("plan", "push", "back_push", "side_left", "side_right")


def body_cmd(v_world: np.ndarray, yaw: float) -> np.ndarray:
    """World-frame velocity (2,) -> body-frame (vx, vy, 0)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1], 0.0])


def candidates(planner, x: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    """Control sequences (T, 3) of the plan and the scripted alternatives (clipped to the limits)."""
    T, dt, yaw = planner.cfg.horizon, planner.cfg.dt, x[2]
    left = np.array([-d[1], d[0]])

    def seq(*parts):  # parts: (world velocity (2,), duration [s])
        rows = [body_cmd(v, yaw) for v, dur in parts for _ in range(round(dur / dt))]
        U = np.zeros((T, 3))
        U[: min(T, len(rows))] = rows[:T]
        return U

    push = (PUSH_SPEED * d, PUSH_TIME)
    out = {
        "plan": np.concatenate([planner.u_prev[None], planner.U[:-1]]),
        "push": seq(push),
        "back_push": seq((-PUSH_SPEED * d, BACK_DIST / PUSH_SPEED), push),
        "side_left": seq((PUSH_SPEED * left, SIDE_DIST / PUSH_SPEED), push),
        "side_right": seq((-PUSH_SPEED * left, SIDE_DIST / PUSH_SPEED), push),
    }
    return {k: np.clip(U, planner.lo, planner.hi) for k, U in out.items()}


def diagnose(planner, x: np.ndarray, d: np.ndarray) -> dict[str, dict[str, float]]:
    """{candidate: {"total": cost, term: summed cost, ...}} from state x, with the planner's cost."""
    from go2_box_climb.skills.push_mppi.mppi import evaluate

    C = candidates(planner, x, d)
    names = list(C)
    tot, terms, _ = evaluate(x, np.stack([C[k] for k in names]), planner.u_prev, planner.params, planner.cfg.weights)
    return {k: {"total": float(tot[i]), **{t: float(v[i]) for t, v in terms.items()}} for i, k in enumerate(names)}


def worse_terms(res: dict, cand: str, top: int = 3) -> str:
    """The terms that make cand more expensive than the plan, largest first: 'body +12.3; approach +4.1'."""
    diff = {t: res[cand][t] - res["plan"].get(t, 0.0) for t in res[cand] if t != "total"}
    pos = sorted(((v, t) for t, v in diff.items() if v > 1e-6), reverse=True)[:top]
    return "; ".join(f"{t} +{v:.1f}" for v, t in pos) or "-"


class HesitationDetector:
    """Opens / closes hesitation windows from per-step signals (see the module docstring)."""

    def __init__(self, dt: float):
        self.dt = dt
        self.still_t = 0.0
        self.vx_hist: list[float] = []
        self.open = False

    def update(self, in_tol: bool, head_to_pp: float, box_speed: float, robot_speed: float, vx: float) -> str | None:
        """Advance one control step. Returns the trigger ("still" / "flip") while a window is open, else None."""
        self.still_t = self.still_t + self.dt if (box_speed < STILL_BOX and robot_speed < STILL_ROBOT) else 0.0
        self.vx_hist = (self.vx_hist + [vx])[-round(FLIP_TIME / self.dt):]
        signs = [np.sign(v) for v in self.vx_hist if abs(v) > FLIP_DEADBAND]
        flips = sum(a != b for a, b in zip(signs, signs[1:]))
        trig = "still" if self.still_t > STILL_TIME else "flip" if flips > FLIP_COUNT else None
        active = (not in_tol) and head_to_pp <= NEAR_PUSH and trig is not None
        self.open = active
        return trig if active else None
