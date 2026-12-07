"""MPPI planner (Model Predictive Path Integral control) for the push.

Each replan:
    1. Take the current plan U (T steps of (vx, vy, wz)), warm-started from the last replan.
    2. Sample K noisy copies of it (Gaussian noise, clipped to the allowed commands).
       Sample 0 is the plan itself without noise, so a good plan is never lost.
    3. Roll every copy out on the planar model and add up its cost S_k.
    4. New plan = weighted average of the samples with weights exp(-(S_k - min S) / lambda):
       cheap rollouts count much more than expensive ones. With the costs' range (1e2-1e4), the
       fixed lambda = 1 gives nearly all the weight to the best sample (effective sample size
       1 / sum(w_k^2) ~ 1-2 of K). ess_target (off by default) picks lambda per update for an
       effective sample size of ess_target x K instead; in the warehouse scenarios that did worse
       (10 %: 3/6, 2 %: 3/6, fixed: 5/6 pushes): averaging samples that pass the box on opposite
       sides drives the robot into it.
    5. Send the plan's first command; shift the plan one step left for next time.
Before step 2, each replan builds the approach guide for the current push point with the given
builder (push_skill.make_field_builder): the walking-distance field (distance_field.py), or in
approach_mode "straight" only the straight line to p_pre (no field). With a path tracker
(path_mode="dubins", see path_planner.py), each replan also sets the cost's target pose to the
tracker's carrot; without one the cost aims at the goal directly.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from go2_box_climb.skills.locomotion import COMMAND_LIMITS

from .cost import CostWeights, box_cost, goal_frame, push_point, running_cost, target_pose, terminal_cost
from .model import DEFAULT_GOAL, PlanarParams, head_point, rollout


def temperature_for_ess(costs: np.ndarray, ess_share: float, iters: int = 40) -> float:
    """lambda (> 0) for which the MPPI weights exp(-(S - min S) / lambda) have an effective sample size
    1 / sum(w^2) of about ess_share x K (bisection on log lambda; the ESS grows with lambda)."""
    d = costs - costs.min()
    spread = float(d.max())
    if spread <= 0:  # all equal: any lambda gives the full ESS
        return 1.0
    target = ess_share * len(costs)
    lo, hi = np.log(spread * 1e-6), np.log(spread * 1e3)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        w = np.exp(-d / np.exp(mid))
        ess = w.sum() ** 2 / np.sum(w**2)
        lo, hi = (mid, hi) if ess < target else (lo, mid)
    return float(np.exp(hi))


def _limits(lo_hi: tuple[float, float], key: str) -> tuple[float, float]:
    """Intersect a push limit with the walking policy's trained range."""
    lo, hi = COMMAND_LIMITS[key]
    return max(lo, lo_hi[0]), min(hi, lo_hi[1])


@dataclass
class MPPIConfig:
    dt: float = 0.1  # model step = replan period [s]
    horizon: int = 30  # steps (3 s)
    num_samples: int = 512  # K
    noise_std: tuple[float, float, float] = (0.15, 0.1, 0.3)  # (vx, vy, wz)
    temperature: float = 1.0  # lambda, used only when ess_target is None
    ess_target: float | None = None  # if set: lambda per update for an effective sample size of this share of K
    # Push commands stay slow (the walking policy then tracks them closely).
    # Raised from (-0.3, 0.4) / 0.3 / 0.6: at the old caps MPPI sat at the forward cap 30-57 % of the
    # approach and the push took ~15 s to reach the goal; the walking policy follows up to 1 m/s.
    vx_limits: tuple[float, float] = (-0.4, 0.6)  # [m/s]
    vy_limits: tuple[float, float] = (-0.4, 0.4)  # [m/s]
    wz_limits: tuple[float, float] = (-0.8, 0.8)  # [rad/s]
    seed: int = 0
    weights: CostWeights = field(default_factory=CostWeights)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lims = [_limits(self.vx_limits, "vx"), _limits(self.vy_limits, "vy"), _limits(self.wz_limits, "wz")]
        return np.array([lo for lo, _ in lims]), np.array([hi for _, hi in lims])


def with_field(p: PlanarParams, x0: np.ndarray, w: CostWeights, field_builder) -> PlanarParams:
    """p with the walking-distance field for state x0 (6,): to the push point of x0, around its box."""
    X0 = x0[None]
    pp, d = push_point(X0, p, w)
    F = field_builder(x0[3:6], pp[0], d[0], head_point(X0, p.head_x)[0], p.platform, p.wall_x, p.wall_half_y)
    return replace(p, field=F)


def with_box_field(p: PlanarParams, x0: np.ndarray, w: CostWeights, box_field_builder) -> PlanarParams:
    """p with the box path field (box_path_mode="field") for state x0 (6,): to the pre-goal point of the
    current target and lane (rebuilt by the builder only when they change)."""
    lane = goal_frame(x0[None], p, w)["lane"][0]
    F = box_field_builder(target_pose(p)[:2], lane, x0[3:5], p.platform, p.wall_x, p.wall_half_y)
    return replace(p, box_field=F)


def evaluate(x0, U, u_prev, p: PlanarParams, w: CostWeights) -> tuple[np.ndarray, dict, np.ndarray]:
    """Total cost (K,), per-term sums over the horizon {name: (K,)}, and the states (K, T+1, 6)."""
    X, _ = rollout(x0, U, p)
    K, T, _ = U.shape
    c0 = float(box_cost(np.asarray(x0, dtype=float)[None], p, w)[0]) if w.push_mode == "gated" else None
    total = np.zeros(K)
    term_sums: dict[str, np.ndarray] = {}
    for t in range(T):
        prev = np.broadcast_to(u_prev, (K, 3)) if t == 0 else U[:, t - 1]
        c, terms = running_cost(X[:, t + 1], X[:, t], U[:, t], prev, p, w, c0)
        total += c
        for k, v in terms.items():
            term_sums[k] = term_sums.get(k, 0.0) + v
    term_sums["terminal"] = terminal_cost(X[:, -1], p, w, c0)
    total += term_sums["terminal"]
    return total, term_sums, X


class MPPIPlanner:
    def __init__(self, head_x: float, field_builder, config: MPPIConfig | None = None, goal=DEFAULT_GOAL,
                 platform: bool = True, body: tuple[float, float, float] = (0.0, 0.0, 0.0), tracker=None,
                 wall_half_y: float = float("inf"), box_field_builder=None):  # fmt: skip
        """field_builder: distance_field.FieldBuilder for the approach cost (push_skill.make_field_builder);
        goal: goal box pose (x, y, yaw) [m, m, rad]; platform: model the platform wall;
        body: (half-length, half-width, center offset ahead of the base) of the robot body rectangle [m]
        (0 = no body cost), see push_skill.body_box; tracker: optional path_planner.PathTracker
        (path_mode="dubins"; None = aim at the goal directly); box_field_builder: optional
        distance_field.BoxFieldBuilder (box_path_mode="field"; None = "direct")."""
        self.cfg = config or MPPIConfig()
        self.tracker = tracker
        self.field_builder = field_builder
        self.box_field_builder = box_field_builder
        if tracker is not None:
            tracker.set_goal(goal)
        self.params = PlanarParams(dt=self.cfg.dt, head_x=head_x, platform=platform, goal=tuple(map(float, goal)),
                                   wall_half_y=float(wall_half_y),
                                   body_half_len=float(body[0]), body_half_wid=float(body[1]),
                                   body_offset_x=float(body[2]))  # fmt: skip
        self.lo, self.hi = self.cfg.bounds()
        self.reset()

    def set_goal(self, goal) -> None:
        """New goal box pose (x, y, yaw); the plan starts over."""
        self.params = replace(self.params, goal=tuple(map(float, goal)))
        if self.tracker is not None:
            self.tracker.set_goal(self.params.goal)
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.cfg.seed)
        self.U = np.zeros((self.cfg.horizon, 3))  # current plan
        self.u_prev = np.zeros(3)  # last command sent
        self.last_terms: dict[str, float] = {}  # cost breakdown of the chosen plan (for logging)
        self.last_states: np.ndarray | None = None  # predicted states of the chosen plan (T+1, 6)
        self.last_ess = float("nan")  # effective sample size of the last update, 1 / sum(w_k^2) (for logging)
        if self.tracker is not None:
            self.tracker.reset()  # the box path is planned again at the next plan()
            self.params = replace(self.params, target=None)
        self.field_builder.reset()
        self.params = replace(self.params, field=None, box_field=None)
        if self.box_field_builder is not None:
            self.box_field_builder.reset()

    def plan(self, x0: np.ndarray) -> np.ndarray:
        """One MPPI update from state x0 (6,); returns the command (vx, vy, wz) to send now."""
        cfg = self.cfg
        if self.tracker is not None:
            self.params = replace(self.params, target=self.tracker.target(x0))
        if self.box_field_builder is not None:  # box path field first: the push point depends on it
            self.params = with_box_field(self.params, x0, cfg.weights, self.box_field_builder)
        self.params = with_field(self.params, x0, cfg.weights, self.field_builder)  # walking distance to the push point
        noise = self.rng.normal(size=(cfg.num_samples, cfg.horizon, 3)) * np.array(cfg.noise_std)
        noise[0] = 0.0  # keep the current plan as one of the samples
        samples = np.clip(self.U + noise, self.lo, self.hi)

        costs, _, _ = evaluate(x0, samples, self.u_prev, self.params, cfg.weights)
        lam = cfg.temperature if cfg.ess_target is None else temperature_for_ess(costs, cfg.ess_target)
        weights = np.exp(-(costs - costs.min()) / lam)
        weights /= weights.sum()
        self.last_ess = float(1.0 / np.sum(weights**2))
        self.U = np.einsum("k,ktc->tc", weights, samples)

        # breakdown of the plan we actually follow (one extra rollout, cheap)
        _, terms, X = evaluate(x0, self.U[None], self.u_prev, self.params, cfg.weights)
        self.last_terms = {k: float(v[0]) for k, v in terms.items()}
        self.last_states = X[0]

        u0 = self.U[0].copy()
        self.u_prev = u0
        self.U = np.concatenate([self.U[1:], self.U[-1:]])  # warm start for the next replan
        return u0
