"""Higher-level path planner for the box (path_mode="dubins"): a Dubins path or a side-step.

A pushed box moves like a car: it goes forward along the push direction and can only turn
with a limited radius rho (an off-center push turns it, see model.py). The shortest such
path between two poses is a **Dubins path**: at most three pieces, each a left arc (L), a
right arc (R) or a straight line (S), of the types LSL, RSR, LSR, RSL, LRL, RLR.

Construction (rho = turning radius, n(theta) = (-sin theta, cos theta) = left normal):
    turning circles   c = p + rho n(theta) (left turn), c = p - rho n(theta) (right turn)
    D, psi            distance and angle from the first to the second circle center
    LSL, RSR          straight length L = D, straight heading phi = psi
    LSR               L = sqrt(D^2 - 4 rho^2), phi = psi + atan2(2 rho, L)   (needs D >= 2 rho)
    RSL               L = sqrt(D^2 - 4 rho^2), phi = psi - atan2(2 rho, L)
    LRL, RLR          a middle circle 2 rho from both end circles (needs D <= 4 rho)
    arcs              turning angles taken mod 2 pi (always forward)
Every candidate is checked by integrating its pieces; the shortest valid one is kept.

Any side: the box is square, so it can travel along any of its 4 side normals. Start
headings box yaw + k 90 deg and goal headings goal yaw + m 90 deg (k, m in 0..3) give 16
pairs. Each is scored as
    score = path length + beta * |robot head - first push point|
(first push point = the middle of the side the robot must push, opposite the start heading),
and the lowest score is kept.

Side-step: a Dubins path cannot move the box sideways over a short distance (a 21 cm shift
needs ~0.7 m of forward travel at rho 0.59, so close to the goal it loops). The box is square,
so the robot can instead change the side it pushes: leg 1 pushes a side to slide the box
sideways onto the lane (the line through the goal along the final push direction), leg 2
pushes it straight in along the lane. For each final push direction (goal yaw + m 90 deg,
box before the goal along it; with the platform: only directions into the platform)
    score = |sideways shift| + distance along the lane
            + beta * (|head - first push point| + 2 half_size)   (walk around a corner to the back side)
Both kinds compete on the same score: long transport keeps the Dubins path, short corrections
get the side-step.

Platform (platform=True): a plan is dropped if, anywhere along it, the box crosses the
platform face or the robot base behind the box (half_size + head_x behind its center) would
stand at or past it. If every plan is dropped, all are kept (the best is still tried).

PathTracker turns the path into the MPPI target ("carrot") at every replan; see its docstring.
All functions take plain numbers (Isaac-free, unit-tested in tests/test_push_mppi.py).
"""

from dataclasses import dataclass

import numpy as np

TWO_PI = 2 * np.pi
TYPES = ("LSL", "RSR", "LSR", "RSL", "LRL", "RLR")


def _mod2pi(a: float) -> float:
    return float(a % TWO_PI)


def _left(theta: float) -> np.ndarray:
    """Left normal n(theta) of a heading [-]."""
    return np.array([-np.sin(theta), np.cos(theta)])


def _ang(v: np.ndarray) -> float:
    return float(np.arctan2(v[1], v[0]))


@dataclass(frozen=True)
class DubinsPath:
    start: tuple[float, float, float]  # (x, y, heading) [m, m, rad]
    kind: str  # e.g. "LSR"
    lengths: tuple[float, float, float]  # length of each piece [m]
    rho: float  # turning radius [m]

    @property
    def length(self) -> float:
        return float(sum(self.lengths))


@dataclass(frozen=True)
class SideStepPath:
    """Straight legs (x0, y0, x1, y1, heading) pushed one after the other, each by a different box side."""

    legs: tuple[tuple[float, float, float, float, float], ...]
    kind: str = "side-step"

    @property
    def start(self) -> tuple[float, float, float]:
        x0, y0, _, _, h = self.legs[0]
        return x0, y0, h

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(float(np.hypot(x1 - x0, y1 - y0)) for x0, y0, x1, y1, _ in self.legs)

    @property
    def length(self) -> float:
        return float(sum(self.lengths))


def step_piece(pose, piece: str, s: float, rho: float) -> tuple[float, float, float]:
    """Pose after moving s meters along one piece ('L', 'R' or 'S') from pose (x, y, heading)."""
    x, y, th = pose
    if piece == "S":
        return x + s * np.cos(th), y + s * np.sin(th), th
    sign = 1.0 if piece == "L" else -1.0
    th2 = th + sign * s / rho
    return x + sign * rho * (np.sin(th2) - np.sin(th)), y - sign * rho * (np.cos(th2) - np.cos(th)), th2


def path_end(path: DubinsPath) -> tuple[float, float, float]:
    pose = path.start
    for piece, s in zip(path.kind, path.lengths):
        pose = step_piece(pose, piece, s, path.rho)
    return pose


def _candidates(start, goal, rho: float) -> list[DubinsPath]:
    """All Dubins candidates (before the end-pose check)."""
    p1, th1 = np.asarray(start[:2], float), float(start[2])
    p2, th2 = np.asarray(goal[:2], float), float(goal[2])
    cl1, cr1 = p1 + rho * _left(th1), p1 - rho * _left(th1)
    cl2, cr2 = p2 + rho * _left(th2), p2 - rho * _left(th2)
    out = []

    def add(kind, a, b, c):
        out.append(DubinsPath(tuple(map(float, start)), kind, (a, b, c), rho))

    # CSC
    for kind, c1, c2 in (("LSL", cl1, cl2), ("RSR", cr1, cr2), ("LSR", cl1, cr2), ("RSL", cr1, cl2)):
        v = c2 - c1
        D, psi = float(np.linalg.norm(v)), _ang(v)
        if kind in ("LSL", "RSR"):
            L, phi = D, psi
        else:
            if D < 2 * rho:
                continue
            L = float(np.sqrt(D**2 - 4 * rho**2))
            phi = psi + np.arctan2(2 * rho, L) if kind == "LSR" else psi - np.arctan2(2 * rho, L)
        a1 = _mod2pi(phi - th1) if kind[0] == "L" else _mod2pi(th1 - phi)
        a2 = _mod2pi(th2 - phi) if kind[2] == "L" else _mod2pi(phi - th2)
        add(kind, rho * a1, L, rho * a2)

    # CCC: middle circle 2 rho from both end circles (both possible sides are tried)
    for kind, c1, c2 in (("LRL", cl1, cl2), ("RLR", cr1, cr2)):
        v = c2 - c1
        D, psi = float(np.linalg.norm(v)), _ang(v)
        if D > 4 * rho or D < 1e-9:
            continue
        alpha = np.arccos(D / (4 * rho))
        for sgn in (1.0, -1.0):
            c3 = c1 + 2 * rho * np.array([np.cos(psi + sgn * alpha), np.sin(psi + sgn * alpha)])
            # heading at a contact point = radius angle +90 deg on a left circle, -90 deg on a right one
            turn = np.pi / 2 if kind == "LRL" else -np.pi / 2
            h1, h2 = _ang(c3 - c1) + turn, _ang(c2 - c3) - turn
            if kind == "LRL":
                a = (_mod2pi(h1 - th1), _mod2pi(h1 - h2), _mod2pi(th2 - h2))
            else:
                a = (_mod2pi(th1 - h1), _mod2pi(h2 - h1), _mod2pi(h2 - th2))
            add(kind, rho * a[0], rho * a[1], rho * a[2])
    return out


def dubins_shortest(start, goal, rho: float, tol: float = 1e-6) -> DubinsPath:
    """Shortest Dubins path from start to goal poses (x, y, heading) with turning radius rho."""
    best = None
    for c in _candidates(start, goal, rho):
        e = path_end(c)
        err = np.hypot(e[0] - goal[0], e[1] - goal[1]) + abs((e[2] - goal[2] + np.pi) % TWO_PI - np.pi)
        if err < 1e-4 * max(1.0, c.length) + tol and (best is None or c.length < best.length):
            best = c
    if best is None:  # cannot happen for rho > 0 (a CSC path always exists), kept as a guard
        raise RuntimeError("no Dubins path found")
    return best


def sample_legs(path, spacing: float = 0.2) -> list[np.ndarray]:
    """Waypoints per leg, each (N, 3) = (x, y, heading), both ends included (a Dubins path is one leg)."""
    if isinstance(path, SideStepPath):
        out = []
        for (x0, y0, x1, y1, h), length in zip(path.legs, path.lengths):
            t = np.linspace(0.0, 1.0, max(1, int(np.ceil(length / spacing - 1e-9))) + 1)
            out.append(np.stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0), np.full_like(t, h)], axis=1))
        return out
    return [_sample_dubins(path, spacing)]


def sample_path(path, spacing: float = 0.2) -> np.ndarray:
    """Waypoints (N, 3) = (x, y, heading) every ``spacing`` meters along the path, both ends included."""
    return np.concatenate(sample_legs(path, spacing))


def _sample_dubins(path: DubinsPath, spacing: float) -> np.ndarray:
    total = path.length
    n = max(1, int(np.ceil(total / spacing - 1e-9)))
    ss = np.linspace(0.0, total, n + 1)
    bounds = np.cumsum((0.0, *path.lengths))
    out = []
    for s in ss:
        pose = path.start
        for i, piece in enumerate(path.kind):
            ds = min(max(s - bounds[i], 0.0), path.lengths[i])  # 0 for pieces not reached yet
            if ds > 0:
                pose = step_piece(pose, piece, ds, path.rho)
        out.append(pose)
    return np.array(out, dtype=float)


@dataclass(frozen=True)
class BoxPlan:
    path: DubinsPath | SideStepPath
    k: int  # start heading = box yaw + k 90 deg
    m: int  # goal heading = goal yaw + m 90 deg
    score: float  # length + beta * walking (see the module docstring) [m]
    push_point: tuple[float, float]  # middle of the side to push first [m]

    @property
    def kind(self) -> str:
        return "side-step" if isinstance(self.path, SideStepPath) else "dubins"


@dataclass(frozen=True)
class Wall:
    """The platform face for the planner: x >= wall_x over |y| < half_y; head_x: base -> head [m]."""

    wall_x: float
    half_y: float = float("inf")
    head_x: float = 0.3


def _k_of(box_yaw: float, heading: float) -> int:
    """Which box side heading (box yaw + k 90 deg) is closest to ``heading``."""
    return min(range(4), key=lambda k: abs(np.angle(np.exp(1j * (box_yaw + k * np.pi / 2 - heading)))))


def side_step_candidates(box, goal, head_xy, beta: float, half_size: float, wall: Wall | None = None,
                         min_shift: float = 0.03) -> list[BoxPlan]:  # fmt: skip
    """Side-step plans (see the module docstring), one per final push direction goal yaw + m 90 deg.
    A sideways shift under ``min_shift`` is skipped (one straight leg into the goal)."""
    out = []
    e = np.asarray(box[:2], float) - np.asarray(goal[:2], float)
    for m in range(4):
        h2 = float(goal[2]) + m * np.pi / 2
        a, n = np.array([np.cos(h2), np.sin(h2)]), _left(h2)
        along, shift = -float(e @ a), float(e @ n)  # distance before the goal along a; offset left of the lane
        if along <= 0.0 or (wall is not None and a[0] < 0.7):  # box past the goal / not pushed into the platform
            continue
        corner = np.asarray(goal[:2], float) - along * a
        if abs(shift) < min_shift:
            legs, h1, switch = ((float(box[0]), float(box[1]), float(goal[0]), float(goal[1]), h2),), h2, 0.0
        else:
            h1 = float(h2 - np.sign(shift) * np.pi / 2)  # toward the lane
            legs = ((float(box[0]), float(box[1]), *map(float, corner), h1), (*map(float, corner), float(goal[0]), float(goal[1]), h2))
            switch = 2 * half_size  # walk around the corner from the side to the back side
        pp = np.asarray(box[:2], float) - half_size * np.array([np.cos(h1), np.sin(h1)])
        walk = float(np.hypot(*(np.asarray(head_xy, float) - pp))) + switch
        path = SideStepPath(legs)
        out.append(BoxPlan(path, _k_of(float(box[2]), h1), m, path.length + beta * walk, (float(pp[0]), float(pp[1]))))
    return out


def crosses_wall(path, wall: Wall, half_size: float, spacing: float = 0.05) -> bool:
    """True if along the path the box crosses the platform face, or the robot base behind it stands at or past it."""
    w = sample_path(path, spacing)
    c, s = np.abs(np.cos(w[:, 2])), np.abs(np.sin(w[:, 2]))
    front, side = half_size * (c + s), half_size * (c + s)  # square box with yaw = heading (mod 90 deg)
    box_in = (w[:, 0] + front > wall.wall_x + 1e-3) & (np.abs(w[:, 1]) - side < wall.half_y)
    back = half_size + wall.head_x
    rx, ry = w[:, 0] - back * np.cos(w[:, 2]), w[:, 1] - back * np.sin(w[:, 2])
    robot_in = (rx >= wall.wall_x) & (np.abs(ry) < wall.half_y)
    return bool(np.any(box_in | robot_in))


def plan_candidates(box, goal, head_xy, rho: float, beta: float, half_size: float,
                    wall: Wall | None = None) -> list[BoxPlan]:  # fmt: skip
    """The 16 any-side Dubins candidates (start heading box yaw + k 90, goal heading goal yaw + m 90) and the
    side-step candidates, scored. With ``wall`` (platform on), plans that cross it are dropped (all kept if none is left).

    box, goal: (x, y, yaw); head_xy: robot head point (x, y); half_size: half the box side [m]."""
    out = []
    for k in range(4):
        h0 = float(box[2]) + k * np.pi / 2
        pp = np.array([box[0] - half_size * np.cos(h0), box[1] - half_size * np.sin(h0)])
        walk = float(np.hypot(*(np.asarray(head_xy, float) - pp)))
        for m in range(4):
            path = dubins_shortest((box[0], box[1], h0), (goal[0], goal[1], float(goal[2]) + m * np.pi / 2), rho)
            out.append(BoxPlan(path, k, m, path.length + beta * walk, (float(pp[0]), float(pp[1]))))
    out += side_step_candidates(box, goal, head_xy, beta, half_size, wall)
    if wall is not None:
        ok = [c for c in out if not crosses_wall(c.path, wall, half_size)]
        out = ok or out
    return out


def plan_box_path(box, goal, head_xy, rho: float, beta: float, half_size: float, wall: Wall | None = None) -> BoxPlan:
    """Lowest-score candidate (see plan_candidates)."""
    return min(plan_candidates(box, goal, head_xy, rho, beta, half_size, wall), key=lambda c: c.score)


class PathTracker:
    """Keeps a Dubins path for the box and gives MPPI its target pose ("carrot") every replan.

    - The path is planned at the first call after set_goal() / reset(), from the box pose then.
    - Carrot: the path point ``lookahead`` meters ahead of the waypoint closest to the box,
      with the path heading as its yaw; within ``lookahead`` of the path end it is the final goal.
    - Replan: when the box is more than ``replan_dist`` from the path. The new candidates are
      scored from the current state; the plan switches to another (k, m) pair only if its score
      is at least ``hysteresis`` (e.g. 20 %) lower than the current pair's, so it does not flip
      between nearly equal choices.
    - Only after first contact: before the head has first come within ``contact_dist`` of the
      box, the robot is still walking to it; bumps then do not trigger a replan.
    - Final approach: with the box within ``final_zone`` of the goal there is no replanning
      (the carrot still comes from the current path).
    - Legs (side-step): the carrot stays on the current leg (it does not cut the corner), so the
      box is on the lane before it is pushed in. The next leg starts once the box is within
      ``leg_tol`` of the leg's end, or closer to a later leg's waypoints.
    """

    def __init__(self, rho: float, lookahead: float, spacing: float, replan_dist: float, beta: float,
                 hysteresis: float, head_x: float, half_size: float, goal=(0.0, 0.0, 0.0),
                 final_zone: float = 0.5, contact_dist: float = 0.05, wall: Wall | None = None,
                 leg_tol: float = 0.04):  # fmt: skip
        self.wall, self.leg_tol = wall, leg_tol
        self.rho, self.lookahead, self.spacing = rho, lookahead, spacing
        self.replan_dist, self.beta, self.hysteresis = replan_dist, beta, hysteresis
        self.head_x, self.half_size = head_x, half_size
        self.final_zone, self.contact_dist = final_zone, contact_dist
        self.set_goal(goal)

    def set_goal(self, goal) -> None:
        self.goal = tuple(map(float, goal))
        self.reset()

    def reset(self) -> None:
        self.plan: BoxPlan | None = None
        self.waypoints: np.ndarray | None = None  # (N, 3), all legs
        self.leg_ends: list[int] = []  # index of each leg's last waypoint
        self.leg = 0  # current leg
        self.carrot: tuple[float, float, float] | None = None
        self.replans = 0  # replans after the first plan (for logging)
        self.touched = False  # head has come within contact_dist of the box

    def _head(self, x) -> tuple[float, float]:
        return x[0] + self.head_x * np.cos(x[2]), x[1] + self.head_x * np.sin(x[2])

    def _replan(self, x) -> None:
        cands = plan_candidates(x[3:6], self.goal, self._head(x), self.rho, self.beta, self.half_size, self.wall)
        best = min(cands, key=lambda c: c.score)
        if self.plan is not None:
            # the current choice keeps its kind and goal side m; its start side is the k whose heading is
            # closest to the path heading where the box is now
            k_now = _k_of(float(x[5]), float(self.waypoints[self._closest(x), 2]))
            mine = [c for c in cands if c.kind == self.plan.kind and c.m == self.plan.m]
            same = next((c for c in mine if c.k == k_now), min(mine, key=lambda c: c.score, default=None))
            if same is not None and best.score > (1.0 - self.hysteresis) * same.score:
                best = same
            self.replans += 1
        self.plan = best
        legs = sample_legs(best.path, self.spacing)
        self.waypoints = np.concatenate(legs)
        self.leg_ends = list(np.cumsum([len(w) for w in legs]) - 1)
        self.leg = 0

    def _head_box_dist(self, x) -> float:
        """Distance from the head to the box outline (0 inside) [m]."""
        hx, hy = self._head(x)
        c, s = np.cos(x[5]), np.sin(x[5])
        dx, dy = hx - x[3], hy - x[4]
        h = np.array([c * dx + s * dy, -s * dx + c * dy])  # head in the box frame
        return float(np.linalg.norm(np.maximum(np.abs(h) - self.half_size, 0.0)))

    def _closest(self, x) -> int:
        """Closest waypoint on the current or a later leg (legs are never gone back to)."""
        lo = 0 if self.leg == 0 else self.leg_ends[self.leg - 1] + 1
        return lo + int(np.argmin(np.hypot(self.waypoints[lo:, 0] - x[3], self.waypoints[lo:, 1] - x[4])))

    def _update_leg(self, x) -> int:
        """Move on to the leg of the closest waypoint, and past legs whose end the box has reached; returns it."""
        i = self._closest(x)
        self.leg = next(k for k, end in enumerate(self.leg_ends) if i <= end)
        while self.leg < len(self.leg_ends) - 1 and np.hypot(*(self.waypoints[self.leg_ends[self.leg], :2] - x[3:5])) <= self.leg_tol:
            self.leg += 1
            i = self._closest(x)
        return i

    def target(self, x) -> tuple[float, float, float]:
        """Carrot pose (x, y, yaw) for planar state x (6,)."""
        if self.plan is None:
            self._replan(x)
        final = np.hypot(x[3] - self.goal[0], x[4] - self.goal[1]) <= self.final_zone  # no replans here
        self.touched = self.touched or self._head_box_dist(x) <= self.contact_dist
        i = self._update_leg(x)
        if self.touched and not final and np.hypot(*(self.waypoints[i, :2] - x[3:5])) > self.replan_dist:
            self._replan(x)
            i = self._update_leg(x)
        j = i + int(round(self.lookahead / self.spacing))
        if j >= len(self.waypoints) - 1:
            self.carrot = self.goal
        else:  # stay on the current leg: no corner cutting
            self.carrot = tuple(map(float, self.waypoints[min(j, self.leg_ends[self.leg])]))
        return self.carrot
