"""Walking-distance map for the approach cost.

The straight-line approach cost pulls the head straight at the push point. When the push
point is on the far side of the box, that line goes through the box: MPPI (3 s horizon) then
walks into the box and stays there (a local minimum). The field instead gives, for every
point on the floor, the length of the shortest walk around the obstacles to the push point.

How it is built (at every replan, from the current state):
  1. A square grid (size ``size``, cell ``cell``) centered between the head and the box.
  2. Blocked cells: the box and, with the platform modeled, the platform wall (x >= wall_x),
     both grown by ``inflate`` = robot body half-width + margin, so that the HEAD point walking
     along a blocked edge keeps the body clear of the obstacle.
  3. The target is the pre-push point p_pre = p* - s d (p*: push point on the box outline,
     d: push direction, s: standoff). Because the inflation is larger than s, p_pre lies inside
     the grown box. A "push lane" is therefore left free: a strip of half-width ``lane_half``
     straight out from p* along -d, past the inflation. The robot reaches p_pre through it.
  4. Dijkstra from p_pre over the free cells, 8-connected, diagonal steps only when both side
     cells are free (no corner cutting). scipy.sparse.csgraph.dijkstra does the work.
  5. Lookup at any (x, y) (any array shape) by bilinear interpolation of the cell values.
     Soft band: a cell in the inflated band around an obstacle holds the smallest
     (value of a reachable free cell + walking distance through the band to that cell): a
     second Dijkstra pass that may walk in the band but not through the box or the wall
     themselves. A head touching the box so gets a finite value that changes smoothly as it
     slides along the box and around its corners, and the band gives no shortcut through the
     box. Cells inside the box / wall: the nearest finite cell's value + the distance to it.
     Only if no cell is reachable at all does the whole grid hold ``blocked`` (a large distance). Outside the grid: the value at the
     nearest grid point + the distance to it.

The cost (cost.py) uses approach = w_app (field(head) + s), or the straight distance
|head - p*| when the head is within ``switch`` of the push point (i.e. pushing; the box has
moved in the rollout but the field was built for the box at the start of the plan).

Route direction (heading_mode="route", cost.py): with the values, each build also stores
route_dir, the unit direction to walk from every cell: downhill on the field. Per axis it
takes the "upwind" difference, toward the lower of the two neighbours (as in eikonal / fast-
marching solvers), not the central difference: on a ridge (e.g. the robot straight in front
of the box, where going around either side is equally long) central differences cancel the
sideways part and point into the box; upwind picks one side (+x / +y on an exact tie).
Cells inside the box / wall themselves, and cells where |grad| < ``route_min_grad`` (flat: no
clear way down), use the straight direction to p_pre instead. The cells of the soft band keep
the gradient, so the direction there leads around the box (the straight line to p_pre would
cut through it). ``route(xy)`` looks it up (bilinear, normalized; where the 4 cells disagree
so much that the average is shorter than ``route_cancel``, the nearest cell's direction); ``trace(start)``
follows it from a point to p_pre (debug view, plots).
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


@dataclass
class DistanceField:
    """Walking distance to p_pre on a grid. values[iy, ix] at origin + (ix, iy) * cell."""

    origin: np.ndarray  # (2,) world xy of cell (0, 0) [m]
    cell: float  # [m]
    values: np.ndarray  # (ny, nx) walking distance [m]; ``blocked`` where blocked / unreachable
    free: np.ndarray  # (ny, nx) bool, the cell is not blocked
    p_pre: np.ndarray  # (2,) the target [m]
    push_point: np.ndarray  # (2,) p* [m]
    d: np.ndarray  # (2,) push direction (unit)
    standoff: float  # s [m]
    switch: float  # head within this of the push point -> straight distance [m]
    blocked: float  # value used only when no cell is reachable [m]
    route_dir: np.ndarray  # (ny, nx, 2) unit walking direction (see the module docstring)
    route_cancel: float  # route(): bilinear average shorter than this -> nearest cell's direction [-]

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        """Field value at points xy (..., 2) [m], bilinear; outside the grid: nearest edge value + distance."""
        xy = np.asarray(xy, dtype=float)
        ny, nx = self.values.shape
        f = (xy - self.origin) / self.cell  # fractional cell index (x, y)
        fc = np.stack([np.clip(f[..., 0], 0, nx - 1), np.clip(f[..., 1], 0, ny - 1)], axis=-1)
        outside = np.linalg.norm(f - fc, axis=-1) * self.cell
        i0 = np.minimum(np.floor(fc).astype(int), [nx - 2, ny - 2])
        t = fc - i0
        ix, iy, tx, ty = i0[..., 0], i0[..., 1], t[..., 0], t[..., 1]
        V = self.values
        v = ((1 - tx) * (1 - ty) * V[iy, ix] + tx * (1 - ty) * V[iy, ix + 1]
             + (1 - tx) * ty * V[iy + 1, ix] + tx * ty * V[iy + 1, ix + 1])  # fmt: skip
        return v + outside

    def route(self, xy: np.ndarray) -> np.ndarray:
        """Walking direction at points xy (..., 2): route_dir, bilinear, normalized (unit vectors).

        Where the interpolated vector is ~0 (opposite cell directions cancel), the straight
        direction to p_pre; at p_pre itself, d."""
        xy = np.asarray(xy, dtype=float)
        ny, nx = self.values.shape
        f = (xy - self.origin) / self.cell
        fc = np.stack([np.clip(f[..., 0], 0, nx - 1), np.clip(f[..., 1], 0, ny - 1)], axis=-1)
        i0 = np.minimum(np.floor(fc).astype(int), [nx - 2, ny - 2])
        t = fc - i0
        ix, iy, tx, ty = i0[..., 0], i0[..., 1], t[..., 0, None], t[..., 1, None]
        R = self.route_dir
        v = ((1 - tx) * (1 - ty) * R[iy, ix] + tx * (1 - ty) * R[iy, ix + 1]
             + (1 - tx) * ty * R[iy + 1, ix] + tx * ty * R[iy + 1, ix + 1])  # fmt: skip
        near = R[iy + (t[..., 1] >= 0.5), ix + (t[..., 0] >= 0.5)]  # nearest cell's direction
        v = np.where(np.linalg.norm(v, axis=-1, keepdims=True) < self.route_cancel, near, v)
        to_pre = self.p_pre - xy
        to_pre = np.where(np.linalg.norm(to_pre, axis=-1, keepdims=True) < 1e-9, self.d, to_pre)
        v = np.where(np.linalg.norm(v, axis=-1, keepdims=True) < 1e-9, to_pre, v)  # zero cell (at p_pre)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def trace(self, start, step: float | None = None, max_len: float | None = None) -> np.ndarray:
        """Points (N, 2) of the walk from start along route() until within one step of p_pre
        (step: default one cell; max_len: default 3 x the field value at the start + the grid size)."""
        step = self.cell if step is None else step
        p = np.asarray(start, dtype=float)
        if max_len is None:
            max_len = 3 * float(self.lookup(p)) + self.cell * self.values.shape[0]
        pts = [p]
        for _ in range(int(max_len / step)):
            if np.linalg.norm(p - self.p_pre) <= step:
                pts.append(self.p_pre.copy())
                break
            p = p + step * self.route(p)
            pts.append(p)
        return np.array(pts)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """(X, Y) world coordinates of the grid points, each (ny, nx)."""
        ny, nx = self.values.shape
        return np.meshgrid(self.origin[0] + self.cell * np.arange(nx), self.origin[1] + self.cell * np.arange(ny))


def blocked_mask(X, Y, box, half_len, half_wid, inflate, platform, wall_x, wall_half_y=np.inf) -> np.ndarray:
    """Grid points closer than ``inflate`` to the box rectangle, or (platform) to the wall x >= wall_x."""
    c, s = np.cos(box[2]), np.sin(box[2])
    dx, dy = X - box[0], Y - box[1]
    bx, by = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)  # box frame
    out = np.hypot(np.maximum(bx - half_len, 0), np.maximum(by - half_wid, 0))
    blocked = out < inflate
    if platform:
        blocked |= wall_mask(X, Y, inflate, wall_x, wall_half_y)
    return blocked


def wall_mask(X, Y, inflate, wall_x, wall_half_y=np.inf) -> np.ndarray:
    """Grid points closer than ``inflate`` to the platform wall (x >= wall_x, |y| <= wall_half_y)."""
    return (X >= wall_x - inflate) & (np.abs(Y) <= wall_half_y + inflate)


def walking_distance(free: np.ndarray, src, cell: float, init: np.ndarray | None = None) -> np.ndarray:
    """Dijkstra over free cells; 8-connected, no corner cutting. inf where unreachable.

    src: one cell (iy, ix) at distance 0, or, with init (ny, nx), the sources are all cells with a
    finite init value, each starting at that value (multi-source)."""
    ny, nx = free.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, w = [], [], []

    def add(a_sl, b_sl, length, extra=None):
        ok = free[a_sl] & free[b_sl]
        if extra is not None:
            ok &= extra
        rows.append(idx[a_sl][ok]), cols.append(idx[b_sl][ok]), w.append(np.full(ok.sum(), length))

    add((slice(None), slice(None, -1)), (slice(None), slice(1, None)), cell)  # right
    add((slice(None, -1), slice(None)), (slice(1, None), slice(None)), cell)  # up
    diag = cell * np.sqrt(2)
    # up-right: (y, x) -> (y+1, x+1); side cells (y, x+1) and (y+1, x) must be free
    add((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None)), diag,
        free[:-1, 1:] & free[1:, :-1])  # fmt: skip
    # up-left: (y, x+1) -> (y+1, x); side cells (y, x) and (y+1, x+1)
    add((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)), diag,
        free[:-1, :-1] & free[1:, 1:])  # fmt: skip
    r, c_, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    n = ny * nx
    if init is None:
        G = coo_matrix((ww, (r, c_)), shape=(n, n)).tocsr()
        return dijkstra(G, directed=False, indices=src[0] * nx + src[1]).reshape(ny, nx)
    # multi-source: a virtual node n linked to every source cell with its start value (+ tiny, kept > 0)
    s_idx = np.flatnonzero(np.isfinite(init.ravel()))
    r = np.concatenate([r, c_, np.full(len(s_idx), n)])
    c2 = np.concatenate([c_, r[: len(c_)], s_idx])
    ww = np.concatenate([ww, ww, init.ravel()[s_idx] + 1e-9])
    G = coo_matrix((ww, (r, c2)), shape=(n + 1, n + 1)).tocsr()
    return dijkstra(G, directed=True, indices=n)[:n].reshape(ny, nx)


def route_directions(values, solid, X, Y, p_pre, cell, min_grad) -> np.ndarray:
    """(ny, nx, 2) unit walking direction per cell: downhill with upwind differences (per axis,
    toward the lower neighbour), or the straight direction to p_pre inside the box / wall and
    where |grad| < min_grad."""
    V = np.pad(values, 1, mode="edge")  # edge: no step off the grid
    c = V[1:-1, 1:-1]

    def down_axis(lo, hi):  # descent speed along +axis from the neighbours below (lo) and above (hi)
        to_hi, to_lo = np.maximum(c - hi, 0.0), np.maximum(c - lo, 0.0)
        return np.where(to_hi >= to_lo, to_hi, -to_lo) / cell  # tie -> + side

    down = np.stack([down_axis(V[1:-1, :-2], V[1:-1, 2:]), down_axis(V[:-2, 1:-1], V[2:, 1:-1])], axis=-1)
    n = np.linalg.norm(down, axis=-1, keepdims=True)
    to_pre = np.stack([p_pre[0] - X, p_pre[1] - Y], axis=-1)
    m = np.linalg.norm(to_pre, axis=-1, keepdims=True)
    to_pre = np.divide(to_pre, m, out=np.zeros_like(to_pre), where=m > 1e-9)
    ok = (n[..., 0] >= min_grad) & ~solid
    return np.where(ok[..., None], down / np.maximum(n, 1e-12), to_pre)


def build_field(box, push_point, d, head, *, half_len, half_wid, inflate, standoff, lane_half, size, cell,
                platform, wall_x, switch, route_min_grad, route_cancel, wall_half_y=np.inf,
                blocked=20.0) -> DistanceField:  # fmt: skip
    """The walking-distance field to p_pre = push_point - standoff d (see the module docstring)."""
    box, pp, d, head = (np.asarray(a, dtype=float) for a in (box, push_point, d, head))
    n = int(round(size / cell)) + 1
    origin = (head + box[:2]) / 2 - size / 2
    X, Y = np.meshgrid(origin[0] + cell * np.arange(n), origin[1] + cell * np.arange(n))
    blk = blocked_mask(X, Y, box, half_len, half_wid, inflate, platform, wall_x, wall_half_y)
    solid = blocked_mask(X, Y, box, half_len, half_wid, 1e-9, platform, wall_x, wall_half_y)  # the box / wall itself
    # push lane: free strip from p* out along -d, past the inflation
    along = -(X - pp[0]) * d[0] - (Y - pp[1]) * d[1]
    lat = -(X - pp[0]) * d[1] + (Y - pp[1]) * d[0]
    lane = (along >= 0) & (along <= inflate + 2 * cell) & (np.abs(lat) <= lane_half)
    if platform:
        lane &= X < wall_x
    free = ~blk | lane
    p_pre = pp - standoff * d
    values = solve_field(free, solid, p_pre, origin, cell, blocked)
    route = route_directions(values, solid, X, Y, p_pre, cell, route_min_grad)
    return DistanceField(origin, cell, values, free, p_pre, pp, d, standoff, switch, blocked, route, route_cancel)


def solve_field(free, solid, target, origin, cell, blocked) -> np.ndarray:
    """Distance values (ny, nx) to ``target`` (2,): Dijkstra over the free cells, then the soft band
    and the cells inside the obstacles (steps 4-5 of the module docstring)."""
    ny, nx = free.shape
    src = np.clip(np.round((np.asarray(target) - origin) / cell).astype(int), 0, [nx - 1, ny - 1])  # (ix, iy)
    if not free[src[1], src[0]]:  # target outside the free area (e.g. against the wall): start from the nearest free cell
        fy, fx = np.nonzero(free)
        k = np.argmin((fx - src[0]) ** 2 + (fy - src[1]) ** 2)
        src = np.array([fx[k], fy[k]])
    dist = walking_distance(free, (int(src[1]), int(src[0])), cell)
    reach = free & np.isfinite(dist)
    if not reach.any():
        return np.full(dist.shape, blocked)
    # soft band: walk on from the reachable cells into the band (not through the box / wall)
    band = walking_distance(~solid, None, cell, init=np.where(reach, dist, np.inf))
    values = np.where(reach, dist, band)
    # inside the box / wall (or cut off): nearest finite cell's value + the distance to it
    fin = np.isfinite(values)
    gap, (iy_, ix_) = distance_transform_edt(~fin, sampling=cell, return_indices=True)
    return np.where(fin, values, values[iy_, ix_] + gap)


def build_box_field(goal_xy, lane, box_xy, *, pre_goal_dist, inflate, cell, pad, platform, wall_x, route_min_grad,
                    route_cancel, wall_half_y=np.inf, blocked=20.0) -> DistanceField:  # fmt: skip
    """Box path field (box_path_mode="field"): distance for the BOX CENTER to the pre-goal point
    p_pre = goal - pre_goal_dist * lane, around the platform (when modeled) grown by ``inflate``
    (box half-size + margin), with the same soft band as the robot field, so the goal and p_pre stay
    reachable inside the band. Grid: the rectangle around the box and the goal, plus ``pad`` on
    every side, cell ``cell``. The cost uses D = value + pre_goal_dist (DistanceField.standoff)
    and the downhill direction route() at the box center."""
    goal_xy, lane, box_xy = (np.asarray(a, dtype=float) for a in (goal_xy, lane, box_xy))
    p_pre = goal_xy - pre_goal_dist * lane
    lo = np.minimum.reduce([goal_xy, box_xy, p_pre]) - pad
    hi = np.maximum.reduce([goal_xy, box_xy, p_pre]) + pad
    nx, ny = (np.ceil((hi - lo) / cell).astype(int) + 1)
    X, Y = np.meshgrid(lo[0] + cell * np.arange(nx), lo[1] + cell * np.arange(ny))
    if platform:
        free, solid = ~wall_mask(X, Y, inflate, wall_x, wall_half_y), wall_mask(X, Y, 1e-9, wall_x, wall_half_y)
    else:
        free, solid = np.ones_like(X, bool), np.zeros_like(X, bool)
    values = solve_field(free, solid, p_pre, lo, cell, blocked)
    route = route_directions(values, solid, X, Y, p_pre, cell, route_min_grad)
    return DistanceField(lo, cell, values, free, p_pre, goal_xy, lane, pre_goal_dist, 0.0, blocked, route, route_cancel)


class BoxFieldBuilder:
    """Builds the box path field once per push, and again only when the target or the lane changes."""

    def __init__(self, **kw):
        self.kw = kw  # build_box_field settings (pre_goal_dist, inflate, cell, pad, route_min_grad, route_cancel)
        self.build_times: list[float] = []
        self.reset()

    def reset(self) -> None:
        self.field: DistanceField | None = None
        self._key = None

    def __call__(self, goal_xy, lane, box_xy, platform: bool, wall_x: float, wall_half_y: float = np.inf) -> DistanceField:
        key = (*np.round(np.asarray(goal_xy, float), 9), *np.round(np.asarray(lane, float), 9))
        if self.field is None or key != self._key:
            t0 = time.perf_counter()
            self.field = build_box_field(goal_xy, lane, box_xy, platform=platform, wall_x=wall_x,
                                         wall_half_y=wall_half_y, **self.kw)  # fmt: skip
            self.build_times.append(time.perf_counter() - t0)
            self._key = key
        return self.field


class FieldBuilder:
    """Builds the field for the planner (at every call) and records the build times."""

    def __init__(self, *, half_len, half_wid, inflate, standoff, lane_half, size, cell, switch, route_min_grad,
                 route_cancel):  # fmt: skip
        self.kw = dict(half_len=half_len, half_wid=half_wid, inflate=inflate, standoff=standoff,
                       lane_half=lane_half, size=size, cell=cell, switch=switch, route_min_grad=route_min_grad,
                       route_cancel=route_cancel)  # fmt: skip
        self.build_times: list[float] = []  # [s], cleared by the skill at each new push
        self.reset()

    def reset(self) -> None:
        """Forget the last field."""
        self.field: DistanceField | None = None

    def __call__(self, box, push_point, d, head, platform: bool, wall_x: float, wall_half_y: float = np.inf) -> DistanceField:
        """Field for the box pose (3,), push point, push direction and head xy."""
        t0 = time.perf_counter()
        self.field = build_field(box, push_point, d, head, platform=platform, wall_x=wall_x, wall_half_y=wall_half_y,
                                 **self.kw)  # fmt: skip
        self.build_times.append(time.perf_counter() - t0)
        return self.field


@dataclass
class StraightGuide:
    """Stand-in for the field in approach_mode "straight" (preset mppi_only): no grid, no Dijkstra.
    Holds only the pre-push point p_pre = p* - standoff d; the walking direction is the straight
    line to it. Same attributes as DistanceField where the cost, the logging and the debug view
    read them (p_pre, push_point, d, standoff, switch, route, trace)."""

    p_pre: np.ndarray  # (2,) [m]
    push_point: np.ndarray  # (2,) p* [m]
    d: np.ndarray  # (2,) push direction (unit)
    standoff: float  # s [m]
    switch: float  # [m] (not used by the straight approach; kept for the same interface)

    def route(self, xy: np.ndarray) -> np.ndarray:
        """Unit vectors (..., 2) from xy straight to p_pre (0 at p_pre)."""
        v = self.p_pre - np.asarray(xy, dtype=float)
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.where(n < 1e-9, 0.0, v / np.maximum(n, 1e-12))

    def trace(self, start, step: float = 0.05, max_len: float | None = None) -> np.ndarray:
        """The straight segment start -> p_pre as points (N, 2), one per step (debug view)."""
        start = np.asarray(start, dtype=float)
        n = max(1, int(np.ceil(np.linalg.norm(self.p_pre - start) / step)))
        return start + np.linspace(0.0, 1.0, n + 1)[:, None] * (self.p_pre - start)


class StraightGuideBuilder:
    """Builds the StraightGuide each replan (same call as FieldBuilder; records the build times)."""

    def __init__(self, *, standoff: float, switch: float):
        self.kw = dict(standoff=standoff, switch=switch)
        self.build_times: list[float] = []
        self.reset()

    def reset(self) -> None:
        self.field: StraightGuide | None = None

    def __call__(self, box, push_point, d, head, platform: bool, wall_x: float, wall_half_y: float = np.inf) -> StraightGuide:
        t0 = time.perf_counter()
        pp, d = np.asarray(push_point, dtype=float), np.asarray(d, dtype=float)
        self.field = StraightGuide(pp - self.kw["standoff"] * d, pp, d, self.kw["standoff"], self.kw["switch"])
        self.build_times.append(time.perf_counter() - t0)
        return self.field
