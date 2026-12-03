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
        blocked |= (X >= wall_x - inflate) & (np.abs(Y) <= wall_half_y + inflate)
    return blocked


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


def build_field(box, push_point, d, head, *, half_len, half_wid, inflate, standoff, lane_half, size, cell,
                platform, wall_x, switch, wall_half_y=np.inf, blocked=20.0) -> DistanceField:  # fmt: skip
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
    src = np.clip(np.round((p_pre - origin) / cell).astype(int), 0, n - 1)  # (ix, iy)
    if not free[src[1], src[0]]:  # p_pre outside the free area (e.g. against the wall): start from the nearest free cell
        fy, fx = np.nonzero(free)
        k = np.argmin((fx - src[0]) ** 2 + (fy - src[1]) ** 2)
        src = np.array([fx[k], fy[k]])
    dist = walking_distance(free, (int(src[1]), int(src[0])), cell)
    reach = free & np.isfinite(dist)
    if not reach.any():
        values = np.full(dist.shape, blocked)
    else:
        # soft band: walk on from the reachable cells into the band (not through the box / wall)
        band = walking_distance(~solid, None, cell, init=np.where(reach, dist, np.inf))
        values = np.where(reach, dist, band)
        # inside the box / wall (or cut off): nearest finite cell's value + the distance to it
        fin = np.isfinite(values)
        gap, (iy_, ix_) = distance_transform_edt(~fin, sampling=cell, return_indices=True)
        values = np.where(fin, values, values[iy_, ix_] + gap)
    return DistanceField(origin, cell, values, free, p_pre, pp, d, standoff, switch, blocked)


class FieldBuilder:
    """Builds the field for the planner (at every call) and records the build times."""

    def __init__(self, *, half_len, half_wid, inflate, standoff, lane_half, size, cell, switch):
        self.kw = dict(half_len=half_len, half_wid=half_wid, inflate=inflate, standoff=standoff,
                       lane_half=lane_half, size=size, cell=cell, switch=switch)  # fmt: skip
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
