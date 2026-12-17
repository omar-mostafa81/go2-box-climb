"""The plan of a push: straight legs for the box, the robot's push pose, and its walking map (numpy).

Legs. The robot cannot pull, and a box pushed while it is off the line it must end on drifts
into the platform. So the box is first turned square, then slid sideways onto the LANE (the
line through the target along the final push direction), then pushed straight in along it:
    turn (only if the box yaw error is > turn_tol): push one face off-center until the box is
         square to the target (yaw mod 90 deg); if no full turn fits (box ~45 deg close to the
         platform), only half or a quarter of it, then plan again; as a last resort, a turn that brings
         the box inside box_wall_margin of the platform (but not into it). A box turned ~45 deg cannot be pushed along a
         world direction at all, so this comes first. Face: the one whose push moves the box
         closest to a staging point (stage_back behind the target on the lane), keeping the box
         off the platform and the robot room to stand, and preferring turns that end at least
         turn_end_back short of the target along the final push (20 per meter closer).
    side (only if the box is more than lane_tol off the lane): sideways onto the lane
    final: straight along the lane to the target
The final push direction is the target's axis pointing into the platform (with the platform);
on open floor, the target axis the box is most behind. Every leg ends with the box square to
the target (yaw mod 90 deg).
shortcut: turn legs check the box path against the platform only, not against an area's edges; fine
for the top box (it starts square to its target, so it never needs a turn leg), add the check if a
start can be turned more than turn_tol.

Push pose. For a leg with direction d the robot pushes the box face whose inward normal is
closest to d, through its center: head `standoff` behind the face center, facing the face.
If the robot would not fit there (body within platform_margin of the platform), the next
closest face within 60 deg of d is used.

Walking map. Distance from every point to the push pose when walking around obstacles (the box
and the platform, grown by nav_inflate so the route leaves room for the body; with an area, also
everything outside it, shrunk by nav_inflate), on a fixed grid
around the scene (Dijkstra). Points inside an obstacle cost 10x per meter, so the map also
leads out of them.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

import torch

from .config import PushParams
from .model import area_gap, platform_sdf, robot_points


@dataclass(frozen=True)
class Leg:
    end: tuple[float, float]  # where the box center ends [m] (turn legs: no end, the box position is free)
    heading: float  # push direction [rad] (turn legs: the pushed face's inward normal)
    yaw: float  # box yaw at the end (mod 90 deg; turn legs: the exact yaw, so the turn direction is fixed) [rad]
    final: bool  # the last leg (ends at the target)
    turn: bool = False  # a turn leg


def _unit(a: float) -> np.ndarray:
    return np.array([np.cos(a), np.sin(a)])


def final_direction(box, target, prm: PushParams) -> float:
    """The final push direction: one of the target's 4 axes (see the module docstring)."""
    rel = np.asarray(target[:2], float) - np.asarray(box[:2], float)
    axes = [float(target[2]) + k * np.pi / 2 for k in range(4)]
    if prm.platform:
        into = [a for a in axes if np.cos(a) > 0.7]  # the axis pointing into the platform (+x)
        if into:
            return into[0]
    return max(axes, key=lambda a: float(rel @ _unit(a)))


def _wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def turn_arc(box, phi: float, delta: float, prm: PushParams, n: int = 20) -> np.ndarray:
    """Box centers (n, 2) while pushing the face with inward normal phi and turning the box by delta [rad]:
    the face (and so the push direction) turns with the box, so the box moves on an arc."""
    length = abs(delta) / prm.turn_rate + 0.1
    a = phi + delta * np.linspace(0, 1, n)
    return np.asarray(box[:2], float) + np.cumsum(length / n * np.stack([np.cos(a), np.sin(a)], 1), axis=0)


def turn_leg(box, target, a: float, prm: PushParams) -> Leg:
    """The turn leg (see the module docstring); a = final push direction. The box turns to the target yaw
    mod 90: the short way (|delta| <= 45 deg), or the long way if no face works for the short way."""
    short = -_wrap90(box[2] - target[2])
    stage = np.asarray(target[:2], float) - prm.stage_back * _unit(a)
    best = None
    full = (short, short - np.sign(short) * np.pi / 2)
    # a box turned ~45 deg close to the platform may have no full turn that fits: then part of a turn (replanned after)
    options = [(k, d, 0.0) for d in full for k in range(4)] + [(k, d * f, 80.0 * (1 - f)) for d in full for f in (0.5, 0.25) for k in range(4)]
    for k, delta, partial in options:
        graze = 0.0
        phi = float(box[2] + k * np.pi / 2)  # inward normal of face k
        arc = turn_arc(box, phi, delta, prm)
        ok = fits(push_pose_face(box, phi, prm), prm)
        if prm.platform:
            yaw = box[2] + delta * np.linspace(0, 1, len(arc))
            reach = prm.box_half * (np.abs(np.cos(yaw)) + np.abs(np.sin(yaw)))  # box front ahead of its center
            near = np.abs(arc[:, 1]) < prm.wall_half_y + prm.box_half
            front = float(np.max(np.where(near, arc[:, 0] + reach, -np.inf)))  # box front closest to the platform
            over = front - (prm.wall_x - prm.box_wall_margin)  # > 0: inside the margin
            ok &= over <= prm.box_wall_margin  # within the margin only costs (below): no other turn may exist
            graze = 20.0 + 500.0 * over if over > 0 else 0.0
        ahead = float((arc[-1] - np.asarray(target[:2], float)) @ _unit(a))  # end along the final push (- = short)
        crowd = max(0.0, ahead + prm.turn_end_back) if prm.platform else 0.0  # no room left for the side + final legs
        score = (0.0 if ok else 100.0) + (graze if prm.platform else 0.0) + (0.0 if np.sign(delta) == np.sign(short) else 10.0) + partial + float(np.linalg.norm(arc[-1] - stage)) + 20.0 * crowd
        if best is None or score < best[0]:
            best = (score, phi, arc[-1], delta)
    return Leg((float(best[2][0]), float(best[2][1])), best[1], float(box[2] + best[3]), False, turn=True)


def plan_legs(box, target, prm: PushParams) -> list[Leg]:
    """Legs from the box pose (x, y, yaw) to the target pose (x, y, yaw)."""
    a = final_direction(box, target, prm)
    if not prm.planner:  # MPPI only: push straight at the target
        rel = np.asarray(target[:2], float) - np.asarray(box[:2], float)
        heading = float(np.arctan2(rel[1], rel[0])) if np.linalg.norm(rel) > 1e-3 else float(a)
        return [Leg((float(target[0]), float(target[1])), heading, float(target[2]), True)]
    if np.rad2deg(abs(_wrap90(box[2] - target[2]))) > prm.turn_tol:
        return [turn_leg(box, target, a, prm), Leg((float(target[0]), float(target[1])), float(a), float(target[2]), True)]
    un = _unit(a + np.pi / 2)
    rel = np.asarray(box[:2], float) - np.asarray(target[:2], float)
    side = float(rel @ un)  # box offset from the lane (+ = left of the push direction)
    legs = []
    if abs(side) > prm.lane_tol:
        corner = np.asarray(box[:2], float) - side * un
        legs.append(Leg((float(corner[0]), float(corner[1])), float(a - np.sign(side) * np.pi / 2), float(target[2]), False))
    legs.append(Leg((float(target[0]), float(target[1])), float(a), float(target[2]), True))
    return legs


def push_pose(box, heading: float, prm: PushParams) -> tuple[float, float, float]:
    """Robot base pose (x, y, yaw) to push the box (x, y, yaw) in direction `heading` (see the module docstring)."""
    inward = [float(box[2] + k * np.pi / 2) for k in range(4)]  # inward normals of the 4 faces
    inward.sort(key=lambda a: abs(np.angle(np.exp(1j * (a - heading)))))
    poses = [push_pose_face(box, a, prm) for a in inward[:2]]
    if abs(np.angle(np.exp(1j * (inward[1] - heading)))) <= np.deg2rad(60) and not fits(poses[0], prm) and fits(poses[1], prm):
        return poses[1]
    return poses[0]


def push_pose_face(box, inward: float, prm: PushParams) -> tuple[float, float, float]:
    """Robot base pose to push the box face with inward normal `inward` through its center."""
    base = np.asarray(box[:2], float) - (prm.box_half + prm.standoff + prm.head_reach) * _unit(inward)
    return float(base[0]), float(base[1]), float(np.angle(np.exp(1j * inward)))


def fits(pose, prm: PushParams) -> bool:
    """The robot body at pose (x, y, yaw) keeps platform_margin from the platform and area_margin inside the area."""
    x = torch.tensor([[*pose, 0.0, 0.0, 0.0]], dtype=torch.float64)
    pts = robot_points(x, prm)
    ok = not prm.platform or bool(platform_sdf(pts, prm).min() >= prm.platform_margin)
    return ok and (prm.area is None or bool(area_gap(pts, prm).min() >= prm.area_margin))


@dataclass
class WalkMap:
    """Walking distance to a goal point on a grid: values (n, n), origin (x, y) of cell (0, 0), cell size."""

    values: np.ndarray
    origin: tuple[float, float]
    cell: float

    def at(self, p: np.ndarray) -> np.ndarray:
        """Bilinear value at points p (..., 2); outside the grid: the edge value plus the distance to the grid."""
        n = self.values.shape[0]
        g = (np.asarray(p, float) - np.asarray(self.origin)) / self.cell
        gc = np.clip(g, 0, n - 1 - 1e-9)
        i0, f = np.floor(gc).astype(int), gc - np.floor(gc)
        v = self.values
        val = (v[i0[..., 1], i0[..., 0]] * (1 - f[..., 0]) * (1 - f[..., 1]) + v[i0[..., 1], i0[..., 0] + 1] * f[..., 0] * (1 - f[..., 1])
               + v[i0[..., 1] + 1, i0[..., 0]] * (1 - f[..., 0]) * f[..., 1] + v[i0[..., 1] + 1, i0[..., 0] + 1] * f[..., 0] * f[..., 1])
        return val + np.linalg.norm(g - gc, axis=-1) * self.cell


def walk_map(goal_xy, box, prm: PushParams, center_xy, size: float = 6.0, cell: float = 0.05) -> WalkMap:
    """Walking distance to goal_xy around the box (x, y, yaw) and the platform, on a size x size grid at center_xy."""
    n = int(round(size / cell)) + 1
    origin = (float(center_xy[0]) - size / 2, float(center_xy[1]) - size / 2)
    xs = origin[0] + cell * np.arange(n)
    ys = origin[1] + cell * np.arange(n)
    X, Y = np.meshgrid(xs, ys)  # [row = y, col = x]
    if not prm.planner:  # MPPI only: straight-line distance, blind to the box and the platform
        return WalkMap(np.hypot(X - goal_xy[0], Y - goal_xy[1]), origin, cell)
    c, s = np.cos(box[2]), np.sin(box[2])
    lx, ly = c * (X - box[0]) + s * (Y - box[1]), -s * (X - box[0]) + c * (Y - box[1])
    r = prm.nav_inflate
    blocked = (np.abs(lx) < prm.box_half + r) & (np.abs(ly) < prm.box_half + r)
    if prm.platform:
        blocked |= (X > prm.wall_x - r) & (np.abs(Y) < prm.wall_half_y + r)
    if prm.area is not None:  # the base keeps nav_inflate inside the area's edges
        x0, x1, y0, y1 = prm.area
        blocked |= ~((X > x0 + r) & (X < x1 - r) & (Y > y0 + r) & (Y < y1 - r))
    cost = np.where(blocked, 10.0, 1.0).ravel()
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):  # each neighbor pair once (8-connected grid)
        a = idx[0:n - di, max(0, -dj):n - max(0, dj)].ravel()
        b = idx[di:n, max(0, dj):n - max(0, -dj)].ravel()
        length = cell * np.hypot(di, dj)
        wt = length * 0.5 * (cost[a] + cost[b])
        rows += [a, b]
        cols += [b, a]
        w += [wt, wt]
    graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tocsr()
    gi = np.clip(np.round((np.asarray(goal_xy) - origin) / cell).astype(int), 0, n - 1)
    dist = dijkstra(graph, indices=int(idx[gi[1], gi[0]]))
    return WalkMap(dist.reshape(n, n), origin, cell)
