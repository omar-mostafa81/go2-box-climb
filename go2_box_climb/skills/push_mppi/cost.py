"""MPPI cost for the push: running cost (per step, with a per-term breakdown) and terminal cost.

All terms are in SI units (m, rad, m/s, rad/s) and are >= 0. Each weight lives in
``CostWeights`` so the cost can be tuned without touching code. Shapes: K rollouts.
The goal box pose (x, y, yaw) is ``PlanarParams.goal``; every error is measured from it.
The box is square, so box yaw errors are taken mod 90 deg (wrap90).

Goal frame and blend (no on/off switches):
    e = R(-goal yaw) (box xy - goal xy) = (e1, e2)       box offset in the goal's own axes
    e_long = max(|e1|, |e2|), e_lat = min(|e1|, |e2|)
    s = exp(-e_long / blend_length)                       0 far from the goal, 1 at the goal
Far away (s ~ 0) the box should point along the push direction (aim); close (s ~ 1) it
should have the goal yaw (yaw) and sit on one of the goal's two axes (line, e_lat = 0),
so the last part of the push is a straight push along that axis (the "lane").

Push direction d (never undefined):
    u = unit(goal - box)                    toward the goal (u = a when the box is at the goal)
    a = goal axis with the larger |e_k|, pointing toward the goal (the lane)
    d = normalize((1 - s) u + s a)
Push point ("shopping cart" rule): stand on the side of the box opposite to d and push
along d. It is where the line from the box center along -d leaves the box outline;
approach and heading pull the robot to it, always (also at the goal).
"""

from dataclasses import dataclass

import numpy as np

from .model import PlanarParams, body_overlap, head_point, wrap_angle, wrap_yaw90


@dataclass
class CostWeights:
    box_pos: float = 50.0  # |box xy - goal xy|^2                         [1/m^2]
    box_lin: float = 20.0  # |box xy - goal xy|: stays strong when only a few cm off [1/m]
    yaw: float = 40.0  # s * wrap90(box yaw - goal yaw)^2                 [1/rad^2]
    aim: float = 20.0  # (1 - s) * wrap90(box yaw - angle(d))^2           [1/rad^2]
    line: float = 50.0  # s * e_lat^2: get onto one of the goal's axes before arriving [1/m^2]
    blend_length: float = 0.5  # L in s = exp(-e_long / L)              [m]
    approach: float = 5.0  # distance from the head to the push point    [1/m]
    heading: float = 5.0  # wrap(robot yaw - angle(d))^2                [1/rad^2]
    box_speed: float = 5.0  # box speed^2, only near the goal           [s^2/m^2]
    box_speed_near: float = 0.03  # "near the goal": box center within this of the goal [m]
    effort_vx: float = 0.5  # vx^2 (same price as sideways)                [s^2/m^2]
    effort_vy: float = 0.5  # vy^2                                       [s^2/m^2]
    effort_wz: float = 0.3  # wz^2                                       [s^2/rad^2]
    smooth: float = 2.0  # ||u_t - u_{t-1}||^2                           [mixed]
    corner: float = 250.0  # head within corner_margin of a corner of the side it touches, ^2  [1/m^2]
    corner_margin: float = 0.05  # [m]
    platform: float = 1000.0  # head at or past the platform face (indicator) [-]
    body: float = 1000.0  # (overlap depth of the robot body rectangle with the box)^2 [1/m^2]
    terminal_scale: float = 50.0  # terminal cost = this x (box_pos + aim + yaw + line) at the last state


def goal_dist(x: np.ndarray, p: PlanarParams) -> np.ndarray:
    """Distance from the box center to the goal center (K,) [m]."""
    return np.linalg.norm(x[:, 3:5] - np.asarray(p.goal[:2]), axis=1)


def box_pos_cost(x: np.ndarray, p: PlanarParams, w: CostWeights) -> np.ndarray:
    """Box position cost (K,): w |e|^2 + w_lin |e|, e = box xy - goal xy (Euclidean)."""
    dist = goal_dist(x, p)
    return w.box_pos * dist**2 + w.box_lin * dist


def goal_frame(x: np.ndarray, p: PlanarParams, w: CostWeights) -> dict[str, np.ndarray]:
    """Box offset in the goal frame and the blend, for K states (K, 6).

    e (K, 2): R(-goal yaw) (box xy - goal xy); e_long, e_lat (K,) [m]; s (K,) in (0, 1];
    lane (K, 2): world unit vector along the goal axis with the larger |e_k|, pointing toward
    the goal (ties -> goal x axis; box exactly on the goal -> +goal x axis).
    """
    gx, gy, gyaw = p.goal
    c, sn = np.cos(gyaw), np.sin(gyaw)
    dx, dy = x[:, 3] - gx, x[:, 4] - gy
    e = np.stack([c * dx + sn * dy, -sn * dx + c * dy], axis=1)
    ae = np.abs(e)
    e_long, e_lat = ae.max(axis=1), ae.min(axis=1)
    k = (ae[:, 1] > ae[:, 0]).astype(int)  # axis with the larger |e_k| (ties -> 0)
    sign = -np.sign(e[np.arange(len(e)), k])  # toward the goal
    sign = np.where(sign == 0, 1.0, sign)
    axes = np.array([[c, sn], [-sn, c]])  # goal x and y axes in the world
    lane = sign[:, None] * axes[k]
    return {"e": e, "e_long": e_long, "e_lat": e_lat, "s": np.exp(-e_long / w.blend_length), "lane": lane}


def push_direction(x: np.ndarray, p: PlanarParams, w: CostWeights, gf: dict | None = None) -> np.ndarray:
    """d (K, 2) = normalize((1 - s) u + s a): u toward the goal, a the lane (see the module docstring)."""
    gf = gf or goal_frame(x, p, w)
    err = np.asarray(p.goal[:2]) - x[:, 3:5]
    dist = np.linalg.norm(err, axis=1)
    u = np.where((dist < 1e-3)[:, None], gf["lane"], err / np.maximum(dist, 1e-9)[:, None])
    s = gf["s"][:, None]
    d = (1 - s) * u + s * gf["lane"]
    n = np.linalg.norm(d, axis=1)
    return np.where((n < 1e-9)[:, None], gf["lane"], d / np.maximum(n, 1e-9)[:, None])


def push_point(x: np.ndarray, p: PlanarParams, w: CostWeights, d: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(push point (K, 2), d (K, 2)) for K states (K, 6).

    push point = box center - r d, with r the center-to-outline distance along d
    (0.30 m through a side center, up to 0.42 m through a corner of the 0.6 m box).
    """
    d = push_direction(x, p, w) if d is None else d
    c, s = np.cos(x[:, 5]), np.sin(x[:, 5])
    dbx, dby = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]  # d in the box frame
    r = (p.box_length / 2) / np.maximum(np.abs(dbx), np.abs(dby))  # square box
    return x[:, 3:5] - r[:, None] * d, d


def goal_costs(x: np.ndarray, p: PlanarParams, w: CostWeights, gf: dict | None = None,
               d: np.ndarray | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """The goal terms (K,) each: box_pos, aim, yaw, line."""
    gf = gf or goal_frame(x, p, w)
    d = push_direction(x, p, w, gf) if d is None else d
    s = gf["s"]
    return {
        "box_pos": box_pos_cost(x, p, w),
        "aim": w.aim * (1 - s) * wrap_yaw90(x[:, 5] - np.arctan2(d[:, 1], d[:, 0])) ** 2,
        "yaw": w.yaw * s * wrap_yaw90(x[:, 5] - p.goal[2]) ** 2,
        "line": w.line * s * gf["e_lat"] ** 2,
    }


def running_cost(
    x: np.ndarray, x_prev: np.ndarray, u: np.ndarray, u_prev: np.ndarray, info: dict, p: PlanarParams, w: CostWeights
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Cost of one step for K rollouts. info: from ``model.step`` (gap and lateral of the nearest side)."""
    gf = goal_frame(x, p, w)
    d = push_direction(x, p, w, gf)
    pp, _ = push_point(x, p, w, d)
    box_speed = np.linalg.norm(x[:, 3:5] - x_prev[:, 3:5], axis=1) / p.dt
    near_goal = goal_dist(x, p) < w.box_speed_near  # full xy distance
    corner_depth = np.maximum(np.abs(info["lateral"]) - (p.box_width / 2 - w.corner_margin), 0.0)
    close = info["gap"] < 0.05

    terms = {
        **goal_costs(x, p, w, gf, d),
        "approach": w.approach * np.linalg.norm(head_point(x, p.head_x) - pp, axis=1),
        "heading": w.heading * wrap_angle(x[:, 2] - np.arctan2(d[:, 1], d[:, 0])) ** 2,
        "box_speed": w.box_speed * box_speed**2 * near_goal,
        "effort": w.effort_vx * u[:, 0] ** 2 + w.effort_vy * u[:, 1] ** 2 + w.effort_wz * u[:, 2] ** 2,
        "smooth": w.smooth * np.sum((u - u_prev) ** 2, axis=1),
        "corner": w.corner * corner_depth**2 * close,
        "platform": w.platform * (head_point(x, p.head_x)[:, 0] >= p.wall_x) * p.platform,  # 0 with platform off
        "body": w.body * body_overlap(x, p) ** 2,  # robot body (not the head) inside the box
    }
    return sum(terms.values()), terms


def terminal_cost(x: np.ndarray, p: PlanarParams, w: CostWeights) -> np.ndarray:
    """Cost of the final state (K,): terminal_scale x (box_pos + aim + yaw + line)."""
    return w.terminal_scale * sum(goal_costs(x, p, w).values())
