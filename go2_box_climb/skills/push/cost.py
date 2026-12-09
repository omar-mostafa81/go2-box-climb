"""MPPI costs of the two push phases (torch). Every term is named, >= 0, in meters or radians x a weight.

Walk phase (go to the push pose; the box must not be touched):
    walk      w_nav * walking distance (around the box and platform) from the base to the push pose
    face      w_face * (1 - cos(heading error)) * exp(-walking distance / face_near)
    clear     w_clear * sum over robot points (body + head) of max(0, clearance - distance to the box)^2
    platform  w_clear * sum over robot points of max(0, platform_margin - distance to the platform)^2
    edge      (with an area) w_clear * (sum over robot points of max(0, area_margin - distance inside the area)^2
              + sum over box corners of max(0, -distance inside the area)^2)   stay on the free floor
    effort    w_effort * |u|^2;   smooth  w_smooth * |u_t - u_{t-1}|^2

Push phase (push the box along the current leg; leg end E, direction d, box yaw target):
    remain    w_remain * max(0, r)       r = (E - box) . d   (meters left)
    over      w_over * max(0, -r)        past the end (a push cannot pull the box back)
    lane      w_lane * |box offset across d|
    yaw       w_yaw * |wrap90(box yaw - target yaw)|
    slow      w_slow * max(0, box speed - v_ref)^2,  v_ref = clip(r / slow_time, slow_min, slow_max)
              (the box slows down as it nears the end, so it does not overshoot)
    touch     w_touch * max(0, |head offset along the face| - touch_band)   keep the head on the face
    body      w_clear * sum over body points (not the head) of max(0, body_margin - distance to the box)^2
    platform, edge, effort, smooth   as above
Turn legs (ctx "turn" = 1) only turn the box: remain, over, lane and slow are off, the yaw
error is to the leg's exact yaw (not mod 90, so the turn direction is the planned one) with
weight w_turn, the head may use more of the face (touch_band_turn), and
    wall      w_over * max(0, box front - (wall_x - box_wall_margin))   keeps the turning box off the platform
The last state of a rollout counts w_terminal times more (its stage terms).
"""

import torch

from .config import PushParams
from .model import area_gap, box_corners, box_sdf, face_contact, platform_sdf, robot_points, wrap, wrap90


def map_lookup(values: torch.Tensor, origin: torch.Tensor, cell: float, p: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of per-environment maps values (E, n, n) [row = y] with origins (E, 2) at points p (E, ..., 2)."""
    E, n = values.shape[0], values.shape[1]
    shape = p.shape[:-1]
    q = p.reshape(E, -1, 2)
    g = (q - origin[:, None, :]) / cell
    gc = g.clamp(0, n - 1 - 1e-4)
    i0 = gc.floor().long()
    f = gc - i0
    flat = values.reshape(E, -1)

    def v(di, dj):
        return flat.gather(1, (i0[..., 1] + di) * n + (i0[..., 0] + dj))

    val = (v(0, 0) * (1 - f[..., 0]) * (1 - f[..., 1]) + v(0, 1) * f[..., 0] * (1 - f[..., 1])
           + v(1, 0) * (1 - f[..., 0]) * f[..., 1] + v(1, 1) * f[..., 0] * f[..., 1])
    val = val + (g - gc).norm(dim=-1) * cell
    return val.reshape(shape)


def walk_terms(x_prev, x, u, u_prev, ctx: dict, prm: PushParams) -> dict[str, torch.Tensor]:
    """Walk-phase terms (E, K) for states x (E, K, 6). ctx: map (E, n, n), map_origin (E, 2), cell, pose (E, 3)."""
    dist = map_lookup(ctx["map"], ctx["map_origin"], ctx["cell"], x[..., :2])
    head_err = wrap(x[..., 2] - ctx["pose"][:, None, 2])
    pts = robot_points(x, prm, head=True)
    box = x[..., None, 3:6].expand(*pts.shape[:-1], 3)
    gap = box_sdf(pts, box, prm.box_half)
    return {
        "walk": prm.w_nav * dist,
        "face": prm.w_face * (1 - torch.cos(head_err)) * torch.exp(-dist / prm.face_near),
        "clear": prm.w_clear * ((prm.clearance - gap).clamp(min=0) ** 2).sum(-1),
        **_common(x, u, u_prev, pts, prm),
    }


def push_terms(x_prev, x, u, u_prev, ctx: dict, prm: PushParams) -> dict[str, torch.Tensor]:
    """Push-phase terms (E, K). ctx: leg_end (E, 2), leg_dir (E, 2) unit, leg_yaw (E,), turn (E,) 0/1."""
    turn = ctx["turn"][:, None]
    move = 1.0 - turn
    rel = ctx["leg_end"][:, None, :] - x[..., 3:5]
    d = ctx["leg_dir"][:, None, :]
    r = (rel * d).sum(-1)
    lane = (rel[..., 0] * d[..., 1] - rel[..., 1] * d[..., 0]).abs()
    err = x[..., 5] - ctx["leg_yaw"][:, None]
    yaw = torch.where(turn > 0, wrap(err), wrap90(err)).abs()  # turn legs: the exact yaw (it sets the turn direction)
    front = x[..., 3] + prm.box_half * (torch.cos(x[..., 5]).abs() + torch.sin(x[..., 5]).abs())
    speed = (x[..., 3:5] - x_prev[..., 3:5]).norm(dim=-1) / prm.dt
    v_ref = (r / prm.slow_time).clamp(prm.slow_min, prm.slow_max)
    fc = face_contact(x, prm)
    body = robot_points(x, prm, head=False)
    box = x[..., None, 3:6].expand(*body.shape[:-1], 3)
    gap = box_sdf(body, box, prm.box_half)
    pts = robot_points(x, prm, head=True)
    return {
        "remain": move * prm.w_remain * r.clamp(min=0),
        "over": move * prm.w_over * (-r).clamp(min=0),
        "lane": move * prm.w_lane * lane,
        "yaw": (move * prm.w_yaw + turn * prm.w_turn) * yaw,
        "slow": move * prm.w_slow * (speed - v_ref).clamp(min=0) ** 2,
        "wall": turn * prm.w_over * (front - (prm.wall_x - prm.box_wall_margin)).clamp(min=0) * float(prm.platform),
        "touch": prm.w_touch * (fc["offset"].abs() - (move * prm.touch_band + turn * prm.touch_band_turn)).clamp(min=0),
        "body": prm.w_clear * ((prm.body_margin - gap).clamp(min=0) ** 2).sum(-1),
        **_common(x, u, u_prev, pts, prm),
    }


def _common(x, u, u_prev, pts, prm: PushParams) -> dict[str, torch.Tensor]:
    out = {
        "effort": prm.w_effort * (u**2).sum(-1),
        "smooth": prm.w_smooth * ((u - u_prev) ** 2).sum(-1),
    }
    if prm.platform:
        out["platform"] = prm.w_clear * ((prm.platform_margin - platform_sdf(pts, prm)).clamp(min=0) ** 2).sum(-1)
    if prm.area is not None:
        robot = ((prm.area_margin - area_gap(pts, prm)).clamp(min=0) ** 2).sum(-1)
        box = ((-area_gap(box_corners(x, prm), prm)).clamp(min=0) ** 2).sum(-1)
        out["edge"] = prm.w_clear * (robot + box)
    return out


STAGE = {"walk": ("walk", "face", "clear", "platform", "edge"),
         "push": ("remain", "over", "lane", "yaw", "wall", "touch", "body", "platform", "edge")}  # fmt: skip


def phase_cost(phase: str, x_prev, x, u, u_prev, ctx, prm: PushParams, terminal: bool = False) -> torch.Tensor:
    """Sum of the phase's terms (E, K) for the step x_prev -> x with command u; at the last state, the
    stage terms count w_terminal times more."""
    terms = (walk_terms if phase == "walk" else push_terms)(x_prev, x, u, u_prev, ctx, prm)
    total = sum(terms.values())
    if terminal:
        total = total + (prm.w_terminal - 1) * sum(terms[k] for k in STAGE[phase] if k in terms)
    return total
