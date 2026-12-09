"""Planar robot + box model for MPPI (torch, batched over any leading dimensions).

State x = [rx, ry, ryaw, bx, by, byaw]: robot base pose and box center pose (env frame).
Command u = [vx, vy, wz]: the walking policy's body-frame command.

One step of length dt (all numbers measured with scripts/push/sysid.py):
    1. Robot: moves with the command (the walking policy reaches a new command in ~0.08 s).
    2. Contact: the head point (head_reach ahead of the base) is inside the box -> it presses
       the nearest face. The box is square: any of its 4 faces can be pushed.
    3. Push: the robot moves into that face at speed v. The box slides along the face's inward
       normal at box_speed(v) (measured: sticks below ~0.25 m/s, then ~ v - 0.1), and an
       off-center contact (offset o along the face) turns it:
           dyaw = rot_gain * o * ds / (c^2 + o^2)   (c: radius of gyration, ds: distance moved).
       (The walking policy reaches a new command in ~0.08 s < dt, so the robot has no lag here.)
    4. The box stops at the platform face. The robot never ends inside the box.
"""

import torch

from .config import PushParams

# Outward face normals in the box frame: 0 +x, 1 +y, 2 -x, 3 -y.
NORMALS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))


def wrap(a: torch.Tensor) -> torch.Tensor:
    """Angle to (-pi, pi]."""
    return torch.atan2(torch.sin(a), torch.cos(a))


def wrap90(a: torch.Tensor) -> torch.Tensor:
    """Angle to [-45, 45) deg: the box is square, so its yaw only matters mod 90 deg."""
    q = torch.pi / 2
    return torch.remainder(a + q / 2, q) - q / 2


def to_local(p: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Points p (..., 2) in the frame of pose (..., 3) = (x, y, yaw)."""
    c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    dx, dy = p[..., 0] - pose[..., 0], p[..., 1] - pose[..., 1]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy], dim=-1)


def to_world(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Vectors v (..., 2) rotated by yaw (...)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], dim=-1)


def rect_sdf(q: torch.Tensor, half_x, half_y) -> torch.Tensor:
    """Signed distance of local points q (..., 2) to a centered rectangle (negative inside) [m]."""
    dx, dy = q[..., 0].abs() - half_x, q[..., 1].abs() - half_y
    outside = torch.sqrt(dx.clamp(min=0) ** 2 + dy.clamp(min=0) ** 2)
    return outside + torch.maximum(dx, dy).clamp(max=0)


def box_sdf(p: torch.Tensor, box: torch.Tensor, half: float) -> torch.Tensor:
    """Signed distance of world points p (..., 2) to the box (..., 3) outline [m]."""
    return rect_sdf(to_local(p, box), half, half)


def platform_sdf(p: torch.Tensor, prm: PushParams) -> torch.Tensor:
    """Signed distance of world points p (..., 2) to the platform (x >= wall_x, |y| <= wall_half_y) [m]."""
    depth = 2.0  # deep enough: only the face and the sides matter
    q = torch.stack([p[..., 0] - (prm.wall_x + depth), p[..., 1]], dim=-1)
    return rect_sdf(q, depth, prm.wall_half_y)


def area_gap(p: torch.Tensor, prm: PushParams) -> torch.Tensor:
    """Distance of world points p (..., 2) inside the area's edge (negative outside) [m]."""
    x0, x1, y0, y1 = prm.area
    q = torch.stack([p[..., 0] - (x0 + x1) / 2, p[..., 1] - (y0 + y1) / 2], dim=-1)
    return -rect_sdf(q, (x1 - x0) / 2, (y1 - y0) / 2)


def box_corners(x: torch.Tensor, prm: PushParams) -> torch.Tensor:
    """World corners (..., 4, 2) of the box in states x (..., 6)."""
    a = prm.box_half
    local = torch.tensor([(a, a), (a, -a), (-a, a), (-a, -a)], dtype=x.dtype, device=x.device)
    yaw = x[..., 5].unsqueeze(-1)
    return x[..., None, 3:5] + to_world(local.expand(*x.shape[:-1], -1, -1), yaw)


def robot_points(x: torch.Tensor, prm: PushParams, head: bool = True) -> torch.Tensor:
    """World points (..., N, 2) of the robot: body rectangle corners and side midpoints (+ the head point)."""
    f, r, w = prm.body_front, -prm.body_rear, prm.body_half_width
    pts = [(f, w), (f, -w), (r, w), (r, -w), (0.0, w), (0.0, -w), ((f + r) / 2, 0.0)]
    if head:
        pts.append((prm.head_reach, 0.0))
    local = torch.tensor(pts, dtype=x.dtype, device=x.device)  # (N, 2)
    yaw = x[..., 2].unsqueeze(-1)
    return x[..., None, :2] + to_world(local.expand(*x.shape[:-1], -1, -1), yaw)


def head_point(x: torch.Tensor, prm: PushParams) -> torch.Tensor:
    c, s = torch.cos(x[..., 2]), torch.sin(x[..., 2])
    return x[..., :2] + prm.head_reach * torch.stack([c, s], dim=-1)


def face_contact(x: torch.Tensor, prm: PushParams) -> dict[str, torch.Tensor]:
    """Where the head is relative to the box: nearest face k, penetration (> 0 inside), offset o along the face,
    and the face's inward normal in the world (the direction a push through it moves the box)."""
    h = to_local(head_point(x, prm), x[..., 3:6])
    a = prm.box_half
    depth = torch.stack([a - h[..., 0], a - h[..., 1], a + h[..., 0], a + h[..., 1]], dim=-1)  # to each face
    k = depth.argmin(dim=-1)
    pen = depth.gather(-1, k.unsqueeze(-1)).squeeze(-1)
    n = torch.tensor(NORMALS, dtype=x.dtype, device=x.device)[k]  # outward normal, box frame
    o = h[..., 0] * -n[..., 1] + h[..., 1] * n[..., 0]  # along the tangent rot90(n)
    inward = to_world(-n, x[..., 5])
    return {"face": k, "pen": pen, "offset": o, "inward": inward}


def box_speed(v: torch.Tensor, prm: PushParams) -> torch.Tensor:
    """Box speed [m/s] when the robot moves into a face at v [m/s] (see the module docstring)."""
    full = (v - prm.push_slip).clamp(min=0)
    ramp = (v - prm.v_creep).clamp(min=0) / (prm.v_full - prm.v_creep) * (prm.v_full - prm.push_slip)
    return torch.minimum(full, ramp)


def step(x: torch.Tensor, u: torch.Tensor, prm: PushParams) -> torch.Tensor:
    """Next state (..., 6) after one step dt with command u (..., 3)."""
    dt = prm.dt
    yaw = x[..., 2]
    v = to_world(u[..., :2], yaw)  # robot velocity, world
    nx = x.clone()
    nx[..., 0:2] = x[..., 0:2] + v * dt
    nx[..., 2] = wrap(yaw + u[..., 2] * dt)

    fc = face_contact(nx, prm)
    d = fc["inward"]
    v_in = (v * d).sum(-1)  # robot speed into the face
    ds = torch.where(fc["pen"] > 0, box_speed(v_in, prm) * dt, torch.zeros_like(v_in))
    if prm.platform:  # the box stops at the platform face (front-most point <= wall_x)
        b = x[..., 5]
        front = x[..., 3] + prm.box_half * (torch.cos(b).abs() + torch.sin(b).abs())
        facing = x[..., 4].abs() < prm.wall_half_y + prm.box_half
        room = ((prm.wall_x - front) / d[..., 0].clamp(min=1e-6)).clamp(min=0)
        ds = torch.where(facing & (d[..., 0] > 0), torch.minimum(ds, room), ds)
    o = fc["offset"]
    nx[..., 3:5] = x[..., 3:5] + ds.unsqueeze(-1) * d
    nx[..., 5] = wrap(x[..., 5] + prm.rot_gain * o * ds / (prm.gyration_sq + o * o))

    # the robot cannot stay inside the box: move it back out of the (new) face along its normal
    fc2 = face_contact(nx, prm)
    back = fc2["pen"].clamp(min=0).unsqueeze(-1) * fc2["inward"]
    nx[..., 0:2] = nx[..., 0:2] - back
    return nx
