"""Where should the box stand for jump 2 (box -> platform)? A study over the box-platform gap. Part: TO.

For every gap the jump is planned again (the robot starts in jump 1's final pose, which moves
with the box) and then checked two ways:
    * in the plan, exactly: how close each robot part comes to the EDGES and FACES of the box
      and the platform (``edge_clearances``). Top surfaces are left out: feet stand there on
      purpose. The head and trunk come closest to the platform face while crouching on the
      box; the front feet come closest to the box's back edge when they push off.
    * in MuJoCo physics, with the feedback controller (``simulate_with_contacts``): does the
      robot land, and does it land without a bounce (how long a landed foot is off the
      platform again)? Every touch other than a foot standing on a flat top at least a foot
      radius from its edge is recorded and named (a leg on an edge or top, a foot on an edge
      or face, the trunk or head anywhere), so it can be marked and explained. It also
      measures how close each robot part comes to the platform's top edge. Also under small
      disturbances (``CASES``).

A small gap leaves the head little room against the platform face while the robot crouches;
a large gap needs a faster push, which the motors cannot give: the robot then leaves the box
too slowly, lands early and short, and bounces.
"""

import io
from contextlib import redirect_stdout
from dataclasses import dataclass

import numpy as np

from go2_box_climb.common import constants as C

from . import planar_model as pm
from .optimizer import BOX_TO_PLATFORM_SETTINGS, JumpSolution, box_to_platform_task, jump1_end_pose, solve_jump
from .robot_params import JumpRobotParams

#: Disturbances tried in MuJoCo for every gap.
CASES = {
    "nominal": {},
    "trunk mass -5%": {"mass": 0.95},
    "trunk mass +5%": {"mass": 1.05},
    "start 2 cm closer to the platform": {"shift": 0.02},
    "foot friction 0.8": {"foot_friction": 0.8},
}


def _seg_dist(p, a, b) -> float:
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    s = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - a - s * (b - a)))


def _faces(box_back: float) -> dict:
    """The vertical faces, each with its top edge: (name, segment from bottom to top edge)."""
    return {
        "platform": ((C.PLATFORM_FRONT_X, 0.0), (C.PLATFORM_FRONT_X, C.PLATFORM_SIZE[2])),
        "box back": ((box_back, 0.0), (box_back, C.BOX_SIZE[2])),
    }


GROUPS = {"head/trunk": ("head", "trunk"), "front legs": ("front",), "rear legs": ("rear",)}


def edge_clearances(sol: JumpSolution, robot: JumpRobotParams, substeps: int = 10) -> dict:
    """Smallest gap [m] from each group of robot parts (GROUPS) to each face+edge, in the plan.

    Returns {(group, face): gap}. Robot parts are the collision shapes as side-view circles
    (trunk outline, head, hips, thighs, calves, and feet while not standing).
    """
    L1, L2, tz, tilt = robot.thigh_length, robot.calf_length, robot.thigh_joint_z, robot.leg_tilt_cos
    hx, hz = robot.trunk_half_size
    faces = _faces(sol.task.start_x[1])
    out = {(g, f): np.inf for g in GROUPS for f in faces}
    K = len(sol.t)
    for k in range(K - 1):
        for s in np.linspace(0.0, 1.0, substeps, endpoint=False):
            x, z, th = (1 - s) * sol.base[k] + s * sol.base[k + 1]
            q = (1 - s) * sol.joints[k] + s * sol.joints[k + 1]
            parts = [("head/trunk", pm.point_world(x, z, th, bx, bz), 0.0)
                     for bx in np.linspace(-hx, hx, 9) for bz in (-hz, hz)]  # fmt: skip
            parts += [("head/trunk", pm.point_world(x, z, th, cx, cz), rad) for cx, cz, rad in (robot.head_upper, robot.head_lower)]
            for leg, group in ((0, "front legs"), (1, "rear legs")):
                hip_x = (robot.front_hip_x, robot.rear_hip_x)[leg]
                hip = np.array(pm.point_world(x, z, th, hip_x, 0.0))
                knee = np.array(pm.knee_world(x, z, th, hip_x, q[2 * leg], L1, np, tz, tilt))
                foot = np.array(pm.foot_world(x, z, th, hip_x, q[2 * leg], q[2 * leg + 1], L1, L2, np, tz, tilt))
                parts.append((group, hip, robot.hip_radius))
                parts += [(group, hip + a * (knee - hip), robot.thigh_half_thickness) for a in np.linspace(0, 1, 6)]
                parts += [(group, knee + a * (foot - knee), robot.calf_radius) for a in np.linspace(0, 0.85, 6)]
                if not (sol.contact[k, leg] and sol.contact[min(k + 1, K - 1), leg]):
                    parts.append((group, foot, robot.foot_radius))
            for group, p, rad in parts:
                for f, (a, b) in faces.items():
                    out[(group, f)] = min(out[(group, f)], _seg_dist(p, a, b) - rad)
    return out


#: Robot shapes measured against the platform's top edge in MuJoCo: {group: shape-name filter}.
EDGE_GROUPS = {
    "front feet": lambda n: n[:2] in ("FL", "FR") and "_foot" in n,
    "rear feet": lambda n: n[:2] in ("RL", "RR") and "_foot" in n,
    "front calves": lambda n: n[:2] in ("FL", "FR") and "_calf" in n,
    "rear calves": lambda n: n[:2] in ("RL", "RR") and "_calf" in n,
    "thighs and hips": lambda n: n[:2] in ("FL", "FR", "RL", "RR") and ("_thigh" in n or "_hip" in n),
    "head": lambda n: n.startswith("Head"),
    "trunk": lambda n: n.startswith("base"),
}


def _point_to_polygon(p, pts) -> float:
    """Distance from point p to the convex hull of 2D points pts (0 when p is inside)."""
    from scipy.spatial import ConvexHull

    hull = pts[ConvexHull(pts).vertices]
    edges = list(zip(hull, np.roll(hull, -1, axis=0)))
    cross = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for a, b in edges]
    if all(c >= 0 for c in cross) or all(c <= 0 for c in cross):
        return 0.0
    return min(_seg_dist(p, a, b) for a, b in edges)


def distance_to_edge(model, data, geom: int, edge_xz) -> float:
    """Exact-or-smaller distance [m] from one MuJoCo robot shape to a scene edge running sideways (along y).

    The edge is a long line, so only the side view (x, z) matters. Spheres are exact; a
    cylinder is treated as the capsule around it (never larger than the true distance); a box
    as its side-view outline.
    """
    c, R, size, kind = data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3), model.geom_size[geom], model.geom_type[geom]
    xz = lambda v: np.asarray(v)[[0, 2]]  # noqa: E731
    if kind == 2:  # sphere
        return float(np.linalg.norm(xz(c) - edge_xz) - size[0])
    if kind == 5:  # cylinder: axis = local z, half length size[1]
        a, b = c - size[1] * R[:, 2], c + size[1] * R[:, 2]
        return _seg_dist(edge_xz, xz(a), xz(b)) - size[0]
    if kind == 6:  # box
        corners = [c + R @ (np.array(s) * size) for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)]
        return _point_to_polygon(np.asarray(edge_xz), np.array([xz(p) for p in corners]))
    raise ValueError(f"shape type {kind} not handled")


@dataclass
class SimCheck:
    success: bool
    reason: str
    head_to_platform: float  # smallest gap head <-> platform (3D shapes) [m]
    clips: dict  # {what: [first time, total duration]} [s]; every contact but a foot standing on a flat top
    slip: float  # largest distance any foot slid while touching [m]
    edge: dict = None  # {EDGE_GROUPS name: smallest distance to the platform's top edge over the run} [m]
    feet_off: float = 0.0  # most time a foot that landed on the platform is off it again (a bounce) [s]

    @property
    def no_bounce(self) -> bool:
        """Lands, and no foot lifts off the platform again for more than 50 ms."""
        return self.success and self.feet_off <= BOUNCE_TIME

    @property
    def clean(self) -> bool:
        """Lands without a bounce, and nothing but feet standing on flat tops ever touched anything."""
        return self.no_bounce and not self.clips


#: A landed foot off the platform for longer than this counts as a bounce [s].
BOUNCE_TIME = 0.05


ROBOT_PREFIXES = ("FL", "FR", "RL", "RR", "ba", "He")  # legs, base (trunk), Head
SCENE = ("box", "platform", "ground")


def touch_name(model, data, contact: int, geom: int) -> str | None:
    """What one MuJoCo contact counts as, for the robot shape ``geom`` in it: None when it is allowed.

    Allowed is only a foot standing on a flat top (contact normal within 18 deg of vertical) with
    the contact point at least a foot radius in from that top's edge. Anything else is named, e.g.
    "RL_calf on the platform edge", "FL foot on the box face", "Head on the platform top".
    """
    import mujoco

    con = data.contact[contact]
    other = con.geom2 if con.geom1 == geom else con.geom1
    n, o = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, x) or "" for x in (geom, other))
    if o not in SCENE or not n.startswith(ROBOT_PREFIXES):
        return None
    flat = abs(con.frame[2]) > 0.95
    if n[2:7] == "_foot":
        inside = model.geom_size[other][0] - abs(con.pos[0] - data.geom_xpos[other][0]) if o != "ground" else np.inf
        if flat and inside >= model.geom_size[geom][0]:
            return None  # a foot standing on a top: on purpose
        part = f"{n[:2]} foot"
    else:
        part = n.rsplit("_", 1)[0] if n[2:3] == "_" else n.split("_")[0]
    if o == "ground":
        return f"{part} on the ground"
    where = "edge" if n[2:7] == "_foot" and flat else ("top" if flat else ("face" if abs(con.frame[0]) > 0.95 else "edge"))
    return f"{part} on the {o} {where}"


def simulate_with_contacts(sol: JumpSolution, box_gap: float, mass: float = 1.0, foot_friction: float = 1.0,
                           shift: float = 0.0) -> SimCheck:  # fmt: skip
    """Run the plan in MuJoCo (feedback controller), record every unplanned contact, and measure the
    smallest distance of each robot group (EDGE_GROUPS) to the platform's top edge.

    Every contact counts, however light or short, except a foot standing on a flat top (contact
    normal within 18 deg of vertical) at least a foot radius from the top's edge. Each one is
    named by where it is: the top, the face or the edge of the platform / box, or the ground.
    """
    import mujoco

    from .mujoco_model import load_scene
    from .mujoco_sim import FEET, simulate_jump

    model, data = load_scene(foot_friction=foot_friction, box_gap=box_gap)
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    model.body_mass[trunk] *= mass
    model.body_inertia[trunk] *= mass
    name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""  # noqa: E731
    clips, slip, copy, real_step = {}, np.zeros(4), mujoco.MjData(model), mujoco.mj_step

    def step(m, d):  # the normal step, then the contacts of the new state are read on a copy
        real_step(m, d)
        copy.qpos[:], copy.qvel[:], copy.ctrl[:] = d.qpos, d.qvel, d.ctrl
        copy.qacc_warmstart[:] = d.qacc_warmstart
        mujoco.mj_forward(m, copy)
        speed = np.zeros(4)
        for c in range(copy.ncon):
            con, force = copy.contact[c], np.zeros(6)
            mujoco.mj_contactForce(m, copy, c, force)
            for g in (con.geom1, con.geom2):
                what = touch_name(m, copy, c, g)
                if what is not None:
                    clips.setdefault(what, [d.time, 0.0])[1] += C.SIM_DT
                n = name(g)
                if n[2:7] == "_foot" and force[0] >= 1.0:  # slip: feet that really carry load
                    v = np.zeros(6)
                    mujoco.mj_objectVelocity(m, copy, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
                    vp = v[3:] + np.cross(v[:3], con.pos - copy.geom_xpos[g])
                    vt = np.linalg.norm(vp - con.frame[:3] * (vp @ con.frame[:3]))
                    speed[FEET.index(n[:2])] = max(speed[FEET.index(n[:2])], vt if vt > 0.1 else 0.0)
        slip[:] += speed * C.SIM_DT

    mujoco.mj_step = step
    try:
        with redirect_stdout(io.StringIO()):
            r = simulate_jump(model, data, sol, "feedback", start_shift_x=shift)
    finally:
        mujoco.mj_step = real_step
    platform = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "platform")
    foot_geom = next(g for g in range(model.ngeom) if name(g)[2:7] == "_foot" and model.geom_contype[g])
    heads = [g for g in range(model.ngeom) if name(g).startswith("Head")]
    edge_xz = np.array([C.PLATFORM_FRONT_X, C.PLATFORM_SIZE[2]])
    shapes = {grp: [g for g in range(model.ngeom) if model.geom_contype[g] and f(name(g))] for grp, f in EDGE_GROUPS.items()}
    head, fromto, edge = np.inf, np.zeros(6), {grp: np.inf for grp in EDGE_GROUPS}
    for k in range(len(r.t)):
        data.qpos[:] = r.qpos[k]
        mujoco.mj_forward(model, data)
        head = min(head, *(mujoco.mj_geomDistance(model, data, g, platform, 0.5, fromto) for g in heads))
        for grp, gs in shapes.items():
            edge[grp] = min(edge[grp], *(distance_to_edge(model, data, g, edge_xz) for g in gs))
    return SimCheck(r.success, r.reason, float(head), clips, float(slip.max()), {k: float(v) for k, v in edge.items()},
                    feet_off_platform(r.t, r.feet, model.geom_size[foot_geom][0]))  # fmt: skip


def feet_off_platform(t: np.ndarray, feet: np.ndarray, foot_radius: float) -> float:
    """Most time any one foot spends off the platform after it first landed there [s] (0 = no bounce).

    ``feet`` (N, 4, 3) are the foot centers over time; a foot is on the platform when it is past
    the platform's front face and within 1 cm of standing on its top.
    """
    down = (feet[:, :, 0] > C.PLATFORM_FRONT_X) & (feet[:, :, 2] < C.PLATFORM_SIZE[2] + foot_radius + 0.01)
    dt, off = t[1] - t[0], 0.0
    for f in range(feet.shape[1]):
        if down[:, f].any():
            off = max(off, (~down[int(np.argmax(down[:, f])):, f]).sum() * dt)
    return float(off)


def study_gap(box_gap: float, robot: JumpRobotParams, reference_path, settings=BOX_TO_PLATFORM_SETTINGS) -> dict:
    """Plan jump 2 for one gap and check it (plan + every case in CASES). Takes about 1-2 minutes."""
    with redirect_stdout(io.StringIO()):
        sol = solve_jump(box_to_platform_task(box_gap, jump1_end_pose(reference_path)), robot, settings)
    out = {"gap": box_gap, "status": sol.status, "solution": sol, "plan": {}, "sim": {}}
    if sol.status != "solved":
        return out
    out["plan"] = edge_clearances(sol, robot)
    for case, kw in CASES.items():
        out["sim"][case] = simulate_with_contacts(sol, box_gap, **kw)
    return out
