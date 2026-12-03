"""Where should the box stand for jump 2 (box -> platform)? A study over the box-platform gap. Part: TO.

For every gap the jump is planned again (the robot starts in jump 1's final pose, which moves
with the box) and then checked two ways:
    * in the plan, exactly: how close each robot part comes to the EDGES and FACES of the box
      and the platform (``edge_clearances``). Top surfaces are left out: feet stand there on
      purpose. The head and trunk come closest to the platform face while crouching on the
      box; the front feet come closest to the box's back edge when they push off.
    * in MuJoCo physics, with the feedback controller (``simulate_with_contacts``): any contact
      that is not a foot standing on a flat top counts as a clip (a leg on an edge, a foot
      against a face, the trunk or head anywhere). Also under small disturbances (``CASES``).

A small gap leaves the head little room against the platform face while the robot crouches;
a large gap makes the jump longer and faster, which the robot follows less well.
"""

import io
from contextlib import redirect_stdout
from dataclasses import dataclass, replace

import numpy as np

from go2_box_climb.common import constants as C

from . import planar_model as pm
from .optimizer import EDGE_CLEARANCE_SETTINGS, JumpSolution, box_to_platform_task, jump1_end_pose, solve_jump
from .robot_params import JumpRobotParams

#: Settings for jump 2 in this study: those of jump 1's edge-clearance version, with more room
#: for the rear legs at the platform edge (rear feet land 22 cm inside it, rear calves 9 cm and
#: rear feet 15 cm from it in flight) and the head 3.5 cm from every surface. Without the extra
#: rear-leg room the rear calves brush the platform edge at every gap in MuJoCo.
JUMP2_STUDY_SETTINGS = replace(EDGE_CLEARANCE_SETTINGS, rear_foot_inside=0.22, rear_foot_edge_clearance=0.15,
                               rear_calf_edge_clearance=0.09, head_clearance=0.035)  # fmt: skip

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


@dataclass
class SimCheck:
    success: bool
    reason: str
    head_to_platform: float  # smallest gap head <-> platform (3D shapes) [m]
    clips: dict  # {what: [first time, duration]} [s]
    slip: float  # largest distance any foot slid while touching [m]


def simulate_with_contacts(sol: JumpSolution, box_gap: float, mass: float = 1.0, foot_friction: float = 1.0,
                           shift: float = 0.0) -> SimCheck:  # fmt: skip
    """Run the plan in MuJoCo (feedback controller) and record every unplanned contact."""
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
            if force[0] < 1.0:
                continue
            for g, other in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                n, o = name(g), name(other)
                if o not in ("box", "platform", "ground") or not n[:2] in FEET + ("ba", "He"):
                    continue
                if n[2:7] == "_foot":
                    v = np.zeros(6)
                    mujoco.mj_objectVelocity(m, copy, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
                    vp = v[3:] + np.cross(v[:3], con.pos - copy.geom_xpos[g])
                    vt = np.linalg.norm(vp - con.frame[:3] * (vp @ con.frame[:3]))
                    speed[FEET.index(n[:2])] = max(speed[FEET.index(n[:2])], vt if vt > 0.1 else 0.0)
                    if abs(con.frame[2]) > 0.95:  # a foot on a flat top: on purpose
                        continue
                    what = f"{n[:2]} foot against the {o}'s side or edge"
                else:
                    what = f"{n.rsplit('_', 1)[0] if n[:2] in FEET else n.split('_')[0]} on the {o}"
                first = clips.setdefault(what, [d.time, 0.0])
                first[1] += C.SIM_DT
        slip[:] += speed * C.SIM_DT

    mujoco.mj_step = step
    try:
        with redirect_stdout(io.StringIO()):
            r = simulate_jump(model, data, sol, "feedback", start_shift_x=shift)
    finally:
        mujoco.mj_step = real_step
    platform = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "platform")
    heads = [g for g in range(model.ngeom) if name(g).startswith("Head")]
    head, fromto = np.inf, np.zeros(6)
    for k in range(0, len(r.t), 2):
        data.qpos[:] = r.qpos[k]
        mujoco.mj_forward(model, data)
        head = min(head, *(mujoco.mj_geomDistance(model, data, g, platform, 0.5, fromto) for g in heads))
    return SimCheck(r.success, r.reason, float(head), clips, float(slip.max()))


def study_gap(box_gap: float, robot: JumpRobotParams, reference_path, settings=JUMP2_STUDY_SETTINGS) -> dict:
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
