"""Named push scenarios for testing the push skill (run_push.py --scenario NAME).

Test scenarios only: the skill itself does not know about them. Each scenario holds
everything a run needs: box start and goal poses (x [m], y [m], yaw [deg]), the area, whether
the planner models the platform wall, and the episode timeout.

A-E      platform scenarios (area "normal", platform on, timeout 40 s): poses in the env frame,
         robot at its default start pose; goal None = the default goal (flush against the
         platform, centered).
L1-L8    open-floor scenarios (area "open", platform off, timeout 45 s; L7 60 s): poses
         RELATIVE to the open-area origin OPEN_ORIGIN, robot at (0, 0) facing +x.
S1-S8    open-floor study scenarios (same frame as L1-L8; timeout 45 s; S2, S3, S4 60 s):
         short / long / awkward start layouts for comparing path and heading modes.
W*       warehouse scenarios (area "normal", platform on, timeout 60 s): a square room
         (WAREHOUSE_ROOM) with the platform on its far wall; the robot starts by the opposite wall
         facing the platform, the box by a side wall (left or right), and the goal is the full task's
         box target (sequencer.BOX_TARGET: 6 cm from the platform, centered, square). W1/W2 are fixed
         layouts; WL / WR / W draw new random starts every episode (left / right / either side,
         sample_starts) from WAREHOUSE_ROBOT and WAREHOUSE_BOX.

Run this file to check every open-floor scenario (box start clear of the robot's head
point and body box; box start and goal > 1 m from the platform):
    python scripts/push_mppi/scenarios.py
"""

from dataclasses import dataclass

import numpy as np

from go2_box_climb.common import constants as C

Pose = tuple[float, float, float]


@dataclass(frozen=True)
class Scenario:
    box: Pose  # box start (x [m], y [m], yaw [deg])
    goal: Pose | None  # goal box pose; None = the default goal (flush against the platform)
    area: str = "normal"  # "normal": env frame; "open": relative to OPEN_ORIGIN (empty floor)
    platform: bool = True  # the planner models the platform wall
    timeout: float = 40.0  # [s]
    robot: Pose = (0.0, 0.0, 0.0)  # robot start (x [m], y [m], yaw [deg]), same frame as box
    random_side: str | None = None  # "left" | "right" | "either": random warehouse starts (sample_starts)


def _open(box: Pose, goal: Pose, timeout: float = 45.0) -> Scenario:
    return Scenario(box, goal, area="open", platform=False, timeout=timeout)


PLATFORM = {
    "A": Scenario((1.0, 0.0, 0.0), None),  # normal start
    "B": Scenario((1.4, 0.0, 60.0), None),  # rotated 60 deg
    "C": Scenario((1.0, 0.0, 45.0), None),  # rotated 45 deg
    "D": Scenario((1.3, 0.10, 0.0), None),  # 10 cm off center
    "E": Scenario((1.1, 2.40, 0.0), None),  # far to the side
}

OPEN_ORIGIN = (-5.0, 0.0)  # open-area origin in the env frame [m]

OPEN = {  # long open-floor pushes (box travel >= 2 m), relative to OPEN_ORIGIN
    "L1": _open((1.0, 0.0, 0.0), (3.0, 0.0, 0.0)),  # long straight: 2.0 m along x
    "L2": _open((1.0, 0.0, 0.0), (2.8, 1.0, 0.0)),  # long diagonal: 1.8 m x, 1.0 m y
    "L3": _open((1.0, 0.0, 0.0), (2.8, 1.0, 30.0)),  # diagonal (1.8 m x, 1.0 m y) + rotate 30 deg
    "L4": _open((1.0, 0.0, 0.0), (3.0, 0.0, 40.0)),  # straight 2.0 m + max rotation 45 deg
    "L5": _open((1.0, 0.0, 0.0), (1.5, 2.0, 0.0)),  # mostly sideways: 0.5 m x, 2.0 m y
    "L6": _open((-1.0, 0.0, 45.0), (3.0, 0.5, 0.0)),  # box behind the robot, turned 45 deg -> square: 4.0 m x, 0.5 m y
    "L7": _open((1.0, 0.0, 0.0), (-1.0, 0.3, 0.0), timeout=60.0),  # backward 2.0 m (walk around the box first)
    "L8": _open((1.6, 0.0, 0.0), (-1.5, 2.0, 0.0)),  # box 1.6 m ahead, goal behind the robot: 3.1 m back, 2.0 m y
}

STUDY = {  # open-floor study scenarios, relative to OPEN_ORIGIN
    "S1": _open((1.0, 0.0, 0.0), (1.3, 0.0, 40.0)),  # short move, big turn: 0.3 m along x + rotate 40 deg
    "S2": _open((1.0, 0.0, 0.0), (4.0, 0.5, 0.0), timeout=60.0),  # very long push: 3.0 m x, 0.5 m y
    "S3": _open((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), timeout=60.0),  # robot between box and goal: box 2.0 m back
    "S4": _open((-1.0, 0.0, 0.0), (-2.5, 0.5, 0.0), timeout=60.0),  # box behind the robot: 1.5 m further back, 0.5 m y
    "S5": _open((0.0, 1.0, 0.0), (1.5, 1.0, 0.0)),  # box to the robot's left: 1.5 m along x
    "S6": _open((1.0, 0.0, 0.0), (1.0, 1.0, 0.0)),  # pure sideways move: 1.0 m along y
    "S7": _open((0.70, 0.0, 0.0), (2.0, 0.0, 0.0)),  # box very close (back face 0.40 m ahead): 1.3 m along x
    "S8": _open((1.0, 0.0, 30.0), (2.5, 0.5, -30.0)),  # rotated box and goal: 1.5 m x, 0.5 m y, 30 -> -30 deg
}

# ---------------- warehouse: square room, platform on the far wall ----------------
WAREHOUSE_ROOM = (-2.0, 2.0, -2.0, 2.0)  # room (x min, x max = platform face, y min, y max), env frame [m]
WAREHOUSE_ROBOT = {"x": (-1.6, -1.2), "y": (-0.4, 0.4), "yaw_deg": (-20.0, 20.0)}  # by the wall opposite the platform
WAREHOUSE_BOX = {"x": (-0.8, 1.0), "abs_y": (1.2, 1.6), "yaw_deg": (-30.0, 30.0)}  # by a side wall (|y|), 0.1-0.5 m from it


def _goal() -> Pose:
    from go2_box_climb.sequencer import BOX_TARGET  # the full task's target, so the push is tested for what it must do

    return (BOX_TARGET[0], BOX_TARGET[1], float(np.degrees(BOX_TARGET[2])))


def _warehouse(robot: Pose, box: Pose, random_side: str | None = None) -> Scenario:
    return Scenario(box, _goal(), area="normal", platform=True, timeout=60.0, robot=robot, random_side=random_side)


WAREHOUSE = {
    "W1": _warehouse((-1.4, 0.0, 0.0), (0.2, 1.4, 0.0)),  # box by the left wall, level with the room's middle
    "W2": _warehouse((-1.4, 0.2, 10.0), (-0.5, -1.5, 25.0)),  # box by the right wall, behind the middle, turned 25 deg
    "WL": _warehouse((-1.4, 0.0, 0.0), (0.2, 1.4, 0.0), "left"),  # random: box by the left wall
    "WR": _warehouse((-1.4, 0.0, 0.0), (0.2, -1.4, 0.0), "right"),  # random: box by the right wall
    "W": _warehouse((-1.4, 0.0, 0.0), (0.2, 1.4, 0.0), "either"),  # random: either wall
}


def sample_starts(sc: Scenario, rng: np.random.Generator) -> tuple[Pose, Pose]:
    """(robot, box) start poses (x, y, yaw [deg]) of one episode: the scenario's own poses, or for a random
    warehouse scenario a fresh draw from WAREHOUSE_ROBOT / WAREHOUSE_BOX on the scenario's side."""
    if sc.random_side is None:
        return sc.robot, sc.box
    u = lambda r: float(rng.uniform(*r))  # noqa: E731
    robot = (u(WAREHOUSE_ROBOT["x"]), u(WAREHOUSE_ROBOT["y"]), u(WAREHOUSE_ROBOT["yaw_deg"]))
    side = {"left": 1.0, "right": -1.0}.get(sc.random_side) or float(rng.choice([-1.0, 1.0]))
    box = (u(WAREHOUSE_BOX["x"]), side * u(WAREHOUSE_BOX["abs_y"]), u(WAREHOUSE_BOX["yaw_deg"]))
    return robot, box


OPEN_AREA = {**OPEN, **STUDY}  # every open-floor scenario
SCENARIOS = {**PLATFORM, **OPEN, **STUDY, **WAREHOUSE}

# ---------------- clearance from the platform ----------------
PLATFORM_XY = (C.PLATFORM_FRONT_X, C.PLATFORM_FRONT_X + C.PLATFORM_SIZE[0], -C.PLATFORM_SIZE[1] / 2,
               C.PLATFORM_SIZE[1] / 2)  # platform footprint (x min, x max, y min, y max), env frame [m]  # fmt: skip
CLEARANCE_MIN = 1.0  # open floor: robot and box must stay farther than this from the platform [m]


def platform_distance(points: np.ndarray) -> float:
    """Smallest distance from points (N, 2), env frame, to the platform footprint (0 inside) [m]."""
    x0, x1, y0, y1 = PLATFORM_XY
    dx = np.maximum(np.maximum(x0 - points[:, 0], points[:, 0] - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - points[:, 1], points[:, 1] - y1), 0.0)
    return float(np.hypot(dx, dy).min())


def box_corners(bx, by, byaw) -> np.ndarray:
    """The 4 corners (4, 2) of the box outline at pose (x, y, yaw [rad])."""
    h = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * np.array(C.BOX_SIZE[:2]) / 2
    c, s = np.cos(byaw), np.sin(byaw)
    return np.column_stack([bx + c * h[:, 0] - s * h[:, 1], by + s * h[:, 0] + c * h[:, 1]])


def open_clearance(name: str, origin=OPEN_ORIGIN) -> float:
    """Closest distance from the platform to the box outline at the start and at the goal,
    and to the robot start, for an open-floor scenario placed at ``origin`` [m]."""
    sc, o = OPEN_AREA[name], np.array(origin)
    pts = [o[None]]  # robot start
    for x, y, yaw in (sc.box, sc.goal):
        pts.append(box_corners(x + o[0], y + o[1], np.deg2rad(yaw)))
    return platform_distance(np.vstack(pts))


def check_open_clearance(names, origin=OPEN_ORIGIN) -> None:
    """Raise if any open-floor scenario's robot start, box start or goal is within CLEARANCE_MIN of the platform."""
    bad = {n: round(open_clearance(n, origin), 2) for n in names if open_clearance(n, origin) <= CLEARANCE_MIN}
    if bad:
        raise ValueError(f"Open-floor scenarios too close to the platform (m): {bad}")


def start_overlap(name: str) -> tuple[float, float]:
    """(head gap, body overlap) [m] of the robot at (0, 0) facing +x vs the box START of an open-floor
    scenario: head gap = distance from the head point to the box outline (< 0: inside the box);
    body overlap = overlap depth of the body-cost rectangle with the box (0: apart).
    Head point and body size come from the push skill (Go2 USD + PushConfig), as in the planner."""
    from go2_box_climb.common.robot_geometry import go2_geometry
    from go2_box_climb.skills.push_mppi import PlanarParams, PushConfig, body_box
    from go2_box_climb.skills.push_mppi.model import body_overlap, face_gap

    cfg = PushConfig()
    L, W, off = body_box(cfg)
    p = PlanarParams(dt=0.1, head_x=go2_geometry().head_lower_pos[0] + cfg.contact_margin, platform=False,
                     body_half_len=L, body_half_wid=W, body_offset_x=off)  # fmt: skip
    bx, by, byaw = OPEN_AREA[name].box
    x = np.array([[0.0, 0.0, 0.0, bx, by, np.deg2rad(byaw)]])
    return float(face_gap(x, p)[0][0]), float(body_overlap(x, p)[0])


if __name__ == "__main__":
    print(f"Open-floor scenarios, origin {OPEN_ORIGIN} (env frame); robot at (0, 0) facing +x.")
    print(f"{'name':4} {'box start (x, y, yaw)':>22} {'goal (x, y, yaw)':>22} {'timeout':>7} {'head gap':>9} "
          f"{'body ovl':>8} {'platform dist':>13}  ok")
    for n, sc in OPEN_AREA.items():
        gap, ovl = start_overlap(n)
        dist = open_clearance(n)
        ok = gap > 0 and ovl == 0 and dist > CLEARANCE_MIN
        f = lambda q: f"({q[0]:+.2f}, {q[1]:+.2f}, {q[2]:+3.0f})"  # noqa: E731
        print(f"{n:4} {f(sc.box):>22} {f(sc.goal):>22} {sc.timeout:6.0f}s {gap:8.3f}m {ovl:7.3f}m {dist:12.2f}m  "
              f"{'yes' if ok else 'NO'}")
