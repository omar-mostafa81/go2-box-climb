"""Named push scenarios for testing the push skill (run_push.py / planar_scenarios.py --scenario).

Test scenarios only: the skill itself does not know about them.
Each scenario is (box start, goal) with poses (x [m], y [m], yaw [deg]).

A-E      platform scenarios (--area normal): poses in the env frame, robot at its default
         start pose; goal None = the default goal (flush against the platform, centered).
L1-L8    open-floor scenarios (--area open --platform off): poses RELATIVE to the open-area
         origin OPEN_ORIGIN, robot at (0, 0) facing +x.
"""

import numpy as np

from go2_box_climb.common import constants as C

PLATFORM = {
    "A": ((1.0, 0.0, 0.0), None),  # normal start
    "B": ((1.4, 0.0, 60.0), None),  # rotated 60 deg
    "C": ((1.0, 0.0, 45.0), None),  # rotated 45 deg
    "D": ((1.3, 0.10, 0.0), None),  # 10 cm off center
    "E": ((1.1, 2.40, 0.0), None),  # far to the side
}

OPEN_ORIGIN = (-5.0, 0.0)  # open-area origin in the env frame (run_push.py --area open) [m]

OPEN = {  # long open-floor pushes (box travel >= 2 m), relative to OPEN_ORIGIN
    "L1": ((1.0, 0.0, 0.0), (3.0, 0.0, 0.0)),  # long straight: 2.0 m along x
    "L2": ((1.0, 0.0, 0.0), (2.8, 1.0, 0.0)),  # long diagonal: 1.8 m x, 1.0 m y
    "L3": ((1.0, 0.0, 0.0), (2.8, 1.0, 30.0)),  # diagonal (1.8 m x, 1.0 m y) + rotate 30 deg
    "L4": ((1.0, 0.0, 0.0), (3.0, 0.0, 40.0)),  # straight 2.0 m + max rotation 45 deg
    "L5": ((1.0, 0.0, 0.0), (1.5, 2.0, 0.0)),  # mostly sideways: 0.5 m x, 2.0 m y
    "L6": ((1.0, 0.0, 45.0), (3.0, 0.5, 0.0)),  # rotated start 45 deg -> square, 2.0 m x, 0.5 m y
    "L7": ((1.0, 0.0, 0.0), (-1.0, 0.3, 0.0)),  # backward 2.0 m (walk around the box first), 0.3 m y
    "L8": ((1.6, 0.0, 0.0), (3.6, 0.0, 0.0)),  # robot starts further away (box 1.6 m ahead), 2.0 m straight
}

SCENARIOS = {**PLATFORM, **OPEN}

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
    (b, g), o = OPEN[name], np.array(origin)
    pts = [o[None]]  # robot start
    for x, y, yaw in (b, g):
        pts.append(box_corners(x + o[0], y + o[1], np.deg2rad(yaw)))
    return platform_distance(np.vstack(pts))


def check_open_clearance(names, origin=OPEN_ORIGIN) -> None:
    """Raise if any open-floor scenario's robot start, box start or goal is within CLEARANCE_MIN of the platform."""
    bad = {n: round(open_clearance(n, origin), 2) for n in names if open_clearance(n, origin) <= CLEARANCE_MIN}
    if bad:
        raise ValueError(f"Open-floor scenarios too close to the platform (m): {bad}")
