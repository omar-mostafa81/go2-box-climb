"""Debug markers for the push skill in Isaac Sim (run_push.py --debug_viz). Visual only, no physics.

Drawn and updated every planner step (0.1 s), read from the skill's planner state; they
never change what the planner or the cost do:
    goal pose     semi-transparent green outline of the box at the goal pose
    push point    cyan dot, plus a short cyan arrow along the push direction d
                  (drawn just above the box top so the box does not hide it)
    head point    small sphere: the head contact point of the planar model, colored by the
                  readiness g (cost.readiness): yellow = walking (g = 0) -> green = ready (g = 1)
    route         thin magenta polyline: the walking route from the head to the pre-push point
                  p_pre, as the route heading follows it: the field's route (mppi_planner), or the
                  straight line (mppi_only, which builds no field)

Markers are USD point instancers (isaaclab.markers), so they show in gui and stream mode.
Import only after the app is launched.
"""

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

from go2_box_climb.common import constants as C
from go2_box_climb.skills.push_mppi.cost import push_point, readiness, walk_distance
from go2_box_climb.skills.push_mppi.model import head_point

YELLOW, GREEN, CYAN, MAGENTA = (1.0, 0.9, 0.1), (0.1, 0.9, 0.3), (0.1, 0.8, 1.0), (0.9, 0.2, 0.9)
G_LEVELS = 5  # head colors from yellow (g = 0) to green (g = 1)
ROUTE_STEP = 0.1  # route polyline: one segment per this length [m]
ROUTE_Z = 0.03  # route drawn just above the floor [m]
MARK_Z = C.BOX_SIZE[2] + 0.05  # push point and arrow drawn just above the box top, so they are not hidden [m]
ARROW_LEN = 0.25  # [m]


def _mat(color, opacity=1.0):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=color, opacity=opacity)


def _quat_yaw(yaw: np.ndarray) -> np.ndarray:
    """(N, 4) quaternions (x, y, z, w) for yaw angles (N,)."""
    yaw = np.atleast_1d(yaw)
    return np.stack([np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)], axis=1)


class PushDebugViz:
    def __init__(self, planner, device: str):
        """planner: the skill's MPPIPlanner. Its params (head point, goal) and cost weights are
        read again at every update, so a goal set later with set_target() is drawn."""
        self.planner, self.device = planner, device
        unit = (1.0, 1.0, 1.0)
        shades = [tuple(float(a + (b - a) * k / (G_LEVELS - 1)) for a, b in zip(YELLOW, GREEN)) for k in range(G_LEVELS)]
        self.head = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/push/head", markers={
            f"g{k}": sim_utils.SphereCfg(radius=0.025, visual_material=_mat(c)) for k, c in enumerate(shades)}))  # fmt: skip
        self.route = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/push/route", markers={
            "seg": sim_utils.CuboidCfg(size=unit, visual_material=_mat(MAGENTA))}))  # fmt: skip
        self.goal = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/push/goal", markers={
            "bar": sim_utils.CuboidCfg(size=unit, visual_material=_mat(GREEN, 0.5))}))  # fmt: skip
        self.push = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/push/push_point", markers={
            "dot": sim_utils.SphereCfg(radius=0.035, visual_material=_mat(CYAN)),
            "shaft": sim_utils.CuboidCfg(size=unit, visual_material=_mat(CYAN)),
            "tip": sim_utils.ConeCfg(radius=0.035, height=0.08, axis="X", visual_material=_mat(CYAN)),
        }))  # fmt: skip

    def _show(self, markers, pos, quat, scales=None, idx=None):
        t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=self.device)  # noqa: E731
        markers.visualize(translations=t(pos), orientations=t(quat), scales=None if scales is None else t(scales),
                          marker_indices=None if idx is None else list(idx))  # fmt: skip

    def update(self, x: np.ndarray, origin: np.ndarray, head_z: float) -> None:
        """x: planar state (6,) in the env frame; origin: env origin (3,) in the world; head_z: head height [m]."""
        p, X = self.planner.params, x[None]  # current params: the goal may have changed
        o = np.asarray(origin, dtype=float)

        # goal outline: 4 thin bars around the goal pose
        gx, gy, gyaw = p.goal
        a, t, hz = p.box_length / 2, 0.02, C.BOX_SIZE[2]
        c, s = np.cos(gyaw), np.sin(gyaw)
        local = [(0.0, a), (0.0, -a), (a, 0.0), (-a, 0.0)]
        pos = [[gx + c * lx - s * ly + o[0], gy + s * lx + c * ly + o[1], hz / 2 + o[2]] for lx, ly in local]
        scl = [[2 * a + t, t, hz], [2 * a + t, t, hz], [t, 2 * a + t, hz], [t, 2 * a + t, hz]]
        self._show(self.goal, pos, _quat_yaw(np.full(4, gyaw)), scl)

        # push point + arrow along d (shaft from the push point toward the box, cone at its end)
        pp, d = push_point(X, p, self.planner.cfg.weights)
        pp, d = pp[0], d[0]
        dyaw = np.arctan2(d[1], d[0])
        mid, tip = pp + d * ARROW_LEN / 2, pp + d * ARROW_LEN
        z = MARK_Z + o[2]
        self._show(self.push,
                   [[pp[0] + o[0], pp[1] + o[1], z], [mid[0] + o[0], mid[1] + o[1], z], [tip[0] + o[0], tip[1] + o[1], z]],
                   _quat_yaw(np.full(3, dyaw)), [[1, 1, 1], [ARROW_LEN, 0.015, 0.015], [1, 1, 1]], idx=[0, 1, 2])  # fmt: skip

        # head contact point, colored by the readiness g; route from the head to p_pre
        h = head_point(X, p.head_x)[0]
        if p.field is None:  # no field yet (before the first replan)
            return
        g = float(readiness(walk_distance(X, p, self.planner.cfg.weights), self.planner.cfg.weights)[0])
        self._show(self.head, [[h[0] + o[0], h[1] + o[1], head_z]], _quat_yaw(0.0), idx=[round(g * (G_LEVELS - 1))])
        pts = p.field.trace(h, step=ROUTE_STEP)
        if len(pts) < 2:
            pts = np.array([h, h + 1e-3])
        a, b = pts[:-1], pts[1:]
        mid, seg = (a + b) / 2, b - a
        n = len(seg)
        self._show(self.route, np.c_[mid + o[:2], np.full(n, ROUTE_Z + o[2])],
                   _quat_yaw(np.arctan2(seg[:, 1], seg[:, 0])),
                   np.c_[np.linalg.norm(seg, axis=1), np.full(n, 0.015), np.full(n, 0.01)])
