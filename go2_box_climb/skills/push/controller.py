"""Push controller for many environments at once: the plan (legs), the phases, and MPPI.

Phases of one environment:
    plan   box already within the tolerance -> hold. Else: legs from the current box pose to the target (planner.plan_legs); the push pose of the
           first leg; the walking map to it. Then -> walk.
    walk   MPPI (walk cost) to the push pose without touching the box. At the pose
           (at_pose, at_face) -> push. If the box moved anyway (> 3 cm) -> plan.
    push   MPPI (push cost) along the leg. Leg end reached (leg_end_tol) -> plan again from the
           box's real pose (a finished final leg -> hold). Box lost (off the line, turned, head off
           the face, for lost_time) or no progress for stuck_time -> plan.
    hold   stand still (zero command). Box out of the tolerance -> plan.
    A plan whose only leg is already finished (box out of the tolerance but past the target, which
    a push cannot undo) ends the episode: "overshoot".
Result: success when the box is inside the jumps' box ranges (config tol_*) and still for
settle_time; timeout after `timeout`.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from .config import PushParams
from .mppi import mppi_update
from .planner import Leg, plan_legs, push_pose, walk_map


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rotate(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


@dataclass
class EnvState:
    phase: str = "plan"
    legs: list[Leg] = field(default_factory=list)
    pose: tuple = (0.0, 0.0, 0.0)  # push pose of the current leg
    pose_box_yaw: float = 0.0  # box yaw when the push pose was planned
    map_box: np.ndarray | None = None  # box pose the walking map was built for
    t: float = 0.0
    t_lost: float = 0.0
    progress_box: np.ndarray | None = None  # box xy at the last 1 cm of progress
    t_progress: float = 0.0
    start_err: tuple = (0.0, 0.0)  # box lane [m] and yaw [deg] errors at the push start
    t_settle: float = 0.0
    result: str = ""  # "" running, "success", "timeout", "overshoot" (eval: "fell")
    plans: int = 0


class PushController:
    def __init__(self, num_envs: int, target, prm: PushParams | None = None, device: str = "cpu", seed: int = 0):
        self.prm = prm or PushParams()
        self.E, self.device = num_envs, device
        self.target = np.asarray(target, float)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        H = self.prm.horizon
        self.U = torch.zeros(num_envs, H, 3, device=device)
        self.u_prev = torch.zeros(num_envs, 3, device=device)
        self.n_map = int(round(6.0 / 0.05)) + 1
        self.maps = torch.zeros(num_envs, self.n_map, self.n_map, device=device)
        self.map_origin = torch.zeros(num_envs, 2, device=device)
        self.env = [EnvState() for _ in range(num_envs)]

    def reset(self, ids=None):
        for i in range(self.E) if ids is None else ids:
            self.env[i] = EnvState()
            self.U[i] = 0.0
            self.u_prev[i] = 0.0

    # ---- helpers ----
    def errors(self, box) -> tuple[float, float]:
        """Box position [m] and yaw (mod 90) [deg] errors to the target."""
        return float(np.hypot(*(box[:2] - self.target[:2]))), float(np.rad2deg(abs(_wrap90(box[2] - self.target[2]))))

    def within_tol(self, box) -> bool:
        """Inside the jumps' box ranges (config tol_*): the nearest corner's reach along the target heading
        counts, as the jumps measure the gap to the platform from it."""
        prm, t = self.prm, self.target
        c, sn = np.cos(t[2]), np.sin(t[2])
        dx, dy = c * (box[0] - t[0]) + sn * (box[1] - t[1]), -sn * (box[0] - t[0]) + c * (box[1] - t[1])
        dyaw = _wrap90(box[2] - t[2])
        ahead = dx + prm.box_half * (abs(np.cos(dyaw)) + abs(np.sin(dyaw)) - 1.0)
        return (-prm.tol_short <= ahead <= prm.tol_ahead and abs(dy) <= prm.tol_side
                and np.rad2deg(abs(dyaw)) <= prm.tol_yaw)

    def _plan(self, i, robot, box):
        s, prm = self.env[i], self.prm
        s.legs = plan_legs(box, self.target, prm)
        s.pose = push_pose(box, s.legs[0].heading, prm)
        s.pose_box_yaw = float(box[2])
        center = 0.5 * (np.asarray(robot[:2]) + np.asarray(s.pose[:2]))
        m = walk_map(s.pose[:2], box, prm, center, size=6.0, cell=0.05)
        self.maps[i] = torch.as_tensor(m.values, dtype=torch.float32, device=self.device)
        self.map_origin[i] = torch.tensor(m.origin, device=self.device)
        s.map_box = np.array(box, float)
        s.phase, s.t_lost, s.plans = "walk", 0.0, s.plans + 1
        self.U[i] = 0.0

    def _leg_errors(self, leg: Leg, box) -> tuple[float, float, float]:
        """Box distance left to the leg end [m], offset from the leg line [m], yaw error [deg]."""
        d = np.array([np.cos(leg.heading), np.sin(leg.heading)])
        rel = np.asarray(leg.end) - box[:2]
        return float(rel @ d), float(abs(rel[0] * d[1] - rel[1] * d[0])), float(abs(np.rad2deg(_wrap90(box[2] - leg.yaw))))

    def _start_push(self, i, box):
        s = self.env[i]
        s.phase, s.t_lost = "push", 0.0
        s.start_err = self._leg_errors(s.legs[0], box)[1:]
        s.progress_box, s.t_progress = np.array(box[:2], float), s.t
        self.U[i] = torch.tensor([self.prm.push_speed, 0.0, 0.0], device=self.device)

    # ---- main ----
    def update(self, robot: np.ndarray, box: np.ndarray) -> np.ndarray:
        """robot, box: (E, 3) poses (x, y, yaw) in the env frame. Returns the commands (E, 3) [vx, vy, wz]."""
        prm, dt = self.prm, self.prm.dt
        for i in range(self.E):
            s, r, b = self.env[i], robot[i], box[i]
            if s.result:
                continue
            s.t += dt
            # success / timeout
            if self.within_tol(b):
                s.t_settle += dt
                if s.t_settle >= prm.settle_time and s.phase == "hold":
                    s.result = "success"
                    continue
            else:
                s.t_settle = 0.0
            if s.t >= prm.timeout:
                s.result = "timeout"
                continue
            if s.phase == "hold" and not self.within_tol(b):
                s.phase = "plan"
            if s.phase == "plan" and self.within_tol(b):  # nothing left to do (the final push still aims for the exact target)
                s.phase = "hold"
                self.U[i] = 0.0
            if s.phase == "plan":
                self._plan(i, r, b)
                g = s.legs[0]
                if g.final and self._leg_errors(g, b)[0] < prm.leg_end_tol:  # past the target: a push cannot bring it back
                    s.result = "overshoot"
                    continue
            if s.phase == "walk":
                if np.hypot(*(b[:2] - s.map_box[:2])) > 0.03 or abs(_wrap(b[2] - s.map_box[2])) > np.deg2rad(5):
                    self._plan(i, r, b)
                elif np.hypot(*(r[:2] - np.asarray(s.pose[:2]))) < prm.at_pose and abs(np.rad2deg(_wrap(r[2] - s.pose[2]))) < prm.at_face:
                    self._start_push(i, b)
            if s.phase == "push":
                self._push_checks(i, r, b)

        cmd = torch.zeros(self.E, 3, device=self.device)
        x0 = torch.as_tensor(np.concatenate([robot, box], axis=1), dtype=torch.float32, device=self.device)
        for phase in ("walk", "push"):
            ids = [i for i in range(self.E) if self.env[i].phase == phase and not self.env[i].result]
            if not ids:
                continue
            idx = torch.tensor(ids, device=self.device)
            ctx = self._ctx(phase, ids, idx)
            U, _ = mppi_update(phase, x0[idx], self.U[idx], ctx, self.u_prev[idx], prm, self.gen)
            cmd[idx] = U[:, 0]
            self.U[idx] = torch.cat([U[:, 1:], U[:, -1:]], dim=1)
        self.u_prev = cmd
        return cmd.cpu().numpy()

    def _ctx(self, phase, ids, idx):
        if phase == "walk":
            pose = torch.tensor([self.env[i].pose for i in ids], dtype=torch.float32, device=self.device)
            return {"map": self.maps[idx], "map_origin": self.map_origin[idx], "cell": 0.05, "pose": pose}
        legs = [self.env[i].legs[0] for i in ids]
        return {
            "leg_end": torch.tensor([g.end for g in legs], dtype=torch.float32, device=self.device),
            "leg_dir": torch.tensor([(np.cos(g.heading), np.sin(g.heading)) for g in legs], dtype=torch.float32, device=self.device),
            "leg_yaw": torch.tensor([g.yaw for g in legs], dtype=torch.float32, device=self.device),
            "turn": torch.tensor([float(g.turn) for g in legs], device=self.device),
        }

    def _push_checks(self, i, r, b):
        s, prm, dt = self.env[i], self.prm, self.prm.dt
        g = s.legs[0]
        remain, lane, yaw = self._leg_errors(g, b)
        if g.turn:
            remain, lane = (0.0 if yaw < prm.turn_done else 1.0), s.start_err[0]  # done by yaw; no line to keep
        if remain < prm.leg_end_tol:  # leg done
            if g.final:
                s.phase = "hold"
                self.U[i] = 0.0
            else:
                s.phase = "plan"
            return
        head = r[:2] + prm.head_reach * np.array([np.cos(r[2]), np.sin(r[2])])
        n = np.array([np.cos(s.pose[2]), np.sin(s.pose[2])])  # inward normal of the pushed face (box yaw + k 90 deg)
        n = _rotate(n, b[2] - s.pose_box_yaw)  # the face turns with the box
        face_c = b[:2] - prm.box_half * n
        head_off = abs((head - face_c) @ np.array([-n[1], n[0]]))  # along the face, from its center
        head_gap = (face_c - head) @ n  # > 0: head behind the face
        lost = lane - s.start_err[0] > prm.lost_lane or yaw - s.start_err[1] > prm.lost_yaw or head_off > prm.lost_head or head_gap > prm.lost_head
        s.t_lost = s.t_lost + dt if lost else 0.0
        if np.hypot(*(b[:2] - s.progress_box)) > 0.01:
            s.progress_box, s.t_progress = np.array(b[:2], float), s.t
        if s.t_lost >= prm.lost_time or s.t - s.t_progress >= prm.stuck_time:
            s.phase = "plan"

