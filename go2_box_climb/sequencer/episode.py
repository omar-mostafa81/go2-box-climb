"""One full-task episode, independent of the simulator: used by scripts/full_task/run_task.py (Isaac Lab) and
scripts/sim2sim/run_task_mujoco.py (MuJoCo), so both run the same skills, sequencer, starts and trial log.

    sample_start(rng)        the random robot and box start of an episode (the n-th draw is episode n)
    hard_jump_start(rng)     --hard: the walk to the jump start ends off its target
    box_log_fields(state)    the start columns of the trial log
    Episode(env_id, args, value_model)   skills + sequencer + bookkeeping; the runner calls start(), step_status()
                             once per policy step, skill.act(), and advances Episode.t by POLICY_DT
``args`` needs: push, jump, sequencer, hard, seed, top_box, max_time, jump1_policy, jump2_policy, double_policy,
downbox_policy (run_task.py's command-line options).
"""

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import append_trial_log
from go2_box_climb.common.skill import SkillStatus
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.reposition import RepositionSkill, down_start_waypoints, jump_start_waypoints, top_start_waypoints
from go2_box_climb.skills.reposition.reposition_skill import BACK_OFF_DISTANCE, box_heading, yaw_of

from .fixed import BOX_TARGET, FixedSequencer
from .value import ValueSequencer

# Start poses: the envelope of the platform push scenarios A-E (box), and around the default start (robot)
BOX_START = {"x": (1.0, 1.4), "y": (-0.5, 0.5), "yaw_deg": (-60.0, 60.0)}
ROBOT_START = {"x": (-0.5, 0.2), "y": (-0.5, 0.5), "yaw_deg": (-45.0, 45.0)}
MIN_CLEARANCE = 0.45  # robot base to the nearest point of the box outline at the start [m]
HARD_OFFSET = {"along": (-0.15, 0.10), "side": (-0.20, 0.20), "yaw": (-np.deg2rad(20.0), np.deg2rad(20.0))}

JUMP_STARTS: list[dict] = []  # the robot's state each time a climb starts -> jump_starts.npz


def yaw_quat(yaw: float) -> list[float]:
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def box_outline_distance(p: np.ndarray, box_xy: np.ndarray, box_yaw: float) -> float:
    """Distance from point p (2,) to the box outline (0 inside) [m]."""
    c, s = np.cos(box_yaw), np.sin(box_yaw)
    d = p - box_xy
    local = np.abs([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) - np.array(C.BOX_SIZE[:2]) / 2
    return float(np.hypot(*np.maximum(local, 0.0)))


def sample_start(rng: np.random.Generator):
    """(robot x, y, yaw), (box x, y, yaw) with the robot clear of the box."""
    u = lambda r: rng.uniform(*r)  # noqa: E731
    while True:
        box = (u(BOX_START["x"]), u(BOX_START["y"]), np.deg2rad(u(BOX_START["yaw_deg"])))
        robot = (u(ROBOT_START["x"]), u(ROBOT_START["y"]), np.deg2rad(u(ROBOT_START["yaw_deg"])))
        if box_outline_distance(np.array(robot[:2]), np.array(box[:2]), box[2]) >= MIN_CLEARANCE:
            return robot, box


def box_log_fields(state: TaskState) -> dict:
    """The box placement vs the platform and the target, for the trial log."""
    byaw = yaw_of(state.box_quat)
    folded = (byaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # square box: the same every 90 deg
    half_x = C.BOX_SIZE[0] / 2 * abs(np.cos(folded)) + C.BOX_SIZE[1] / 2 * abs(np.sin(folded))
    return {"box_gap": round(C.PLATFORM_FRONT_X - (state.box_pos[0] + half_x), 4),
            "box_offset_y": round(state.box_pos[1] - BOX_TARGET[1], 4), "box_yaw": round(float(folded), 4),
            "robot_x": round(state.base_pos[0], 4), "robot_y": round(state.base_pos[1], 4),
            "robot_yaw": round(yaw_of(state.base_quat), 4)}


def hard_jump_start(rng: np.random.Generator):
    """jump_start_waypoints with the final pose moved by a random HARD_OFFSET (box-frame along/side, heading)."""

    def waypoints(state: TaskState):
        wps = jump_start_waypoints(state)
        x, y, yaw = wps[-1]
        a, sd, dyaw = (rng.uniform(*HARD_OFFSET[k]) for k in ("along", "side", "yaw"))
        psi = box_heading(state.box_quat)  # the offset follows the box's axes
        wps[-1] = (x - a * np.cos(psi) - sd * np.sin(psi), y - a * np.sin(psi) + sd * np.cos(psi), yaw + dyaw)
        return wps

    return waypoints


class Episode:
    """One robot's skills, sequencer and the bookkeeping of its current episode."""

    def __init__(self, env_id: int, args, value_model=None):
        from go2_box_climb.skills.jump.jump_from_scratch.jump_skill import JumpScratchSkill
        from go2_box_climb.skills.jump.jump_from_tracking.jump_skill import JumpTrackingSkill
        from go2_box_climb.skills.locomotion import WalkSkill
        from go2_box_climb.skills.push.config import TOP_BOX_PARAMS
        from go2_box_climb.skills.push.push_skill import PushSkill
        from go2_box_climb.skills.push_mppi.push_skill import PushMPPISkill, preset_config

        self.env_id, self.args = env_id, args
        self.skills = {
            "push": (PushSkill(BOX_TARGET, seed=args.seed + env_id) if args.push == "mppi"
                     else PushMPPISkill(config=preset_config(args.push, goal=BOX_TARGET))),
            "reposition_jump": RepositionSkill(WalkSkill(), hard_jump_start(np.random.default_rng(args.seed + 1000 + env_id))
                                               if args.hard else jump_start_waypoints, name="reposition_jump", back_off=BACK_OFF_DISTANCE),
            "reposition_down": RepositionSkill(WalkSkill(), down_start_waypoints, name="reposition_down"),
            "jump_down": JumpScratchSkill("downbox", args.downbox_policy),
        }
        if args.jump == "to":
            self.skills["jump_ground_box"] = JumpTrackingSkill("ground_to_box", policy_path=args.jump1_policy)
            self.skills["jump_box_platform"] = JumpTrackingSkill("box_to_platform", policy_path=args.jump2_policy)
        else:
            self.skills["jump_double"] = JumpScratchSkill("double", args.double_policy)
        if args.top_box:
            self.skills["reposition_top"] = RepositionSkill(WalkSkill(), top_start_waypoints, name="reposition_top")
            self.skills["push_top"] = PushSkill(C.TOP_BOX_TARGET, params=TOP_BOX_PARAMS, seed=args.seed + env_id,
                                                box="top_box", name="push_top")
        self.seq = (ValueSequencer(args.jump, value_model, top_box=args.top_box) if args.sequencer == "value"
                    else FixedSequencer(args.jump, top_box=args.top_box))
        self.number, self.pending, self.t = -1, None, 0.0

    def prefix(self) -> str:
        return f"[env {self.env_id} ep {self.number}] "

    def start(self, number: int, state: TaskState) -> None:
        self.number, self.t, self.history, self.attempt = number, 0.0, [], 0
        self.key = None
        state.time = 0.0  # the episode clock restarts (the state may carry the previous episode's)
        self._next(state, last=None, success=False, reason="")

    def _next(self, state, last, success, reason) -> None:
        self.key = self.seq.next_skill(last, success, reason, prefix=self.prefix(), state=state)
        if self.key is not None:
            self.skill, self.skill_t0, self.just_started = self.skills[self.key], self.t, True
            self.start_fields = box_log_fields(state)
            self.skill.reset(state)
            self.history.append(self.key)
            if self.key in ("jump_ground_box", "jump_double"):  # where the climb really starts (jump training uses them)
                JUMP_STARTS.append({"joint_pos": np.asarray(state.joint_pos, float), "joint_vel": np.asarray(state.joint_vel, float),
                                    "base_z": float(state.base_pos[2]), "base_quat": np.asarray(state.base_quat, float),
                                    "base_lin_vel": np.asarray(state.base_lin_vel, float),
                                    "base_ang_vel": np.asarray(state.base_ang_vel, float)})

    def step_status(self, state: TaskState, trials_path: str) -> None:
        """Judge the running skill (not right after it started) and move on when it ends."""
        if self.just_started:
            self.just_started = False
            return
        status = self.skill.status(state)
        if status == SkillStatus.RUNNING:
            return
        ok = status == SkillStatus.SUCCESS
        reason = getattr(self.skill, "end_reason", "") or ("success" if ok else "failure")
        dur = self.t - self.skill_t0
        moved = f", box moved {self.skill.box_moved[0]:.1f} cm / {self.skill.box_moved[1]:.1f} deg" if hasattr(self.skill, "box_moved") else ""
        print(f"{self.prefix()}{self.key}: {status.value.upper()} ({reason}) after {dur:.1f} s{moved}", flush=True)
        a = self.args
        append_trial_log(trials_path, {"skill": self.key, "variant": f"{a.push}+{a.jump}+{a.sequencer}",
                                       "trial_id": f"{self.number}-{self.attempt}", "success": int(ok),
                                       "duration_s": round(dur, 2), "failure_reason": "" if ok else reason,
                                       **self.start_fields})
        self.attempt += 1
        self.end = f"{self.key}:{reason}"
        self._next(state, last=self.key, success=ok, reason=reason)

    def over(self) -> bool:
        return self.key is None or self.t >= self.args.max_time
