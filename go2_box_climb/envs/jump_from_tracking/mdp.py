"""Custom pieces of the jump-tracking environment (Isaac-dependent).

    JumpReferenceCommand   holds the reference, places robot and box at every reset
                           (random start conditions from common/constants.py), and
                           remembers each robot's start pose (the reference's anchor)
                           and the state of its one jump (real jump, landing; landing.py)
    jump_obs               the policy observation (built by the Isaac-free observation.py)
    track_* rewards        closeness to the reference at the current time
    success_after_jump     the success bonus, paid only after a real jump (landing.py;
                           training rules "jump", the default)
    JumpSuccess            success termination (conditions held for JUMP_SUCCESS_SETTLE_S)
    open_loop_actions      actions that just replay the reference's joint angles (checks)

Time. The reference time of an env is ``episode_length_buf * step_dt``: 0 right after
a reset, and the time of the current state when rewards and terminations are computed
(Isaac Lab counts the step before computing them). Training therefore starts every
episode at reference time 0 (``init_at_random_ep_len=False`` in train.py).
"""

from collections.abc import Sequence
from dataclasses import MISSING

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass

from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.skills.jump.jump_from_tracking.checks import (
    FEET_ON_TARGET_DEFAULT,
    feet_on_start,
    feet_on_target,
    settle_steps,
    success_now,
)
from go2_box_climb.skills.jump.jump_from_tracking.jump_math import quat_angle, quat_from_yaw, quat_mul, tilt_between, yaw_of
from go2_box_climb.skills.jump.jump_from_tracking.landing import (
    JumpState,
    check_rules,
    feet_moved_cost,
    front_leg_errors,
    landing_joint_targets,
    update_feet_down,
    update_front_landing,
    update_jump,
    update_rear_hop,
)
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import flight_pose_score
from go2_box_climb.skills.jump.jump_from_tracking.observation import jump_observation
from go2_box_climb.skills.jump.jump_from_tracking.reference import Anchor, ReferenceSample, load_reference
from go2_box_climb.skills.jump.jump_from_tracking.start import reference_state, sample_start

from go2_box_climb.skills.jump.jump_from_scratch.s2r import ActionDelay

from .stress import add_obs_noise

FOOT_RADIUS = go2_geometry().foot_radius  # [m], from the Go2 USD (rule 13)

FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")  # same order as common/formats.py FEET


def _t(x):
    return x.torch if hasattr(x, "torch") else x


# =============================================================================
# Command: the reference, the start conditions and the anchor
# =============================================================================


class JumpReferenceCommand(CommandTerm):
    """The jump reference of every env, anchored to that env's start pose.

    ``command`` is the phase (time / reference duration), one number per env.
    Each reset (= each new jump attempt) draws new start conditions for the box and the
    robot (skills/jump/jump_from_tracking/start.py, ranges from common/constants.py),
    puts them into the simulation, and places the reference from the robot's start to the
    actual landing target (reference.py, "Anchoring").
    """

    cfg: "JumpReferenceCommandCfg"

    def __init__(self, cfg: "JumpReferenceCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.box = env.scene[cfg.box_name]
        self.track = load_reference(cfg.jump, cfg.reference_path, device=self.device)
        self.walk_bank = None  # recorded climb starts (cfg.walk_starts): joints, height, tilt as after walking
        if cfg.walk_starts:
            import numpy as np

            b = np.load(cfg.walk_starts)
            q = torch.as_tensor(b["base_quat"], dtype=torch.float32, device=self.device)
            tilt = quat_mul(quat_from_yaw(-yaw_of(q)), q)  # heading removed: only roll and pitch are kept
            self.walk_bank = {"joint_pos": torch.as_tensor(b["joint_pos"], dtype=torch.float32, device=self.device),
                              "joint_vel": torch.as_tensor(b["joint_vel"], dtype=torch.float32, device=self.device),
                              "base_z": torch.as_tensor(b["base_z"], dtype=torch.float32, device=self.device), "tilt": tilt}
        n = self.num_envs
        # where the reference is placed in each env's current attempt (reference.py, "Anchoring")
        self.start_xy = torch.zeros(n, 2, device=self.device)
        self.start_yaw = torch.zeros(n, device=self.device)
        self.target_xy = torch.zeros(n, 2, device=self.device)
        self.target_yaw = torch.zeros(n, device=self.device)
        # start conditions of the current attempt (env frame), kept for the evaluation logs
        self.box_gap = torch.zeros(n, device=self.device)
        self.box_offset_y = torch.zeros(n, device=self.device)
        self.box_yaw = torch.zeros(n, device=self.device)
        self.start_distance = torch.zeros(n, device=self.device)
        # reference time at which the current attempt started (> 0: started part-way, training only)
        self.t0 = torch.zeros(n, device=self.device)
        # stress test: when this attempt's one push comes, and whether it came already
        self.push_time = torch.zeros(n, device=self.device)
        self.pushed = torch.ones(n, dtype=torch.bool, device=self.device)
        # the attempt's one jump (landing.py), per env; updated once per policy step (_update_jump)
        self.jump = JumpState(n, self.device)
        self._jump_step = -1  # common_step_counter of the last update
        # training rules "landing" only (landing.update_front_landing): in_flight, jumped, landed (N,), touched (N, 4)
        self.rules = check_rules(cfg.rules)
        self.landing_flags = [torch.zeros(n, dtype=torch.bool, device=self.device) for _ in range(3)]
        self.landing_flags.append(torch.zeros(n, 4, dtype=torch.bool, device=self.device))
        # feet stay where they land (landing.update_feet_down): recorded since the robot's front landing, and where
        self.foot_down = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
        self.foot_down_xy = torch.zeros(n, 4, 2, device=self.device)
        self.feet_sensor = SceneEntityCfg(cfg.contact_sensor_name, body_names=list(FEET), preserve_order=True)
        self.feet_sensor.resolve(env.scene)
        sensor = env.scene.sensors[cfg.contact_sensor_name]
        every_body = sensor.find_bodies(".*", preserve_order=True)[0]  # the sensor covers every robot part
        self.other_sensor_ids = [i for i in every_body if i not in set(self.feet_sensor.body_ids)]
        self.feet_bodies = self.robot.find_bodies(list(FEET), preserve_order=True)[0]
        self.final_joint_pos = self.track.joint_pos[-1]  # (12,) the reference's final (standing) pose
        self.metrics["error_joint_pos"] = torch.zeros(n, device=self.device)
        self.metrics["error_base_pos"] = torch.zeros(n, device=self.device)
        self.metrics["randomization"] = torch.zeros(n, device=self.device)  # curriculum scale (0..1) in use

    def __str__(self) -> str:
        return (
            f"JumpReferenceCommand: jump {self.cfg.jump}, reference {self.cfg.reference_path or 'references/'}, "
            f"{self.track.num_samples} samples, {self.track.duration:.2f} s"
        )

    # --- reference time and targets ---------------------------------------------

    def time(self) -> torch.Tensor:
        """(N,) reference time of each env [s] (see the module docstring), plus the start time t0."""
        return self._env.episode_length_buf.float() * self._env.step_dt + self.t0

    def randomization_scale(self) -> float:
        """Curriculum: 0 (nominal starts) before the ramp, growing linearly to 1 (full ranges) at its end."""
        ramp = self.cfg.randomization_ramp_steps
        if ramp is None:
            return 1.0
        start, end = ramp
        return float(min(max((self._env.common_step_counter - start) / max(end - start, 1), 0.0), 1.0))

    @property
    def anchor(self) -> Anchor:
        return Anchor(self.start_xy, self.start_yaw, self.target_xy, self.target_yaw)

    def targets(self, lookahead: float = 0.0) -> ReferenceSample:
        """Anchored reference values at time() + lookahead (env frame)."""
        return self.track.at_anchored(self.time() + lookahead, self.anchor)

    def _update_jump(self) -> None:
        """Advance the jump state (landing.py) by this policy step, once per step whoever asks first
        (a reward, or _update_command at the end of the step)."""
        step = self._env.common_step_counter
        if step == self._jump_step:
            return
        self._jump_step = step
        sensor = self._env.scene.sensors[self.feet_sensor.name]
        touching = torch.linalg.norm(_t(sensor.data.net_forces_w), dim=-1) > self.cfg.foot_contact_force
        foot_contact = touching[:, self.feet_sensor.body_ids]
        other_contact = touching[:, self.other_sensor_ids].any(dim=-1)
        origins = self._env.scene.env_origins
        feet = _t(self.robot.data.body_pos_w)[:, self.feet_bodies, :] - origins.unsqueeze(1)
        box_pos, box_quat = _t(self.box.data.root_pos_w) - origins, _t(self.box.data.root_quat_w)
        on_start = feet_on_start(self.cfg.jump, feet, box_pos, box_quat, FOOT_RADIUS)
        on_top = feet_on_target(self.cfg.jump, feet, box_pos, box_quat, FOOT_RADIUS)
        fresh = self._env.episode_length_buf > 0  # right after a reset the sensor still shows the previous attempt
        update_jump(self.jump, self.time(), foot_contact, other_contact, on_start, on_top, fresh)
        if self.rules == "landing":
            liftoff = self.track.front_liftoff_time
            update_front_landing(*self.landing_flags, self.time(), liftoff, foot_contact, on_top, fresh)
        landed = self.landing_flags[2] if self.rules == "landing" else self.jump.landed  # = front_landed()
        update_feet_down(self.foot_down, self.foot_down_xy, feet[..., :2], foot_contact, landed, fresh)

    def front_landed(self) -> torch.Tensor:
        """(N,) True once a front foot is down on the target top after a real jump (training rules "jump"),
        or after a flight whose every first touch was on the target top (rules "landing"; landing.py)."""
        self._update_jump()
        return self.landing_flags[2] if self.rules == "landing" else self.jump.landed

    def feet_down(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 4) bool and (N, 4, 2) [m, env frame]: the feet recorded since the robot's front landing
        (front_landed), and where each first touched down (landing.update_feet_down)."""
        self._update_jump()
        return self.foot_down, self.foot_down_xy

    def jump_broken(self) -> torch.Tensor:
        """(N,) True once the attempt has broken the jump rule (landing.py)."""
        self._update_jump()
        return self.jump.void

    def jump_state(self) -> JumpState:
        """The attempt's jump state (landing.JumpState), advanced to this policy step."""
        self._update_jump()
        return self.jump

    def jump_ok(self) -> torch.Tensor:
        """(N,) True once the attempt has made a real jump: all four feet came down on the target top (landing.py)."""
        self._update_jump()
        return self.jump.ok()

    def joint_targets(self) -> torch.Tensor:
        """(N, 12) joint angles the policy is rewarded for: the reference's, except that with
        ``calm_front_landing`` the front legs are asked for the final pose once they are down."""
        q = self.targets().joint_pos
        if not self.cfg.calm_front_landing:
            return q
        return landing_joint_targets(q, self.final_joint_pos, self.front_landed())

    @property
    def command(self) -> torch.Tensor:
        return (self.time() / self.track.duration).clamp(0.0, 1.0).unsqueeze(-1)

    # --- reset: start conditions --------------------------------------------------

    def _resample_command(self, env_ids: Sequence[int]):
        """Called at every reset: draw new start conditions (start.py) and put robot and box there.

        With probability ``rsi_prob`` the attempt starts part-way through the jump (reference
        state initialization, training only): at a random reference time t0, in the reference's
        state at t0 including its velocities, lifted by ``rsi_lift`` so it never starts inside
        the box. The others start at t0 = 0, standing still in the reference's first pose.
        """
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(ids)
        if n == 0:
            return
        scale = self.randomization_scale() * self.cfg.range_scale
        s = sample_start(
            self.cfg.jump, self.track, n, self.device, scale=scale, robot_lateral=self.cfg.robot_lateral,
            jump2_box=self.cfg.jump2_box, jump2_shift=self.cfg.jump2_shift,
        )
        t0 = torch.zeros(n, device=self.device)
        if self.cfg.rsi_prob > 0:
            use = torch.rand(n, device=self.device) < self.cfg.rsi_prob
            t0 = torch.where(use, torch.rand(n, device=self.device) * self.track.duration, t0)
        st = reference_state(self.track, s.anchor, t0)
        pos = st.base_pos.clone()
        pos[:, 2] += (t0 > 0).float() * self.cfg.rsi_lift
        # some attempts start from a recorded stance after walking (cfg.walk_starts), not the plan's first pose
        if self.walk_bank is not None and self.cfg.walk_start_prob > 0:
            use = (t0 == 0) & (torch.rand(n, device=self.device) < self.cfg.walk_start_prob)
            k = torch.randint(len(self.walk_bank["base_z"]), (n,), device=self.device)
            u = use.unsqueeze(-1)
            st.joint_pos = torch.where(u, self.walk_bank["joint_pos"][k], st.joint_pos)
            st.joint_vel = torch.where(u, self.walk_bank["joint_vel"][k], st.joint_vel)
            pos[:, 2] = torch.where(use, self.walk_bank["base_z"][k], pos[:, 2])
            st.base_quat = torch.where(u, quat_mul(quat_from_yaw(s.robot_yaw), self.walk_bank["tilt"][k]), st.base_quat)
        # stress test (stress.py): imperfect starts, as after a real push
        if self.cfg.start_joint_noise > 0:
            a = self.cfg.start_joint_noise
            limits = _t(self.robot.data.soft_joint_pos_limits)[ids]
            noisy = st.joint_pos + (2.0 * torch.rand_like(st.joint_pos) - 1.0) * a
            st.joint_pos = torch.clamp(noisy, limits[..., 0], limits[..., 1])
        if self.cfg.start_speed > 0:
            v = self.cfg.start_speed
            st.lin_vel = st.lin_vel.clone()
            st.lin_vel[:, :2] += (2.0 * torch.rand(n, 2, device=self.device) - 1.0) * v

        origins = self._env.scene.env_origins[ids]
        zeros6 = torch.zeros(n, 6, device=self.device)
        self.box.write_root_pose_to_sim_index(root_pose=torch.cat((s.box_pos + origins, s.box_quat), dim=-1), env_ids=ids)
        self.box.write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=ids)
        self.robot.write_root_pose_to_sim_index(root_pose=torch.cat((pos + origins, st.base_quat), dim=-1), env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.cat((st.lin_vel, st.ang_vel), dim=-1), env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=st.joint_pos, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=st.joint_vel, env_ids=ids)
        # hold the start pose until the first action arrives
        self.robot.set_joint_position_target_index(target=st.joint_pos, env_ids=ids)
        self.t0[ids] = t0
        self.metrics["randomization"][ids] = scale

        # the reference is placed for this attempt: from the robot's start to the actual landing target
        self.start_xy[ids] = s.anchor.start_xy
        self.start_yaw[ids] = s.anchor.start_yaw
        self.target_xy[ids] = s.anchor.target_xy
        self.target_yaw[ids] = s.anchor.target_yaw
        self.box_gap[ids], self.box_offset_y[ids], self.box_yaw[ids] = s.box_gap, s.box_offset_y, s.box_yaw
        self.start_distance[ids] = s.start_distance
        self.jump.reset(ids, t0, self.track.flight_start_time, self.track.landing_time)
        for flag in self.landing_flags:  # rules "landing": False at every reset, also part-way starts
            flag[ids] = False
        self.foot_down[ids] = False
        if self.cfg.push_speed > 0:  # stress test: one push at a random time before the planned landing
            self.push_time[ids] = t0 + torch.rand(n, device=self.device) * (self.track.landing_time - t0).clamp(min=0.0)
            self.pushed[ids] = False

    def _update_command(self):
        """Every step: keep the jump state current even if no reward asked for it. Stress test only: give
        each attempt its one push (a sudden horizontal velocity change) when it is due."""
        self._update_jump()
        if self.cfg.push_speed <= 0:
            return
        # not in the step of a reset itself: the robot's velocity data is only fresh after one physics step
        due = ~self.pushed & (self.time() >= self.push_time) & (self._env.episode_length_buf > 0)
        if not due.any():
            return
        ids = due.nonzero().squeeze(-1)
        angle = torch.rand(len(ids), device=self.device) * 2.0 * torch.pi  # random horizontal direction
        vel = _t(self.robot.data.root_vel_w)[ids].clone()  # (lin, ang), world frame
        vel[:, 0] += self.cfg.push_speed * torch.cos(angle)
        vel[:, 1] += self.cfg.push_speed * torch.sin(angle)
        self.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        self.pushed[ids] = True

    def _update_metrics(self):
        """Add up the tracking errors of this step (turned into per-episode means in reset).

        The joint error is measured against what the policy is rewarded for (joint_targets).
        """
        ref = self.targets()
        q = _t(self.robot.data.joint_pos)
        p = _t(self.robot.data.root_pos_w) - self._env.scene.env_origins
        self.metrics["error_joint_pos"] += torch.linalg.norm(q - self.joint_targets(), dim=-1)
        self.metrics["error_base_pos"] += torch.linalg.norm(p - ref.base_pos, dim=-1)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        # The metrics hold sums over the episode's steps: divide by the episode length so the
        # logged values (Metrics/jump_reference/...) are mean errors per step [rad, m], whether the
        # attempt lasted 0.5 s or 3 s. (episode_length_buf is set to 0 only after this reset.)
        ids = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        steps = self._env.episode_length_buf[ids].float().clamp(min=1.0)
        for name in ("error_joint_pos", "error_base_pos"):  # ("randomization" is a value, not a sum)
            self.metrics[name][ids] = self.metrics[name][ids] / steps
        return super().reset(env_ids)


@configclass
class JumpReferenceCommandCfg(CommandTermCfg):
    class_type: type = JumpReferenceCommand
    asset_name: str = "robot"
    box_name: str = "box"
    jump: str = MISSING  # "ground_to_box" or "box_to_platform"
    reference_path: str | None = None  # None = the final file in references/
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # only at resets (each reset = new attempt)
    rsi_prob: float = 0.0  # share of attempts that start part-way through the jump (training only)
    rsi_lift: float = 0.02  # those are placed this much higher [m], so they never start inside the box
    walk_starts: str | None = None  # .npz of recorded climb starts (run_task.py jump_starts.npz); training only
    walk_start_prob: float = 0.0  # share of attempts (from t0 = 0) that start from one of them
    randomization_ramp_steps: tuple[int, int] | None = None  # curriculum (env steps); None = full ranges always
    # stress test only (stress.py; set by JumpTrackEnvCfg.stress_mode), the defaults change nothing
    range_scale: float = 1.0  # start/box ranges x this (> 1 = wider than the shared ranges)
    robot_lateral: float = 0.0  # robot off the middle of the box face, +- this [m] (jump 1)
    jump2_shift: float | None = None  # jump 2's start moved +- this along x [m]; None = JUMP2_START_SHIFT (jump 2)
    start_joint_noise: float = 0.0  # start joint angles +- this off the reference's first pose [rad]
    start_speed: float = 0.0  # start velocity +- this in x and y [m/s]
    push_speed: float = 0.0  # one push of this size [m/s], random direction, before the planned landing
    # jump chain only (scripts/jump_from_tracking/chain.py): jump 1's box where jump 2 needs it (start.sample_start)
    jump2_box: bool = False
    # calm landing (landing.py): once the front feet are down again, front legs -> final pose
    calm_front_landing: bool = True
    rules: str = "jump"  # training rules (landing.RULES): what the landing rewards need; set by env cfg set_rules()
    contact_sensor_name: str = "contact_forces"
    foot_contact_force: float = 1.0  # [N] a foot counts as touching above this force


def reference_term(env: ManagerBasedRLEnv, command_name: str) -> JumpReferenceCommand:
    return env.command_manager.get_term(command_name)


# =============================================================================
# Observation
# =============================================================================


def jump_obs(env: ManagerBasedRLEnv, command_name: str, noise: dict[str, float] | None = None) -> torch.Tensor:
    """The full policy observation (layout in skills/jump/jump_from_tracking/observation.py).

    ``noise`` (stress test only): uniform sensor noise per observation part (stress.add_obs_noise).
    """
    cmd = reference_term(env, command_name)
    robot, box = cmd.robot, cmd.box
    origins = env.scene.env_origins
    obs = jump_observation(
        track=cmd.track,
        time=cmd.time(),
        anchor=cmd.anchor,
        base_pos=_t(robot.data.root_pos_w) - origins,
        base_quat=_t(robot.data.root_quat_w),
        base_lin_vel=_t(robot.data.root_lin_vel_w),
        base_ang_vel=_t(robot.data.root_ang_vel_w),
        joint_pos=_t(robot.data.joint_pos),
        joint_vel=_t(robot.data.joint_vel),
        last_action=env.action_manager.action,
        box_pos=_t(box.data.root_pos_w) - origins,
        box_quat=_t(box.data.root_quat_w),
    )
    return add_obs_noise(obs, noise) if noise else obs


# =============================================================================
# Rewards (tracking: exp(-error^2 / std^2), 1 = perfect)
# =============================================================================


def track_joint_pos_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Joint angles close to the reference (sum of squared errors over the 12 joints).

    With the calm landing, the front legs' targets become the final pose once the front feet are down.
    """
    target = reference_term(env, command_name).joint_targets()
    err = torch.sum(torch.square(_t(env.scene["robot"].data.joint_pos) - target), dim=-1)
    return torch.exp(-err / std**2)


def front_legs_hold_after_landing(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Calm landing, scored per front leg (landing.py): 0 until the front feet are down, then the
    mean over FL and FR of exp(-e^2 / std^2), e = that leg's joint error to the final pose [rad]."""
    cmd = reference_term(env, command_name)
    err = front_leg_errors(_t(env.scene["robot"].data.joint_pos), cmd.final_joint_pos)
    score = torch.exp(-torch.square(err) / std**2).mean(dim=-1)
    return torch.where(cmd.front_landed(), score, torch.zeros_like(score))


def track_base_height_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Base height close to the reference."""
    ref = reference_term(env, command_name).targets()
    z = _t(env.scene["robot"].data.root_pos_w)[:, 2]
    return torch.exp(-torch.square(z - ref.base_pos[:, 2]) / std**2)


def track_base_xy_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Horizontal base position close to the (anchored) reference."""
    ref = reference_term(env, command_name).targets()
    xy = _t(env.scene["robot"].data.root_pos_w)[:, :2] - env.scene.env_origins[:, :2]
    return torch.exp(-torch.sum(torch.square(xy - ref.base_pos[:, :2]), dim=-1) / std**2)


def track_base_orientation_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Base orientation close to the (anchored) reference (rotation angle between them)."""
    ref = reference_term(env, command_name).targets()
    angle = quat_angle(_t(env.scene["robot"].data.root_quat_w), ref.base_quat)
    return torch.exp(-torch.square(angle) / std**2)


def track_flight_pose_exp(env: ManagerBasedRLEnv, command_name: str, std_pitch: float, std_rear: float) -> torch.Tensor:
    """The flight look (motion_check.flight_pose_score; train.py --flight_pose): in the plan's flight, body
    pitch and rear thigh/calf angles close to the plan at the same time; 0 outside the flight."""
    cmd = reference_term(env, command_name)
    data = env.scene["robot"].data
    return flight_pose_score(cmd.time(), cmd.track, _t(data.root_quat_w), _t(data.joint_pos), std_pitch, std_rear)


def track_foot_contact(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float = 1.0
) -> torch.Tensor:
    """Fraction of feet whose contact (force > threshold) matches the reference's plan, in [0, 1]."""
    ref = reference_term(env, command_name).targets()
    f = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids, :]
    contact = (torch.linalg.norm(f, dim=-1) > threshold).float()
    return 1.0 - torch.mean(torch.abs(contact - ref.foot_contact), dim=-1)


def feet_planted(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, std: float, threshold: float = 1.0
) -> torch.Tensor:
    """(N,) in [0, 1]: the feet that touch something (force > threshold) stand still.

    Each touching foot scores exp(-v^2 / std^2), v its horizontal speed [m/s]; the result is the
    mean over the touching feet, and 1 when no foot touches. So touching down neither earns nor
    costs anything, only sliding costs: no reason to touch down early, and none to avoid landing.
    """
    f = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids, :]
    contact = torch.linalg.norm(f, dim=-1) > threshold
    data = env.scene[asset_cfg.name].data
    vel = getattr(data, "body_link_lin_vel_w", None)
    vel = _t(vel if vel is not None else data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    score = torch.exp(-torch.sum(torch.square(vel), dim=-1) / std**2)
    n = contact.float().sum(dim=-1)
    mean = torch.where(contact, score, torch.zeros_like(score)).sum(dim=-1) / n.clamp(min=1.0)
    return torch.where(n > 0, mean, torch.ones_like(mean))


def feet_moved_after_landing(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """(N,) cost in [0, 1], use with a negative weight (landing.feet_moved_cost): from the robot's
    front landing on (front_landed), how far the feet have moved horizontally from where they first
    touched down since;
    a step and a slide both count, a foot that stays where it came down costs nothing."""
    cmd = reference_term(env, command_name)
    down, down_xy = cmd.feet_down()
    feet = _t(cmd.robot.data.body_pos_w)[:, cmd.feet_bodies, :2] - env.scene.env_origins[:, :2].unsqueeze(1)
    return feet_moved_cost(down, down_xy, feet, std)


def success_after_jump(env: ManagerBasedRLEnv, command_name: str, term_key: str = "success") -> torch.Tensor:
    """(N,) 1 when the attempt succeeds (the shared success rule, termination ``term_key``) after a real
    jump (landing.py), else 0. Ending up on the target any other way (a step-up, a crawl) earns nothing."""
    done = env.termination_manager.get_term(term_key)
    return (done & reference_term(env, command_name).jump_ok()).float()


def feet_on_target_after_landing(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Fraction of feet on the target surface (checks.py), counted only from the planned landing time on."""
    cmd = reference_term(env, command_name)
    origins = env.scene.env_origins
    feet = _t(cmd.robot.data.body_pos_w)[:, asset_cfg.body_ids, :] - origins.unsqueeze(1)
    box_pos = _t(cmd.box.data.root_pos_w) - origins
    on = feet_on_target(cmd.cfg.jump, feet, box_pos, _t(cmd.box.data.root_quat_w), FOOT_RADIUS)
    landed = (cmd.time() >= cmd.track.landing_time).float()
    return on.float().mean(dim=-1) * landed


# =============================================================================
# Terminations
# =============================================================================


def far_from_reference(env: ManagerBasedRLEnv, command_name: str, max_distance: float) -> torch.Tensor:
    """Training only: the base is more than ``max_distance`` [m] from the (anchored) reference.

    Ends attempts that have given up on the jump (e.g. staying on the ground while the
    reference is in the air), so imitating the leg motion alone is not rewarded for long.
    Not used in evaluation, which judges with the shared jump rules only.
    """
    ref = reference_term(env, command_name).targets()
    p = _t(env.scene["robot"].data.root_pos_w) - env.scene.env_origins
    return torch.linalg.norm(p - ref.base_pos, dim=-1) > max_distance


def tilt_off_reference(env: ManagerBasedRLEnv, command_name: str, max_angle: float) -> torch.Tensor:
    """Training only (train.py --tilt_stop): the body is tilted more than ``max_angle`` [rad] away from the
    reference's tilt at the same time (roll and pitch together, heading ignored: jump_math.tilt_between).

    Measured against the plan, not against level: the plan itself pitches about 34 deg nose-up at
    take-off. Ends attempts whose body rotation leaves the plan (e.g. no nose-up at take-off, then a
    nose-down dive in the flight), so such a take-off stops paying at once, as for the jump rule.
    Not used in evaluation.
    """
    ref = reference_term(env, command_name).targets()
    return tilt_between(_t(env.scene["robot"].data.root_quat_w), ref.base_quat) > max_angle


class RearHopBeforeJump(ManagerTermBase):
    """Training only (train.py --rear_hop_stop): before the flight, both rear feet have been in the air while
    a front foot was down for more than ``max_air_s`` in total (landing.update_rear_hop).

    The plan keeps its rear feet down until its flight. A policy that hops its rear feet forward first
    (one did, 13-34 cm, even from the planned start) breaks no jump rule, because the front feet stay
    down; this stop ends such an attempt, as the jump-rule stop does for a full hop. Not used in evaluation.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.air = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.air[:] = 0.0
        else:
            self.air[torch.as_tensor(env_ids, device=self.air.device, dtype=torch.long)] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        threshold: float,
        max_air_s: float,
    ) -> torch.Tensor:
        jump = reference_term(env, command_name).jump_state()
        f = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids, :]
        contact = torch.linalg.norm(f, dim=-1) > threshold
        before = (env.episode_length_buf > 0) & jump.grounded & ~jump.used  # this attempt's data, before the flight
        update_rear_hop(self.air, before, contact, env.step_dt)
        return self.air > max_air_s


def jump_rule_broken(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Training only: the attempt broke the jump rule (landing.py): a step-up or crawl, a hop
    before the jump, a first touch after the flight off the target top, a leg touching, or the
    feet not all down within the landing window.

    Such an attempt has lost the success bonus and the landing rewards already; ending it
    also takes away the tracking rewards it would still collect every step, so breaking the
    rule stops paying at once. Not used in evaluation, which judges with the shared jump
    rules only (and reports the jump rule separately).
    """
    return reference_term(env, command_name).jump_broken()


# =============================================================================
# Success termination
# =============================================================================


class JumpSuccess(ManagerTermBase):
    """True once the success conditions (checks.py) have held for JUMP_SUCCESS_SETTLE_S.

    It counts, per env, how many policy steps in a row the conditions held; the count
    restarts at every reset.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.params.get("asset_name", "robot")]
        self.box = env.scene[cfg.params.get("box_name", "box")]
        self.feet_ids, _ = self.robot.find_bodies(list(FEET), preserve_order=True)
        self.foot_radius = go2_geometry().foot_radius
        self.ok_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.needed = settle_steps()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.ok_steps[:] = 0
        else:
            self.ok_steps[torch.as_tensor(env_ids, device=self.ok_steps.device, dtype=torch.long)] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        jump: str,
        min_feet: int = FEET_ON_TARGET_DEFAULT,
        asset_name: str = "robot",
        box_name: str = "box",
        max_tilt: float = float(C.JUMP_SUCCESS_MAX_TILT),
    ) -> torch.Tensor:
        origins = env.scene.env_origins
        feet = _t(self.robot.data.body_pos_w)[:, self.feet_ids, :] - origins.unsqueeze(1)
        box_pos = _t(self.box.data.root_pos_w) - origins
        on = feet_on_target(jump, feet, box_pos, _t(self.box.data.root_quat_w), self.foot_radius)
        ok = success_now(_t(self.robot.data.root_quat_w), _t(self.robot.data.root_lin_vel_w), on, min_feet, max_tilt)
        # count in place (+1 if ok, back to 0 if not): a new tensor made under torch.inference_mode
        # (play.py / eval.py) could not be reset later outside it
        self.ok_steps.add_(1).mul_(ok.long())
        return self.ok_steps >= self.needed


# =============================================================================
# Open-loop replay of the reference (no policy): used to check a reference
# =============================================================================


def open_loop_actions(env: ManagerBasedRLEnv, command_name: str = "jump_reference") -> torch.Tensor:
    """Actions whose joint targets are the reference's joint angles at the next step.

    action = (q_ref(t + dt) - DEFAULT_JOINT_POS) / ACTION_SCALE, i.e. the PD motors simply try to
    follow the reference. Shows whether the reference works without any learning (usually not).
    """
    ref = reference_term(env, command_name).targets(lookahead=env.step_dt)
    q0 = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=ref.joint_pos.dtype, device=ref.joint_pos.device)
    return (ref.joint_pos - q0) / C.ACTION_SCALE


# =============================================================================
# Delayed joint targets (training: commands reach the motors 0-40 ms late, as for the RL jump)
# =============================================================================


class DelayedJointPositionAction(JointPositionAction):
    """Joint position targets that reach the motors ``delay_steps`` policy steps late (one delay per attempt,
    the default pose until then; the RL jump's ActionDelay)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.delay = None
        if tuple(cfg.delay_steps) != (0, 0):
            gen = torch.Generator(device=self.device).manual_seed(int(env.cfg.seed or 0) + 4)
            self.delay = ActionDelay(self._offset.expand(self.num_envs, -1).clone(), tuple(cfg.delay_steps), gen)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        if self.delay is not None:
            self._processed_actions = self.delay(self._processed_actions)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self.delay is not None:
            self.delay.reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_steps: tuple[int, int] = (0, 0)  # policy steps late, uniform per attempt
