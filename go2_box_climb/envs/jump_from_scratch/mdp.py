"""Isaac Lab terms of the from-scratch jump: start command and rule state, pair actions, observation, rewards, terminations."""

import math
import os
from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp import JointPositionActionCfg, randomize_rigid_body_material
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from go2_box_climb.common import constants as C
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.skills.jump.jump_from_scratch.checks import (
    CONTACT_FORCE, EVENTS, FEET, MIN_FLIGHT_STEPS, SETTLE_STEPS, Attempt, feet_raised, on_box, on_platform, success_now,
)  # fmt: skip
from go2_box_climb.skills.jump.jump_from_scratch.observation import (
    JUMP1_OBS_DIM, NEXT_BOX_X, OBS_DIM, PAIR_ACTION_DIM, expand_pair_actions, scratch_observation,
)  # fmt: skip
from go2_box_climb.skills.jump.jump_from_scratch.rotations import tilt_of
from go2_box_climb.skills.jump.jump_from_scratch.s2r import ActionDelay, InputHistory, add_input_noise, delay_max, draw_pose_bias
from go2_box_climb.skills.jump.jump_from_scratch.start import box_half_extent_x, sample_start, standing_base_height

FOOT_RADIUS = go2_geometry().foot_radius
# every link but the feet, each its own sensor filtered on the box and platform: PhysX filters one sensor body at a time
OTHER_LINKS = ("base", "Head_upper", "Head_lower") + tuple(
    f"{leg}_{part}" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")
)
DOWN_TARGET_AHEAD = 0.5  # [m] the way down ends on the ground this far beyond the box
# the way down's stand bar (README.md), read at import: base height band [m], calves off their straight limit [rad], tilt [deg]
STAND_MIN_Z = float(os.environ.get("JUMP_STAND_MIN_Z", "0.22"))
STAND_MAX_Z = float(os.environ.get("JUMP_STAND_MAX_Z", "0"))
CALF_MARGIN = float(os.environ.get("JUMP_STAND_CALF_MARGIN", "0"))
STAND_MAX_TILT = float(os.environ.get("JUMP_STAND_MAX_TILT", "0"))
print(f"[INFO] Way-down stand rule: base {STAND_MIN_Z} to {STAND_MAX_Z} m, calf margin {CALF_MARGIN} rad, "
      f"tilt max {STAND_MAX_TILT} deg; 0 = off", flush=True)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class JumpStartCommand(CommandTerm):
    """Puts robot and box at every reset (one attempt per episode) and keeps the attempt's rule state; the command is the clock."""

    cfg: "JumpStartCommandCfg"

    def __init__(self, cfg: "JumpStartCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.task = cfg.jump
        self.robot, self.box = env.scene[cfg.asset_name], env.scene[cfg.box_name]
        n, dev = self.num_envs, self.device
        # the spawner's boxes go to the envs round-robin, as Isaac Lab's sequential cloning assigns them
        sizes = torch.as_tensor(cfg.box_sizes or [tuple(C.BOX_SIZE)], dtype=torch.float32, device=dev)
        self.box_size = sizes[torch.arange(n, device=dev) % len(sizes)]
        self.box_gap, self.box_offset_y, self.box_yaw, self.start_yaw = (torch.zeros(n, device=dev) for _ in range(4))
        self.start_xy = torch.zeros(n, 2, device=dev)
        self.default_joint_pos = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float32, device=dev)
        self.feet_cfg = SceneEntityCfg(cfg.asset_name, body_names=list(FEET), preserve_order=True)
        self.feet_cfg.resolve(env.scene)
        self.feet_sensor_ids = env.scene.sensors["contact_forces"].find_bodies(list(FEET), preserve_order=True)[0]
        self.calf_ids = self.robot.find_joints(".*_calf_joint")[0]
        self.metrics["randomization"] = torch.zeros(n, device=dev)
        self.metrics["box_height_error"] = torch.zeros(n, device=dev)  # resting box center against its half height
        if self.task != "ground_to_box":  # the s2r read-backs, logged by the two-jump stages
            for k in ("gain_scale", "delay_steps", "bias_box_m", "bias_turn_deg"):
                self.metrics[k] = torch.full((n,), float(k == "gain_scale"), device=dev)
        # s2r draws from a generator of its own, so the start conditions draw as without them
        self.s2r_gen = torch.Generator(device=dev).manual_seed(int(env.cfg.seed or 0) + 3)
        self.box_bias, self.platform_bias = torch.zeros(n, 3, device=dev), torch.zeros(n, 2, device=dev)
        self.base_gains = None  # the actuators' own stiffness and damping, read at the first reset
        self.attempt = Attempt.zeros(n, dev)
        self.phase_step = -1  # common_step_counter of the last rule update
        self.ok_steps = torch.zeros(n, dtype=torch.long, device=dev)  # success conditions held, steps without a break
        self.now = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in EVENTS}
        self.ever = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in EVENTS}
        self.last = {k: torch.zeros(n, device=dev) for k in EVENTS}  # the previous attempt's events, for eval.py
        # one push per attempt (eval condition, variant dr) from a generator of its own, for the same reason
        self.push_on = cfg.push_speed > 0 or cfg.push_prob > 0
        if self.push_on:
            self.push_gen = torch.Generator(device=dev).manual_seed(int(env.cfg.seed or 0) + 1)
            self.push_at, self.push_dir = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
            self.push_v = torch.full((n,), float(cfg.push_speed), device=dev)
            self.pushed = torch.ones(n, dtype=torch.bool, device=dev)

    def __str__(self) -> str:
        return f"JumpStartCommand: task {self.task}, standing base height {standing_base_height():.3f} m"

    def jump2_now(self) -> torch.Tensor:
        """(N,) bool: past the first landing; jump 1 alone keeps its first clock and target."""
        j = self.attempt.jump1.jumped
        return torch.zeros_like(j) if self.task == "ground_to_box" else j

    def final_jumped(self) -> torch.Tensor:
        return (self.attempt.jump1 if self.task == "ground_to_box" else self.attempt.jump2).jumped

    def time(self) -> torch.Tensor:
        return self._env.episode_length_buf.float() * self._env.step_dt

    def jump_time(self) -> torch.Tensor:
        """(N,) [s] since the current jump started: the attempt's start, then the first landing."""
        since = torch.where(self.jump2_now(), self.attempt.landing1_steps.float() * self._env.step_dt, 0.0)
        return (self.time() - since).clamp(min=0.0)

    def randomization_scale(self) -> float:
        """Curriculum: nominal starts before the ramp, the full ranges after it (None: always full)."""
        ramp = self.cfg.randomization_ramp_steps
        if ramp is None:
            return 1.0
        start, end = ramp
        return float(min(max((self._env.common_step_counter - start) / max(end - start, 1), 0.0), 1.0))

    def target_pos(self) -> torch.Tensor:
        """(N, 3) the base's standing pose at the end of the next jump: over the box, then the platform (or the ground)."""
        p = _t(self.box.data.root_pos_w) - self._env.scene.env_origins
        h = standing_base_height()
        box = torch.stack((p[:, 0], p[:, 1], p[:, 2] + self.box_size[:, 2] / 2 + h), dim=-1)
        if self.task == "downbox":
            x = p[:, 0] - box_half_extent_x(self.box_yaw, self.box_size) - DOWN_TARGET_AHEAD
            after = torch.stack((x, p[:, 1], torch.full_like(x, h)), dim=-1)
        else:  # above the virtual box the policy sees past jump 1
            after = torch.stack((torch.full_like(p[:, 0], NEXT_BOX_X), p[:, 1], torch.full_like(p[:, 0], C.PLATFORM_SIZE[2] + h)), dim=-1)
        return torch.where(self.jump2_now().unsqueeze(-1), after, box)

    @property
    def command(self) -> torch.Tensor:
        return (self.jump_time() / C.JUMP_TIME_LIMIT_S).clamp(0.0, 1.0).unsqueeze(-1)

    def _resample_command(self, env_ids: Sequence[int]):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(ids)
        for k in EVENTS:
            self.last[k][ids] = self.ever[k][ids].float()
            self.ever[k][ids] = False
        c = self.cfg
        if self.push_on:
            lo, hi = c.push_time_range
            self.push_at[ids] = torch.rand(n, device=self.device, generator=self.push_gen) * (hi - lo) + lo
            self.push_dir[ids] = (torch.rand(n, device=self.device, generator=self.push_gen) * 2 - 1) * math.pi
            if c.push_prob > 0:  # variant dr: a speed per push, and a push only with push_prob
                lo, hi = c.push_speed_range
                v = torch.rand(n, device=self.device, generator=self.push_gen) * (hi - lo) + lo
                self.push_v[ids] = v * (torch.rand(n, device=self.device, generator=self.push_gen) < c.push_prob)
            self.pushed[ids] = False
        scale = self.randomization_scale()
        s = sample_start(self.task, n, self.device, scale, self.box_size[ids], c.start_side)
        self.attempt.reset(ids)
        self.ok_steps[ids] = 0
        origins = self._env.scene.env_origins[ids]
        zeros6 = torch.zeros(n, 6, device=self.device)
        q = self.default_joint_pos.expand(n, -1).clone()
        self.box.write_root_pose_to_sim_index(root_pose=torch.cat((s.box_pos + origins, s.box_quat), dim=-1), env_ids=ids)
        self.box.write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=ids)
        self.robot.write_root_pose_to_sim_index(root_pose=torch.cat((s.robot_pos + origins, s.robot_quat), dim=-1), env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
        self.robot.set_joint_position_target_index(target=q, env_ids=ids)  # hold the pose until the first action
        self.box_gap[ids], self.box_offset_y[ids], self.box_yaw[ids] = s.box_gap, s.box_offset_y, s.box_yaw
        self.start_xy[ids], self.start_yaw[ids] = s.robot_pos[:, :2], s.robot_yaw
        self.metrics["randomization"][ids] = scale
        if c.pose_bias:
            self.box_bias[ids], self.platform_bias[ids] = draw_pose_bias(n, self.device, self.s2r_gen)
            self.metrics["bias_box_m"][ids] = self.box_bias[ids, :2].norm(dim=-1)
            self.metrics["bias_turn_deg"][ids] = torch.rad2deg(self.box_bias[ids, 2].abs())
        delay = self._env.action_manager.get_term("joint_pos").delay  # the action term resets before the commands
        if delay is not None:
            self.metrics["delay_steps"][ids] = delay.delay[ids].float()
        if c.gains_range is not None:  # the explicit actuators compute their torques from these tensors
            act = self.robot.actuators["base_legs"]
            if self.base_gains is None:
                self.base_gains = (act.stiffness.clone(), act.damping.clone())
            lo, hi = c.gains_range
            g = torch.rand(n, 1, device=self.device, generator=self.s2r_gen) * (hi - lo) + lo
            act.stiffness[ids] = self.base_gains[0][ids] * g
            act.damping[ids] = self.base_gains[1][ids] * g
            self.metrics["gain_scale"][ids] = g.squeeze(-1)

    def _update_command(self):
        """The attempt's one push, at its drawn time: the base's horizontal velocity changes by its speed and direction."""
        if not self.push_on:
            return
        due = ~self.pushed & (self.time() >= self.push_at)
        if not due.any():
            return
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        vel = _t(self.robot.data.root_vel_w)[ids].clone()
        vel[:, 0] += self.push_v[ids] * torch.cos(self.push_dir[ids])
        vel[:, 1] += self.push_v[ids] * torch.sin(self.push_dir[ids])
        self.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        self.pushed[ids] = True

    def _update_metrics(self):
        z = _t(self.box.data.root_pos_w)[:, 2] - self._env.scene.env_origins[:, 2]
        self.metrics["box_height_error"].copy_((z - self.box_size[:, 2] / 2).abs())  # in place, as ok_steps


@configclass
class JumpStartCommandCfg(CommandTermCfg):
    class_type: type = JumpStartCommand
    asset_name: str = "robot"
    box_name: str = "box"
    jump: str = "double"  # checks.TASKS
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # only at resets: each reset is a new attempt
    randomization_ramp_steps: tuple[int, int] | None = None  # curriculum in env steps; None = full ranges
    start_side: tuple[float, float] | None = None  # [m] robot sideways of the face's middle, either side (condition start_side)
    push_speed: float = 0.0  # [m/s] one push per attempt (condition)
    push_time_range: tuple[float, float] = (0.0, 1.5)  # [s] after the attempt's start
    box_sizes: tuple[tuple[float, float, float], ...] | None = None  # the spawner's boxes, one per env round-robin
    push_speed_range: tuple[float, float] = (0.0, 0.0)  # [m/s] variant dr: each push's speed, with push_prob
    push_prob: float = 0.0
    obs_noise: bool = False  # variant s2r: input noise every step, poses read off, PD gains scaled per attempt
    pose_bias: bool = False
    gains_range: tuple[float, float] | None = None


def start_term(env: ManagerBasedRLEnv, command_name: str) -> JumpStartCommand:
    return env.command_manager.get_term(command_name)


def _feet(env: ManagerBasedRLEnv, cmd: JumpStartCommand) -> torch.Tensor:
    return _t(cmd.robot.data.body_pos_w)[:, cmd.feet_cfg.body_ids, :] - env.scene.env_origins.unsqueeze(1)


def _box(env: ManagerBasedRLEnv, cmd: JumpStartCommand):
    return _t(cmd.box.data.root_pos_w) - env.scene.env_origins, _t(cmd.box.data.root_quat_w)


def _touching(sensor, body_ids=None, filtered: bool = False) -> torch.Tensor:
    """(N, B) bool: touched above CONTACT_FORCE in any physics step of this policy step (filtered: the filter bodies only)."""
    if filtered:
        f = torch.linalg.norm(_t(sensor.data.force_matrix_w_history), dim=-1).amax(dim=(1, 3))
    else:
        f = torch.linalg.norm(_t(sensor.data.net_forces_w_history)[:, :, body_ids], dim=-1).amax(dim=1)
    return f > CONTACT_FORCE


def update_jump_phase(env: ManagerBasedRLEnv, command_name: str) -> JumpStartCommand:
    """Advances the rule once per policy step (later calls in the same step change nothing) and sets ``now`` and ``ever``."""
    cmd = start_term(env, command_name)
    if cmd.phase_step == env.common_step_counter:
        return cmd
    sensors = env.scene.sensors
    contact = _touching(sensors["contact_forces"], cmd.feet_sensor_ids)
    feet = _feet(env, cmd)
    if cmd.task == "ground_to_box":  # jump 1 alone has no platform sensors
        platform = torch.zeros_like(contact)
    else:
        platform = torch.stack([_touching(sensors[f"platform_{f}"], filtered=True)[:, 0] for f in FEET], dim=-1)
    box_pos, box_quat = _box(env, cmd)
    now = cmd.attempt.update(cmd.task, contact, feet_raised(feet, FOOT_RADIUS),
                             on_box(feet, box_pos, box_quat, FOOT_RADIUS, cmd.box_size), on_platform(feet, FOOT_RADIUS), platform)
    hit = [_touching(sensors[f"obstacle_{link}"], filtered=True)[:, 0] for link in OTHER_LINKS]
    now["obstacle_contact"] = torch.stack(hit, dim=-1).any(dim=-1)
    for k in EVENTS:
        v = now.get(k, torch.zeros_like(now["obstacle_contact"]))
        cmd.now[k].copy_(v)
        cmd.ever[k].logical_or_(v)
    cmd.phase_step = env.common_step_counter
    return cmd


class BoxFrictionPerRobot(randomize_rigid_body_material):
    """Variant dr's startup event: one box friction per robot, static = dynamic, from a generator of its own so the robot's
    friction and mass draws stay as without it."""

    def __init__(self, cfg, env):
        state = torch.get_rng_state()
        super().__init__(cfg, env)
        torch.set_rng_state(state)
        lo, hi = cfg.params["static_friction_range"]
        g = torch.Generator().manual_seed(int(env.cfg.seed or 0) + 2)
        b = self._impl.material_buckets  # (num_buckets, 3): static, dynamic, restitution
        b[:, 0] = torch.rand(b.shape[0], generator=g) * (hi - lo) + lo
        b[:, 1] = b[:, 0]
        b[:, 2] = 0.0


class PairJointPositionAction(JointPositionAction):
    """6 pair actions to the 12 joint targets DEFAULT_JOINT_POS + ACTION_SCALE * expand_pair_actions(a), s2r delay, _hist."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._processed_actions = self._offset.clone()  # hold the default pose until the first action
        self.delay = None
        span = (0, max(d for _, d in cfg.delay_schedule)) if cfg.delay_schedule else tuple(cfg.delay_steps)
        if span != (0, 0):
            gen = torch.Generator(device=self.device).manual_seed(int(env.cfg.seed or 0) + 4)
            self.delay = ActionDelay(self._processed_actions.expand(self.num_envs, -1), span, gen)
        self.history = InputHistory(self.num_envs, self.device) if cfg.hist else None

    @property
    def action_dim(self) -> int:
        return PAIR_ACTION_DIM

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        actions = expand_pair_actions(self._raw_actions)
        if self.history is not None:  # once per policy step, in last_action's form
            self.history.push(actions)
        target = actions * self._scale + self._offset
        self._processed_actions = target if self.delay is None else self.delay(target)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self.delay is not None:  # training's schedule counts this process's iterations
            hi = None
            if self.cfg.delay_schedule:
                hi = delay_max(self.cfg.delay_schedule, self._env.common_step_counter // self.cfg.steps_per_iteration)
            self.delay.reset(env_ids, hi)
        if self.history is not None:
            self.history.reset(env_ids)


@configclass
class PairJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = PairJointPositionAction
    delay_steps: tuple[int, int] = (0, 0)  # policy steps late, uniform per attempt (condition delay_N)
    delay_schedule: tuple[tuple[int, int], ...] | None = None  # variant s2r: ((iteration, D), ...)
    steps_per_iteration: int = 24
    hist: bool = False


def scratch_obs(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    cmd = start_term(env, command_name)
    robot, origins, down, bias = cmd.robot, env.scene.env_origins, cmd.task == "downbox", cmd.cfg.pose_bias
    box_pos, box_quat = _box(env, cmd)
    obs = scratch_observation(
        time=cmd.jump_time(),
        base_pos=_t(robot.data.root_pos_w) - origins,
        base_quat=_t(robot.data.root_quat_w),
        base_lin_vel=_t(robot.data.root_lin_vel_w),
        base_ang_vel=_t(robot.data.root_ang_vel_w),
        joint_pos=_t(robot.data.joint_pos),
        joint_vel=_t(robot.data.joint_vel),
        last_action=expand_pair_actions(env.action_manager.action),
        box_pos=box_pos,
        box_quat=box_quat,
        jump2=None if down else cmd.jump2_now(),
        flag=cmd.jump2_now() if down else None,
        down=down,
        box_bias=cmd.box_bias if bias else None,
        platform_bias=cmd.platform_bias if bias else None,
        width=JUMP1_OBS_DIM if cmd.task == "ground_to_box" else OBS_DIM,
    )
    if cmd.cfg.obs_noise:
        obs = add_input_noise(obs, cmd.s2r_gen)
    history = env.action_manager.get_term("joint_pos").history
    if history is not None:  # the joint angles as read now, noise included
        history.read(obs[:, 9:21])
        obs = torch.cat((obs, history.inputs()), dim=-1)
    return obs


def progress_to_target(env: ManagerBasedRLEnv, command_name: str, max_speed: float, near: float, horizontal: bool = False):
    """[m/s] the base's speed toward its next standing pose, clipped and faded near it: a potential, so it cannot be farmed;
    horizontal (variant safe) so a drop earns nothing by itself."""
    cmd = start_term(env, command_name)
    d = cmd.target_pos() - (_t(cmd.robot.data.root_pos_w) - env.scene.env_origins)
    if horizontal:
        d = d * torch.tensor([1.0, 1.0, 0.0], device=d.device)
    dist = torch.linalg.norm(d, dim=-1).clamp(min=1e-6)
    speed = torch.sum(_t(cmd.robot.data.root_lin_vel_w) * d, dim=-1) / dist
    return speed.clamp(-max_speed, max_speed) * (dist / near).clamp(max=1.0)


def _stands(env: ManagerBasedRLEnv, cmd: JumpStartCommand) -> torch.Tensor:
    """(N,) bool: after the final real jump, upright and still with all feet on the final surface (way down: its stand bar)."""
    robot, feet = cmd.robot, _feet(env, cmd)
    if cmd.task == "downbox":
        on = ~feet_raised(feet, FOOT_RADIUS)
    elif cmd.task == "double":
        on = on_platform(feet, FOOT_RADIUS)
    else:
        on = on_box(feet, *_box(env, cmd), FOOT_RADIUS, cmd.box_size)
    ok = success_now(_t(robot.data.root_quat_w), _t(robot.data.root_lin_vel_w), on) & cmd.final_jumped()
    if cmd.task != "downbox" or not (STAND_MIN_Z > 0 or STAND_MAX_Z > 0 or CALF_MARGIN > 0 or STAND_MAX_TILT > 0):
        return ok
    z = _t(robot.data.root_pos_w)[:, 2] - env.scene.env_origins[:, 2]
    ok = ok & (z >= STAND_MIN_Z)
    if STAND_MAX_Z > 0:
        ok = ok & (z <= STAND_MAX_Z)
    if CALF_MARGIN > 0:
        lim = getattr(robot.data, "joint_pos_limits", None)
        lim = _t(lim if lim is not None else robot.data.soft_joint_pos_limits)[:, cmd.calf_ids, 1]
        ok = ok & (_t(robot.data.joint_pos)[:, cmd.calf_ids] <= lim - CALF_MARGIN).all(dim=-1)
    if STAND_MAX_TILT > 0:
        ok = ok & (tilt_of(_t(robot.data.root_quat_w)) <= math.radians(STAND_MAX_TILT))
    return ok


def stand_after_jump(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _stands(env, start_term(env, command_name)).float()


def joint_action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Squared change of the 12 joint actions since the last step (the 6 pair actions expanded), as the
    TO-guided policy's action_rate on its 12 actions, so both pay the same for the same motion."""
    am = env.action_manager
    return torch.sum((expand_pair_actions(am.action) - expand_pair_actions(am.prev_action)) ** 2, dim=1)


def feet_above_base(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """[m] summed over the feet, how far each rises above the base (world vertical): legs kicked up in flight."""
    cmd = start_term(env, command_name)
    feet_z = _t(cmd.robot.data.body_pos_w)[:, cmd.feet_cfg.body_ids, 2]
    return (feet_z - _t(cmd.robot.data.root_pos_w)[:, 2:3]).clamp(min=0.0).sum(dim=1)


class LandingTogether(ManagerTermBase):
    """Landing on each surface (the box top, then the platform; the way down: the box top, then the ground) all at
    once, as the TO jump does (variant _land).

    The first foot on a top opens a window of ``window_s``; in it, each step costs
        part "feet":  the number of feet not yet down on that top (front feet first, rear feet stepping up after)
        part "pitch": the nose-down pitch [rad] (the TO jump lands level on the platform); not on the way down
    Bounded: a foot still not down after the window costs nothing more, so waiting longer never pays.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.first = torch.full((env.num_envs, 2), -1, dtype=torch.long, device=env.device)  # step of the first touch per top

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.first[:] = -1
        else:
            self.first[torch.as_tensor(env_ids, device=self.first.device, dtype=torch.long)] = -1

    def __call__(self, env: ManagerBasedRLEnv, command_name: str, part: str, window_s: float) -> torch.Tensor:
        cmd = update_jump_phase(env, command_name)
        down_task = cmd.task == "downbox"
        if down_task and part == "pitch":  # going down, leaning nose-down to land is natural
            return torch.zeros(env.num_envs, device=env.device)
        contact = _touching(env.scene.sensors["contact_forces"], cmd.feet_sensor_ids)
        feet = _feet(env, cmd)
        box_top = on_box(feet, *_box(env, cmd), FOOT_RADIUS, cmd.box_size)
        second = ~feet_raised(feet, FOOT_RADIUS) if down_task else on_platform(feet, FOOT_RADIUS)  # way down: the ground
        tops = torch.stack((box_top, second), dim=1)
        down = contact.unsqueeze(1) & tops  # (N, 2 tops, 4 feet)
        step = env.episode_length_buf.unsqueeze(1)
        self.first = torch.where((self.first < 0) & down.any(dim=-1), step, self.first)
        open_ = (self.first >= 0) & (step - self.first < round(window_s / env.step_dt))  # (N, 2)
        if part == "feet":
            return (open_ * (~down).sum(dim=-1)).sum(dim=-1).float()
        x, y, z, w = _t(cmd.robot.data.root_quat_w).unbind(-1)  # (x, y, z, w), as rotations.py
        pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))  # > 0: nose down
        return open_.any(dim=-1).float() * pitch.clamp(min=0.0)


class HopBeforeJump(ManagerTermBase):
    """1 at each hop (variant _nohop): a flight of MIN_FLIGHT_STEPS or more that ends before the first jump has
    landed, i.e. back on the start surface. Nothing else in the rules stops a policy hopping toward the edge."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.air = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)  # steps with all four feet off

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.air[:] = 0
        else:
            self.air[torch.as_tensor(env_ids, device=self.air.device, dtype=torch.long)] = 0

    def __call__(self, env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
        cmd = update_jump_phase(env, command_name)  # the jump rule first, so a landing on the target counts as jumped
        touching = _touching(env.scene.sensors["contact_forces"], cmd.feet_sensor_ids).any(dim=-1)
        hop = touching & (self.air >= MIN_FLIGHT_STEPS) & ~cmd.attempt.jump1.jumped & (env.episode_length_buf > 1)
        self.air = torch.where(touching, torch.zeros_like(self.air), self.air + 1)
        return hop.float()


def rule_event(env: ManagerBasedRLEnv, command_name: str, event: str) -> torch.Tensor:
    return update_jump_phase(env, command_name).now[event].clone()


def rule_cost(env: ManagerBasedRLEnv, command_name: str, event: str) -> torch.Tensor:
    return rule_event(env, command_name, event).float()


def success(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """The final real jump, then standing for SETTLE_STEPS without a break."""
    cmd = update_jump_phase(env, command_name)
    cmd.ok_steps.add_(1).mul_(_stands(env, cmd).long())  # in place: a new tensor under inference_mode could not be reset
    return cmd.ok_steps >= SETTLE_STEPS
