"""Jump-tracking task: the Go2 jumps ground -> box or box -> platform, guided by a reference.

One environment config for both jumps; ``JumpTrackEnvCfg().configure(jump, reference_path)``
picks the jump and the reference file. Built on the shared basic scene (robot, box,
platform, contact sensor; envs/scene/box_climb_scene.py) and the shared robot contract
(common/constants.py). Every episode is ONE jump attempt from new random start
conditions (see mdp.JumpReferenceCommand).

    observation   77 numbers (skills/jump/jump_from_tracking/observation.py)
    action        12 joint targets: DEFAULT_JOINT_POS + ACTION_SCALE * action (PD, shared contract)
    rewards       follow the reference (base height / position / orientation, joints, foot
                  contacts) + feet on the target after the planned landing + success bonus
                  - fall penalty - effort and smoothness penalties; calm landing: once the
                  front feet are down after a real jump, the front legs are asked for the
                  final pose, in the joint reward and in a per-leg reward (front_legs_hold);
                  the success bonus and the landing rewards need ONE real jump: a flight from
                  the start surface, every foot first down on the target top
                  (skills/jump/jump_from_tracking/landing.py); feet that touch something do
                  not slide (feet_planted); from the robot's front landing on, feet stay where
                  they came down: no step forward to reach the planned final position
                  (feet_moved, landing.py). ``set_rules("landing")`` (train.py --rules) uses
                  the landing-only rules instead (landing.RULES). ``add_flight_pose()``
                  (train.py --flight_pose, off by default): in the plan's flight, body pitch
                  and rear legs close to the plan (motion_check.flight_pose_score)
    training      PPO with left-right mirrored copies of every sample (agents.py,
                  skills/jump/jump_from_tracking/mirror.py)
    episode end   success (held JUMP_SUCCESS_SETTLE_S), fall (trunk/head contact or tilt
                  > JUMP_MAX_TILT), or JUMP_TIME_LIMIT_S

Training aids (switched off by ``eval_mode()``, which play.py and eval.py use, so the
policy is judged with the shared jump rules only):
    * early stop when the base is more than FAR_FROM_REFERENCE_M from the reference
    * early stop when the attempt breaks the jump rule (landing.py; mdp.jump_rule_broken;
      training rules "jump" only)
    * ``add_tilt_stop()`` (train.py --tilt_stop, off by default): early stop when the body's
      tilt is more than TILT_STOP_RAD from the plan's (mdp.tilt_off_reference)
    * ``add_rear_hop_stop()`` (train.py --rear_hop_stop, off by default): early stop when the
      rear feet hop before the flight (both up, a front foot down, over REAR_HOP_S; mdp.RearHopBeforeJump)
    * RSI_PROB of the attempts start part-way through the jump (reference state initialization)
    * curriculum: the start/box ranges grow from nominal to the full shared ranges between
      RANDOMIZATION_RAMP_ITERATIONS
    * box friction randomized over BOX_FRICTION_RANGE (evaluation: the shared BOX_FRICTION)

``stress_mode({factor: level})`` (after eval_mode) makes conditions harder than in
evaluation, for the stress test (stress.py): wider ranges, imperfect starts, a push
during the jump, sensor noise, mass and friction.
"""

import math

import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg

from go2_box_climb.common import constants as C
from go2_box_climb.envs.scene.box_climb_scene import BoxClimbSceneCfg
from go2_box_climb.skills.jump.jump_from_tracking.landing import check_rules
from go2_box_climb.skills.jump.jump_from_tracking.reference import check_jump

from . import mdp
from .agents import STEPS_PER_ITERATION
from .stress import FRICTION_MAX, OBS_NOISE, STRESS_FACTORS, check_factors

COMMAND = "jump_reference"  # name of the command term that holds the reference

# ---- Reward weights (starting values; tuned on the real references) -----------------
# Isaac Lab multiplies every term by the policy step (0.02 s). Tracking terms are in [0, 1]
# per step, so a weight w gives at most w per second of good tracking; the success bonus and
# fall penalty happen once, so their weights are large (250 * 0.02 = 5 once).
# The body's path is weighted above the joint angles: copying the leg motion alone (without
# leaving the ground) must not pay off.
WEIGHTS = {
    "track_base_height": 2.0,
    "track_base_xy": 2.0,
    "track_base_orientation": 1.0,
    "track_joint_pos": 1.0,
    "track_foot_contact": 0.5,
    "feet_on_target": 1.0,  # per step, from the planned landing on
    "front_legs_hold": 1.0,  # per step, once the front feet are down (calm landing, per leg)
    "feet_planted": 1.0,  # per step: the feet that touch something do not slide (1 when none touches)
    # per step, from the robot's front landing on: feet moved from where they came down (a step or a slide). It must
    # outweigh the base-position reward's pull to the planned final position: landing 20 cm short loses
    # 2 x 0.36 of track_base_xy per step, stepping both front feet 18 cm forward costs 3 x 0.48
    "feet_moved": -3.0,
    # per step, in the plan's flight only (about 18 steps), off unless train.py --flight_pose: at most ~1.8 per
    # attempt, a third of the success bonus, so the robot moves toward the planned flight look where that
    # does not cost the success (e.g. a rear leg touching the box edge breaks the jump rule)
    "flight_pose": 5.0,
    "success": 250.0,
    "fall": -250.0,
    "action_rate": -0.01,
    "joint_torques": -2.0e-4,
    "joint_acc": -2.5e-7,
    "joint_pos_limits": -5.0,
}
# Widths of the exp(-error^2 / std^2) tracking rewards: wide enough that being closer to the
# planned path is still rewarded when the robot is far from it
TRACK_STD = {
    "base_height": 0.15,  # [m]
    "base_xy": 0.3,  # [m]
    "base_orientation": 0.4,  # [rad]
    "joint_pos": 0.6,  # [rad], over the sum of the 12 squared joint errors
    # [rad], per front leg (hip, thigh, calf): a calm leg (~0.2 rad) scores ~0.85, a kicking
    # one (~1.2 rad) ~0
    "front_legs_hold": 0.5,
    "feet_planted": 0.2,  # [m/s] horizontal speed of a touching foot: 0.2 m/s scores 0.37
    # [m] how far a foot is from where it came down: a step of 18 cm costs 0.96, a 3 cm slip 0.09
    "feet_moved": 0.1,
    # flight look (--flight_pose): wide, because a policy can be far off in the air (one was 26 deg too
    # nose-down, rear legs ~1.8 rad off): [rad] body pitch error, and [rad] over the mean of the four
    # squared rear thigh/calf errors
    "flight_pitch": 0.35,
    "flight_rear": 1.0,
}
FOOT_CONTACT_FORCE = 1.0  # [N] a foot counts as touching above this force
FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=list(mdp.FEET), preserve_order=True)
FEET_BODIES = SceneEntityCfg("robot", body_names=list(mdp.FEET), preserve_order=True)

# ---- Training aids (see the module docstring) ------------------------------------------
FAR_FROM_REFERENCE_M = 0.3  # early stop when the base is farther than this from the reference [m]
# Early stop when the body's tilt is farther than this from the plan's (train.py --tilt_stop, off by default)
# [rad]. In the plan's flight (eval.py --motion) a plan-like body stays within 17 deg of the plan in every
# attempt (v7b), while a policy that skips the take-off nose-up and dives later is 52-66 deg off at its worst
TILT_STOP_RAD = math.radians(30.0)
# Early stop when, before the flight, both rear feet have been in the air while a front foot was down for more
# than this in total (train.py --rear_hop_stop, off by default) [s]. The plan: 0. A rear hop seen in evaluation:
# 124-159 ms on average. 4 policy steps leave room for a start that drops 2 cm (part-way starts, about 64 ms)
REAR_HOP_S = 0.08
RSI_PROB = 0.5  # share of attempts that start part-way through the jump
RANDOMIZATION_RAMP_ITERATIONS = (200, 1000)  # start/box ranges: nominal before, full after
BASE_MASS_RANGE = (1 / 1.1, 1.1)  # base mass scale (TO's MuJoCo check: the plan is sensitive to mass)
# Box material friction in training (the shared BOX_FRICTION is 1.0). The box multiplies friction,
# so feet on the box get robot friction (0.4-1.25) x this: 0.2-2.5 instead of 0.2-0.63. The plan
# uses up to 0.4 on the box (TO: mu 0.5, 80% of it), which 0.2-0.63 gives only to about half the
# robots; the wider range teaches a landing that also works on a grippy box. Evaluation keeps the
# shared value (eval_mode removes this); eval.py --stress box_friction=<level> checks other values.
BOX_FRICTION_RANGE = (0.5, 1.0)  # shared with the RL jump (fair comparison)
ACTION_DELAY_STEPS = (0, 2)  # joint targets 0-40 ms late in training, as the RL jump (evaluation: none)
# Training's success needs the body within this tilt (evaluation: the shared 20 deg). With 20 deg the
# policy learned to settle at 18-21 deg on the box, so half its full-task landings missed the rule.
TRAIN_SUCCESS_MAX_TILT = math.radians(12.0)


@configclass
class CommandsCfg:
    jump_reference = mdp.JumpReferenceCommandCfg(jump="ground_to_box", foot_contact_force=FOOT_CONTACT_FORCE)


@configclass
class ActionsCfg:
    joint_pos = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(C.JOINT_NAMES),
        scale=C.ACTION_SCALE,
        use_default_offset=True,  # targets = default pose + scale * action (default pose = DEFAULT_JOINT_POS)
        preserve_order=True,
        delay_steps=ACTION_DELAY_STEPS,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        jump = ObsTerm(func=mdp.jump_obs, params={"command_name": COMMAND})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    # startup: foot/body friction 0.4-1.25 (as for walking) and base mass (BASE_MASS_RANGE)
    physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.25),
            "dynamic_friction_range": (0.4, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    add_base_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": BASE_MASS_RANGE,
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    # startup, training only (eval_mode removes it): box friction (BOX_FRICTION_RANGE)
    box_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("box"),
            "static_friction_range": BOX_FRICTION_RANGE,
            "dynamic_friction_range": BOX_FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    # reset: done by the command term (mdp.JumpReferenceCommand places robot and box)


@configclass
class RewardsCfg:
    track_joint_pos = RewTerm(
        func=mdp.track_joint_pos_exp,
        weight=WEIGHTS["track_joint_pos"],
        params={"command_name": COMMAND, "std": TRACK_STD["joint_pos"]},
    )
    front_legs_hold = RewTerm(
        func=mdp.front_legs_hold_after_landing,
        weight=WEIGHTS["front_legs_hold"],
        params={"command_name": COMMAND, "std": TRACK_STD["front_legs_hold"]},
    )
    feet_planted = RewTerm(
        func=mdp.feet_planted,
        weight=WEIGHTS["feet_planted"],
        params={
            "sensor_cfg": FEET_SENSOR,
            "asset_cfg": FEET_BODIES,
            "std": TRACK_STD["feet_planted"],
            "threshold": FOOT_CONTACT_FORCE,
        },
    )
    track_base_height = RewTerm(
        func=mdp.track_base_height_exp,
        weight=WEIGHTS["track_base_height"],
        params={"command_name": COMMAND, "std": TRACK_STD["base_height"]},
    )
    track_base_xy = RewTerm(
        func=mdp.track_base_xy_exp,
        weight=WEIGHTS["track_base_xy"],
        params={"command_name": COMMAND, "std": TRACK_STD["base_xy"]},
    )
    track_base_orientation = RewTerm(
        func=mdp.track_base_orientation_exp,
        weight=WEIGHTS["track_base_orientation"],
        params={"command_name": COMMAND, "std": TRACK_STD["base_orientation"]},
    )
    track_foot_contact = RewTerm(
        func=mdp.track_foot_contact,
        weight=WEIGHTS["track_foot_contact"],
        params={"command_name": COMMAND, "sensor_cfg": FEET_SENSOR, "threshold": FOOT_CONTACT_FORCE},
    )
    feet_on_target = RewTerm(
        func=mdp.feet_on_target_after_landing,
        weight=WEIGHTS["feet_on_target"],
        params={"command_name": COMMAND, "asset_cfg": FEET_BODIES},
    )
    feet_moved = RewTerm(
        func=mdp.feet_moved_after_landing,
        weight=WEIGHTS["feet_moved"],
        params={"command_name": COMMAND, "std": TRACK_STD["feet_moved"]},
    )
    success = RewTerm(func=mdp.success_after_jump, weight=WEIGHTS["success"], params={"command_name": COMMAND})
    fall = RewTerm(
        func=base_mdp.is_terminated_term, weight=WEIGHTS["fall"], params={"term_keys": ["fall_contact", "fall_tilt"]}
    )
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=WEIGHTS["action_rate"])
    joint_torques = RewTerm(func=base_mdp.joint_torques_l2, weight=WEIGHTS["joint_torques"])
    joint_acc = RewTerm(func=base_mdp.joint_acc_l2, weight=WEIGHTS["joint_acc"])
    joint_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=WEIGHTS["joint_pos_limits"])
    flight_pose: RewTerm | None = None  # the flight look, off unless JumpTrackEnvCfg.add_flight_pose()


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)  # JUMP_TIME_LIMIT_S (episode_length_s)
    fall_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=list(C.JUMP_FAILURE_CONTACT_BODIES)),
            "threshold": 1.0,
        },
    )
    fall_tilt = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": float(C.JUMP_MAX_TILT)})
    success = DoneTerm(func=mdp.JumpSuccess, params={"jump": "ground_to_box", "max_tilt": TRAIN_SUCCESS_MAX_TILT})
    # training only (removed by eval_mode)
    far_from_reference = DoneTerm(
        func=mdp.far_from_reference, params={"command_name": COMMAND, "max_distance": FAR_FROM_REFERENCE_M}
    )
    jump_rule_broken = DoneTerm(func=mdp.jump_rule_broken, params={"command_name": COMMAND})
    tilt_off_reference: DoneTerm | None = None  # off unless JumpTrackEnvCfg.add_tilt_stop()
    rear_hop: DoneTerm | None = None  # off unless JumpTrackEnvCfg.add_rear_hop_stop()


@configclass
class JumpTrackEnvCfg(ManagerBasedRLEnvCfg):
    """Jump-tracking environment. Call ``configure(jump, reference_path)`` before use."""

    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    scene: BoxClimbSceneCfg = BoxClimbSceneCfg(num_envs=4096, env_spacing=C.ENV_SPACING)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        # --- Robot contract (single source of truth: go2_box_climb.common) ---
        self.decimation = C.DECIMATION
        self.sim.dt = C.SIM_DT
        self.sim.render_interval = C.DECIMATION
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = C.SIM_DT
        # --- One jump attempt per episode ---
        self.episode_length_s = C.JUMP_TIME_LIMIT_S
        # --- Training aids (eval_mode switches them off) ---
        self.commands.jump_reference.rsi_prob = RSI_PROB
        self.commands.jump_reference.randomization_ramp_steps = tuple(
            i * STEPS_PER_ITERATION for i in RANDOMIZATION_RAMP_ITERATIONS
        )
        # --- Camera (gui / stream / --video): side view of robot 0 ---
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.viewer.eye = (0.4, -2.6, 1.0)
        self.viewer.lookat = (0.4, 0.0, 0.3)

    def configure(self, jump: str, reference_path: str | None = None) -> "JumpTrackEnvCfg":
        """Pick the jump and its reference file (None = the final one in references/)."""
        check_jump(jump)
        self.commands.jump_reference.jump = jump
        self.commands.jump_reference.reference_path = str(reference_path) if reference_path else None
        self.terminations.success.params["jump"] = jump
        return self

    def set_rules(self, rules: str) -> "JumpTrackEnvCfg":
        """Training rules (landing.RULES, train.py --rules). "jump" (the default): the success bonus and the
        landing rewards need one real jump, and breaking the jump rule ends the attempt. "landing": the
        landing rewards need a flight whose every first touch is on the target top; the success bonus is
        paid for any success and no attempt ends for breaking a rule. Evaluation is the same for both."""
        self.commands.jump_reference.rules = check_rules(rules)
        if rules == "landing":
            self.rewards.success = RewTerm(
                func=base_mdp.is_terminated_term, weight=WEIGHTS["success"], params={"term_keys": "success"}
            )
            self.terminations.jump_rule_broken = None
        return self

    def add_flight_pose(self) -> "JumpTrackEnvCfg":
        """Add the flight-look reward (train.py --flight_pose): in the plan's flight, body pitch and rear
        thigh/calf angles close to the plan at the same time (motion_check.flight_pose_score). Off by
        default; the other rewards are unchanged."""
        self.rewards.flight_pose = RewTerm(
            func=mdp.track_flight_pose_exp,
            weight=WEIGHTS["flight_pose"],
            params={
                "command_name": COMMAND,
                "std_pitch": TRACK_STD["flight_pitch"],
                "std_rear": TRACK_STD["flight_rear"],
            },
        )
        return self

    def add_tilt_stop(self) -> "JumpTrackEnvCfg":
        """Training-only early stop (train.py --tilt_stop): the body's tilt is more than TILT_STOP_RAD away
        from the plan's at the same time (mdp.tilt_off_reference). Off by default; eval_mode removes it."""
        self.terminations.tilt_off_reference = DoneTerm(
            func=mdp.tilt_off_reference, params={"command_name": COMMAND, "max_angle": TILT_STOP_RAD}
        )
        return self

    def add_rear_hop_stop(self) -> "JumpTrackEnvCfg":
        """Training-only early stop (train.py --rear_hop_stop): before the flight, both rear feet in the air
        while a front foot is down for more than REAR_HOP_S in total (mdp.RearHopBeforeJump). Off by default;
        eval_mode removes it."""
        self.terminations.rear_hop = DoneTerm(
            func=mdp.RearHopBeforeJump,
            params={
                "command_name": COMMAND,
                "sensor_cfg": FEET_SENSOR,
                "threshold": FOOT_CONTACT_FORCE,
                "max_air_s": REAR_HOP_S,
            },
        )
        return self

    def eval_mode(self) -> "JumpTrackEnvCfg":
        """Judge with the shared jump rules only (eval.py, play.py): no early stop on drifting from the
        reference, every attempt from the start, full start/box ranges."""
        self.terminations.far_from_reference = None
        self.terminations.jump_rule_broken = None  # eval.py reports the jump rule per attempt instead
        self.terminations.tilt_off_reference = None
        self.terminations.rear_hop = None
        self.commands.jump_reference.rsi_prob = 0.0
        self.commands.jump_reference.randomization_ramp_steps = None
        self.events.box_material = None  # the shared box friction (stress box_friction checks others)
        self.actions.joint_pos.delay_steps = (0, 0)
        self.terminations.success.params["max_tilt"] = float(C.JUMP_SUCCESS_MAX_TILT)  # the shared rule
        return self

    def stress_mode(self, stress: dict[str, float]) -> "JumpTrackEnvCfg":
        """Make conditions harder than in evaluation (stress test, stress.py): {factor: level}.

        Call after eval_mode(). Factors that are not given stay at their nominal value.
        """
        for name in stress:
            if name not in STRESS_FACTORS:
                raise ValueError(f"Unknown stress factor {name!r}; known: {sorted(STRESS_FACTORS)}")
        cmd = self.commands.jump_reference
        check_factors(cmd.jump, stress)
        cmd.range_scale = stress.get("range_scale", 1.0)
        cmd.robot_lateral = stress.get("robot_lateral", 0.0)
        cmd.jump2_shift = stress.get("jump2_shift")  # None = the shared JUMP2_START_SHIFT
        cmd.start_joint_noise = stress.get("start_joint_noise", 0.0)
        cmd.start_speed = stress.get("start_speed", 0.0)
        cmd.push_speed = stress.get("push", 0.0)  # one kick during the jump (the command term applies it)
        if stress.get("obs_noise", 0.0) > 0:
            level = stress["obs_noise"]
            self.observations.policy.jump.params["noise"] = {k: level * v for k, v in OBS_NOISE.items()}
        if "mass" in stress:
            m = stress["mass"]
            self.events.add_base_mass.params["mass_distribution_params"] = (1.0 / m, m)
        if "friction_min" in stress:
            f = (stress["friction_min"], FRICTION_MAX)
            self.events.physics_material.params["static_friction_range"] = f
            self.events.physics_material.params["dynamic_friction_range"] = f
        if "box_friction" in stress:  # the box's own material (this env only; shared BOX_FRICTION unchanged)
            f, spawn = stress["box_friction"], self.scene.box.spawn
            material = spawn.physics_material.replace(static_friction=f, dynamic_friction=f)
            self.scene.box = self.scene.box.replace(spawn=spawn.replace(physics_material=material))
        return self

    def play_mode(self):
        """Fewer robots for watching (used by play.py), under evaluation conditions."""
        super().play_mode()
        self.eval_mode()
        self.scene.num_envs = 16
