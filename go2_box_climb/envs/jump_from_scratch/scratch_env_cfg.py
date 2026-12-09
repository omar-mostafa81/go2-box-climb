"""From-scratch jump environment on the basic scene: one attempt per episode, judged by the real-jump rule (checks.py).

Tasks (configure): ground_to_box is jump 1 alone (54 inputs), double jumps ground, box, platform and downbox goes back down
by way of the box (60 inputs, 108 with _hist). Training variants (apply_variant) and evaluation conditions (CONDITIONS) are
the ones README.md "Jump learned from scratch" uses.
"""

import os
import re

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg

from go2_box_climb.common import constants as C
from go2_box_climb.envs.scene.box_climb_scene import BoxClimbSceneCfg
from go2_box_climb.skills.jump.jump_from_scratch.checks import FEET, TASKS, time_limit

from . import mdp
from .agents import STEPS_PER_ITERATION

COMMAND = "jump_start"
# Isaac Lab scales every term by the 0.02 s policy step, so the success bonus of 250 pays 5 once
WEIGHTS = {"reach": 4.0, "stand": 3.0, "success": 250.0, "effort": -2.0e-4}
PROGRESS_MAX_SPEED, PROGRESS_NEAR = 1.5, 0.1  # [m/s] faster closing in earns no more; [m] reach fades out this close
RANDOMIZATION_RAMP_ITERATIONS = (200, 1000)  # start ranges grow from nominal to full, as the TO-guided policy's
BASE_MASS_RANGE = (1 / 1.1, 1.1)  # as the TO-guided policy, so both are trained and judged alike
BODY_FRICTION = (0.4, 1.25)  # as walking and the TO-guided jump
OBSTACLES = ["{ENV_REGEX_NS}/Box", "{ENV_REGEX_NS}/Platform/geometry/mesh"]  # the platform's collider


@configclass
class CommandsCfg:
    jump_start = mdp.JumpStartCommandCfg()


@configclass
class ActionsCfg:
    joint_pos = mdp.PairJointPositionActionCfg(
        asset_name="robot", joint_names=list(C.JOINT_NAMES), scale=C.ACTION_SCALE, use_default_offset=True, preserve_order=True
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        jump = ObsTerm(func=mdp.scratch_obs, params={"command_name": COMMAND})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": BODY_FRICTION,
            "dynamic_friction_range": BODY_FRICTION,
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


@configclass
class RewardsCfg:
    reach = RewTerm(
        func=mdp.progress_to_target,
        weight=WEIGHTS["reach"],
        params={"command_name": COMMAND, "max_speed": PROGRESS_MAX_SPEED, "near": PROGRESS_NEAR},
    )
    stand = RewTerm(func=mdp.stand_after_jump, weight=WEIGHTS["stand"], params={"command_name": COMMAND})
    success = RewTerm(func=base_mdp.is_terminated_term, weight=WEIGHTS["success"], params={"term_keys": "success"})
    effort = RewTerm(func=base_mdp.joint_torques_l2, weight=WEIGHTS["effort"])


def _event(event: str) -> DoneTerm:
    return DoneTerm(func=mdp.rule_event, params={"command_name": COMMAND, "event": event})


@configclass
class TerminationsCfg:
    early_touch = _event("early_touch")
    obstacle_contact = _event("obstacle_contact")
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    fall_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=list(C.JUMP_FAILURE_CONTACT_BODIES)), "threshold": 1.0},
    )
    fall_tilt = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": float(C.JUMP_MAX_TILT)})
    success = DoneTerm(func=mdp.success, params={"command_name": COMMAND})


# Training variants (train.py --variant): a base, then suffixes
#   steps     jump 1: boxes of TRAIN_BOX_HEIGHTS, one per env, so lower boxes teach the jump first
#   leap      the double: a foot on the box side, on the platform face or back on the box after a landing spoils it
#   safe      the way down: reach counts along the ground only and every spoil costs SPOIL_PENALTY
#   dr_safe   safe with per-robot domain randomization (DR_*), never in evaluation
#   _drfs     dr_safe's frictions and shoves alone (the task's box and start), never in evaluation
#   _upright  UPRIGHT_WEIGHT on the squared tilt    _selfcol  leg-to-leg collision, as a real Go2 has
#   _hipdev   HIP_DEV_WEIGHT on the hips' distance from the default pose
#   _fch, _gc  FACE_COST_HEAVY per second of a foot on the box side, FACE_COST of one back on the ground, after the landing
#   _s2r      input noise, poses read up to 2 cm and 3 degrees off, PD gains 80 to 100 %; the delay is --delay_schedule
#   _hist     48 more inputs: the commands and joint angles of the steps before
#   _lowN     N per meter per second on each foot's height above the base, world vertical (legs kicked up in flight)
#   _smooth   the TO-guided policy's regularizers, same weights (SMOOTH_WEIGHTS): joint-target rate, joint
#             acceleration, joint limits; without them the targets zig-zag step to step and the legs flail in flight
#   _land     land on each top all at once and not nose-down (LAND_WEIGHTS, mdp.LandingTogether): without it the
#             front feet land first and the rear feet step up ~0.2 s later
#   _nohop    HOP_WEIGHT on each hop before the first jump (a flight landing back on the start surface)
#   _drs      the domain randomization shared with the TO-guided jumps: box friction DRS_BOX_FRICTION per robot,
#             body friction BODY_FRICTION on the ground's 1.0, no shoves, never in evaluation
VARIANT_TASK = {"steps": "ground_to_box", "leap": "double", "safe": "downbox", "dr_safe": "downbox"}
SUFFIXES = {"drfs", "upright", "selfcol", "hipdev", "fch", "gc", "s2r", "hist", "smooth", "drs", "land", "nohop"}
LAND_WEIGHTS = {"feet": -5.0, "pitch": -25.0}  # per foot not yet down / per rad nose-down, each step of the landing window
HOP_WEIGHT = -100.0  # per hop: 2 after the step time, 40 % of the success bonus (mdp.HopBeforeJump)
LAND_WINDOW = 0.3  # [s] after the first foot on a top (the TO jump: all four down within 20-120 ms)
SMOOTH_WEIGHTS = {"action_rate": -0.01, "joint_acc": -2.5e-7, "joint_pos_limits": -5.0}  # = jump_from_tracking's
DRS_BOX_FRICTION = (0.5, 1.0)  # = jump_from_tracking's BOX_FRICTION_RANGE
TRAIN_BOX_HEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.25, 0.25, 0.25)  # [m] half of the envs at the real height
HIP_DEV_WEIGHT, FACE_COST, FACE_COST_HEAVY = -0.25, -10.0, -25.0
SPOIL_PENALTY = 250.0  # as the success bonus
SPOILS_DOWNBOX = ["early_touch", "obstacle_contact", "fall_contact", "fall_tilt", "back_up", "early_down"]
UPRIGHT_WEIGHT = -5.0
S2R_GAINS = (0.8, 1.0)
DR_PUSH_SPEED, DR_PUSH_PROB = (0.0, 1.0), 0.5  # [m/s] one push in half the attempts, at a uniform time and direction
DR_BOX_TOPS = (0.50, 0.525, 0.55, 0.575, 0.60)  # [m] square tops, BOX_SIZE's height
DR_BOX_FRICTION, DR_GROUND_FRICTION = (0.3, 1.0), (0.5, 1.5)  # the ground is one plane, so the bodies' range carries it

# Evaluation conditions (eval.py --condition), one factor each
CONDITIONS = {
    "nominal": {},
    "delay_1": {"delay_steps": 1},
    "delay_2": {"delay_steps": 2},
    "fric_low": {"ground_friction": 0.5, "box_friction": 0.3},
    "push_0.5": {"push_speed": 0.5},  # one push per attempt, uniform time 0 to 1.5 s and direction
    "push_1.0": {"push_speed": 1.0},
    "start_side": {"start_side": (0.10, 0.20)},
}


def _self_collision(env_cfg: "JumpScratchEnvCfg") -> None:
    robot = env_cfg.scene.robot
    props = robot.spawn.articulation_props.replace(enabled_self_collisions=True)
    env_cfg.scene.robot = robot.replace(spawn=robot.spawn.replace(articulation_props=props))


def _boxes(env_cfg: "JumpScratchEnvCfg", sizes) -> None:
    """One box size per env, round-robin, in the spawner and the command alike."""
    box = env_cfg.scene.box
    env_cfg.scene.box = box.replace(
        spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=[box.spawn.replace(size=size) for size in sizes], random_choice=False)
    )
    env_cfg.commands.jump_start.box_sizes = tuple(sizes)


def apply_variant(env_cfg: "JumpScratchEnvCfg", variant: str) -> None:
    words = variant.split("_")
    base = "dr_safe" if words[:2] == ["dr", "safe"] else words[0]
    suffixes = set(words[len(base.split("_")):])
    low = [s for s in suffixes if re.fullmatch(r"low\d+", s)]
    if VARIANT_TASK.get(base) != env_cfg.commands.jump_start.jump or not suffixes - set(low) <= SUFFIXES or len(low) > 1:
        raise ValueError(f"Variant {variant!r} is not one of --jump {env_cfg.commands.jump_start.jump}'s: README.md lists them")
    cmd, rewards, terms = env_cfg.commands.jump_start, env_cfg.rewards, env_cfg.terminations
    if "s2r" in suffixes:
        cmd.obs_noise, cmd.pose_bias, cmd.gains_range = True, True, S2R_GAINS
    env_cfg.actions.joint_pos.hist = "hist" in suffixes
    if "selfcol" in suffixes:
        _self_collision(env_cfg)
    if base == "steps":
        _boxes(env_cfg, [(C.BOX_SIZE[0], C.BOX_SIZE[1], h) for h in TRAIN_BOX_HEIGHTS])
    if "hipdev" in suffixes:
        hips = SceneEntityCfg("robot", joint_names=[".*_hip_joint"])
        rewards.hip_deviation = RewTerm(func=base_mdp.joint_deviation_l1, weight=HIP_DEV_WEIGHT, params={"asset_cfg": hips})
    for suffix, name, event, weight in (("fch", "face_cost", "face_touch", FACE_COST_HEAVY), ("gc", "ground_cost", "ground_touch", FACE_COST)):
        if suffix in suffixes:
            setattr(rewards, name, RewTerm(func=mdp.rule_cost, weight=weight, params={"command_name": COMMAND, "event": event}))
    if base in ("safe", "dr_safe"):
        rewards.reach.params["horizontal"] = True
        rewards.spoil = RewTerm(func=base_mdp.is_terminated_term, weight=-SPOIL_PENALTY, params={"term_keys": SPOILS_DOWNBOX})
    if low:
        rewards.feet_low = RewTerm(func=mdp.feet_above_base, weight=-float(low[0][3:]), params={"command_name": COMMAND})
    if "upright" in suffixes:
        rewards.upright = RewTerm(func=base_mdp.flat_orientation_l2, weight=UPRIGHT_WEIGHT)
    if "land" in suffixes:
        for part, w in LAND_WEIGHTS.items():
            setattr(rewards, f"land_{part}", RewTerm(func=mdp.LandingTogether, weight=w,
                                                     params={"command_name": COMMAND, "part": part, "window_s": LAND_WINDOW}))
    if "nohop" in suffixes:
        rewards.hop = RewTerm(func=mdp.HopBeforeJump, weight=HOP_WEIGHT, params={"command_name": COMMAND})
    if "smooth" in suffixes:
        rewards.action_rate = RewTerm(func=mdp.joint_action_rate_l2, weight=SMOOTH_WEIGHTS["action_rate"])
        rewards.joint_acc = RewTerm(func=base_mdp.joint_acc_l2, weight=SMOOTH_WEIGHTS["joint_acc"])
        rewards.joint_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=SMOOTH_WEIGHTS["joint_pos_limits"])
    if "drs" in suffixes:
        if base == "dr_safe" or "drfs" in suffixes:
            raise ValueError("_drs replaces dr_safe's and _drfs's randomization; use one of them")
        env_cfg.events.box_friction = EventTerm(
            func=mdp.BoxFrictionPerRobot,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("box"), "static_friction_range": DRS_BOX_FRICTION,
                    "dynamic_friction_range": DRS_BOX_FRICTION, "restitution_range": (0.0, 0.0), "num_buckets": 4096},
        )  # fmt: skip
    if base == "dr_safe" or "drfs" in suffixes:
        cmd.push_prob, cmd.push_speed_range = DR_PUSH_PROB, DR_PUSH_SPEED
        cmd.push_time_range = (0.0, time_limit(cmd.jump))
        if base == "dr_safe":
            _boxes(env_cfg, [(top, top, C.BOX_SIZE[2]) for top in DR_BOX_TOPS])
        friction = (BODY_FRICTION[0] * DR_GROUND_FRICTION[0], BODY_FRICTION[1] * DR_GROUND_FRICTION[1])
        env_cfg.events.physics_material.params["static_friction_range"] = friction
        env_cfg.events.physics_material.params["dynamic_friction_range"] = friction
        env_cfg.events.box_friction = EventTerm(
            func=mdp.BoxFrictionPerRobot,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("box"), "static_friction_range": DR_BOX_FRICTION,
                    "dynamic_friction_range": DR_BOX_FRICTION, "restitution_range": (0.0, 0.0), "num_buckets": 4096},
        )  # fmt: skip
    if base == "leap":
        for event in ("face_touch", "platform_face", "box_touch"):
            setattr(terms, event, _event(event))


def apply_condition(env_cfg: "JumpScratchEnvCfg", condition: str) -> None:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {tuple(CONDITIONS)}")
    c, scene, cmd = CONDITIONS[condition], env_cfg.scene, env_cfg.commands.jump_start
    if "ground_friction" in c:
        f = c["ground_friction"]
        scene.terrain.physics_material = scene.terrain.physics_material.replace(static_friction=f, dynamic_friction=f)
        env_cfg.sim.physics_material = scene.terrain.physics_material
    if "box_friction" in c:
        f, spawn = c["box_friction"], scene.box.spawn
        material = spawn.physics_material.replace(static_friction=f, dynamic_friction=f)
        scene.box = scene.box.replace(spawn=spawn.replace(physics_material=material))
    cmd.push_speed = c.get("push_speed", 0.0)
    cmd.start_side = c.get("start_side")
    if "delay_steps" in c:
        env_cfg.actions.joint_pos.delay_steps = (c["delay_steps"], c["delay_steps"])


@configclass
class JumpScratchEnvCfg(ManagerBasedRLEnvCfg):
    """Call ``configure(task)`` before use."""

    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    scene: BoxClimbSceneCfg = BoxClimbSceneCfg(num_envs=4096, env_spacing=C.ENV_SPACING)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = C.DECIMATION
        self.sim.dt = C.SIM_DT
        self.sim.render_interval = C.DECIMATION
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = C.SIM_DT
        self.scene.contact_forces.history_length = C.DECIMATION  # every physics step of a policy step
        self.commands.jump_start.randomization_ramp_steps = tuple(i * STEPS_PER_ITERATION for i in RANDOMIZATION_RAMP_ITERATIONS)
        self.viewer.origin_type = "asset_root"  # side view of robot 0, as the TO-guided policy's
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.viewer.eye = (0.4, -2.6, 1.0)
        self.viewer.lookat = (0.4, 0.0, 0.3)

    def configure(self, task: str) -> "JumpScratchEnvCfg":
        """The task's attempt length, contact sensors and spoils (README.md)."""
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
        self.commands.jump_start.jump = task
        self.episode_length_s = time_limit(task)
        one = task == "ground_to_box"  # jump 1 alone needs no platform sensors
        sensors = [(f"obstacle_{link}", link, OBSTACLES[:1] if one else OBSTACLES) for link in mdp.OTHER_LINKS]
        sensors += [] if one else [(f"platform_{foot}", foot, OBSTACLES[1:]) for foot in FEET]
        for name, link, prims in sensors:
            setattr(self.scene, name, ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/Robot/{link}", filter_prim_paths_expr=list(prims),
                                                       update_period=C.SIM_DT, history_length=C.DECIMATION))
        if task == "downbox":
            self.terminations.back_up, self.terminations.early_down = _event("back_up"), _event("early_down")
        elif task == "double":
            self.terminations.early_platform, self.terminations.ground_touch = _event("early_platform"), _event("ground_touch")
        return self

    def eval_mode(self) -> "JumpScratchEnvCfg":
        """Full start ranges; JUMP_SELF_COLLISION=1 judges a _selfcol policy with its legs colliding, as it trained."""
        self.commands.jump_start.randomization_ramp_steps = None
        if os.environ.get("JUMP_SELF_COLLISION") == "1":
            _self_collision(self)
            print("[INFO] Read back: self-collision on (JUMP_SELF_COLLISION=1)")
        return self
