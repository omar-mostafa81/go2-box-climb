"""Run the full task: push the box to the jump spot, climb ground -> box -> platform, jump back down.

Every episode starts with the robot and the box at random poses (the envelope of the push
scenarios A-E, scripts/push_mppi/scenarios.py); the box target is fixed (sequencer.BOX_TARGET:
where the jump policies expect it). The sequencer picks each next skill when one ends; this
script only runs the simulator, builds the robot state and logs every skill attempt.

    --push       mppi_only | mppi_planner   which push skill preset
    --jump       to | rl                    TO-guided jumps (two policies) or from scratch (one double jump)
    --sequencer  fixed                      the sequencer (value-based: next step)
The way down is the from-scratch way-down policy for both --jump choices.

Examples (repository root):
    python scripts/full_task/run_task.py --push mppi_planner --jump to --episodes 8 --num_envs 4
    python scripts/full_task/run_task.py --push mppi_only --jump rl --scene warehouse --mode gui --episodes 1

Output: outputs/full_task/<date_time>_<push>_<jump>_<sequencer>/
    trials.csv     one row per skill attempt (common/formats.py trial log: the sequencer's training data)
    episodes.csv   one row per episode: result, time, the skills run, how it ended
    summary.json   success rate and mean completion time
"""

import argparse

from go2_box_climb.envs.scene import SCENES
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Run the full box-climbing task with the sequencer.")
parser.add_argument("--push", choices=("mppi_only", "mppi_planner"), default="mppi_planner")
parser.add_argument("--jump", choices=("to", "rl"), default="to")
parser.add_argument("--sequencer", choices=("fixed",), default="fixed")
parser.add_argument("--scene", choices=SCENES, default="basic")
parser.add_argument("--episodes", type=int, default=4, help="Total episodes.")
parser.add_argument("--num_envs", type=int, default=4, help="Episodes run side by side (basic scene only).")
parser.add_argument("--max_time", type=float, default=180.0, help="Time budget per episode [s].")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--box_friction", type=float, default=None,
                    help="Box friction (default: the shared BOX_FRICTION, 0.5). The TO-guided jumps trained over 0.5-2.0, "
                         "tuned and evaluated at 1.0; it also sets the box-ground friction the push works against.")
parser.add_argument("--robot_friction", type=float, default=1.0,
                    help="Friction of every robot body (all policies trained 0.4-1.25; Isaac's default would be 0.5). "
                         "Feet on the box get robot x box friction.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
if args.scene == "warehouse":
    args.num_envs = 1
args.num_envs = min(args.num_envs, args.episodes)
simulation_app = launch(args)

# --- Everything below needs the simulator to be running ---
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.formats import append_trial_log  # noqa: E402
from go2_box_climb.common.skill import SkillStatus  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import get_scene_cfg_class  # noqa: E402
from go2_box_climb.sequencer import BOX_TARGET, FixedSequencer  # noqa: E402
from go2_box_climb.skills.jump.jump_from_scratch.jump_skill import JumpScratchSkill  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.jump_skill import JumpTrackingSkill  # noqa: E402
from go2_box_climb.skills.locomotion import WalkSkill  # noqa: E402
from go2_box_climb.skills.push_mppi.push_skill import PushMPPISkill, preset_config  # noqa: E402
from go2_box_climb.skills.reposition import RepositionSkill, down_start_waypoints, jump_start_waypoints  # noqa: E402
from go2_box_climb.skills.reposition.reposition_skill import BACK_OFF_DISTANCE  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

# Start poses: the envelope of the platform push scenarios A-E (box), and around the default start (robot)
BOX_START = {"x": (1.0, 1.4), "y": (-0.5, 0.5), "yaw_deg": (-60.0, 60.0)}
ROBOT_START = {"x": (-0.5, 0.2), "y": (-0.5, 0.5), "yaw_deg": (-45.0, 45.0)}
MIN_CLEARANCE = 0.45  # robot base to the nearest point of the box outline at the start [m]
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def yaw_quat(yaw: float) -> list[float]:
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def yaw_of(q) -> float:
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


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


class Episode:
    """One robot's skills, sequencer and the bookkeeping of its current episode."""

    def __init__(self, env_id: int):
        self.env_id = env_id
        self.skills = {
            "push": PushMPPISkill(config=preset_config(args.push, goal=BOX_TARGET)),
            "reposition_jump": RepositionSkill(WalkSkill(), jump_start_waypoints, name="reposition_jump", back_off=BACK_OFF_DISTANCE),
            "reposition_down": RepositionSkill(WalkSkill(), down_start_waypoints, name="reposition_down"),
            "jump_down": JumpScratchSkill("downbox"),
        }
        if args.jump == "to":
            self.skills["jump_ground_box"] = JumpTrackingSkill("ground_to_box")
            self.skills["jump_box_platform"] = JumpTrackingSkill("box_to_platform")
        else:
            self.skills["jump_double"] = JumpScratchSkill("double")
        self.seq = FixedSequencer(args.jump)
        self.number, self.pending, self.t = -1, None, 0.0

    def prefix(self) -> str:
        return f"[env {self.env_id} ep {self.number}] "

    def start(self, number: int, state: TaskState) -> None:
        self.number, self.t, self.history, self.attempt = number, 0.0, [], 0
        self.key = None
        state.time = 0.0  # the episode clock restarts (the state may carry the previous episode's)
        self._next(state, last=None, success=False, reason="")

    def _next(self, state, last, success, reason) -> None:
        self.key = self.seq.next_skill(last, success, reason, prefix=self.prefix())
        if self.key is not None:
            self.skill, self.skill_t0, self.just_started = self.skills[self.key], self.t, True
            self.start_fields = box_log_fields(state)
            self.skill.reset(state)
            self.history.append(self.key)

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
        print(f"{self.prefix()}{self.key}: {status.value.upper()} ({reason}) after {dur:.1f} s{moved}")
        append_trial_log(trials_path, {"skill": self.key, "variant": f"{args.push}+{args.jump}+{args.sequencer}",
                                       "trial_id": f"{self.number}-{self.attempt}", "success": int(ok),
                                       "duration_s": round(dur, 2), "failure_reason": "" if ok else reason,
                                       **self.start_fields})
        self.attempt += 1
        self.end = f"{self.key}:{reason}"
        self._next(state, last=self.key, success=ok, reason=reason)

    def over(self) -> bool:
        return self.key is None or self.t >= args.max_time


def main():
    out = REPO_ROOT / "outputs" / "full_task" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.push}_{args.jump}_{args.sequencer}"
    out.mkdir(parents=True, exist_ok=True)
    trials_path = str(out / "trials.csv")
    rng = np.random.default_rng(args.seed)

    scene_cfg = get_scene_cfg_class(args.scene)(num_envs=args.num_envs)
    if args.box_friction is not None:
        mat = scene_cfg.box.spawn.physics_material.replace(static_friction=args.box_friction, dynamic_friction=args.box_friction)
        scene_cfg.box = scene_cfg.box.replace(spawn=scene_cfg.box.spawn.replace(physics_material=mat))
    if args.jump == "rl":  # the from-scratch policies trained and are evaluated with the legs colliding
        props = scene_cfg.robot.spawn.articulation_props.replace(enabled_self_collisions=True)
        scene_cfg.robot = scene_cfg.robot.replace(spawn=scene_cfg.robot.spawn.replace(articulation_props=props))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    robot, box, contacts = scene["robot"], scene["box"], scene["contact_forces"]
    mat = wp.to_torch(robot.root_view.get_material_properties()).clone()  # (envs, shapes, [static, dynamic, restitution])
    mat[..., :2] = args.robot_friction
    robot.root_view.set_material_properties(wp.from_torch(mat, dtype=wp.float32),
                                            wp.from_torch(torch.arange(args.num_envs, dtype=torch.int32), dtype=wp.int32))
    assert list(robot.joint_names) == list(C.JOINT_NAMES), f"Joint order mismatch: {robot.joint_names}"
    T = lambda x: (x.torch if hasattr(x, "torch") else x).detach().cpu().numpy().astype(float)  # noqa: E731
    origins = scene.env_origins.cpu().numpy()
    feet_b = [robot.body_names.index(f) for f in FEET]
    feet_s = [contacts.body_names.index(f) for f in FEET]
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=sim.device, dtype=torch.float32)
    if args.mode != "headless":
        o = origins[0]
        sim.set_camera_view(eye=(o[0] - 1.5, o[1] - 3.5, 2.2), target=(o[0] + 1.8, o[1], 0.3))

    def states() -> list[TaskState]:
        """Every robot's state; time = its episode clock (the TO-guided jumps follow their reference with it)."""
        rp, rq, rv, rw = (T(robot.data.root_pos_w), T(robot.data.root_quat_w), T(robot.data.root_lin_vel_w),
                          T(robot.data.root_ang_vel_w))
        jp, jv, fp = T(robot.data.joint_pos), T(robot.data.joint_vel), T(robot.data.body_pos_w)[:, feet_b]
        bp, bq, bv, bw = T(box.data.root_pos_w), T(box.data.root_quat_w), T(box.data.root_lin_vel_w), T(box.data.root_ang_vel_w)
        force = np.linalg.norm(T(contacts.data.net_forces_w_history)[:, :, feet_s], axis=-1).max(axis=1)  # as the jump envs read it
        return [TaskState(base_pos=rp[i] - origins[i], base_quat=rq[i], base_lin_vel=rv[i], base_ang_vel=rw[i],
                          joint_pos=jp[i], joint_vel=jv[i], box_pos=bp[i] - origins[i], box_quat=bq[i], box_lin_vel=bv[i],
                          box_ang_vel=bw[i], foot_pos=fp[i] - origins[i], foot_contact=force[i] > 1.0, time=runs[i].t)
                for i in range(args.num_envs)]

    def place(i: int) -> None:
        (rx, ry, ryaw), (bx, by, byaw) = sample_start(rng)
        o, ids = origins[i], torch.tensor([i], device=sim.device)
        pose = lambda x, y, z, yaw: torch.tensor([[o[0] + x, o[1] + y, z, *yaw_quat(yaw)]], device=sim.device)  # noqa: E731
        zero = torch.zeros(1, 6, device=sim.device)
        robot.write_root_pose_to_sim_index(root_pose=pose(rx, ry, C.ROBOT_START_POS[2], ryaw), env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
        robot.write_joint_state_to_sim_index(position=default_q.unsqueeze(0), velocity=torch.zeros(1, 12, device=sim.device),
                                             env_ids=ids)
        box.write_root_pose_to_sim_index(root_pose=pose(bx, by, C.BOX_SIZE[2] / 2, byaw), env_ids=ids)
        box.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
        scene.reset(ids)

    runs = [Episode(i) for i in range(args.num_envs)]
    for i in range(args.num_envs):
        place(i)
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(C.SIM_DT)
    started = 0
    for i, s in enumerate(states()):
        runs[i].start(started, s)
        started += 1
    results, active = [], [True] * args.num_envs
    print(f"[INFO] {args.episodes} episodes, {args.num_envs} side by side: push {args.push}, jump {args.jump}, "
          f"sequencer {args.sequencer}, box target {np.round(BOX_TARGET, 3).tolist()}, box friction "
          f"{args.box_friction if args.box_friction is not None else C.BOX_FRICTION}, robot friction {args.robot_friction}. Output: {out}")
    wall0 = time.time()
    while simulation_app.is_running() and any(active):
        sts = states()
        targets = default_q.repeat(args.num_envs, 1)
        for i, r in enumerate(runs):
            if not active[i]:
                continue
            r.step_status(sts[i], trials_path)
            if r.over():
                ok = r.seq.done()
                end = "success" if ok else ("time budget" if r.t >= args.max_time else r.end)
                results.append({"episode": r.number, "env": i, "success": int(ok), "time_s": round(r.t, 1),
                                "skills": " > ".join(r.history), "end": end})
                print(f"{r.prefix()}EPISODE {'SUCCESS' if ok else 'FAILED'} after {r.t:.1f} s ({end}): {' > '.join(r.history)}")
                if started < args.episodes:  # new random start; the episode begins after one physics step
                    place(i)
                    r.pending, started = started, started + 1
                else:
                    active[i] = False
                continue
            targets[i] = default_q + C.ACTION_SCALE * torch.tensor(r.skill.act(sts[i]), device=sim.device, dtype=torch.float32)
        robot.set_joint_position_target_index(target=targets)
        for k in range(C.DECIMATION):
            scene.write_data_to_sim()
            sim.step(render=(args.mode != "headless" and k == C.DECIMATION - 1))
            scene.update(C.SIM_DT)
        new = None
        for i, r in enumerate(runs):
            if active[i]:
                r.t += C.POLICY_DT
                if r.pending is not None:
                    new = new or states()
                    r.start(r.pending, new[i])
                    r.pending = None

    with open(out / "episodes.csv", "w") as f:
        f.write("episode,env,success,time_s,end,skills\n")
        for e in sorted(results, key=lambda e: e["episode"]):
            f.write(f"{e['episode']},{e['env']},{e['success']},{e['time_s']},{e['end']},{e['skills']}\n")
    done = [e for e in results if e["success"]]
    summary = {"push": args.push, "jump": args.jump, "sequencer": args.sequencer,
               "box_friction": args.box_friction if args.box_friction is not None else C.BOX_FRICTION,
               "robot_friction": args.robot_friction, "episodes": len(results),
               "successes": len(done), "success_rate": round(len(done) / max(len(results), 1), 3),
               "mean_time_success_s": round(float(np.mean([e["time_s"] for e in done])), 1) if done else None,
               "wall_time_min": round((time.time() - wall0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[INFO] Done: {summary['successes']}/{summary['episodes']} episodes succeeded. Saved: {out}")


if __name__ == "__main__":
    main()
    close_app(simulation_app)
