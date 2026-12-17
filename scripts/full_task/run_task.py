"""Run the full task: push the box to the jump spot, climb ground -> box -> platform, move the top box,
jump back down.

Every episode starts with the robot and the box at random poses (the envelope of the push
scenarios A-E, scripts/push_mppi/scenarios.py); the box target is fixed (sequencer.BOX_TARGET:
where the jump policies expect it). With --top_box (default) a second box stands on the platform
(constants.TOP_BOX_START, behind the landing zone and off the robot's centre line); after the
climb the robot walks away from the edge (reposition_top) and pushes it into the platform's storage row (constants.TOP_BOX_TARGET, the yellow
marking) with the same push skill (skills/push, TOP_BOX_PARAMS: stay on the platform top), then
goes down. The sequencer picks each next skill when one ends; this
script only runs the simulator, builds the robot state and logs every skill attempt.

    --push       mppi | mppi_only | mppi_planner   the push skill (skills/push), or an older push_mppi preset
    --jump       to | rl                    TO-guided jumps (two policies) or from scratch (one double jump)
    --sequencer  fixed | value              the fixed order, or value-based choices (sequencer/value.py)
    --[no-]top_box                          the top box and its push (default on)
The way down is the from-scratch way-down policy for both --jump choices.

Examples (repository root):
    python scripts/full_task/run_task.py --push mppi --jump to --episodes 8 --num_envs 4
    python scripts/full_task/run_task.py --push mppi_only --jump rl --scene warehouse --mode gui --episodes 1
    python scripts/full_task/run_task.py --mode headless --video --episodes 4   # one MP4 per episode in videos/

Output: outputs/full_task/<date_time>_<push>_<jump>_<sequencer>/
    trials.csv     one row per skill attempt (common/formats.py trial log: the sequencer's training data)
    episodes.csv   one row per episode: result, time, the skills run, how it ended
    summary.json   success rate and mean completion time
    jump_starts.npz  the robot's state (joints, base height and tilt) each time a climb started
"""

import argparse

from go2_box_climb.envs.scene import SCENES
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Run the full box-climbing task with the sequencer.")
parser.add_argument("--push", choices=("mppi", "mppi_only", "mppi_planner"), default="mppi",
                    help="mppi: the push skill (skills/push); mppi_only / mppi_planner: the older push_mppi presets.")
parser.add_argument("--jump", choices=("to", "rl"), default="to")
parser.add_argument("--sequencer", choices=("fixed", "value"), default="fixed")
parser.add_argument("--hard", action="store_true",
                    help="Harder starts for the sequencer study: every walk to the jump start ends off its target "
                         "(sideways +-20 cm, heading +-20 deg, 15 cm closer to 10 cm farther), drawn anew each walk.")
parser.add_argument("--value_model", default="policies/sequencer/value_model.pkl",
                    help="--sequencer value: the fitted success models (scripts/sequencer/fit_value_model.py).")
parser.add_argument("--scene", choices=SCENES, default="basic")
parser.add_argument("--top_box", action=argparse.BooleanOptionalAction, default=True,
                    help="A second box on the platform, pushed into the storage row after the climb (default on).")
parser.add_argument("--episodes", type=int, default=4, help="Total episodes.")
parser.add_argument("--num_envs", type=int, default=4, help="Episodes run side by side (basic scene only).")
parser.add_argument("--max_time", type=float, default=180.0, help="Time budget per episode [s].")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--box_friction", type=float, default=None,
                    help="Box friction (default: the shared BOX_FRICTION, 1.0). The jumps train over 0.5-1.0; "
                         "tuned and evaluated at 1.0; it also sets the box-ground friction the push works against.")
parser.add_argument("--jump1_policy", default=None, help="--jump to: TorchScript policy for jump 1 (default: the released one).")
parser.add_argument("--jump2_policy", default=None, help="--jump to: TorchScript policy for jump 2 (default: the released one).")
parser.add_argument("--double_policy", default=None, help="--jump rl: climb policy checkpoint (default: the released one).")
parser.add_argument("--downbox_policy", default=None, help="Way-down policy checkpoint (default: the released one).")
parser.add_argument("--robot_friction", type=float, default=None,
                    help="Friction of every robot body (default: the shared ROBOT_FRICTION, 1.0; all policies trained 0.4-1.25). "
                         "Feet on the box get robot x box friction.")
parser.add_argument("--video_size", type=int, nargs=2, default=None, metavar=("W", "H"),
                    help="--video: render size in pixels (default: the viewport's, 1280 720).")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
if args.scene == "warehouse" or args.video:  # --video: one env, one MP4 per episode
    args.num_envs = 1
args.num_envs = min(args.num_envs, args.episodes)
simulation_app = launch(args)

# --- Everything below needs the simulator to be running ---
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.utils.video import VideoRecorder, set_frame_size  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import add_top_box, get_scene_cfg_class, set_robot_friction  # noqa: E402
from go2_box_climb.sequencer import BOX_TARGET, ValueModel  # noqa: E402
from go2_box_climb.sequencer.episode import JUMP_STARTS, Episode, sample_start, yaw_quat  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
VALUE_MODEL = ValueModel.load(REPO_ROOT / args.value_model) if args.sequencer == "value" else None


def main():
    out = REPO_ROOT / "outputs" / "full_task" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.push}_{args.jump}_{args.sequencer}{'_hard' if args.hard else ''}"
    out.mkdir(parents=True, exist_ok=True)
    trials_path = str(out / "trials.csv")
    rng = np.random.default_rng(args.seed)

    scene_cfg = get_scene_cfg_class(args.scene)(num_envs=args.num_envs)
    if args.box_friction is not None:
        mat = scene_cfg.box.spawn.physics_material.replace(static_friction=args.box_friction, dynamic_friction=args.box_friction)
        scene_cfg.box = scene_cfg.box.replace(spawn=scene_cfg.box.spawn.replace(physics_material=mat))
    if args.top_box:
        add_top_box(scene_cfg)
    if args.jump == "rl":  # the from-scratch policies trained and are evaluated with the legs colliding
        props = scene_cfg.robot.spawn.articulation_props.replace(enabled_self_collisions=True)
        scene_cfg.robot = scene_cfg.robot.replace(spawn=scene_cfg.robot.spawn.replace(articulation_props=props))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    robot, box, contacts = scene["robot"], scene["box"], scene["contact_forces"]
    top_box = scene["top_box"] if args.top_box else None
    if args.robot_friction is None:
        args.robot_friction = C.ROBOT_FRICTION
    set_robot_friction(robot, args.robot_friction)
    assert list(robot.joint_names) == list(C.JOINT_NAMES), f"Joint order mismatch: {robot.joint_names}"
    T = lambda x: (x.torch if hasattr(x, "torch") else x).detach().cpu().numpy().astype(float)  # noqa: E731
    origins = scene.env_origins.cpu().numpy()
    feet_b = [robot.body_names.index(f) for f in FEET]
    feet_s = [contacts.body_names.index(f) for f in FEET]
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=sim.device, dtype=torch.float32)
    render = args.mode != "headless" or args.video
    if args.video and args.video_size:
        set_frame_size(*args.video_size)
    if render:
        o = origins[0]
        sim.set_camera_view(eye=(o[0] - 1.8, o[1] - 4.5, 2.8), target=(o[0] + 2.2, o[1], 0.4))

    def states() -> list[TaskState]:
        """Every robot's state; time = its episode clock (the TO-guided jumps follow their reference with it)."""
        rp, rq, rv, rw = (T(robot.data.root_pos_w), T(robot.data.root_quat_w), T(robot.data.root_lin_vel_w),
                          T(robot.data.root_ang_vel_w))
        jp, jv, fp = T(robot.data.joint_pos), T(robot.data.joint_vel), T(robot.data.body_pos_w)[:, feet_b]
        bp, bq, bv, bw = T(box.data.root_pos_w), T(box.data.root_quat_w), T(box.data.root_lin_vel_w), T(box.data.root_ang_vel_w)
        force = np.linalg.norm(T(contacts.data.net_forces_w_history)[:, :, feet_s], axis=-1).max(axis=1)  # as the jump envs read it
        tp, tq = (T(top_box.data.root_pos_w) - origins, T(top_box.data.root_quat_w)) if top_box else ([None] * args.num_envs,) * 2
        return [TaskState(base_pos=rp[i] - origins[i], base_quat=rq[i], base_lin_vel=rv[i], base_ang_vel=rw[i],
                          joint_pos=jp[i], joint_vel=jv[i], box_pos=bp[i] - origins[i], box_quat=bq[i], box_lin_vel=bv[i],
                          box_ang_vel=bw[i], foot_pos=fp[i] - origins[i], foot_contact=force[i] > 1.0, time=runs[i].t,
                          top_box_pos=tp[i], top_box_quat=tq[i])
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
        if top_box is not None:  # back to its start on the platform
            tx, ty, tyaw = C.TOP_BOX_START
            top_box.write_root_pose_to_sim_index(root_pose=pose(tx, ty, C.PLATFORM_SIZE[2] + C.BOX_SIZE[2] / 2, tyaw), env_ids=ids)
            top_box.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
        scene.reset(ids)

    runs = [Episode(i, args, VALUE_MODEL) for i in range(args.num_envs)]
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
    video = None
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
                if video is not None:
                    video.close()
                    video = None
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
            sim.step(render=(render and k == C.DECIMATION - 1))
            scene.update(C.SIM_DT)
        new = None
        for i, r in enumerate(runs):
            if active[i]:
                r.t += C.POLICY_DT
                if r.pending is not None:
                    new = new or states()
                    r.start(r.pending, new[i])
                    r.pending = None
        if args.video and active[0]:  # real speed: one frame per policy step
            video = video or VideoRecorder(f"full_task_{args.jump}_{args.scene}_ep{runs[0].number}", fps=1 / C.POLICY_DT)
            video.capture()

    with open(out / "episodes.csv", "w") as f:
        f.write("episode,env,success,time_s,end,skills\n")
        for e in sorted(results, key=lambda e: e["episode"]):
            f.write(f"{e['episode']},{e['env']},{e['success']},{e['time_s']},{e['end']},{e['skills']}\n")
    done = [e for e in results if e["success"]]
    summary = {"push": args.push, "jump": args.jump, "sequencer": args.sequencer, "hard": args.hard,
               "box_friction": args.box_friction if args.box_friction is not None else C.BOX_FRICTION,
               "robot_friction": args.robot_friction, "episodes": len(results),
               "successes": len(done), "success_rate": round(len(done) / max(len(results), 1), 3),
               "mean_time_success_s": round(float(np.mean([e["time_s"] for e in done])), 1) if done else None,
               "wall_time_min": round((time.time() - wall0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if JUMP_STARTS:
        np.savez(out / "jump_starts.npz", **{k: np.stack([j[k] for j in JUMP_STARTS]) for k in JUMP_STARTS[0]})
    print(f"[INFO] Done: {summary['successes']}/{summary['episodes']} episodes succeeded. Saved: {out}")


if __name__ == "__main__":
    main()
    close_app(simulation_app)
