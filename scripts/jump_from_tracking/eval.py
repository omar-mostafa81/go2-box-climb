"""Evaluate the jump-tracking policy (or the bare reference): success rate over many attempts.

Each round resets all robots (new random start conditions from common/constants.py) and
runs until every robot has finished ONE attempt; only that first attempt counts. Each
attempt is logged as one row of the shared trial log (common/formats.py
TRIAL_LOG_COLUMNS: skill, variant, start conditions, success, duration, failure reason),
so the box-placement study and the sequencer can read it.

    --checkpoint <run>/model_<N>.pt   evaluate the trained policy (variant "to_rl")
    --open_loop                       no policy, the motors follow the reference
                                      (variant "reference_open_loop")
    --stress factor=level             stress test: one condition harder than normal
                                      (envs/jump_from_tracking/stress.py); repeat to combine
    --motion                          also measure, per attempt, the front legs after landing,
                                      the rear feet before take-off, thigh/calf contacts,
                                      where the rear feet land, how close the rear calves
                                      come to the box edge, and how far the feet slide after
                                      landing (motion_check.py)

Output (never overwritten, a new time stamp per run):
    checkpoint:  <run>/eval/<model_N>_<jump>_<date_time>_trials.csv and _summary.json
    open loop:   outputs/jump_from_tracking/eval/open_loop_<jump>_<date_time>_trials.csv and _summary.json
    stress:      the same folder + stress/, the setting in the file name and in the summary
                 (scripts/jump_from_tracking/stress_report.py turns a sweep into a table and plot)
    --motion:    the same folder, <...>_motion.csv (one row per attempt, same trial_id) and a printed summary

Examples (from the repository root):
    python scripts/jump_from_tracking/eval.py --jump ground_to_box \
        --checkpoint logs/rsl_rl/go2_jump_track_ground_to_box/<run>/model_1499.pt
    python scripts/jump_from_tracking/eval.py --jump ground_to_box --open_loop --rounds 1 \
        --reference outputs/jump_from_tracking/placeholder_jump_ground_to_box.npz
    python scripts/jump_from_tracking/eval.py --jump ground_to_box --stress push=0.5 \
        --checkpoint logs/rsl_rl/go2_jump_track_ground_to_box/<run>/model_1499.pt
"""

import argparse

from go2_box_climb.envs.jump_from_tracking.stress import parse_stress, stress_tag
from go2_box_climb.skills.jump.jump_from_tracking.reference import JUMPS, reference_file
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Evaluate the jump-tracking policy (success rate).")
parser.add_argument("--jump", choices=JUMPS, required=True)
parser.add_argument("--reference", type=str, default=None, help="Reference .npz (default: references/).")
who = parser.add_mutually_exclusive_group(required=True)
who.add_argument("--checkpoint", type=str, help="Checkpoint (.pt) to evaluate.")
who.add_argument("--open_loop", action="store_true", help="No policy: follow the reference's joint angles.")
parser.add_argument("--num_envs", type=int, default=256, help="Robots per round (one attempt each).")
parser.add_argument("--rounds", type=int, default=4, help="Rounds (attempts = num_envs * rounds).")
parser.add_argument(
    "--stress", action="append", metavar="FACTOR=LEVEL", help="Stress test: a harder condition (stress.py); repeatable."
)
parser.add_argument(
    "--motion", action="store_true", help="Also log per-attempt motion measures (motion_check.py)."
)
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
reference = reference_file(args.jump, args.reference)  # fail fast, before Isaac Sim starts
stress = parse_stress(args.stress)

simulation_app = launch(args)

# --- Everything below needs the simulator to be running ---
import csv  # noqa: E402
import importlib.metadata  # noqa: E402
import json  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_box_climb.common.formats import append_trial_log  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.agents import JumpTrackPPORunnerCfg  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.jump_env_cfg import COMMAND, JumpTrackEnvCfg  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.mdp import FEET, FOOT_RADIUS, _t, open_loop_actions  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.checks import feet_on_target  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.jump_policy import SKILL_NAMES  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.landing import front_leg_errors  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import (  # noqa: E402
    LEG_BODIES,
    REAR_FEET,
    MotionLog,
    calf_edge_clearance,
    inside_near_edge,
    motion_summary,
)
from go2_box_climb.skills.jump.jump_from_tracking.reference import PLACEHOLDER_DIR  # noqa: E402

OUTCOMES = ("success", "fall_contact", "fall_tilt", "time_out")  # priority if several happen at once


def main():
    # shared jump rules only: no training aids (early stop, part-way starts), full start/box ranges
    env_cfg = JumpTrackEnvCfg().configure(args.jump, str(reference)).eval_mode()
    if args.stress:
        env_cfg.stress_mode(stress)
    env_cfg = resolve_presets(env_cfg)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
    u = env.unwrapped
    cmd = u.command_manager.get_term(COMMAND)
    tm = u.termination_manager
    if args.motion:  # feet and legs among the robot's bodies and in the contact sensor (motion_check.py)
        robot = u.scene["robot"]
        sensor = u.scene.sensors[cmd.cfg.contact_sensor_name]
        origins = u.scene.env_origins
        rear = list(REAR_FEET)
        feet_bodies, _ = robot.find_bodies(list(FEET), preserve_order=True)
        feet_sensor, _ = sensor.find_bodies(list(FEET), preserve_order=True)
        leg_sensor = [sensor.find_bodies(list(names), preserve_order=True)[0] for names in LEG_BODIES]
        # a calf body's frame sits at its knee (calf joint), like go2_geometry's calf_length (knee -> foot center)
        rear_knees, _ = robot.find_bodies([f"{FEET[i][:2]}_calf" for i in REAR_FEET], preserve_order=True)

        def touching(ids):  # (N, len(ids)) bool: these bodies touch something (contact force)
            return torch.linalg.norm(_t(sensor.data.net_forces_w)[:, ids, :], dim=-1) > cmd.cfg.foot_contact_force

        def motion_inputs():  # this step's measurements for MotionLog.update (env frame)
            feet = _t(robot.data.body_pos_w)[:, feet_bodies, :] - origins.unsqueeze(1)
            knees = _t(robot.data.body_pos_w)[:, rear_knees, :] - origins.unsqueeze(1)
            box_pos, box_quat = _t(cmd.box.data.root_pos_w) - origins, _t(cmd.box.data.root_quat_w)
            return {
                "rear_calf_clear": calf_edge_clearance(args.jump, knees, feet[:, rear], box_pos, box_quat),
                "feet_xy": feet[..., :2],
                "feet_contact": touching(feet_sensor),
                "rear_feet_xy": feet[:, rear, :2],
                "rear_contact": touching(feet_sensor)[:, rear],
                "leg_touch": torch.stack([touching(ids).any(dim=-1) for ids in leg_sensor], dim=-1),
                "rear_edge": inside_near_edge(args.jump, feet, box_pos, box_quat)[:, rear],
                "rear_on_top": feet_on_target(args.jump, feet, box_pos, box_quat, FOOT_RADIUS)[:, rear],
            }

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.checkpoint:
        agent_cfg = JumpTrackPPORunnerCfg().for_jump(args.jump)
        agent_cfg.device = args.device
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=u.device)
        variant = "to_rl"
        out_dir = Path(args.checkpoint).parent / "eval"
        prefix = f"{Path(args.checkpoint).stem}_{args.jump}_{stamp}"
    else:

        def policy(_obs):
            return open_loop_actions(u, COMMAND)

        variant = "reference_open_loop"
        out_dir = PLACEHOLDER_DIR / "eval"
        prefix = f"open_loop_{args.jump}_{stamp}"
    if args.stress:  # kept apart from the normal evaluations (the trial logs other parts read)
        out_dir = out_dir / "stress"
        prefix = prefix.replace(f"_{stamp}", f"_{stress_tag(stress)}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{prefix}_trials.csv"

    n, dev = args.num_envs, u.device
    trial_id = 0
    totals = dict.fromkeys(OUTCOMES, 0)
    success_durations = []
    motion_rows = []
    for r in range(args.rounds):
        u.reset()
        obs = env.get_observations()
        # start conditions of this round's attempts (the command term draws them at reset)
        start = {
            "box_gap": cmd.box_gap.clone(),
            "box_offset_y": cmd.box_offset_y.clone(),
            "box_yaw": cmd.box_yaw.clone(),
            "robot_x": cmd.start_xy[:, 0].clone(),
            "robot_y": cmd.start_xy[:, 1].clone(),
            "robot_yaw": cmd.start_yaw.clone(),
        }
        if args.motion:  # how far the anchoring moves this attempt's path (reference.py)
            shift = cmd.track.anchor_shift(cmd.anchor)
            motion_start = {
                "start_distance_m": cmd.start_distance.clone(),
                "shift_forward_m": shift[:, 0],
                "shift_left_m": shift[:, 1],
            }
            motion = None
        finished = torch.zeros(n, dtype=torch.bool, device=dev)
        outcome = torch.full((n,), -1, dtype=torch.long, device=dev)
        duration = torch.zeros(n, device=dev)
        for k in range(u.max_episode_length + 1):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            new = dones.bool() & ~finished
            if new.any():
                undecided = new.clone()
                for i, name in enumerate(OUTCOMES):
                    hit = undecided & tm.get_term(name)
                    outcome[hit] = i
                    undecided &= ~hit
                duration[new] = (k + 1) * u.step_dt
                finished |= new
            if args.motion:  # robots that just finished are already reset: only the others count
                with torch.inference_mode():
                    m = motion_inputs()
                    if motion is None:  # after the first step: where the rear feet stand at the start
                        xy0 = m["rear_feet_xy"]
                        motion = MotionLog(xy0, cmd.start_yaw.clone(), cmd.track.front_liftoff_time, u.step_dt)
                    err = front_leg_errors(_t(robot.data.joint_pos), cmd.final_joint_pos)
                    motion.update(~finished, cmd.time(), landed=cmd.front_landed(), front_err=err, **m)
            if finished.all():
                break
        if args.motion:
            res = {**motion_start, **motion.results()}
        for e in range(n):
            o = int(outcome[e])
            name = OUTCOMES[o] if o >= 0 else "not_finished"
            ok = name == "success"
            totals[name] = totals.get(name, 0) + 1
            if ok:
                success_durations.append(float(duration[e]))
            append_trial_log(
                str(csv_path),
                {
                    "skill": SKILL_NAMES[args.jump],
                    "variant": variant,
                    "trial_id": trial_id,
                    "success": int(ok),
                    "duration_s": round(float(duration[e]), 3),
                    **{key: round(float(v[e]), 4) for key, v in start.items()},
                    "failure_reason": "" if ok else name,
                },
            )
            if args.motion:
                row = {"trial_id": trial_id, **{key: round(float(v[e]), 4) for key, v in res.items()}}
                motion_rows.append({**row, "outcome": name})
            trial_id += 1
        print(f"[INFO] Round {r + 1}/{args.rounds}: success {(outcome == 0).float().mean().item():.1%}")

    attempts = trial_id
    summary = {
        "jump": args.jump,
        "variant": variant,
        "checkpoint": args.checkpoint,
        "reference": str(reference),
        "stress": stress,  # {} = normal evaluation
        "attempts": attempts,
        "success_rate": round(totals["success"] / attempts, 4),
        "outcomes": {k: round(v / attempts, 4) for k, v in totals.items()},
        "mean_success_duration_s": round(sum(success_durations) / len(success_durations), 3) if success_durations else None,
        "trials_csv": str(csv_path),
    }
    if args.motion:
        motion_path = out_dir / f"{prefix}_motion.csv"
        with open(motion_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(motion_rows[0]))
            writer.writeheader()
            writer.writerows(motion_rows)
        summary["motion_csv"] = str(motion_path)
        summary["motion"] = motion_summary(motion_rows)
    with open(out_dir / f"{prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[INFO] {attempts} attempts: " + ", ".join(f"{k} {v:.1%}" for k, v in summary["outcomes"].items()))
    for line in summary.get("motion", []):
        print(f"[INFO] {line}")
    print(f"[INFO] Saved: {csv_path}\n[INFO] Saved: {out_dir / f'{prefix}_summary.json'}")
    if args.motion:
        print(f"[INFO] Saved: {motion_path}")
    env.close()


if __name__ == "__main__":
    main()
    close_app(simulation_app)
