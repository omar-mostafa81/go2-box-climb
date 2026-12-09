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
                                      come to the box edge, how far the feet slide after
                                      landing, the take-off speed and flight height, and the
                                      body pitch and rear legs in the flight, next to the
                                      plan's (motion_check.py)
    --train_box_friction              a check: keep the training's box friction randomization,
                                      print the friction each box really got (read back from
                                      PhysX) and the success per friction band
    --stochastic                      a check: act like in training, the policy's action plus
                                      random noise of its learned spread (the Gaussian PPO
                                      samples from), instead of the noise-free action

Every evaluation also reports, per attempt, whether the robot made one real jump or which
jump rule it broke first (a step-up or crawl, a hop back, a leg touching, ...; landing.py),
when it broke it, when the one flight started and ended, and which feet touched where; and
where it ended, in the target's frame (base position, heading, tilt, joint angles;
motion_check.end_pose), with the spread over the successes after a real jump (jump 2 must
start from any of jump 1's end poses).
"Success" stays the shared rule, so it compares with the from-scratch policy; "success after
a real jump" is the share that also jumped.

Output (never overwritten, a new time stamp per run):
    checkpoint:  <run>/eval/<model_N>_<jump>_<date_time>_trials.csv, _jumps.csv, _end_pose.csv and _summary.json
    open loop:   outputs/jump_from_tracking/eval/open_loop_<jump>_<date_time>_... (the same files)
    stress:      the same folder + stress/, the setting in the file name and in the summary
                 (scripts/jump_from_tracking/stress_report.py turns a sweep into a table and plot);
                 --train_box_friction and --stochastic go there too (named in the file name)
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

from go2_box_climb.envs.jump_from_tracking.stress import check_factors, parse_stress, stress_tag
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
parser.add_argument(
    "--train_box_friction",
    action="store_true",
    help="Check: keep the training's box friction randomization and report the friction each box really got.",
)
parser.add_argument(
    "--stochastic",
    action="store_true",
    help="Check: act with the training's exploration noise (action + Gaussian noise of the learned std).",
)
parser.add_argument("--walk_starts", default=None,
                    help="Recorded climb starts (.npz, run_task.py's jump_starts.npz): some attempts start from them.")
parser.add_argument("--walk_start_prob", type=float, default=0.5, help="Share of attempts that start from --walk_starts.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
reference = reference_file(args.jump, args.reference)  # fail fast, before Isaac Sim starts
stress = parse_stress(args.stress)
check_factors(args.jump, stress)  # e.g. robot_lateral is for jump 1 only
if args.train_box_friction and "box_friction" in stress:
    parser.error("--train_box_friction and --stress box_friction=... cannot be combined")
if args.stochastic and not args.checkpoint:
    parser.error("--stochastic needs --checkpoint (the open-loop replay has no policy noise)")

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

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.formats import append_trial_log  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.agents import JumpTrackPPORunnerCfg  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.jump_env_cfg import (  # noqa: E402
    BOX_FRICTION_RANGE,
    COMMAND,
    EventsCfg,
    JumpTrackEnvCfg,
)
from go2_box_climb.envs.jump_from_tracking.mdp import FEET, FOOT_RADIUS, _t, open_loop_actions  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.checks import feet_on_target  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.jump_policy import SKILL_NAMES  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.landing import (  # noqa: E402
    broke_feet_of,
    front_leg_errors,
    jump_category,
    jump_summary,
)
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import (  # noqa: E402
    LEG_BODIES,
    REAR_FEET,
    TAKE_OFF_MARGIN_S,
    FlightLog,
    MotionLog,
    TakeOffLog,
    calf_edge_clearance,
    end_pose,
    end_pose_summary,
    flight_pose,
    flight_summary,
    flight_window,
    inside_near_edge,
    motion_summary,
    reference_flight,
    reference_take_off,
    take_off_summary,
    target_top,
)
from go2_box_climb.skills.jump.jump_from_tracking.reference import PLACEHOLDER_DIR  # noqa: E402

OUTCOMES = ("success", "fall_contact", "fall_tilt", "time_out")  # priority if several happen at once


def box_friction_per_env(box) -> torch.Tensor | None:
    """(N,) static friction of each env's box as PhysX holds it now, or None if it cannot be read."""
    try:
        view = getattr(box, "root_physx_view", None) or getattr(box, "root_view")
        m = view.get_material_properties()  # (N, shapes, 3): static friction, dynamic friction, restitution
        if not isinstance(m, torch.Tensor):
            if hasattr(m, "torch"):
                m = m.torch
            else:
                import warp as wp

                m = wp.to_torch(m)
        return m.reshape(m.shape[0], -1, 3)[:, 0, 0].float().cpu()
    except Exception as e:  # a check only: report it, the evaluation itself still runs
        print(f"[WARN] Could not read the box friction from PhysX: {e!r}")
        return None


def jump_now(js) -> dict[str, torch.Tensor]:
    """The values of the jump state (landing.JumpState) the report needs, per env, this step."""
    none = torch.full_like(js.flight_t, -1.0)
    return {
        "ok": js.ok(),
        "used": js.used.clone(),
        "void": js.void.clone(),
        "reason": js.reason.clone(),
        "spread": js.landing_spread(),
        "broke_at": js.void_t.clone(),
        "flight_start": torch.where(js.used, js.flight_t, none),
        "flight_end": torch.where(js.jumped, js.first_touch_t, none),
        "bad_feet": js.bad_feet.clone(),
        "bad_on_start": js.bad_on_start.clone(),
    }


def action_std(runner) -> torch.Tensor:
    """(12,) the policy's learned exploration noise: the std of the Gaussian PPO samples actions from
    (rsl_rl logs its mean as "Mean action std"). Found by name among the algorithm's networks."""
    for module in vars(runner.alg).values():
        if isinstance(module, torch.nn.Module):
            for name, p in module.named_parameters():
                last = name.split(".")[-1]
                if "std" in last:
                    return (p.detach().exp() if "log" in last else p.detach()).reshape(-1)
    raise RuntimeError("No action std parameter found in the policy; --stochastic cannot be used.")


def main():
    # shared jump rules only: no training aids (early stop, part-way starts), full start/box ranges
    env_cfg = JumpTrackEnvCfg().configure(args.jump, str(reference)).eval_mode()
    if args.stress:
        env_cfg.stress_mode(stress)
    if args.train_box_friction:  # the check: box friction randomized as in training (eval_mode removes it)
        env_cfg.events.box_material = EventsCfg().box_material
    if args.walk_starts:
        env_cfg.commands.jump_reference.walk_starts = args.walk_starts
        env_cfg.commands.jump_reference.walk_start_prob = args.walk_start_prob
    env_cfg = resolve_presets(env_cfg)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
    u = env.unwrapped
    cmd = u.command_manager.get_term(COMMAND)
    tm = u.termination_manager
    box_mu = box_friction_per_env(u.scene["box"]) if args.train_box_friction else None
    # where each attempt ends (motion_check.end_pose): joints looked up by name, in JOINT_NAMES order
    joint_ids = u.scene["robot"].find_joints(list(C.JOINT_NAMES), preserve_order=True)[0]

    def end_now() -> dict[str, torch.Tensor]:
        robot, origins = u.scene["robot"], u.scene.env_origins
        return end_pose(
            args.jump,
            _t(robot.data.root_pos_w) - origins,
            _t(robot.data.root_quat_w),
            _t(robot.data.joint_pos)[:, joint_ids],
            _t(cmd.box.data.root_pos_w) - origins,
            _t(cmd.box.data.root_quat_w),
        )

    if box_mu is not None:
        print(
            f"[INFO] Box friction as PhysX holds it (static, one value per box): min {box_mu.min():.3f}, "
            f"mean {box_mu.mean():.3f}, max {box_mu.max():.3f}, {len(torch.unique(box_mu))} different values "
            f"(training range {BOX_FRICTION_RANGE[0]}-{BOX_FRICTION_RANGE[1]})"
        )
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

        def take_off_inputs():  # this step's measurements for TakeOffLog.update (env frame)
            feet_z = _t(robot.data.body_pos_w)[:, feet_bodies, 2] - origins[:, 2:3]
            box_pos = _t(cmd.box.data.root_pos_w) - origins
            return {
                "base_z": _t(robot.data.root_pos_w)[:, 2] - origins[:, 2],
                "base_vel": _t(robot.data.root_lin_vel_w),
                "rear_lift": feet_z[:, rear] - target_top(args.jump, box_pos) - FOOT_RADIUS,
            }

        def flight_inputs():  # this step's pose and the plan's at the same reference time (FlightLog.update)
            plan = cmd.track.at(cmd.time())
            return {
                "pose": flight_pose(_t(robot.data.root_quat_w), _t(robot.data.joint_pos)[:, joint_ids]),
                "plan": flight_pose(plan.base_quat, plan.joint_pos),
            }

        ref_take_off = reference_take_off(cmd.track, args.jump, FOOT_RADIUS)
        ref_flight = reference_flight(cmd.track)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.checkpoint:
        agent_cfg = JumpTrackPPORunnerCfg().for_jump(args.jump)
        agent_cfg.device = args.device
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=u.device)
        if args.stochastic:  # as in training: the noise-free action plus Gaussian noise of the learned std
            std = action_std(runner).to(u.device)
            print(
                f"[INFO] Stochastic actions: learned std mean {std.mean():.3f} "
                f"(min {std.min():.3f}, max {std.max():.3f})"
            )
            mean_action = policy

            def policy(obs):
                a = mean_action(obs)
                return a + std * torch.randn_like(a)

        variant = "to_rl"
        out_dir = Path(args.checkpoint).parent / "eval"
        prefix = f"{Path(args.checkpoint).stem}_{args.jump}_{stamp}"
    else:

        def policy(_obs):
            return open_loop_actions(u, COMMAND)

        variant = "reference_open_loop"
        out_dir = PLACEHOLDER_DIR / "eval"
        prefix = f"open_loop_{args.jump}_{stamp}"
    tags = [stress_tag(stress)] if args.stress else []
    tags += [name for name in ("train_box_friction", "stochastic") if getattr(args, name)]
    if tags:  # apart from the normal evaluations (the trial logs other parts read)
        out_dir = out_dir / "stress"
        prefix = prefix.replace(f"_{stamp}", f"_{'_'.join(tags)}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{prefix}_trials.csv"

    n, dev = args.num_envs, u.device
    trial_id = 0
    totals = dict.fromkeys(OUTCOMES, 0)
    success_durations = []
    motion_rows = []
    jump_rows = []
    end_rows = []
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
        # each attempt's jump state (landing.py) as it was in its last step before it finished
        jump = {key: v.clone() for key, v in jump_now(cmd.jump).items()}
        end = {key: v.clone() for key, v in end_now().items()}  # ... and its pose then (motion_check.end_pose)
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
            # robots that just finished are already reset: keep their values from the step before
            live = ~finished
            for key, value in jump_now(cmd.jump).items():
                jump[key][live] = value[live]
            for key, value in end_now().items():
                end[key][live] = value[live]
            if args.motion:  # robots that just finished are already reset: only the others count
                with torch.inference_mode():
                    m = motion_inputs()
                    if motion is None:  # after the first step: where the rear feet stand at the start
                        xy0 = m["rear_feet_xy"]
                        motion = MotionLog(xy0, cmd.start_yaw.clone(), cmd.track.front_liftoff_time, u.step_dt)
                        take_off = TakeOffLog(cmd.start_yaw.clone(), cmd.track.landing_time + TAKE_OFF_MARGIN_S)
                        flight = FlightLog(n, *flight_window(cmd.track), device=dev)
                    err = front_leg_errors(_t(robot.data.joint_pos), cmd.final_joint_pos)
                    motion.update(~finished, cmd.time(), landed=cmd.front_landed(), front_err=err, **m)
                    take_off.update(~finished, cmd.time(), **take_off_inputs())
                    flight.update(~finished, cmd.time(), **flight_inputs())
            if finished.all():
                break
        if args.motion:
            res = {**motion_start, **motion.results(), **take_off.results(), **flight.results()}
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
            j = {key: v[e] for key, v in jump.items()}
            flags = (bool(j["ok"]), bool(j["used"]), bool(j["void"]), int(j["reason"]))
            broke_feet, broke_where = broke_feet_of(j["bad_feet"].tolist(), j["bad_on_start"].tolist())
            jump_row = {
                "trial_id": trial_id,
                "outcome": name,
                "jump": jump_category(*flags),
                "landing_spread_s": round(float(j["spread"]), 3),
                "broke_at_s": round(float(j["broke_at"]), 3) if flags[2] else -1.0,
                "flight_start_s": round(float(j["flight_start"]), 3),
                "flight_end_s": round(float(j["flight_end"]), 3),
                "broke_feet": broke_feet,
                "broke_where": broke_where,
            }
            if box_mu is not None:
                jump_row["box_friction"] = round(float(box_mu[e]), 4)
            jump_rows.append(jump_row)
            end_rows.append(
                {
                    "trial_id": trial_id,
                    "outcome": name,
                    "jump": jump_row["jump"],
                    **{key: round(float(v[e]), 4) for key, v in end.items()},
                }
            )
            trial_id += 1
        real = jump["ok"] & (outcome == 0)
        print(
            f"[INFO] Round {r + 1}/{args.rounds}: success {(outcome == 0).float().mean().item():.1%}, "
            f"after a real jump {real.float().mean().item():.1%}"
        )

    attempts = trial_id
    jumps_path = out_dir / f"{prefix}_jumps.csv"
    with open(jumps_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(jump_rows[0]))
        writer.writeheader()
        writer.writerows(jump_rows)
    end_pose_path = out_dir / f"{prefix}_end_pose.csv"
    with open(end_pose_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(end_rows[0]))
        writer.writeheader()
        writer.writerows(end_rows)
    end_stats, end_lines = end_pose_summary(end_rows)
    real_success =sum(1 for row in jump_rows if row["outcome"] == "success" and row["jump"] == "real_jump")
    kinds = sorted({row["jump"] for row in jump_rows})
    ref_times = (cmd.track.front_liftoff_time, cmd.track.flight_start_time, cmd.track.landing_time)
    summary = {
        "jump": args.jump,
        "variant": variant,
        "checkpoint": args.checkpoint,
        "reference": str(reference),
        "stress": stress,  # {} = normal evaluation
        "train_box_friction": bool(args.train_box_friction),
        "stochastic": bool(args.stochastic),
        "attempts": attempts,
        "success_rate": round(totals["success"] / attempts, 4),
        "success_after_real_jump_rate": round(real_success / attempts, 4),
        "outcomes": {k: round(v / attempts, 4) for k, v in totals.items()},
        "jumps": {kind: sum(1 for row in jump_rows if row["jump"] == kind) for kind in kinds},
        "jump_lines": jump_summary(jump_rows, ref_times),
        "mean_success_duration_s": round(sum(success_durations) / len(success_durations), 3) if success_durations else None,
        "end_pose": end_stats,  # spread over the successes after a real jump (motion_check.end_pose_summary)
        "end_pose_lines": end_lines,
        "trials_csv": str(csv_path),
        "jumps_csv": str(jumps_path),
        "end_pose_csv": str(end_pose_path),
    }
    if box_mu is not None:
        summary["box_friction"] = {"min": float(box_mu.min()), "mean": float(box_mu.mean()), "max": float(box_mu.max())}
    if args.motion:
        motion_path = out_dir / f"{prefix}_motion.csv"
        with open(motion_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(motion_rows[0]))
            writer.writeheader()
            writer.writerows(motion_rows)
        summary["motion_csv"] = str(motion_path)
        summary["reference_take_off"] = ref_take_off
        summary["reference_flight"] = ref_flight
        summary["motion"] = (
            motion_summary(motion_rows)
            + take_off_summary(motion_rows, ref_take_off)
            + flight_summary(motion_rows, ref_flight)
        )
    with open(out_dir / f"{prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[INFO] {attempts} attempts: " + ", ".join(f"{k} {v:.1%}" for k, v in summary["outcomes"].items()))
    for line in summary["jump_lines"] + summary.get("motion", []) + end_lines:
        print(f"[INFO] {line}")
    print(f"[INFO] Saved: {csv_path}\n[INFO] Saved: {jumps_path}\n[INFO] Saved: {end_pose_path}")
    print(f"[INFO] Saved: {out_dir / f'{prefix}_summary.json'}")
    if args.motion:
        print(f"[INFO] Saved: {motion_path}")
    env.close()


if __name__ == "__main__":
    main()
    close_app(simulation_app)
