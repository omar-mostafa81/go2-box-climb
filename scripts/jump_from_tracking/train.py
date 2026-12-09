"""Train the TO-guided jump policy (one per jump) with PPO (rsl_rl).

Each episode is one jump attempt from random start conditions (common/constants.py),
guided by the jump's reference (references/, from the TO part). Before the real
references exist, train on a placeholder to check that everything works:

    python scripts/jump_from_tracking/make_placeholder_reference.py
    python scripts/jump_from_tracking/train.py --jump ground_to_box --max_iterations 20 \
        --reference outputs/jump_from_tracking/placeholder_jump_ground_to_box.npz

Real training (no window), with the final reference in references/:
    python scripts/jump_from_tracking/train.py --jump ground_to_box
    python scripts/jump_from_tracking/train.py --jump box_to_platform

--rules picks the training rules (landing.py): "jump" (default) or "landing" (landing only).

--flight_pose adds a reward for the flight look (off by default): in the plan's flight, body pitch
and rear thigh/calf angles close to the plan (jump_env_cfg.add_flight_pose). eval.py --motion
measures the same in its "Flight" lines.

--tilt_stop ends a training attempt when the body is tilted more than 30 deg away from the plan's tilt at
the same time (jump_env_cfg.add_tilt_stop; off by default, never in evaluation). --rear_hop_stop ends it when
the rear feet hop before the flight while a front foot stays down (jump_env_cfg.add_rear_hop_stop; same).

--load <checkpoint> continues training from a trained policy (fine-tuning, e.g. after a reward
change), with the full start ranges from the first iteration (no curriculum); --max_iterations
then counts the extra iterations.

Output: logs/rsl_rl/go2_jump_track_<jump>/<date_time>[_<run_name>]/: checkpoints
model_<iteration>.pt every 50 iterations, TensorBoard files, params/ (the exact settings
used, plus a copy of the reference as params/reference.npz) and plots/training.png,
plots/rewards.png, plots/jump.png (redrawn every 30 s). Ctrl+C stops training and saves
a checkpoint.
"""

import argparse
import math

from go2_box_climb.skills.jump.jump_from_tracking.landing import RULES
from go2_box_climb.skills.jump.jump_from_tracking.reference import JUMPS, reference_file
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Train the TO-guided jump policy (PPO).")
parser.add_argument("--jump", choices=JUMPS, required=True)
parser.add_argument(
    "--reference", type=str, default=None, help="Reference .npz (default: the final one in references/)."
)
parser.add_argument("--num_envs", type=int, default=4096, help="Robots simulated in parallel.")
parser.add_argument("--max_iterations", type=int, default=None, help="PPO iterations (default: 1500).")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--load", type=str, default=None, help="Checkpoint (.pt) to continue from.")
parser.add_argument("--run_name", type=str, default="", help="Optional suffix for the run folder name.")
parser.add_argument(
    "--rules",
    choices=list(RULES),
    default="jump",
    help="Training rules (landing.py): 'jump' = success and landing rewards need one real jump, breaking the "
    "jump rule ends the attempt; 'landing' = landing rewards need a clean landing after a flight, success "
    "bonus for any success, no early stop.",
)
parser.add_argument(
    "--flight_pose",
    action="store_true",
    help="Add the flight-look reward: body pitch and rear legs close to the plan in its flight (off by default).",
)
parser.add_argument(
    "--tilt_stop",
    action="store_true",
    help="Training-only early stop: the body tilted more than 30 deg away from the plan's tilt (off by default).",
)
parser.add_argument(
    "--rear_hop_stop",
    action="store_true",
    help="Training-only early stop: the rear feet hop (both up, a front foot down) before the flight (off by default).",
)
parser.add_argument("--no_delay", action="store_true", help="Train without the 0-40 ms command delay (ACTION_DELAY_STEPS).")
parser.add_argument("--success_tilt", type=float, default=None,
                    help="Training's success tilt limit [deg] (default: TRAIN_SUCCESS_MAX_TILT, 12; evaluation always 20).")
parser.add_argument("--walk_starts", default=None,
                    help="Recorded climb starts (.npz, run_task.py's jump_starts.npz): some attempts start from them.")
parser.add_argument("--walk_start_prob", type=float, default=0.5, help="Share of attempts that start from --walk_starts.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
reference = reference_file(args.jump, args.reference)  # fail fast, before Isaac Sim starts

simulation_app = launch(args)

# --- Everything below needs the simulator to be running ---
import importlib.metadata  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_box_climb.common.formats import JumpReference  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.agents import JumpTrackPPORunnerCfg  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.jump_env_cfg import JumpTrackEnvCfg  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.plots import JumpLivePlotter  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.mirror import reference_is_mirror_symmetric  # noqa: E402
from go2_box_climb.utils.runs import RSL_RL_LOGS  # noqa: E402


def main():
    env_cfg = JumpTrackEnvCfg().configure(args.jump, str(reference)).set_rules(args.rules)
    if args.flight_pose:
        env_cfg.add_flight_pose()
    if args.tilt_stop:
        env_cfg.add_tilt_stop()
    if args.walk_starts:
        env_cfg.commands.jump_reference.walk_starts = args.walk_starts
        env_cfg.commands.jump_reference.walk_start_prob = args.walk_start_prob
    if args.no_delay:
        env_cfg.actions.joint_pos.delay_steps = (0, 0)
    if args.success_tilt is not None:
        env_cfg.terminations.success.params["max_tilt"] = math.radians(args.success_tilt)
    if args.rear_hop_stop:
        env_cfg.add_rear_hop_stop()
    env_cfg = resolve_presets(env_cfg)
    if args.load:  # the loaded policy already handles the full start ranges: no curriculum from nominal again
        env_cfg.commands.jump_reference.randomization_ramp_steps = None
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed

    agent_cfg = JumpTrackPPORunnerCfg().for_jump(args.jump)
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    agent_cfg.run_name = args.run_name
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    if agent_cfg.algorithm.symmetry_cfg is not None and not reference_is_mirror_symmetric(
        JumpReference.load(str(reference))
    ):  # mirrored samples of a one-sided jump would teach the wrong motion (mirror.py)
        raise ValueError(f"Training uses mirroring, but the reference is not left-right symmetric: {reference}")

    log_dir = RSL_RL_LOGS / agent_cfg.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.run_name:
        log_dir = log_dir.with_name(f"{log_dir.name}_{args.run_name}")
    print(f"[INFO] Jump {args.jump}: {args.num_envs} robots, {agent_cfg.max_iterations} iterations")
    print(f"[INFO] Training rules: {args.rules} ({RULES[args.rules]})")
    print(f"[INFO] Flight-look reward (--flight_pose): {'on' if args.flight_pose else 'off'}")
    print(f"[INFO] Tilt early stop (--tilt_stop): {'on' if args.tilt_stop else 'off'}")
    print(f"[INFO] Rear-hop early stop (--rear_hop_stop): {'on' if args.rear_hop_stop else 'off'}")
    print(f"[INFO] Reference: {reference}")
    print(f"[INFO] Logging to: {log_dir}")

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    if args.load:
        print(f"[INFO] Starting from checkpoint: {args.load}")
        runner.load(args.load)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    shutil.copyfile(reference, log_dir / "params" / "reference.npz")  # the exact reference this run used
    with open(log_dir / "params" / "reference.txt", "w") as f:
        f.write(f"{reference}\n")
    if args.load:
        with open(log_dir / "params" / "started_from.txt", "w") as f:
            f.write(f"{args.load}\n")

    plotter = JumpLivePlotter(log_dir).start()
    print(f"[INFO] Training plots (redrawn every {plotter.every_s:.0f} s): {log_dir / 'plots'}")
    start = time.time()
    try:
        # Every episode must start at reference time 0 (the robot is placed in the reference's
        # first pose), so episodes are NOT started at random lengths.
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
        print(f"[INFO] Training finished in {(time.time() - start) / 60:.1f} min. Run folder: {log_dir}")
    except KeyboardInterrupt:
        path = os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt")
        runner.save(path)
        print(f"\n[INFO] Stopped by user after {(time.time() - start) / 60:.1f} min. Saved: {path}")
    plotter.stop()  # final redraw
    env.close()


if __name__ == "__main__":
    main()
    close_app(simulation_app)
