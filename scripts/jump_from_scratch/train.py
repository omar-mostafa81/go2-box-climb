"""Train one stage of the from-scratch jump with PPO (rsl_rl); README.md "Jump learned from scratch" lists the stages.

    python scripts/jump_from_scratch/train.py --jump double --variant leap_selfcol --seed 7 --max_iterations 101 \
        --load <stage 3 run>/model_3200.pt
"""

import argparse

from go2_box_climb.skills.jump.jump_from_scratch.checks import TASKS
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Train the from-scratch jump policy (PPO).")
parser.add_argument("--jump", choices=TASKS, required=True)
parser.add_argument("--variant", required=True, help="Training variant (scratch_env_cfg.apply_variant).")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--load", type=str, default=None, help="Checkpoint (.pt) of the previous stage.")
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--delay_schedule", default=None, help="_s2r variants: ITERATION:D,... e.g. 0:0,50:1,150:2.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()

simulation_app = launch(args)

import importlib.metadata  # noqa: E402
import os  # noqa: E402
from datetime import datetime  # noqa: E402

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_box_climb.envs.jump_from_scratch.agents import JumpScratchPPORunnerCfg  # noqa: E402
from go2_box_climb.envs.jump_from_scratch.scratch_env_cfg import JumpScratchEnvCfg, apply_variant  # noqa: E402
from go2_box_climb.skills.jump.jump_from_scratch.observation import JUMP1_OBS_DIM, OBS_DIM, OBS_DIM_HIST, widen_checkpoint  # noqa: E402
from go2_box_climb.skills.jump.jump_from_scratch.s2r import parse_delay_schedule  # noqa: E402
from go2_box_climb.utils.runs import RSL_RL_LOGS  # noqa: E402
from go2_box_climb.utils.training_plots import LivePlotter  # noqa: E402


def main():
    env_cfg = JumpScratchEnvCfg().configure(args.jump)
    apply_variant(env_cfg, args.variant)
    if ("_s2r" in args.variant) != (args.delay_schedule is not None):
        raise ValueError("--delay_schedule goes with a _s2r variant, and only with it")
    if args.delay_schedule:
        env_cfg.actions.joint_pos.delay_schedule = parse_delay_schedule(args.delay_schedule)
    if args.load:  # the ramp counts this process's steps from 0, so a continued run starts at the full ranges
        env_cfg.commands.jump_start.randomization_ramp_steps = None
    env_cfg = resolve_presets(env_cfg)
    env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = args.num_envs, args.device, args.seed
    agent_cfg = JumpScratchPPORunnerCfg()
    agent_cfg.experiment_name = f"go2_jump_scratch_{args.jump}"
    agent_cfg.seed, agent_cfg.device, agent_cfg.run_name = args.seed, args.device, args.run_name
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    log_dir = RSL_RL_LOGS / agent_cfg.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.run_name:
        log_dir = log_dir.with_name(f"{log_dir.name}_{args.run_name}")
    print(f"[INFO] {args.jump}, variant {args.variant}, {args.num_envs} robots; logging to {log_dir}")

    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    if args.load:
        load, ckpt = args.load, torch.load(args.load, map_location="cpu", weights_only=False)
        # a jump 1 policy gets the 6 two-jump inputs, a _hist variant the 48 history inputs, all with zero weights
        steps = [] if args.jump == "ground_to_box" else [(JUMP1_OBS_DIM, OBS_DIM)] + [(OBS_DIM, OBS_DIM_HIST)] * env_cfg.actions.joint_pos.hist
        if sum(widen_checkpoint(ckpt, a, b) for a, b in steps):
            load = str(log_dir / "params" / "start_widened.pt")
            os.makedirs(os.path.dirname(load), exist_ok=True)
            torch.save(ckpt, load)
            print(f"[INFO] Widened the inputs with zero weights: {load}")
        runner.load(load)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    plotter = LivePlotter(log_dir).start()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)  # every attempt starts at time 0
    plotter.stop()
    env.close()


if __name__ == "__main__":
    main()
    close_app(simulation_app)
