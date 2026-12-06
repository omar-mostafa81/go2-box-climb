"""Watch a from-scratch policy: a few robots repeat attempts from random starts; prints how the attempts ended.

    JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/play.py --jump double --checkpoint policies/jump_from_scratch/double.pt
"""

import argparse

from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Play the from-scratch jump policy.")
parser.add_argument("--jump", choices=("ground_to_box", "double", "downbox"), required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds (default: until closed).")
add_launch_args(parser, default_mode="gui")
args = parser.parse_args()

simulation_app = launch(args)

import importlib.metadata  # noqa: E402

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.envs.jump_from_scratch.agents import JumpScratchPPORunnerCfg, reads_history  # noqa: E402
from go2_box_climb.envs.jump_from_scratch.scratch_env_cfg import JumpScratchEnvCfg  # noqa: E402


def main():
    env_cfg = JumpScratchEnvCfg().configure(args.jump)
    env_cfg.play_mode()
    env_cfg.eval_mode()
    env_cfg = resolve_presets(env_cfg)
    env_cfg.actions.joint_pos.hist = reads_history(args.checkpoint)  # 108 inputs (double.pt, downbox.pt) or 54 (jump1.pt)
    env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = args.num_envs, args.device, args.seed
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
    u = env.unwrapped
    agent_cfg = JumpScratchPPORunnerCfg()
    agent_cfg.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    tm = u.termination_manager
    counts = dict.fromkeys(tm.active_terms, 0)
    obs, sim_time = env.get_observations(), 0.0
    while simulation_app.is_running() and (args.duration is None or sim_time < args.duration):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        sim_time += C.POLICY_DT
        for k in counts:
            counts[k] += int((dones.bool() & tm.get_term(k)).sum())
    print(f"[INFO] Attempt endings in {sim_time:.1f} s: {counts}")
    env.close()


if __name__ == "__main__":
    main()
    close_app(simulation_app)
