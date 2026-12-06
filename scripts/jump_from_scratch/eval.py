"""Success rate of a from-scratch policy over --rounds x --num_envs attempts, each robot's first attempt counted.

The policy acts with its mean action from full-range random starts, reseeded with --seed. A double counts with one clean
leap per jump (leap_successes: no foot on the box side, the platform face, or back on the box). Writes, under logs/jump_from_scratch/
eval/<model>_<jump>_<condition>_<time>_trials.csv (the shared trial log), _jumps.csv (outcome and events) and _summary.json.

    JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/eval.py --jump double --seed 2026 --condition nominal \
        --checkpoint policies/jump_from_scratch/double.pt
"""

import argparse
import csv

from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Evaluate the from-scratch jump policy (success rate).")
parser.add_argument("--jump", choices=("ground_to_box", "double", "downbox"), required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--condition", default="nominal", help="scratch_env_cfg.CONDITIONS")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()

simulation_app = launch(args)

import importlib.metadata  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_box_climb.common.formats import append_trial_log  # noqa: E402
from go2_box_climb.envs.jump_from_scratch.agents import JumpScratchPPORunnerCfg, reads_history  # noqa: E402
from go2_box_climb.envs.jump_from_scratch.scratch_env_cfg import COMMAND, JumpScratchEnvCfg, apply_condition  # noqa: E402
from go2_box_climb.skills.jump.jump_from_scratch.checks import EVENTS  # noqa: E402

# the outcome of an attempt that ends on several at once
OUTCOMES = ("success", "obstacle_contact", "early_touch", "early_down", "early_platform", "face_touch", "platform_face", "box_touch",
            "ground_touch", "back_up", "fall_contact", "fall_tilt", "time_out")  # fmt: skip
LEAP_SPOILS = ("face_touch", "platform_face", "box_touch")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main():
    env_cfg = JumpScratchEnvCfg().configure(args.jump).eval_mode()
    env_cfg = resolve_presets(env_cfg)
    apply_condition(env_cfg, args.condition)
    env_cfg.actions.joint_pos.hist = reads_history(args.checkpoint)  # 108 inputs (double.pt, downbox.pt) or 54 (jump1.pt)
    env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = args.num_envs, args.device, args.seed
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
    u = env.unwrapped
    cmd, tm, n, dev = u.command_manager.get_term(COMMAND), u.termination_manager, args.num_envs, u.device
    agent_cfg = JumpScratchPPORunnerCfg()
    agent_cfg.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    torch.manual_seed(args.seed)  # the same start conditions for every checkpoint
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=dev)
    out_dir = Path("logs") / "jump_from_scratch" / "eval"  # run output stays in the ignored logs/
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"{Path(args.checkpoint).stem}_{args.jump}_{args.condition}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    outcomes = [o for o in OUTCOMES if o in tm.active_terms]
    rows = []
    for r in range(args.rounds):
        u.reset()
        obs = env.get_observations()
        start = {"box_gap": cmd.box_gap, "box_offset_y": cmd.box_offset_y, "box_yaw": cmd.box_yaw, "robot_x": cmd.start_xy[:, 0],
                 "robot_y": cmd.start_xy[:, 1], "robot_yaw": cmd.start_yaw}  # fmt: skip
        start = {k: v.clone() for k, v in start.items()}
        finished = torch.zeros(n, dtype=torch.bool, device=dev)
        outcome = torch.full((n,), -1, dtype=torch.long, device=dev)
        duration = torch.zeros(n, device=dev)
        events = {k: torch.zeros(n, device=dev) for k in EVENTS}  # read at the attempt's reset
        for k in range(u.max_episode_length + 1):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            new = dones.bool() & ~finished
            if new.any():
                undecided = new.clone()
                for i, name in enumerate(outcomes):
                    hit = undecided & tm.get_term(name)
                    outcome[hit] = i
                    undecided &= ~hit
                duration[new] = (k + 1) * u.step_dt
                for key, v in cmd.last.items():
                    events[key][new] = v[new]
                finished |= new
            if finished.all():
                break
        for e in range(n):
            o = int(outcome[e])
            name = outcomes[o] if o >= 0 else "not_finished"
            row = {"trial_id": len(rows), "outcome": name, **{k: int(events[k][e] > 0.5) for k in EVENTS}}
            append_trial_log(str(prefix) + "_trials.csv", {
                "skill": f"jump_{args.jump}", "variant": f"scratch/{args.condition}", "trial_id": row["trial_id"],
                "success": int(name == "success"), "duration_s": round(float(duration[e]), 3),
                **{key: round(float(v[e]), 4) for key, v in start.items()}, "failure_reason": "" if name == "success" else name,
            })  # fmt: skip
            rows.append(row)
        print(f"[INFO] Round {r + 1}/{args.rounds}: success {(outcome == 0).float().mean().item():.1%}")
    with open(str(prefix) + "_jumps.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("trial_id", "outcome") + EVENTS)
        writer.writeheader()
        writer.writerows(rows)
    wins = sum(r["outcome"] == "success" for r in rows)
    leap = sum(r["outcome"] == "success" and not any(r[k] for k in LEAP_SPOILS) for r in rows)
    summary = {"jump": args.jump, "condition": args.condition, "checkpoint": args.checkpoint, "seed": args.seed, "attempts": len(rows),
               "successes": wins, "success_ci95": wilson(wins, len(rows)), "leap_successes": leap, "leap_ci95": wilson(leap, len(rows)),
               "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in outcomes + ["not_finished"]}}  # fmt: skip
    with open(str(prefix) + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[RESULT] {json.dumps(summary)}")
    env.close()


if __name__ == "__main__":
    main()
    close_app(simulation_app)
