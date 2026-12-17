"""Record one jump in Isaac Lab at every physics step, for the step-by-step comparison with MuJoCo (compare_jump.py).

One robot in the basic scene, the same start as eval_skills.py attempt 1 (climb_start with seed 1000 + i; the box
in the trained range, the robot behind it), self-collisions on as in run_task.py --jump rl. The robot stands
1.5 s on the walking policy, then the jump skill runs until it ends. At every 5 ms physics step it saves: time,
the held joint target, joint angles and speeds, the motor torques Isaac applied, the 3D contact force on each
foot, the base pose and velocity, and the box pose. Output: outputs/sim2sim/jump_compare/isaac_<skill>_<i>.npz

    python scripts/sim2sim/record_isaac_jump.py --skill double --mode headless
    python scripts/sim2sim/record_isaac_jump.py --skill ground_to_box --mode headless   (TO jump 1, then jump 2)
"""

import argparse
import sys
from pathlib import Path

from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--skill", choices=("double", "downbox", "ground_to_box"), default="double")
parser.add_argument("--attempt", type=int, default=0, help="eval_skills.py attempt number (start seed 1000 + attempt).")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
simulation_app = launch(args)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.skill import SkillStatus  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import get_scene_cfg_class, set_robot_friction  # noqa: E402
from go2_box_climb.sequencer.episode import yaw_quat  # noqa: E402
from go2_box_climb.skills.locomotion import WalkSkill  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from eval_skills import STAND_S, climb_start  # noqa: E402

FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def main():
    down = args.skill == "downbox"
    robot0, box0 = climb_start(np.random.default_rng(1000 + args.attempt), down=down)
    cfg = get_scene_cfg_class("basic")(num_envs=1)
    if args.skill != "ground_to_box":  # the from-scratch jumps run with the legs colliding (run_task.py)
        props = cfg.robot.spawn.articulation_props.replace(enabled_self_collisions=True)
        cfg.robot = cfg.robot.replace(spawn=cfg.robot.spawn.replace(articulation_props=props))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(cfg)
    sim.reset()
    robot, box, contacts = scene["robot"], scene["box"], scene["contact_forces"]
    set_robot_friction(robot, C.ROBOT_FRICTION)
    assert list(robot.joint_names) == list(C.JOINT_NAMES)
    T = lambda x: (x.torch if hasattr(x, "torch") else x).detach().cpu().numpy().astype(float)  # noqa: E731
    o = scene.env_origins.cpu().numpy()[0]
    feet_b = [robot.body_names.index(f) for f in FEET]
    feet_s = [contacts.body_names.index(f) for f in FEET]
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=sim.device, dtype=torch.float32)

    ids = torch.tensor([0], device=sim.device)
    pose = lambda x, y, z, yaw: torch.tensor([[o[0] + x, o[1] + y, z, *yaw_quat(yaw)]], device=sim.device, dtype=torch.float32)  # noqa: E731
    z0 = C.PLATFORM_SIZE[2] + C.ROBOT_START_POS[2] if down else C.ROBOT_START_POS[2]
    robot.write_root_pose_to_sim_index(root_pose=pose(robot0[0], robot0[1], z0, robot0[2]), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=sim.device), env_ids=ids)
    robot.write_joint_state_to_sim_index(position=default_q.unsqueeze(0), velocity=torch.zeros(1, 12, device=sim.device), env_ids=ids)
    box.write_root_pose_to_sim_index(root_pose=pose(box0[0], box0[1], C.BOX_SIZE[2] / 2, box0[2]), env_ids=ids)
    box.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=sim.device), env_ids=ids)
    scene.reset(ids)
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(C.SIM_DT)

    def state(t):
        force = np.linalg.norm(T(contacts.data.net_forces_w_history)[0][:, feet_s], axis=-1).max(axis=0)
        return TaskState(base_pos=T(robot.data.root_pos_w)[0] - o, base_quat=T(robot.data.root_quat_w)[0],
                         base_lin_vel=T(robot.data.root_lin_vel_w)[0], base_ang_vel=T(robot.data.root_ang_vel_w)[0],
                         joint_pos=T(robot.data.joint_pos)[0], joint_vel=T(robot.data.joint_vel)[0],
                         box_pos=T(box.data.root_pos_w)[0] - o, box_quat=T(box.data.root_quat_w)[0],
                         box_lin_vel=T(box.data.root_lin_vel_w)[0], box_ang_vel=T(box.data.root_ang_vel_w)[0],
                         foot_pos=T(robot.data.body_pos_w)[0][feet_b] - o, foot_contact=force > 1.0, time=t)

    log = {k: [] for k in ("t", "phase", "target", "q", "qd", "tau", "foot_force", "base_pos", "base_quat", "base_lin_vel",
                           "base_ang_vel", "box_pos", "box_quat")}

    def physics_step(t_sub, phase, target):
        robot.set_joint_position_target_index(target=target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(C.SIM_DT)
        log["t"].append(t_sub)
        log["phase"].append(phase)
        log["target"].append(T(target)[0])
        log["q"].append(T(robot.data.joint_pos)[0])
        log["qd"].append(T(robot.data.joint_vel)[0])
        log["tau"].append(T(robot.data.applied_torque)[0])
        log["foot_force"].append(T(contacts.data.net_forces_w)[0][feet_s])
        log["base_pos"].append(T(robot.data.root_pos_w)[0] - o)
        log["base_quat"].append(T(robot.data.root_quat_w)[0])
        log["base_lin_vel"].append(T(robot.data.root_lin_vel_w)[0])
        log["base_ang_vel"].append(T(robot.data.root_ang_vel_w)[0])
        log["box_pos"].append(T(box.data.root_pos_w)[0] - o)
        log["box_quat"].append(T(box.data.root_quat_w)[0])

    def run(skill, t, phase, max_s, check=True):
        s = state(t)
        skill.reset(s)
        first, steps, status = True, 0, "running"
        while steps * C.POLICY_DT < max_s:
            if check and not first:
                st = skill.status(s)
                if st != SkillStatus.RUNNING:
                    status = st.value
                    break
            first = False
            target = default_q.unsqueeze(0) + C.ACTION_SCALE * torch.tensor(skill.act(s), device=sim.device, dtype=torch.float32).unsqueeze(0)
            for k in range(C.DECIMATION):
                physics_step(t + (k + 1) * C.SIM_DT, phase, target)
            t += C.POLICY_DT
            steps += 1
            s = state(t)
        return t, status, s

    t, _, s = run(WalkSkill(), 0.0, 0, STAND_S, check=False)
    jump_start = {"t": t, "base_pos": s.base_pos, "base_quat": s.base_quat, "base_lin_vel": s.base_lin_vel,
                  "base_ang_vel": s.base_ang_vel, "joint_pos": s.joint_pos, "joint_vel": s.joint_vel,
                  "box_pos": s.box_pos, "box_quat": s.box_quat}
    if args.skill == "ground_to_box":
        from go2_box_climb.skills.jump.jump_from_tracking.jump_skill import JumpTrackingSkill

        t, status, s = run(JumpTrackingSkill("ground_to_box"), t, 1, 6.0)
        if status == "success":
            t, status, s = run(JumpTrackingSkill("box_to_platform"), t, 2, 6.0)
    else:
        from go2_box_climb.skills.jump.jump_from_scratch.jump_skill import JumpScratchSkill

        t, status, s = run(JumpScratchSkill(args.skill), t, 1, 6.0)
    out = REPO_ROOT / "outputs" / "sim2sim" / "jump_compare"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"isaac_{args.skill}_{args.attempt}.npz"
    np.savez(path, status=status, robot0=robot0, box0=box0, **{k: np.asarray(v) for k, v in log.items()},
             **{f"start_{k}": np.asarray(v) for k, v in jump_start.items()})
    print(f"[INFO] {args.skill} attempt {args.attempt}: {status} after {t - jump_start['t']:.2f} s. Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
    close_app(simulation_app)
