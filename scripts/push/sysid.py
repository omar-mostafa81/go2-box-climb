"""Measure how the robot (walking policy at push height) and the box really move, for the push model.

Every environment runs one experiment, all side by side:
    walk_*   box moved out of the way; a step command for 2.5 s, then zero: how fast the robot
             reaches the commanded speed (lag) and how far it drifts after the command stops.
    push_*   box 1 cm in front of the head, the robot pushes straight for 3 s, then stops: how the
             box follows the robot, how far it slides after the stop, how much an off-center push
             (head offset o from the face center) turns it.

    python scripts/push/sysid.py --mode headless
Output: outputs/push_sysid/<date_time>/sysid.npz (+ a printed summary).
"""

import argparse

from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Robot and box response measurements for the push model.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
simulation_app = launch(args)

from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.robot_geometry import go2_geometry  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import get_scene_cfg_class, set_robot_friction  # noqa: E402
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

HEAD_X = go2_geometry().head_lower_pos[0]  # base -> head front, from the USD (rule 13)
T_ON, T_OFF, T_END = 0.5, 3.0, 4.5  # command on / off / end [s] (walk)
P_ON, P_OFF, P_END = 0.5, 3.5, 5.0  # (push)

EXPS = [("walk", (v, 0.0, 0.0), 0.0) for v in (0.2, 0.4, 0.6)]
EXPS += [("walk", (0.0, v, 0.0), 0.0) for v in (0.2, 0.4)]
EXPS += [("walk", (0.0, 0.0, w), 0.0) for w in (0.4, 0.8)]
EXPS += [("push", (v, 0.0, 0.0), o) for v in (0.2, 0.3, 0.5) for o in (0.0, 0.1, 0.2)]
EXPS += [("push", (v, 0.0, 0.0), 0.0) for v in (0.22, 0.24, 0.26, 0.28, 0.35, 0.4)]


def yaw_quat(yaw):
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def yaw_of(q):
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    n = len(EXPS)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(get_scene_cfg_class("basic")(num_envs=n))
    sim.reset()
    robot, box = scene["robot"], scene["box"]
    set_robot_friction(robot)
    T = lambda x: (x.torch if hasattr(x, "torch") else x).detach().cpu().numpy().astype(float)  # noqa: E731
    origins = scene.env_origins.cpu().numpy()
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=sim.device, dtype=torch.float32)
    for i, (kind, _, off) in enumerate(EXPS):
        o, ids = origins[i], torch.tensor([i], device=sim.device)
        pose = lambda x, y, z, yaw: torch.tensor([[o[0] + x, o[1] + y, z, *yaw_quat(yaw)]], device=sim.device)  # noqa: E731
        zero = torch.zeros(1, 6, device=sim.device)
        robot.write_root_pose_to_sim_index(root_pose=pose(0.0, 0.0, C.ROBOT_START_POS[2], 0.0), env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
        robot.write_joint_state_to_sim_index(position=default_q.unsqueeze(0), velocity=torch.zeros(1, 12, device=sim.device), env_ids=ids)
        bx, by = (HEAD_X + C.BOX_SIZE[0] / 2 + 0.01, -off) if kind == "push" else (0.0, 2.5)
        box.write_root_pose_to_sim_index(root_pose=pose(bx, by, C.BOX_SIZE[2] / 2, 0.0), env_ids=ids)
        box.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
    scene.reset()
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(C.SIM_DT)

    walkers = [WalkSkill() for _ in range(n)]
    steps = int(round(P_END / C.POLICY_DT))
    log = {k: np.zeros((steps, n, d)) for k, d in (("robot", 3), ("robot_vb", 3), ("box", 3), ("box_v", 2), ("cmd", 3))}
    for t in range(steps):
        rp, rq, rv, rw = T(robot.data.root_pos_w), T(robot.data.root_quat_w), T(robot.data.root_lin_vel_w), T(robot.data.root_ang_vel_w)
        bp, bq, bv = T(box.data.root_pos_w), T(box.data.root_quat_w), T(box.data.root_lin_vel_w)
        jp, jv = T(robot.data.joint_pos), T(robot.data.joint_vel)
        targets = default_q.repeat(n, 1)
        for i, (kind, cmd, _) in enumerate(EXPS):
            on, off = (T_ON, T_OFF) if kind == "walk" else (P_ON, P_OFF)
            ts = t * C.POLICY_DT
            c = np.array(cmd) if on <= ts < off else np.zeros(3)
            if t == 0:
                walkers[i].reset(None)
            walkers[i].set_command(*c, PUSH_BODY_HEIGHT)
            s = TaskState(base_pos=rp[i] - origins[i], base_quat=rq[i], base_lin_vel=rv[i], base_ang_vel=rw[i],
                          joint_pos=jp[i], joint_vel=jv[i], box_pos=bp[i] - origins[i], box_quat=bq[i])
            targets[i] = default_q + C.ACTION_SCALE * torch.tensor(walkers[i].act(s), device=sim.device, dtype=torch.float32)
            yaw = yaw_of(rq[i])
            cy, sy = np.cos(yaw), np.sin(yaw)
            log["robot"][t, i] = (*(rp[i, :2] - origins[i, :2]), yaw)
            log["robot_vb"][t, i] = (cy * rv[i, 0] + sy * rv[i, 1], -sy * rv[i, 0] + cy * rv[i, 1], rw[i, 2])
            log["box"][t, i] = (*(bp[i, :2] - origins[i, :2]), yaw_of(bq[i]))
            log["box_v"][t, i] = bv[i, :2]
            log["cmd"][t, i] = c
        robot.set_joint_position_target_index(target=targets)
        for k in range(C.DECIMATION):
            scene.write_data_to_sim()
            sim.step(render=(args.mode != "headless" and k == C.DECIMATION - 1))
            scene.update(C.SIM_DT)

    out = REPO_ROOT / "outputs" / "push_sysid" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sysid.npz", exps=np.array([f"{k}|{c}|{o}" for k, c, o in EXPS]), dt=C.POLICY_DT, head_x=HEAD_X, **log)
    print(f"[INFO] Saved {out / 'sysid.npz'}")
    summarize(log)


def summarize(log):
    dt = C.POLICY_DT
    print("\n== walking (push height): step response")
    for i, (kind, cmd, _) in enumerate(EXPS):
        if kind != "walk":
            continue
        a = int(np.argmax(np.abs(cmd)))
        v = log["robot_vb"][:, i, a]
        target = cmd[a]
        on, off = int(T_ON / dt), int(T_OFF / dt)
        t63 = next((k for k in range(on, off) if abs(v[k]) >= 0.63 * abs(target)), off) - on
        steady = v[off - 25:off].mean()
        p = log["robot"][:, i]
        drift = np.hypot(*(p[-1, :2] - p[off, :2])) if a < 2 else abs(np.angle(np.exp(1j * (p[-1, 2] - p[off, 2]))))
        stop = next((k for k in range(off, len(v)) if abs(v[k]) < 0.05 * max(abs(target), 0.1)), len(v)) - off
        print(f"cmd {cmd}: tau63 {t63 * dt:.2f} s, steady {steady:+.3f} (cmd {target:+.2f}), after stop: drift {drift:.3f} "
              f"{'m' if a < 2 else 'rad'}, settles in {stop * dt:.2f} s")
    print("\n== pushing: box response (box moved / robot moved during the push, slide after stop, yaw change)")
    for i, (kind, cmd, off) in enumerate(EXPS):
        if kind != "push":
            continue
        on, of = int(P_ON / dt), int(P_OFF / dt)
        b, r = log["box"][:, i], log["robot"][:, i]
        box_d, rob_d = b[of, 0] - b[on, 0], r[of, 0] - r[on, 0]
        slide = np.hypot(*(b[-1, :2] - b[of, :2]))
        dyaw = np.rad2deg(b[of, 2] - b[on, 2])
        side = b[of, 1] - b[on, 1]
        vbox = np.linalg.norm(log["box_v"][of - 25:of, i], axis=1).mean()
        print(f"v {cmd[0]:.1f} offset {off:.1f}: box {box_d:.3f} m (robot {rob_d:.3f}), box speed {vbox:.3f}, side {side:+.3f} m, "
              f"yaw {dyaw:+.1f} deg ({dyaw / max(box_d, 1e-3):+.0f} deg/m), slide after stop {slide * 100:.1f} cm, "
              f"robot yaw {np.rad2deg(r[of, 2]):+.1f} deg")


if __name__ == "__main__":
    main()
    close_app(simulation_app)
