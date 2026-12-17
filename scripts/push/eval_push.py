"""Evaluate the push skill on many random starts at once (one episode per environment, in parallel).

Start sets:
    task       the full task's starts (scripts/full_task/run_task.py): box x 1.0-1.4, y +-0.5,
               yaw +-60 deg; robot x -0.5-0.2, y +-0.5, yaw +-45 deg; robot >= 0.45 m from the box
    warehouse  robot by the wall opposite the platform (x -1.6 to -1.2, y +-0.4, yaw +-20 deg), box
               by a side wall (x -0.8 to 1.0, |y| 1.2-1.6, yaw +-30 deg). No walls are simulated.
    both       half of each

Per episode it records: result (success / timeout / fell), time, final box errors (position, yaw,
gap to the platform), the number of plans, and the safety checks:
    walk_touch     the box moved > 5 mm in total while the robot was walking to a push pose, not
                   counting the first 0.5 s of a walk (the box still coasting and the robot leaving
                   it right after a push): the robot touched the box when it should not
    box_platform   the box touched the platform (gap < 5 mm) at any time
    robot_platform a robot point (body or head, planar model) went into the platform

    python scripts/push/eval_push.py --set both --num_envs 64 --mode headless
Output: outputs/push_eval/<date_time>_<set>/ (summary.json, episodes.csv, paths.png).
"""

import argparse

from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Evaluate the push skill on many random starts in parallel.")
parser.add_argument("--set", choices=("task", "warehouse", "both"), default="both", help="Start set (see the docstring).")
parser.add_argument("--num_envs", type=int, default=64, help="Episodes, all run at once (one per environment).")
parser.add_argument("--seed", type=int, default=0, help="Random seed of the starts.")
parser.add_argument("--timeout", type=float, default=60.0, help="Episode timeout [s].")
parser.add_argument("--no_planner", action="store_true", help="Ablation: MPPI only (one straight push, straight-line walking).")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
simulation_app = launch(args)

import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import get_scene_cfg_class, set_robot_friction  # noqa: E402
from go2_box_climb.sequencer import BOX_TARGET  # noqa: E402
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill, has_fallen  # noqa: E402
from go2_box_climb.skills.push.config import PushParams  # noqa: E402
from go2_box_climb.skills.push.controller import PushController  # noqa: E402
from go2_box_climb.skills.push.model import platform_sdf, robot_points  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

TASK_BOX = {"x": (1.0, 1.4), "y": (-0.5, 0.5), "yaw_deg": (-60.0, 60.0)}
TASK_ROBOT = {"x": (-0.5, 0.2), "y": (-0.5, 0.5), "yaw_deg": (-45.0, 45.0)}
WH_ROBOT = {"x": (-1.6, -1.2), "y": (-0.4, 0.4), "yaw_deg": (-20.0, 20.0)}
WH_BOX = {"x": (-0.8, 1.0), "abs_y": (1.2, 1.6), "yaw_deg": (-30.0, 30.0)}
MIN_CLEARANCE = 0.45  # robot base to the box outline at a task start [m]


def yaw_quat(yaw):
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def sample(kind: str, rng) -> tuple[np.ndarray, np.ndarray]:
    u = lambda r: rng.uniform(*r)  # noqa: E731
    if kind == "warehouse":
        robot = np.array([u(WH_ROBOT["x"]), u(WH_ROBOT["y"]), np.deg2rad(u(WH_ROBOT["yaw_deg"]))])
        box = np.array([u(WH_BOX["x"]), rng.choice([-1, 1]) * u(WH_BOX["abs_y"]), np.deg2rad(u(WH_BOX["yaw_deg"]))])
        return robot, box
    while True:
        box = np.array([u(TASK_BOX["x"]), u(TASK_BOX["y"]), np.deg2rad(u(TASK_BOX["yaw_deg"]))])
        robot = np.array([u(TASK_ROBOT["x"]), u(TASK_ROBOT["y"]), np.deg2rad(u(TASK_ROBOT["yaw_deg"]))])
        c, s = np.cos(box[2]), np.sin(box[2])
        d = robot[:2] - box[:2]
        local = np.abs([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) - C.BOX_SIZE[0] / 2
        if np.hypot(*np.maximum(local, 0)) >= MIN_CLEARANCE:
            return robot, box


def main():
    n = args.num_envs
    kinds = ["task" if (args.set == "task" or (args.set == "both" and i % 2 == 0)) else "warehouse" for i in range(n)]
    rng = np.random.default_rng(args.seed)
    starts = [sample(k, rng) for k in kinds]
    out = REPO_ROOT / "outputs" / "push_eval" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.set}{'_no_planner' if args.no_planner else ''}"
    out.mkdir(parents=True, exist_ok=True)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(get_scene_cfg_class("basic")(num_envs=n))
    sim.reset()
    robot, box = scene["robot"], scene["box"]
    set_robot_friction(robot)
    T = lambda x: (x.torch if hasattr(x, "torch") else x).detach().cpu().numpy().astype(float)  # noqa: E731
    origins = scene.env_origins.cpu().numpy()
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=sim.device, dtype=torch.float32)
    for i, (r, b) in enumerate(starts):
        o, ids = origins[i], torch.tensor([i], device=sim.device)
        pose = lambda x, y, z, yaw: torch.tensor([[o[0] + x, o[1] + y, z, *yaw_quat(yaw)]], device=sim.device, dtype=torch.float32)  # noqa: E731
        zero = torch.zeros(1, 6, device=sim.device)
        robot.write_root_pose_to_sim_index(root_pose=pose(r[0], r[1], C.ROBOT_START_POS[2], r[2]), env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
        robot.write_joint_state_to_sim_index(position=default_q.unsqueeze(0), velocity=torch.zeros(1, 12, device=sim.device), env_ids=ids)
        box.write_root_pose_to_sim_index(root_pose=pose(b[0], b[1], C.BOX_SIZE[2] / 2, b[2]), env_ids=ids)
        box.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
    scene.reset()
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(C.SIM_DT)
    if args.mode != "headless":
        o = origins[0]
        sim.set_camera_view(eye=(o[0] - 1.5, o[1] - 3.5, 3.0), target=(o[0] + 1.0, o[1], 0.3))

    prm = replace(PushParams(), timeout=args.timeout, planner=not args.no_planner)
    ctl = PushController(n, BOX_TARGET, prm, device=args.device, seed=args.seed)
    walkers = [WalkSkill() for _ in range(n)]
    for w in walkers:
        w.reset(None)
    per_plan = int(round(prm.dt / C.POLICY_DT))  # policy steps per MPPI replan
    cmd = np.zeros((n, 3))
    fell = np.zeros(n, bool)
    walk_touch = np.zeros(n)
    box_platform = np.zeros(n, bool)
    robot_platform = np.zeros(n, bool)
    paths = [[] for _ in range(n)]
    last_box = None
    walk_steps = np.zeros(n, int)  # replans since the walk phase started
    t0, k = time.time(), 0
    while True:
        rp, rq, rv, rw = T(robot.data.root_pos_w), T(robot.data.root_quat_w), T(robot.data.root_lin_vel_w), T(robot.data.root_ang_vel_w)
        bp, bq = T(box.data.root_pos_w), T(box.data.root_quat_w)
        jp, jv = T(robot.data.joint_pos), T(robot.data.joint_vel)
        r_pose = np.stack([rp[:, 0] - origins[:, 0], rp[:, 1] - origins[:, 1], yaw_of(rq.T)], axis=1)
        b_pose = np.stack([bp[:, 0] - origins[:, 0], bp[:, 1] - origins[:, 1], yaw_of(bq.T)], axis=1)
        if k % per_plan == 0:
            walking = np.array([s.phase == "walk" and not s.result for s in ctl.env])
            walk_steps = np.where(walking, walk_steps + 1, 0)
            if last_box is not None:  # box motion during walk phases
                moved = np.linalg.norm(b_pose[:, :2] - last_box[:, :2], axis=1)
                walk_touch += np.where(walking & (walk_steps > 5), moved, 0.0)
            last_box = b_pose.copy()
            cmd = ctl.update(r_pose, b_pose)
            for i in range(n):
                if fell[i]:
                    ctl.env[i].result = ctl.env[i].result or "fell"
                if not ctl.env[i].result:
                    paths[i].append((*r_pose[i], *b_pose[i], ["plan", "walk", "push", "hold"].index(ctl.env[i].phase)))
            front = b_pose[:, 0] + C.BOX_SIZE[0] / 2 * (np.abs(np.cos(b_pose[:, 2])) + np.abs(np.sin(b_pose[:, 2])))
            box_platform |= (front > C.PLATFORM_FRONT_X - 0.005) & (np.abs(b_pose[:, 1]) < C.PLATFORM_SIZE[1] / 2 + 0.3)
            pts = robot_points(torch.as_tensor(np.concatenate([r_pose, b_pose], 1)), prm)
            robot_platform |= (platform_sdf(pts, prm).min(dim=1).values < 0).numpy()
            if all(s.result for s in ctl.env):
                break
        targets = default_q.repeat(n, 1)
        for i in range(n):
            if ctl.env[i].result:
                c = np.zeros(3)
            else:
                c = cmd[i]
            walkers[i].set_command(*c, PUSH_BODY_HEIGHT)
            s = TaskState(base_pos=rp[i] - origins[i], base_quat=rq[i], base_lin_vel=rv[i], base_ang_vel=rw[i],
                          joint_pos=jp[i], joint_vel=jv[i], box_pos=bp[i] - origins[i], box_quat=bq[i])
            fell[i] |= has_fallen(s)
            targets[i] = default_q + C.ACTION_SCALE * torch.tensor(walkers[i].act(s), device=sim.device, dtype=torch.float32)
        robot.set_joint_position_target_index(target=targets)
        for j in range(C.DECIMATION):
            scene.write_data_to_sim()
            sim.step(render=(args.mode != "headless" and j == C.DECIMATION - 1))
            scene.update(C.SIM_DT)
        k += 1
        if k % 250 == 0:
            done = sum(bool(s.result) for s in ctl.env)
            print(f"[INFO] t = {k * C.POLICY_DT:.0f} s, finished {done}/{n}, wall {time.time() - t0:.0f} s", flush=True)

    rows = []
    for i, s in enumerate(ctl.env):
        pos, yaw = ctl.errors(b_pose[i])
        front = b_pose[i, 0] + C.BOX_SIZE[0] / 2 * (abs(np.cos(b_pose[i, 2])) + abs(np.sin(b_pose[i, 2])))
        rows.append({"env": i, "set": kinds[i], "result": s.result, "time": round(s.t, 1), "pos_err": round(pos, 4),
                     "yaw_err_deg": round(yaw, 2), "gap": round(C.PLATFORM_FRONT_X - front, 4), "plans": s.plans,
                     "walk_touch": round(float(walk_touch[i]), 3), "box_platform": bool(box_platform[i]),
                     "robot_platform": bool(robot_platform[i]),
                     "start_robot": np.round(starts[i][0], 3).tolist(), "start_box": np.round(starts[i][1], 3).tolist()})
    with open(out / "episodes.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {}
    for name in sorted(set(kinds)) + ["all"]:
        rs = [r for r in rows if name in ("all", r["set"])]
        ok = [r for r in rs if r["result"] == "success"]
        summary[name] = {
            "episodes": len(rs), "success": len(ok), "success_rate": round(len(ok) / len(rs), 3),
            "results": {k: sum(r["result"] == k for r in rs) for k in ("success", "timeout", "overshoot", "fell")},
            "time_mean_success": round(float(np.mean([r["time"] for r in ok])), 1) if ok else None,
            "pos_err_mean_success": round(float(np.mean([r["pos_err"] for r in ok])), 4) if ok else None,
            "pos_err_max_success": round(float(np.max([r["pos_err"] for r in ok])), 4) if ok else None,
            "yaw_err_max_success": round(float(np.max([r["yaw_err_deg"] for r in ok])), 2) if ok else None,
            "gap_range_success": [min(r["gap"] for r in ok), max(r["gap"] for r in ok)] if ok else None,
            "walk_touch_episodes": sum(r["walk_touch"] > 0.005 for r in rs),
            "box_platform_episodes": sum(r["box_platform"] for r in rs),
            "robot_platform_episodes": sum(r["robot_platform"] for r in rs),
        }
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=2, default=str))
    np.savez(out / "paths.npz", *[np.array(p) for p in paths])
    plot_paths(paths, rows, out / "paths.png")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if r["result"] != "success" or r["walk_touch"] > 0.005 or r["box_platform"] or r["robot_platform"]:
            print("[CHECK]", r)
    print(f"[INFO] Saved {out}")


def plot_paths(paths, rows, file):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    m = min(len(paths), 32)
    cols = 8
    fig, axes = plt.subplots((m + cols - 1) // cols, cols, figsize=(3 * cols, 2.6 * ((m + cols - 1) // cols)), squeeze=False)
    half = C.BOX_SIZE[0] / 2
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])

    def outline(p):
        c, s = np.cos(p[2]), np.sin(p[2])
        return corners @ np.array([[c, s], [-s, c]]) + p[:2]

    for i, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if i >= m or len(paths[i]) == 0:
            continue
        p = np.array(paths[i])
        ax.add_patch(Rectangle((C.PLATFORM_FRONT_X, -C.PLATFORM_SIZE[1] / 2), 1.0, C.PLATFORM_SIZE[1], color="0.8"))
        ax.add_patch(Polygon(outline(p[0, 3:6]), fill=False, ec="0.5", ls="--"))
        ax.add_patch(Polygon(outline(p[-1, 3:6]), fill=False, ec="k"))
        ax.add_patch(Polygon(outline(np.array(BOX_TARGET)), fill=False, ec="g", ls=":"))
        for ph, col in ((1, "tab:blue"), (2, "tab:red")):
            q = np.where(p[:, 6] == ph, 1.0, np.nan)
            ax.plot(p[:, 0] * q, p[:, 1] * q, color=col, lw=1)
        ax.plot(p[:, 3], p[:, 4], color="k", lw=0.8)
        r = rows[i]
        ax.set_title(f"{i} {r['set'][:4]} {r['result']} {r['time']}s\nerr {r['pos_err'] * 100:.1f} cm {r['yaw_err_deg']:.1f} deg",
                     fontsize=7)
        ax.set_xlim(-2.0, 2.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
    fig.suptitle("Robot path (blue: walk, red: push), box center path (black), start box (dashed), end box (solid), "
                 "target (green dotted), platform (gray)", fontsize=9)
    fig.tight_layout()
    fig.savefig(file, dpi=110)


if __name__ == "__main__":
    main()
    close_app(simulation_app)
