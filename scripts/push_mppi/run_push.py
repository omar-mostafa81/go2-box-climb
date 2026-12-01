"""Run and evaluate the MPPI push skill in Isaac Sim.

The robot starts at the origin, the box at BOX_START_POS. PushMPPISkill plans walking
commands with MPPI and the walking policy turns them into joint targets, exactly as in
the full task. Each episode ends on SUCCESS or FAILURE, with an end reason (success,
stuck, no_contact, fell, timeout; see push_skill.py); then the world is reset.

--scenario NAME starts the box at a named pose and sets the goal (scripts/push_mppi/scenarios.py)
by moving the box there after each reset. --horizon / --samples / --timeout override the planner
horizon, the rollouts per replan and the episode timeout (defaults: MPPIConfig / PushConfig).
--platform on|off: the planner models the platform wall (and its cost term) or not.
--debug_viz draws visual-only markers (scripts/push_mppi/debug_viz.py): body box (red when it
overlaps the box), head point, goal outline, push point and push direction. Use it with gui/stream.
--area open: after each reset the robot and the box are teleported to an empty region of the
floor (origin --area_origin, default OPEN_ORIGIN = (-5, 0)); open-floor scenario poses (L1-L8) are relative to
it. The robot gets zero velocity and the default standing joint pose, and stands still for 0.5 s
before the push starts. The distance from the platform to the robot / box is checked every step
(warning below 1 m); every start and goal is checked to be > 1 m from it before the run.
Use --platform off in this mode. The timeout is then PushConfig.timeout_open (45 s).

Output (ignored by git): logs/push_mppi/<YYYY-MM-DD_HH-MM-SS>/
    steps.csv      one row per policy step: time, robot/box pose, box errors vs the goal (pos, x, y,
                   yaw), command, cost terms, and the box
                   side the head touches (front/left/back/right in the box frame, or none; from
                   geometry, for logging only)
    episodes.csv   one row per episode: result, end reason, time, final box errors vs the goal
                   (pos, x, y, yaw), time in hold mode, final robot speed and yaw rate, final robot
                   pose relative to the box (side, offset, heading error), sides touched,
                   closest platform distance
    push.png       box errors, commands and the largest cost terms over time (episode 0)

Examples (from the repository root):
    python scripts/push_mppi/run_push.py --mode stream                       # watch one push
    python scripts/push_mppi/run_push.py --mode headless --episodes 10       # evaluate
    python scripts/push_mppi/run_push.py --mode stream --scenario E --horizon 40 --episodes 30
    python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L2
"""

import argparse

from go2_box_climb.envs.scene import SCENES
from scenarios import (  # scripts/push_mppi/scenarios.py, next to this script
    CLEARANCE_MIN,
    OPEN,
    OPEN_ORIGIN,
    SCENARIOS,
    box_corners,
    check_open_clearance,
    platform_distance,
)
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Run / evaluate the MPPI push skill.")
parser.add_argument("--scene", choices=SCENES, default="basic", help="World to load.")
parser.add_argument("--episodes", type=int, default=1, help="Number of pushes to run.")
parser.add_argument("--timeout", type=float, default=None,
                    help="Seconds before an episode counts as failed (default: PushConfig.timeout).")  # fmt: skip
parser.add_argument("--contact_margin", type=float, default=None,
                    help="Head contact point beyond the head frame [m] (default: PushConfig.contact_margin).")  # fmt: skip
parser.add_argument("--samples", type=int, default=None, help="MPPI rollouts per replan K (default: MPPIConfig).")
parser.add_argument("--horizon", type=int, default=None, help="MPPI horizon in steps of 0.1 s (default: MPPIConfig).")
parser.add_argument("--scenario", choices=SCENARIOS, default=None,
                    help="Box start pose and goal from scripts/push_mppi/scenarios.py (default: the normal start).")  # fmt: skip
parser.add_argument("--platform", choices=("on", "off"), default="on", help="Planner models the platform wall.")
parser.add_argument("--area", choices=("normal", "open"), default="normal",
                    help="open: teleport robot and box to an empty floor region (open-floor scenarios L1-L8).")  # fmt: skip
parser.add_argument("--area_origin", type=float, nargs=2, default=OPEN_ORIGIN, help="Open-area origin x y [m].")
parser.add_argument("--debug_viz", action="store_true",
                    help="Draw debug markers (body box, head point, goal, push point and direction); visual only.")  # fmt: skip
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
if args.area == "open" and args.scenario not in OPEN:
    parser.error(f"--area open needs an open-floor scenario: {', '.join(OPEN)}")
if args.area == "open":
    check_open_clearance([args.scenario], args.area_origin)  # start and goal > 1 m from the platform
simulation_app = launch(args)

import csv  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.skill import SkillStatus  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import get_scene_cfg_class  # noqa: E402
from go2_box_climb.skills.push_mppi import (  # noqa: E402
    DEFAULT_GOAL,
    MPPIConfig,
    PushConfig,
    PushMPPISkill,
    box_errors_planar,
    planar_state,
)
from go2_box_climb.skills.push_mppi import robot_vs_box  # noqa: E402
from go2_box_climb.skills.push_mppi.cost import goal_frame  # noqa: E402
from go2_box_climb.skills.push_mppi.model import SIDE_NAMES, nearest_side  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

TERMS = ("box_pos", "aim", "yaw", "line", "approach", "heading", "box_speed", "effort", "smooth", "corner",
         "platform", "body", "terminal")  # fmt: skip
STAND_TIME = 0.5  # robot stands still after the reset / teleport before the push starts [s]


def fmt_pose(p) -> str:
    return f"({p[0]:+.2f}, {p[1]:+.2f}, {np.degrees(p[2]):+.0f} deg)"


def _np(x):
    return (x.torch if hasattr(x, "torch") else x)[0].detach().cpu().numpy().astype(float)


def plot_episode(steps_csv, png, episode: int = 0):
    """Plot one episode from steps.csv: box state, commands, cost terms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(steps_csv) as f:
        rows = [r for r in csv.DictReader(f) if int(r["episode"]) == episode]
    if not rows:
        return
    col = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "side"}
    t = col["t"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t, 100 * col["err_x"], label="box x error [cm]")
    ax[0].plot(t, 100 * col["err_y"], label="box y error [cm]")
    ax[0].plot(t, np.degrees(col["err_yaw"]), label="box yaw error, mod 90 [deg]")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[1].plot(t, col["vx"], label="vx [m/s]")
    ax[1].plot(t, col["vy"], label="vy [m/s]")
    ax[1].plot(t, col["wz"], label="wz [rad/s]")
    ax[1].plot(t, col["h"], label="body height h [m]")
    for k in sorted(TERMS, key=lambda k: -col[k].max())[:6]:
        ax[2].plot(t, col[k], label=k)
    ax[2].set_yscale("symlog", linthresh=1.0)
    ax[0].set_title("Box error vs the goal"), ax[1].set_title("Command to the walking policy")
    ax[2].set_title("MPPI cost of the followed plan (largest terms)"), ax[2].set_xlabel("time [s]")
    for a in ax:
        a.legend(fontsize=8, loc="upper right"), a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


def main():
    out_dir = REPO_ROOT / "logs" / "push_mppi" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(get_scene_cfg_class(args.scene)(num_envs=1))
    sim.reset()
    robot, box = scene["robot"], scene["box"]
    assert list(robot.joint_names) == list(C.JOINT_NAMES), f"Joint order mismatch: {robot.joint_names}"
    origin = scene.env_origins[0].cpu().numpy()
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=sim.device, dtype=torch.float32)

    mppi = MPPIConfig()
    mppi.num_samples = args.samples or mppi.num_samples
    mppi.horizon = args.horizon or mppi.horizon
    # scenario poses (yaw in rad); open area: shifted by the area origin into the env frame
    offset = np.array([*args.area_origin, 0.0]) if args.area == "open" else np.zeros(3)
    box_rel, goal_rel = SCENARIOS[args.scenario] if args.scenario else (None, None)
    box_rel = None if box_rel is None else np.array([box_rel[0], box_rel[1], np.deg2rad(box_rel[2])])
    goal_rel = np.array(DEFAULT_GOAL) if goal_rel is None else np.array([goal_rel[0], goal_rel[1], np.deg2rad(goal_rel[2])])
    goal = goal_rel + offset
    cfg = PushConfig(mppi=mppi, platform=args.platform == "on")
    cfg.contact_margin = cfg.contact_margin if args.contact_margin is None else args.contact_margin
    cfg.timeout = args.timeout or (cfg.timeout_open if args.area == "open" else cfg.timeout)
    skill = PushMPPISkill(config=cfg)
    viz = None
    if args.debug_viz:
        from debug_viz import PushDebugViz  # scripts/push_mppi/debug_viz.py (needs the running app)
        from go2_box_climb.common.robot_geometry import go2_geometry

        viz = PushDebugViz(skill.planner, sim.device)
        head_dz = go2_geometry().head_lower_pos[2]  # head frame height above the base [m]
    skill.set_target(goal)
    if args.area == "open" and cfg.platform:
        print("[WARN] --area open with --platform on: the planner models a wall that is far away; use --platform off.")
    print(f"[INFO] Area {args.area}, platform {args.platform}. Scenario {args.scenario or 'normal start'}: horizon {mppi.horizon} steps ({mppi.horizon * mppi.dt:.1f} s), "
          f"samples {mppi.num_samples}, timeout {cfg.timeout:.0f} s, tolerance (hold and success) "
          f"{100 * cfg.tol_pos:.0f} cm / {np.degrees(cfg.tol_yaw):.0f} deg. Head contact point "
          f"{skill.planner.params.head_x:.3f} m ahead of the base. Output: {out_dir}")  # fmt: skip

    def touched_side(x) -> str:
        """Box side the head touches (box frame), from geometry; for logging only."""
        s = nearest_side(x[None], skill.planner.params)
        return SIDE_NAMES[s["side"][0]] if s["gap"][0] <= cfg.contact_gap else "none"

    def read_state(t: float) -> TaskState:
        return TaskState(
            base_pos=_np(robot.data.root_pos_w) - origin,
            base_quat=_np(robot.data.root_quat_w),
            base_lin_vel=_np(robot.data.root_lin_vel_w),
            base_ang_vel=_np(robot.data.root_ang_vel_w),
            joint_pos=_np(robot.data.joint_pos),
            joint_vel=_np(robot.data.joint_vel),
            box_pos=_np(box.data.root_pos_w) - origin,
            box_quat=_np(box.data.root_quat_w),
            box_lin_vel=_np(box.data.root_lin_vel_w),
            box_ang_vel=_np(box.data.root_ang_vel_w),
            time=t,
        )

    def reset_world():
        for asset in (robot, box):
            pose = (asset.data.default_root_pose.torch if hasattr(asset.data.default_root_pose, "torch")
                    else asset.data.default_root_pose).clone()  # fmt: skip
            pose[:, :3] += scene.env_origins + torch.tensor(offset, device=sim.device, dtype=torch.float32)
            asset.write_root_pose_to_sim_index(root_pose=pose)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=sim.device))
        robot.write_joint_state_to_sim_index(
            position=default_q.unsqueeze(0), velocity=torch.zeros(1, C.NUM_JOINTS, device=sim.device)
        )
        if box_rel is not None:  # move the box to the scenario pose, resting on the floor (quaternion x, y, z, w)
            bx, by, byaw = box_rel + offset
            half = byaw / 2
            box_pose = torch.tensor([[bx, by, C.BOX_START_POS[2], 0.0, 0.0, np.sin(half), np.cos(half)]],
                                    device=sim.device, dtype=torch.float32)  # fmt: skip
            box_pose[:, :3] += scene.env_origins
            box.write_root_pose_to_sim_index(root_pose=box_pose)
        scene.reset()
        # let the robot stand still on its feet before the skill starts
        for _ in range(C.DECIMATION * round(STAND_TIME / C.POLICY_DT)):
            robot.set_joint_position_target_index(target=default_q.unsqueeze(0))
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(C.SIM_DT)

    step_file = open(out_dir / "steps.csv", "w", newline="")
    steps = csv.writer(step_file)
    steps.writerow(["episode", "t", "rx", "ry", "ryaw", "bx", "by", "byaw", "err_pos", "err_x", "err_y", "err_yaw",
                    "e_lat", "s", "vx", "vy", "wz", "h", *TERMS, "side"])  # fmt: skip
    episodes = []

    for ep in range(args.episodes):
        if not simulation_app.is_running():
            break
        reset_world()
        state = read_state(0.0)
        skill.reset(state)
        x0, world = planar_state(state), origin[:2]
        print(f"[ep {ep}] start poses (x, y, yaw), relative to the {'open-area origin' if args.area == 'open' else 'env origin'}"
              f" / world:\n    robot {fmt_pose(x0[:3] - offset)} / {fmt_pose(x0[:3] + [*world, 0])}"
              f"\n    box   {fmt_pose(x0[3:] - offset)} / {fmt_pose(x0[3:] + [*world, 0])}"
              f"\n    goal  {fmt_pose(goal - offset)} / {fmt_pose(goal + [*world, 0])}")  # fmt: skip
        status, t = SkillStatus.RUNNING, 0.0
        clearance = np.inf  # closest the robot (base, head) or the box came to the platform [m]
        touches = {n: 0 for n in SIDE_NAMES}  # policy steps with the head on each box side
        while simulation_app.is_running():
            t0 = time.time()
            state = read_state(t)
            status = skill.status(state)
            if status != SkillStatus.RUNNING:
                break
            action = skill.act(state)
            target = default_q + C.ACTION_SCALE * torch.tensor(action, device=sim.device, dtype=torch.float32)
            robot.set_joint_position_target_index(target=target.unsqueeze(0))
            for i in range(C.DECIMATION):
                scene.write_data_to_sim()
                sim.step(render=(args.mode != "headless" and i == C.DECIMATION - 1))
                scene.update(C.SIM_DT)
            t += C.POLICY_DT

            x = planar_state(state)
            if viz is not None and (round(t / C.POLICY_DT) - 1) % cfg.replan_every == 0:  # once per planner step
                viz.update(x, origin, state.base_pos[2] + origin[2] + head_dz)
            terms = skill.last_cost_terms
            side = touched_side(x)
            touches[side] = touches.get(side, 0) + 1
            err = box_errors_planar(x, skill.goal)
            gf = goal_frame(x[None], skill.planner.params, skill.cfg.mppi.weights)  # e_lat, blend s
            head = x[:2] + skill.planner.params.head_x * np.array([np.cos(x[2]), np.sin(x[2])])
            near = platform_distance(np.vstack([x[:2], head, box_corners(*x[3:])]))
            if args.area == "open" and near < CLEARANCE_MIN <= clearance:
                print(f"\n[WARN] ep {ep} t {t:.1f} s: robot or box {near:.2f} m from the platform (< {CLEARANCE_MIN} m)")
            clearance = min(clearance, near)
            steps.writerow([ep, f"{t:.2f}", *np.round(x, 4), *np.round(err, 4), round(float(gf["e_lat"][0]), 4),
                            round(float(gf["s"][0]), 3), *np.round(skill.command, 3),
                            *(round(terms.get(k, 0.0), 3) for k in TERMS), side])  # fmt: skip
            if round(t / C.POLICY_DT) % 25 == 0:  # status line every 0.5 s
                pos, ex, ey, eyaw = err
                top = sorted(terms.items(), key=lambda kv: -kv[1])[:3]
                print(f"\r[ep {ep}] t {t:5.1f}s cmd {np.round(skill.command, 2).tolist()} | box err {100 * pos:5.1f} cm "
                      f"(x {100 * ex:+5.1f}, y {100 * ey:+5.1f}) yaw {np.degrees(eyaw):+5.1f} deg | top cost "
                      + ", ".join(f"{k} {v:.1f}" for k, v in top) + "   ", end="", flush=True)  # fmt: skip
            if args.mode != "headless":
                p = state.base_pos + origin
                sim.set_camera_view(eye=(p[0] - 1.2, p[1] - 1.8, 1.2), target=(p[0] + 0.6, p[1], 0.2))
                time.sleep(max(0.0, C.POLICY_DT - (time.time() - t0)))  # real time

        xf = planar_state(state)
        pos, ex, ey, eyaw = box_errors_planar(xf, skill.goal)  # yaw mod 90 deg
        speed, wz = float(np.linalg.norm(state.base_lin_vel[:2])), float(state.base_ang_vel[2])
        rside, roff, rhead = robot_vs_box(xf, skill.planner.params)
        hold_t = skill.monitor.hold_time
        e_lat = float(goal_frame(xf[None], skill.planner.params, skill.cfg.mppi.weights)["e_lat"][0])
        sides = " ".join(f"{n}:{k}" for n, k in touches.items() if k and n != "none") or "none"
        episodes.append([ep, status.value, skill.end_reason, round(t, 2), round(100 * pos, 1), round(100 * ex, 1),
                         round(100 * ey, 1), round(float(np.degrees(eyaw)), 1), round(100 * e_lat, 1),
                         round(hold_t, 2), round(speed, 3),
                         round(wz, 3), rside, round(100 * roff, 1), round(float(np.degrees(rhead)), 1), sides,
                         round(clearance, 2)])  # fmt: skip
        print(f"\n[ep {ep}] {status.value.upper()} ({skill.end_reason}) after {t:.1f} s: box error {100 * pos:.1f} cm "
              f"(x {100 * ex:+.1f}, y {100 * ey:+.1f}), yaw {np.degrees(eyaw):+.1f} deg, e_lat {100 * e_lat:.1f} cm | "
              f"hold {hold_t:.1f} s | robot "
              f"speed {speed:.3f} m/s, yaw rate {wz:+.3f} rad/s, at box side {rside} (offset {100 * roff:+.1f} cm, "
              f"heading err {np.degrees(rhead):+.0f} deg) | sides touched (steps): {sides}"
              f" | closest to the platform {clearance:.2f} m")  # fmt: skip

    step_file.close()
    with open(out_dir / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "result", "end_reason", "time_s", "err_pos_cm", "err_x_cm", "err_y_cm", "err_yaw_deg",
                    "e_lat_cm", "hold_time_s", "robot_speed_mps", "yaw_rate_radps", "robot_side", "robot_offset_cm",
                    "robot_heading_err_deg", "sides_touched", "platform_clearance_m"])  # fmt: skip
        w.writerows(episodes)
    if episodes:
        ok = [e for e in episodes if e[1] == "success"]
        plot_episode(out_dir / "steps.csv", out_dir / "push.png")
        print(f"[INFO] Success {len(ok)}/{len(episodes)}"
              + (f", mean time {np.mean([e[3] for e in ok]):.1f} s" if ok else "") + f". Logs: {out_dir}")  # fmt: skip


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Stopped (Ctrl+C).")
    close_app(simulation_app)
