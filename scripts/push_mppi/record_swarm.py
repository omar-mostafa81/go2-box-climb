"""Presentation video of many MPPI pushes at once, with the planner's markers.

Each env is the basic scene (robot, box, platform) with a random start: the box anywhere in BOX_AREA
(a square in front of the platform), the robot behind it (ROBOT_FROM_BOX). Every robot runs its own
PushMPPISkill (preset mppi_planner) to the full task's box target (sequencer.BOX_TARGET). A robot whose
push ended stands still with the walking policy. Two layouts (--layout):

    grid     the envs side by side, --spacing m apart (default 64 envs, an 8 x 8 grid). Every scene draws
             the markers of debug_viz.py (goal outline, push point and arrow, head point colored by
             readiness, walking route), THICK times thicker so they show from far away; an ended push
             keeps only its goal outline. The camera starts close on env --hero and rises to a view of
             the whole grid (CAM_HOLD, CAM_MOVE). The video ends TAIL s after every push ended, or at
             --timeout.
    overlay  every env on the same spot (env_spacing 0). Isaac Lab's collision filtering between envs
             (on by default) means each robot only touches its own box and platform, and the identical
             platforms look like one. Env --hero keeps its normal look and its markers; every other
             robot and box is a see-through ghost (GHOST). The video ends TAIL s after the hero's push.

Recording is slow (the skills plan one after another on the CPU), so every run also saves the poses
and markers of every frame to logs/push_mppi/swarm/<name>.npz. --replay FILE plays them back without
any planning (much faster), so the look, the hero or the camera can be changed without re-running.

Examples (from the repository root):
    python scripts/push_mppi/record_swarm.py --mode headless --video                         # 64-env grid
    python scripts/push_mppi/record_swarm.py --mode headless --video --layout overlay --num_envs 20
    python scripts/push_mppi/record_swarm.py --mode headless --video --replay logs/push_mppi/swarm/<name>.npz --hero 3
"""

import argparse

from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Record many MPPI pushes at once, with the planner's markers.")
parser.add_argument("--layout", choices=("grid", "overlay"), default="grid", help="Record only (a replay keeps it).")
parser.add_argument("--num_envs", type=int, default=64, help="Number of robot + box pairs (record only).")
parser.add_argument("--spacing", type=float, default=9.0, help="Grid: distance between envs [m] (record only).")
parser.add_argument("--hero", type=int, default=0, help="Grid: env the camera starts on; overlay: env in full color.")
parser.add_argument("--seed", type=int, default=0, help="Seed of the start poses; env i uses MPPI seed seed + i.")
parser.add_argument("--timeout", type=float, default=30.0, help="Record: simulate at most this long [s].")
parser.add_argument("--replay", default=None, help="Play back a saved .npz instead of running the pushes.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
simulation_app = launch(args)

from datetime import datetime  # noqa: E402
import time  # noqa: E402

import carb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from pxr import Usd  # noqa: E402

from debug_viz import make_markers, marker_poses, show  # noqa: E402  (next to this script)
from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.robot_geometry import go2_geometry  # noqa: E402
from go2_box_climb.common.skill import SkillStatus  # noqa: E402
from go2_box_climb.common.state import TaskState  # noqa: E402
from go2_box_climb.envs.scene import get_scene_cfg_class, set_robot_friction  # noqa: E402
from go2_box_climb.sequencer import BOX_TARGET  # noqa: E402
from go2_box_climb.skills.locomotion.walking_policy import PUSH_BODY_HEIGHT  # noqa: E402
from go2_box_climb.skills.push_mppi import MPPIConfig, PushMPPISkill, box_errors, planar_state, preset_config  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402
from go2_box_climb.utils.video import VideoRecorder  # noqa: E402

BOX_AREA = {"x": (-0.8, 0.6), "y": (-1.2, 1.2), "yaw_deg": (-30.0, 30.0)}  # box start square, env frame [m, deg]
ROBOT_FROM_BOX = {"dx": (-1.3, -0.9), "dy": (-0.3, 0.3), "yaw_deg": (-30.0, 30.0)}  # robot start, from the box [m, deg]
GHOST = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.75, 1.0), roughness=0.4, opacity=0.1)
THICK = {"grid": 3.0, "overlay": 1.0}  # marker size factor
MARKER_GROUPS = ("goal", "push", "head", "route")
STAND_TIME = 0.5  # stand still after the reset before the pushes start [s]
TAIL = 2.0  # keep recording this long after the last (grid) / the hero's (overlay) push ended [s]
CAM_HOLD, CAM_MOVE = 4.0, 6.0  # grid camera: close on the hero this long, then rise to the full view over this [s]
OUT_DIR = REPO_ROOT / "logs" / "push_mppi" / "swarm"


def sample_starts(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(robot, box) start poses, each (n, 3) = (x, y, yaw [rad]) in the env frame."""
    u = lambda r: rng.uniform(*r, size=n)  # noqa: E731
    box = np.stack([u(BOX_AREA["x"]), u(BOX_AREA["y"]), np.deg2rad(u(BOX_AREA["yaw_deg"]))], 1)
    robot = np.stack([box[:, 0] + u(ROBOT_FROM_BOX["dx"]), box[:, 1] + u(ROBOT_FROM_BOX["dy"]),
                      np.deg2rad(u(ROBOT_FROM_BOX["yaw_deg"]))], 1)  # fmt: skip
    return robot, box


def camera(t: float, layout: str, origins: np.ndarray, hero: int) -> tuple[np.ndarray, np.ndarray]:
    """(eye, target) of the camera at sim time t."""
    o = origins[hero]
    close_eye, close_target = o + (-1.8, -3.2, 2.2), o + (0.8, 0.0, 0.3)
    if layout == "overlay":
        return o + (-3.0, -4.0, 3.2), o + (0.6, 0.0, 0.2)
    span = np.ptp(origins[:, :2], axis=0).max() + 8.0  # grid size + one scene [m]
    center = origins.mean(0) + (1.0, 0.0, 0.0)  # a scene's middle is ~1 m ahead of its origin
    top_eye, top_target = center + (0.0, -0.3 * span, 1.35 * span), center  # whole grid in frame (~40 deg vertical view)
    s = np.clip((t - CAM_HOLD) / CAM_MOVE, 0.0, 1.0)
    s = s * s * (3 - 2 * s)  # smoothstep: ease in and out
    return close_eye + s * (top_eye - close_eye), close_target + s * (top_target - close_target)


def main():
    data = dict(np.load(args.replay)) if args.replay else None
    n = len(data["end_t"]) if data else args.num_envs
    layout = str(data.get("layout", "overlay")) if data else args.layout
    spacing = float(data.get("spacing", 0.0)) if data else (args.spacing if layout == "grid" else 0.0)
    hero = args.hero
    assert 0 <= hero < n, f"--hero must be in 0..{n - 1}"
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene = InteractiveScene(get_scene_cfg_class("basic")(num_envs=n, env_spacing=spacing))
    if layout == "overlay":  # ghost look: RTX draws partial opacity only with fractional cutout opacity on
        carb.settings.get_settings().set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
        GHOST.func("/World/Looks/Ghost", GHOST)
        stage = sim_utils.get_current_stage()
        for i in range(n):
            if i != hero:
                for name in ("Robot", "Box"):
                    path = f"/World/envs/env_{i}/{name}"
                    # the robot's meshes are instanced (shared, read-only): give this copy its own meshes first
                    while inst := [p for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.IsInstanceable()]:
                        for p in inst:
                            p.SetInstanceable(False)
                    sim_utils.bind_visual_material(path, "/World/Looks/Ghost")
    markers = make_markers("/Visuals/swarm")
    sim.reset()
    set_robot_friction(scene["robot"])
    robot, box = scene["robot"], scene["box"]
    assert list(robot.joint_names) == list(C.JOINT_NAMES), f"Joint order mismatch: {robot.joint_names}"
    dev = sim.device
    origins = scene.env_origins.cpu().numpy()
    default_q = torch.tensor(C.DEFAULT_JOINT_POS, device=dev, dtype=torch.float32).repeat(n, 1)
    tt = lambda a: torch.tensor(np.asarray(a), device=dev, dtype=torch.float32)  # noqa: E731
    npy = lambda v: (v.torch if hasattr(v, "torch") else v).detach().cpu().numpy().astype(float)  # noqa: E731
    zeros6 = torch.zeros(n, 6, device=dev)

    def draw_markers(rows: dict) -> None:
        """rows: {group: (k, 12) = env, pos (3), quat (4), scale (3), marker index}; overlay: the hero's only."""
        for g, r in rows.items():
            r = r[r[:, 0] == hero] if layout == "overlay" else r
            show(markers[g], r[:, 1:4], r[:, 4:8], r[:, 8:11], r[:, 11].astype(int), dev)

    def frame_done(t: float) -> None:
        eye, target = camera(t, layout, origins, hero)
        sim.set_camera_view(eye=tuple(eye), target=tuple(target))

    tag = f"push_swarm_{layout}{n}_hero{hero}"
    video = VideoRecorder(tag, fps=1 / C.POLICY_DT, enabled=args.video)  # 1 frame per policy step

    if data:  # replay: write the saved poses (and markers) each frame, no planning
        end = data["end_t"][hero] if layout == "overlay" else np.nanmax(data["end_t"])
        frames = len(data["robot_pose"]) if np.isnan(end) else min(len(data["robot_pose"]), round((end + TAIL) / C.POLICY_DT))
        mk_frames = list(data.get("mk_frames", []))
        mk_start = {g: np.r_[0, np.cumsum(data[f"mk_{g}_n"])] for g in MARKER_GROUPS} if mk_frames else {}
        print(f"[INFO] Replaying {frames} frames of {args.replay} ({layout}, hero env {hero}).")
        for f in range(frames):
            if not simulation_app.is_running():
                break
            q = tt(data["joint_pos"][f])
            robot.write_root_pose_to_sim_index(root_pose=tt(data["robot_pose"][f]))
            robot.write_root_velocity_to_sim_index(root_velocity=zeros6)
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q)
            box.write_root_pose_to_sim_index(root_pose=tt(data["box_pose"][f]))
            box.write_root_velocity_to_sim_index(root_velocity=zeros6)
            if f in mk_frames:
                u = mk_frames.index(f)
                draw_markers({g: data[f"mk_{g}"][mk_start[g][u]:mk_start[g][u + 1]] for g in MARKER_GROUPS})
            frame_done(f * C.POLICY_DT)
            scene.write_data_to_sim()
            sim.step(render=True)  # one 5 ms physics step from rest: negligible drift before the frame is drawn
            scene.update(C.SIM_DT)
            video.capture()
        video.close()
        return

    # record: random starts, written for all envs at once (quaternion x, y, z, w; yaw only)
    robot_start, box_start = sample_starts(n, np.random.default_rng(args.seed))

    def pose(p, z):
        return np.stack([p[:, 0], p[:, 1], np.full(n, z), 0 * p[:, 2], 0 * p[:, 2], np.sin(p[:, 2] / 2),
                         np.cos(p[:, 2] / 2)], 1) + np.c_[origins, np.zeros((n, 4))]  # fmt: skip

    robot.write_root_pose_to_sim_index(root_pose=tt(pose(robot_start, C.ROBOT_START_POS[2])))
    robot.write_root_velocity_to_sim_index(root_velocity=zeros6)
    robot.write_joint_state_to_sim_index(position=default_q, velocity=torch.zeros_like(default_q))
    box.write_root_pose_to_sim_index(root_pose=tt(pose(box_start, C.BOX_START_POS[2])))
    box.write_root_velocity_to_sim_index(root_velocity=zeros6)
    scene.reset()

    def step():
        for i in range(C.DECIMATION):
            scene.write_data_to_sim()
            sim.step(render=i == C.DECIMATION - 1)
            scene.update(C.SIM_DT)

    for _ in range(round(STAND_TIME / C.POLICY_DT)):
        robot.set_joint_position_target_index(target=default_q)
        step()

    def read_states(t: float) -> list[TaskState]:
        d = {k: npy(v) for k, v in {
            "rp": robot.data.root_pos_w, "rq": robot.data.root_quat_w, "rv": robot.data.root_lin_vel_w,
            "rw": robot.data.root_ang_vel_w, "q": robot.data.joint_pos, "qd": robot.data.joint_vel,
            "bp": box.data.root_pos_w, "bq": box.data.root_quat_w, "bv": box.data.root_lin_vel_w,
            "bw": box.data.root_ang_vel_w}.items()}  # fmt: skip
        return [TaskState(base_pos=d["rp"][i] - origins[i], base_quat=d["rq"][i], base_lin_vel=d["rv"][i],
                          base_ang_vel=d["rw"][i], joint_pos=d["q"][i], joint_vel=d["qd"][i],
                          box_pos=d["bp"][i] - origins[i], box_quat=d["bq"][i], box_lin_vel=d["bv"][i],
                          box_ang_vel=d["bw"][i], time=t) for i in range(n)]  # fmt: skip

    skills = []
    for i, state in enumerate(read_states(0.0)):
        cfg = preset_config("mppi_planner", mppi=MPPIConfig(seed=args.seed + i), platform=True, timeout=args.timeout)
        skill = PushMPPISkill(config=cfg)
        skill.set_target(BOX_TARGET)
        skill.reset(state)
        skills.append(skill)
    ended, end_t = [None] * n, np.full(n, np.nan)  # end reason / sim time of each push (None / nan = still pushing)
    saved = {"robot_pose": [], "joint_pos": [], "box_pose": []}  # one entry per frame
    mk = {g: [] for g in MARKER_GROUPS}  # marker rows of each update (k, 12), per group
    mk_frames = []  # frame of each marker update (once per planner step)
    head_dz = go2_geometry().head_lower_pos[2]  # head frame height above the base [m]

    print(f"[INFO] {n} pushes ({layout}, spacing {spacing} m) to the box target {BOX_TARGET}, seed {args.seed}. "
          "This runs slower than real time.")  # fmt: skip
    t, f, wall0, t_all = 0.0, 0, time.time(), np.inf  # t_all: sim time when every push had ended
    video_end = lambda: end_t[hero] if layout == "overlay" else t_all  # noqa: E731
    while simulation_app.is_running() and t < min(args.timeout, t_all + TAIL):
        actions, rows = [], {g: [] for g in MARKER_GROUPS}
        update = f % skills[0].cfg.replan_every == 0
        for i, (skill, state) in enumerate(zip(skills, read_states(t))):
            if ended[i] is None and skill.status(state) != SkillStatus.RUNNING:
                ended[i], end_t[i] = skill.end_reason, t
                err = 100 * box_errors(state, skill.goal)[0]
                print(f"\n[env {i}] {ended[i]} after {t:.1f} s, box error {err:.1f} cm")
            if ended[i] is None:
                actions.append(skill.act(state))
            else:  # push over: stand still with the walking policy
                skill.walk.set_command(0.0, 0.0, 0.0, PUSH_BODY_HEIGHT)
                actions.append(skill.walk.act(state))
            if update:
                m = marker_poses(skill.planner, planar_state(state), origins[i],
                                 state.base_pos[2] + origins[i][2] + head_dz, THICK[layout])  # fmt: skip
                for g, (pos, quat, scale, idx) in m.items():
                    if ended[i] is None or g == "goal":  # an ended push keeps only its goal outline
                        rows[g].append(np.c_[np.full(len(idx), i), pos, quat, scale, idx])
        if update:
            rows = {g: np.vstack(r) if r else np.zeros((0, 12)) for g, r in rows.items()}
            draw_markers(rows)
            for g in MARKER_GROUPS:
                mk[g].append(rows[g])
            mk_frames.append(f)
        robot.set_joint_position_target_index(target=default_q + C.ACTION_SCALE * tt(actions))
        frame_done(t)
        step()
        if not video_end() + TAIL <= t:  # (nan / inf: still pushing)
            video.capture()
        saved["robot_pose"].append(np.c_[npy(robot.data.root_pos_w), npy(robot.data.root_quat_w)])
        saved["joint_pos"].append(npy(robot.data.joint_pos))
        saved["box_pose"].append(np.c_[npy(box.data.root_pos_w), npy(box.data.root_quat_w)])
        t, f = t + C.POLICY_DT, f + 1
        if t_all == np.inf and None not in ended:
            t_all = t
        if f % 25 == 0:
            print(f"\r[INFO] sim {t:5.1f} s (wall {time.time() - wall0:6.0f} s), ended {n - ended.count(None)}/{n}",
                  end="", flush=True)  # fmt: skip
    video.close()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{tag}_seed{args.seed}_{datetime.now():%Y-%m-%d_%H-%M-%S}.npz"
    np.savez_compressed(out, end_t=end_t, layout=layout, spacing=spacing, mk_frames=np.array(mk_frames),
                        **{k: np.array(v, dtype=np.float32) for k, v in saved.items()},
                        **{f"mk_{g}": np.vstack(mk[g]).astype(np.float32) for g in MARKER_GROUPS},
                        **{f"mk_{g}_n": np.array([len(r) for r in mk[g]]) for g in MARKER_GROUPS})  # fmt: skip
    ok = sum(e == "success" for e in ended)
    print(f"\n[INFO] Success {ok}/{n}; still running at the end: {ended.count(None)}. Saved for replay: {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Stopped (Ctrl+C).")
    close_app(simulation_app)
