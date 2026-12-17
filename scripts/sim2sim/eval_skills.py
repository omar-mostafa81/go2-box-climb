"""Each skill alone in MuJoCo (sim-to-sim), to compare with its Isaac Lab numbers. No Isaac needed.

    walk    walking policy: commanded vs. measured forward / sideways / turn speed, and body height
    push    PushSkill on the 64 seeded task starts of scripts/push/eval_push.py --set task (Isaac: 63/64)
    climb   TO jump 1 -> jump 2 and the from-scratch climb, from starts in the trained ranges (Isaac: 100 %)
    down    the from-scratch way down from the platform (Isaac: 100 %)

Every robot first stands 1.5 s on the walking policy (as it arrives in the full task), then the skill runs with
its own success rules until it ends. Results: outputs/sim2sim/skills_<date_time>/ (summary.json, one CSV per test).

--video N records the first N episodes of each test (real Go2 meshes, --speed times real time) and joins them into
one video per skill in videos/sim2sim/skills/ (walk: a demo of every command instead).

    python scripts/sim2sim/eval_skills.py                       # all tests
    python scripts/sim2sim/eval_skills.py --tests push climb_to --episodes 64 --workers 16
    python scripts/sim2sim/eval_skills.py --episodes 3 --video 3 --speed 1.5   # videos only (3 attempts per skill)
"""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime
from multiprocessing import get_context

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.skill import SkillStatus
from go2_box_climb.utils.runs import REPO_ROOT

STAND_S = 1.5
SKILL_CAP_S = 70.0  # safety stop per skill; every skill ends itself earlier
VIDEO_DIR = REPO_ROOT / "videos" / "sim2sim" / "skills"
SIDE = {"azimuth": 90.0, "elevation": -10.0}  # from -y, across the jump direction
CAMERAS = {
    "push": {"lookat": (0.7, 0.0, 0.2), "distance": 5.2, "azimuth": 90.0, "elevation": -38.0},
    "climb_to": {"lookat": (1.45, 0.0, 0.45), "distance": 3.3, **SIDE},
    "climb_rl": {"lookat": (1.45, 0.0, 0.45), "distance": 3.3, **SIDE},
    "down": {"lookat": (1.75, 0.0, 0.45), "distance": 3.5, **SIDE},
    "walk": {"lookat": (0.0, 0.0, 0.3), "distance": 2.6, "azimuth": 30.0, "elevation": -15.0},
}
TITLES = {"push": "push (MPPI + planner)", "climb_to": "climb, TO-tracking jumps", "climb_rl": "climb, RL from scratch",
          "down": "way down, RL from scratch"}


def run_skill(env, skill, t: float, rec=None) -> tuple[str, str, float]:
    """Run ``skill`` from the current state as run_task.py does (status from the second step on).
    Returns (status, end_reason, end time)."""
    s = env.state(t)
    skill.reset(s)
    t0, first = t, True
    while t - t0 < SKILL_CAP_S:
        if not first:
            st = skill.status(s)
            if st != SkillStatus.RUNNING:
                return st.value, getattr(skill, "end_reason", "") or st.value, t
        first = False
        env.step(skill.act(s))
        t += C.POLICY_DT
        s = env.state(t)
        if rec is not None:
            rec.capture(t)
    return "failure", "cap", t


def stand(env, walk, seconds=STAND_S, rec=None) -> float:
    s = env.state(0.0)
    walk.reset(s)
    t = 0.0
    for _ in range(int(round(seconds / C.POLICY_DT))):
        env.step(walk.act(s))
        t += C.POLICY_DT
        s = env.state(t)
        if rec is not None:
            rec.capture(t)
    return t


def _recorder(env, test, i, video):
    if not video:
        return None
    from go2_box_climb.sim2sim.video import Recorder

    return Recorder(env, VIDEO_DIR / f"{test}_part{i}.mp4", CAMERAS[test], title=f"MuJoCo: {TITLES[test]}, attempt {i + 1}",
                    speed=video["speed"])


def _finish(rec, t, result: str):
    """Show the outcome in the title and hold the last picture for 1 s."""
    if rec is None:
        return
    rec.title += f": {result}"
    for k in range(1, int(round(1.0 / C.POLICY_DT)) + 1):
        rec.capture(t + k * C.POLICY_DT)
    rec.close()


# ---------------------------------------------------------------- starts
def _push_sample(rng):
    box_r, robot_r = {"x": (1.0, 1.4), "y": (-0.5, 0.5), "yaw_deg": (-60.0, 60.0)}, {"x": (-0.5, 0.2), "y": (-0.5, 0.5), "yaw_deg": (-45.0, 45.0)}
    u = lambda r: rng.uniform(*r)  # noqa: E731
    while True:  # = eval_push.sample("task", rng)
        box = np.array([u(box_r["x"]), u(box_r["y"]), np.deg2rad(u(box_r["yaw_deg"]))])
        robot = np.array([u(robot_r["x"]), u(robot_r["y"]), np.deg2rad(u(robot_r["yaw_deg"]))])
        c, s = np.cos(box[2]), np.sin(box[2])
        d = robot[:2] - box[:2]
        local = np.abs([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) - C.BOX_SIZE[0] / 2
        if np.hypot(*np.maximum(local, 0)) >= 0.45:
            return robot, box


def climb_start(rng, down: bool = False):
    """Box and robot in the trained ranges (common/constants.py), as the jump trainings draw them."""
    u = lambda r: rng.uniform(*r)  # noqa: E731
    gap, off, byaw = u(C.BOX_GAP_RANGE), u(C.BOX_LATERAL_RANGE), u(C.BOX_YAW_RANGE)
    half = C.BOX_SIZE[0] / 2 * abs(np.cos(byaw)) + C.BOX_SIZE[1] / 2 * abs(np.sin(byaw))
    box = (C.PLATFORM_FRONT_X - gap - half, C.BOX_TARGET_POS[1] + off, byaw)
    dist, yaw = u(C.JUMP1_START_DISTANCE), u(C.JUMP_START_YAW)
    if down:  # on the platform, in line with the box, facing it
        return (C.PLATFORM_FRONT_X + dist, box[1], np.pi + yaw), box
    face = (box[0] - C.BOX_SIZE[0] / 2 * np.cos(byaw), box[1] - C.BOX_SIZE[0] / 2 * np.sin(byaw))
    return (face[0] - dist, face[1] + u(C.JUMP1_START_LATERAL), yaw), box


# ---------------------------------------------------------------- one episode per test (runs in a worker)
def episode(job):
    import torch

    torch.set_num_threads(1)
    from go2_box_climb.sequencer.value import box_fields
    from go2_box_climb.sequencer import BOX_TARGET
    from go2_box_climb.sim2sim.mujoco_env import MujocoTaskEnv
    from go2_box_climb.skills.locomotion import WalkSkill

    test, i, args, video, contact = job
    rng = np.random.default_rng(1000 + i)
    if test == "push":
        from go2_box_climb.skills.push.push_skill import PushSkill

        robot, box = args
        env = MujocoTaskEnv(real_meshes=bool(video), **contact)
        env.reset(robot, box)
        rec = _recorder(env, test, i, video)
        st, reason, t = run_skill(env, PushSkill(BOX_TARGET, seed=i), 0.0, rec)
        _finish(rec, t, "success" if st == "success" else reason)
        gap, off, yaw = box_fields(env.state())
        return {"test": test, "i": i, "success": int(st == "success"), "reason": reason, "time_s": round(t, 2),
                "box_gap": round(gap, 4), "box_offset_y": round(off, 4), "box_yaw_deg": round(np.rad2deg(yaw), 2)}
    if test in ("climb_to", "climb_rl", "down"):
        robot, box = climb_start(rng, down=test == "down")
        env = MujocoTaskEnv(self_collision=test != "climb_to", real_meshes=bool(video), **contact)  # as run_task.py
        env.reset(robot, box, robot_z=C.PLATFORM_SIZE[2] + C.ROBOT_START_POS[2] if test == "down" else None)
        rec = _recorder(env, test, i, video)
        t = stand(env, WalkSkill(), rec=rec)
        if test == "climb_to":
            from go2_box_climb.skills.jump.jump_from_tracking.jump_skill import JumpTrackingSkill

            stages = [JumpTrackingSkill("ground_to_box"), JumpTrackingSkill("box_to_platform")]
        else:
            from go2_box_climb.skills.jump.jump_from_scratch.jump_skill import JumpScratchSkill

            stages = [JumpScratchSkill("downbox" if test == "down" else "double")]
        for k, skill in enumerate(stages):
            st, reason, t = run_skill(env, skill, t, rec)
            if st != "success":
                _finish(rec, t, f"{skill.name} {reason}")
                return {"test": test, "i": i, "success": 0, "reason": f"{skill.name}:{reason}", "stage": k}
        _finish(rec, t, "success")
        return {"test": test, "i": i, "success": 1, "reason": "success", "stage": len(stages)}
    raise ValueError(test)


def walk_test(contact: dict) -> list[dict]:
    """One robot per command: 2 s to reach it, then the mean over 4 s (body frame)."""
    import torch

    from go2_box_climb.sim2sim.mujoco_env import MujocoTaskEnv
    from go2_box_climb.skills.locomotion import WalkSkill

    torch.set_num_threads(4)
    rows = []
    cmds = [("forward", (0.3, 0, 0)), ("forward", (0.6, 0, 0)), ("forward", (1.0, 0, 0)), ("sideways", (0, 0.4, 0)),
            ("turn", (0, 0, 0.8))] + [("height", (0, 0, 0, h)) for h in np.arange(0.25, 0.345, 0.01)] + [("push height", (0.3, 0, 0, 0.27))]
    for kind, cmd in cmds:
        env, walk = MujocoTaskEnv(**contact), WalkSkill()
        env.reset((0.0, -5.5, np.pi / 2), (20.0, 20.0, 0.0))  # walking along +y: 7.5 m of free floor, the platform beside
        t = stand(env, walk)
        walk.set_command(*cmd)
        meas = []
        s = env.state(t)
        for k in range(300):
            env.step(walk.act(s))
            t += C.POLICY_DT
            s = env.state(t)
            if k >= 100:
                yaw = 2 * np.arctan2(s.base_quat[2], s.base_quat[3])
                c, sn = np.cos(yaw), np.sin(yaw)
                v = s.base_lin_vel
                meas.append((c * v[0] + sn * v[1], -sn * v[0] + c * v[1], s.base_ang_vel[2], s.base_pos[2]))
        m = np.mean(meas, axis=0)
        rows.append({"kind": kind, "command": [round(float(x), 3) for x in cmd], "vx": round(m[0], 3), "vy": round(m[1], 3),
                     "wz": round(m[2], 3), "height": round(m[3], 3), "fell": bool(s.base_pos[2] < 0.15)})
        print(rows[-1], flush=True)
    return rows


def walk_video(speed: float) -> None:
    """One robot walking along the platform: forward at three speeds, sideways, turning, then the height sweep."""
    import torch

    from go2_box_climb.sim2sim.mujoco_env import MujocoTaskEnv
    from go2_box_climb.sim2sim.video import Recorder
    from go2_box_climb.skills.locomotion import WalkSkill

    torch.set_num_threads(4)
    env, walk = MujocoTaskEnv(real_meshes=True), WalkSkill()
    env.reset((0.0, -5.0, np.pi / 2), (20.0, 20.0, 0.0))
    rec = Recorder(env, VIDEO_DIR / "walk.mp4", CAMERAS["walk"], speed=speed, track=True)
    plan = [("standing", (0, 0, 0), 1.0), ("forward 0.3 m/s", (0.3, 0, 0), 2.5), ("forward 0.6 m/s", (0.6, 0, 0), 2.0),
            ("forward 1.0 m/s", (1.0, 0, 0), 2.0), ("stop", (0, 0, 0), 1.0), ("sideways 0.4 m/s", (0, 0.4, 0), 2.0),
            ("turning 0.8 rad/s", (0, 0, 0.8), 2.5)]
    plan += [(f"body height {h:.2f} m", (0, 0, 0, h), 0.5) for h in np.arange(0.25, 0.345, 0.01)]
    t, s = 0.0, env.state(0.0)
    walk.reset(s)
    for label, cmd, seconds in plan:
        walk.set_command(*cmd)
        rec.title = f"MuJoCo: walking policy, {label}"
        for _ in range(int(round(seconds / C.POLICY_DT))):
            env.step(walk.act(s))
            t += C.POLICY_DT
            s = env.state(t)
            rec.capture(t)
    rec.close()


def join_videos(test: str) -> None:
    """videos/sim2sim/skills/<test>_part*.mp4 -> <test>.mp4 (parts removed)."""
    import imageio_ffmpeg

    parts = sorted(VIDEO_DIR.glob(f"{test}_part*.mp4"), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
    if not parts:
        return
    lst = VIDEO_DIR / f"{test}_parts.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(VIDEO_DIR / f"{test}.mp4")], check=True)
    for p in [*parts, lst]:
        p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", default=["walk", "push", "climb_to", "climb_rl", "down"],
                    choices=("walk", "push", "climb_to", "climb_rl", "down"))
    ap.add_argument("--episodes", type=int, default=64, help="Episodes per test (push: the first N of the 64 starts).")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--rigid_contact", action="store_true", help="Contacts like PhysX's (MujocoTaskEnv rigid_contact).")
    ap.add_argument("--contact_timeconst", type=float, default=0.002, help="With --rigid_contact: contact time constant [s].")
    ap.add_argument("--video", type=int, default=0, help="Record the first N episodes of each test (and the walk demo).")
    ap.add_argument("--speed", type=float, default=1.5, help="Video playback speed (x real time).")
    args = ap.parse_args()
    video = {"speed": args.speed} if args.video else None
    if video:
        os.environ.setdefault("MUJOCO_GL", "egl")  # off-screen rendering (the workers inherit it)
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    out = REPO_ROOT / "outputs" / "sim2sim" / f"skills_{datetime.now():%Y-%m-%d_%H-%M-%S}{f'_rigid{args.contact_timeconst * 1000:g}ms' if args.rigid_contact else ''}"
    out.mkdir(parents=True, exist_ok=True)
    contact = {"rigid_contact": args.rigid_contact, "contact_timeconst": args.contact_timeconst}
    summary = {"contact": contact}
    if "walk" in args.tests:
        summary["walk"] = walk_test(contact)
        if video:
            walk_video(args.speed)
    rng = np.random.default_rng(0)
    starts = [_push_sample(rng) for _ in range(64)][: args.episodes]
    vid = lambda i: video if i < args.video else None  # noqa: E731
    jobs = [("push", i, s, vid(i), contact) for i, s in enumerate(starts)] if "push" in args.tests else []
    jobs += [(t, i, None, vid(i), contact) for t in ("climb_to", "climb_rl", "down") if t in args.tests for i in range(args.episodes)]
    rows = []
    if jobs:
        with get_context("spawn").Pool(args.workers) as pool:
            for r in pool.imap_unordered(episode, jobs):
                rows.append(r)
                print(r, flush=True)
    if video:
        for test in ("push", "climb_to", "climb_rl", "down"):
            join_videos(test)
    for test in ("push", "climb_to", "climb_rl", "down"):
        rs = sorted((r for r in rows if r["test"] == test), key=lambda r: r["i"])
        if not rs:
            continue
        with open(out / f"{test}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        ok = [r for r in rs if r["success"]]
        summary[test] = {"episodes": len(rs), "successes": len(ok),
                         "failures": dict(sorted({r["reason"]: sum(x["reason"] == r["reason"] for x in rs if not x["success"])
                                                  for r in rs if not r["success"]}.items()))}
        if test == "push" and ok:
            summary[test].update({"time_mean_success": round(float(np.mean([r["time_s"] for r in ok])), 1),
                                  "pos_err_hint": "box_gap / box_offset_y / box_yaw_deg per episode in push.csv"})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "walk"}, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
