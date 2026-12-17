"""The full task in MuJoCo (sim-to-sim): the same skills, policies, sequencer, starts and logs as run_task.py.

Episode n starts from the n-th draw of sequencer/episode.sample_start with --seed, exactly as run_task.py draws
them, so episode n here and in Isaac Lab begin from the same robot and box pose. No top box (as the study runs,
--no-top_box). Episodes run in parallel worker processes (--workers); --mode gui shows them one after another in
the MuJoCo viewer at real speed; --video records the first --video episodes (real Go2 meshes, real speed).

    python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 32
    python scripts/sim2sim/run_task_mujoco.py --jump rl --sequencer value --episodes 32 --workers 16
    python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 1 --mode gui
    MUJOCO_GL=egl python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 2 --video 2

Output: outputs/sim2sim/full_task/<date_time>_<push>_<jump>_<sequencer>[_hard]/ trials.csv, episodes.csv,
summary.json (the formats of run_task.py); videos in videos/sim2sim/.
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.utils.runs import REPO_ROOT

CAMERA = {"lookat": (1.3, 0.0, 0.4), "distance": 4.6, "azimuth": 90.0, "elevation": -14.0}  # side view from -y: push, climb and way down in one line


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the full box-climbing task in MuJoCo.")
    p.add_argument("--push", choices=("mppi",), default="mppi")
    p.add_argument("--jump", choices=("to", "rl"), default="to")
    p.add_argument("--sequencer", choices=("fixed", "value"), default="fixed")
    p.add_argument("--hard", action="store_true", help="As run_task.py --hard.")
    p.add_argument("--value_model", default="policies/sequencer/value_model.pkl")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--max_time", type=float, default=180.0, help="Time budget per episode [s].")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jump1_policy", default=None)
    p.add_argument("--jump2_policy", default=None)
    p.add_argument("--double_policy", default=None)
    p.add_argument("--downbox_policy", default=None)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--mode", choices=("headless", "gui"), default="headless")
    p.add_argument("--video", type=int, default=0, help="Record the first N episodes to videos/sim2sim/.")
    p.add_argument("--rigid_contact", action="store_true", help="Contacts like PhysX's (MujocoTaskEnv rigid_contact).")
    a = p.parse_args(argv)
    a.top_box = False
    return a


def run_episode(job):
    """One episode; returns its result row and its trial-log rows (written by the main process)."""
    import torch

    torch.set_num_threads(1)
    from go2_box_climb.sequencer import ValueModel
    from go2_box_climb.sequencer.episode import Episode
    from go2_box_climb.sim2sim.mujoco_env import MujocoTaskEnv

    number, start, args, video_path = job
    vm = ValueModel.load(REPO_ROOT / args.value_model) if args.sequencer == "value" else None
    env = MujocoTaskEnv(self_collision=args.jump == "rl", real_meshes=bool(video_path), rigid_contact=args.rigid_contact)
    env.reset(*start)
    ep = Episode(number, args, vm)
    trials = Path(f"/dev/shm/go2_sim2sim_{os.getpid()}_{number}.csv") if Path("/dev/shm").exists() else Path(f"trials_{number}.tmp")
    trials.unlink(missing_ok=True)
    viewer = recorder = None
    if args.mode == "gui":
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        _set_camera(viewer.cam)
    if video_path:
        from go2_box_climb.sim2sim.video import Recorder

        recorder = Recorder(env, video_path, CAMERA)
    ep.start(number, env.state(0.0))
    wall0 = time.time()
    while not ep.over():
        s = env.state(ep.t)
        ep.step_status(s, str(trials))
        if ep.over():
            break
        env.step(ep.skill.act(s))
        ep.t += C.POLICY_DT
        if viewer is not None:
            viewer.sync()
            time.sleep(max(0.0, ep.t - (time.time() - wall0)))
        if recorder is not None:
            recorder.capture(ep.t)
    if viewer is not None:
        viewer.close()
    if recorder is not None:
        recorder.close()
    ok = ep.seq.done()
    end = "success" if ok else ("time budget" if ep.t >= args.max_time else getattr(ep, "end", "?"))
    rows = list(csv.DictReader(open(trials))) if trials.exists() else []
    trials.unlink(missing_ok=True)
    return {"episode": number, "env": number, "success": int(ok), "time_s": round(ep.t, 1),
            "end": end, "skills": " > ".join(ep.history)}, rows


def _set_camera(cam):
    cam.lookat[:] = CAMERA["lookat"]
    cam.distance, cam.azimuth, cam.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]


def main():
    args = parse_args()
    if args.video and args.mode == "headless":
        os.environ.setdefault("MUJOCO_GL", "egl")  # off-screen rendering without a display (the workers inherit it)
    from go2_box_climb.sequencer.episode import sample_start

    tag = f"{args.push}_{args.jump}_{args.sequencer}{'_hard' if args.hard else ''}{'_rigid' if args.rigid_contact else ''}"
    out = REPO_ROOT / "outputs" / "sim2sim" / "full_task" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    starts = [sample_start(rng) for _ in range(args.episodes)]  # episode n = the n-th draw, as in run_task.py
    vdir = REPO_ROOT / "videos" / "sim2sim"
    if args.video:
        vdir.mkdir(parents=True, exist_ok=True)
    jobs = [(n, starts[n], args, str(vdir / f"full_task_{tag}_ep{n}.mp4") if n < args.video else None)
            for n in range(args.episodes)]
    print(f"[INFO] MuJoCo full task: {args.episodes} episodes, jump {args.jump}, sequencer {args.sequencer}"
          f"{', hard' if args.hard else ''}. Output: {out}", flush=True)
    wall0, results, trials = time.time(), [], []
    if args.mode == "gui" or args.workers <= 1:
        done = map(run_episode, jobs)
    else:
        pool = get_context("spawn").Pool(args.workers)
        done = pool.imap_unordered(run_episode, jobs)
    for res, rows in done:
        results.append(res)
        trials += rows
        print(f"[ep {res['episode']}] EPISODE {'SUCCESS' if res['success'] else 'FAILED'} after {res['time_s']} s "
              f"({res['end']}): {res['skills']}  [{len(results)}/{args.episodes}]", flush=True)
    order = lambda r: tuple(int(x) for x in r["trial_id"].split("-"))  # noqa: E731
    if trials:
        with open(out / "trials.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trials[0]))
            w.writeheader()
            w.writerows(sorted(trials, key=order))
    with open(out / "episodes.csv", "w") as f:
        f.write("episode,env,success,time_s,end,skills\n")
        for e in sorted(results, key=lambda e: e["episode"]):
            f.write(f"{e['episode']},{e['env']},{e['success']},{e['time_s']},{e['end']},{e['skills']}\n")
    ok = [e for e in results if e["success"]]
    summary = {"simulator": "mujoco", "rigid_contact": args.rigid_contact, "push": args.push, "jump": args.jump, "sequencer": args.sequencer, "hard": args.hard,
               "box_friction": C.BOX_FRICTION, "robot_friction": C.ROBOT_FRICTION, "episodes": len(results),
               "successes": len(ok), "success_rate": round(len(ok) / max(len(results), 1), 3),
               "mean_time_success_s": round(float(np.mean([e["time_s"] for e in ok])), 1) if ok else None,
               "wall_time_min": round((time.time() - wall0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[INFO] Done: {len(ok)}/{len(results)} episodes succeeded. Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
