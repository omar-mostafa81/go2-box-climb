"""Plan a jump with trajectory optimization, save the reference, and draw the plots.

Isaac Sim is NOT started: this runs on any computer (CasADi + numpy + matplotlib).

Examples (from the repository root):
    python scripts/jump_to/plan_jump.py                          # ground -> box, draft to outputs/
    python scripts/jump_to/plan_jump.py --start-distance 0.40    # start 0.40 m behind the box
    python scripts/jump_to/plan_jump.py --figures                # also copy the figures to docs/figures/
    python scripts/jump_to/plan_jump.py --release                # also write references/jump_ground_to_box_edge_clearance.npz
    python scripts/jump_to/plan_jump.py --version original       # the first plan (references/jump_ground_to_box.npz)
    python scripts/jump_to/plan_jump.py --video                  # also write an MP4 video (phones / WhatsApp)
    python scripts/jump_to/plan_jump.py --jump box_to_platform --mujoco    # jump 2 (box 10 cm before the platform)
    python scripts/jump_to/plan_jump.py --jump box_to_platform --release   # also write references/jump_box_to_platform.npz

Jump 2 starts where jump 1 ends (references/jump_ground_to_box_edge_clearance.npz). --mujoco runs
it in MuJoCo under 5 disturbances and lists every contact that is not a foot standing on a top.

Output (ignored by git): outputs/jump_to/<jump>_edge_clearance/ (or <jump>/ for the original;
box_to_platform/ for jump 2)
    solution.pkl (the full plan), reference.npz (JumpReference), foot_paths.png,
    foot_timeline.png, feet_3d.png, jump_dynamics.png, jump_animation.gif
"""

import argparse
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from go2_box_climb.common.formats import REFERENCE_FILES
from go2_box_climb.skills.jump.to import plots
from go2_box_climb.skills.jump.to.optimizer import (BOX_TO_PLATFORM_SETTINGS, JUMP2_BOX_GAP, JUMP_SETTINGS,
                                                    box_to_platform_task, ground_to_box_task, jump1_end_pose,
                                                    solve_jump)  # fmt: skip
from go2_box_climb.skills.jump.to.physics_check import check_edges, check_jump
from go2_box_climb.skills.jump.to.reference import to_jump_reference
from go2_box_climb.skills.jump.to.robot_params import jump_robot_params

ROOT = Path(__file__).resolve().parents[2]
JUMP1_END = ROOT / "references" / "jump_ground_to_box_edge_clearance.npz"  # jump 2 starts where this one ends


def mujoco_check(sol, gap: float):
    """Jump 2 in MuJoCo (feedback controller) under every disturbance case: lands, bounces, and every touch."""
    from go2_box_climb.skills.jump.to.box_gap import CASES, simulate_with_contacts

    print("MuJoCo (touch = any contact but a foot standing on a top; bounce = a landed foot off the platform"
          " > 50 ms; distances to the platform's top edge):")
    for case, kw in CASES.items():
        s = simulate_with_contacts(sol, gap, **kw)
        verdict = (f"FAILS ({s.reason})" if not s.success else ("lands, no bounce" if s.no_bounce else "lands, BOUNCES")
                   + (", touched" if s.clips else ", no touch"))  # fmt: skip
        print(f"  {case:34s} {verdict}; feet off after landing {1000 * s.feet_off:.0f} ms, slip {100 * s.slip:.1f} cm")
        print("    edge: " + ", ".join(f"{k} {100 * v:.1f} cm" for k, v in s.edge.items()))
        for what, (t0, dur) in s.clips.items():
            print(f"    touch: {what}, {1000 * dur:.0f} ms from {t0:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jump", default="ground_to_box", choices=["ground_to_box", "box_to_platform"],
                        help="which jump to plan")  # fmt: skip
    parser.add_argument("--start-distance", type=float, default=0.45, help="jump 1: base x behind the box front face [m]")
    parser.add_argument("--version", default="edge_clearance", choices=list(JUMP_SETTINGS), help="jump 1: which plan")
    parser.add_argument("--gap", type=float, default=JUMP2_BOX_GAP, help="jump 2: box to platform distance [m]")
    parser.add_argument("--mujoco", action="store_true", help="jump 2: also check it in MuJoCo (~2 min)")
    parser.add_argument("--no-animation", action="store_true", help="skip the GIF (it takes ~20 s)")
    parser.add_argument("--video", action="store_true",
                        help="also write jump_animation.mp4 (phone/WhatsApp video; needs imageio-ffmpeg)")  # fmt: skip
    parser.add_argument("--figures", action="store_true", help="copy the PNG figures to docs/figures/")
    parser.add_argument("--release", action="store_true", help="also write the final reference to references/")
    args = parser.parse_args()

    robot = jump_robot_params()
    if args.jump == "box_to_platform":
        task, settings, name = box_to_platform_task(args.gap, jump1_end_pose(JUMP1_END)), BOX_TO_PLATFORM_SETTINGS, "box_to_platform"
        print(f"Jump 2: box {100 * args.gap:.1f} cm before the platform, start where {JUMP1_END.name} ends")
    else:
        task, settings = ground_to_box_task(args.start_distance), JUMP_SETTINGS[args.version]
        name = task.name if args.version == "original" else f"{task.name}_{args.version}"
    print(f"Robot: {robot.mass:.2f} kg, pitch inertia {robot.pitch_inertia:.3f} kg m^2 (from {robot.usd_url})")

    t0 = time.time()
    sol = solve_jump(task, robot, settings)
    print(f"Optimizer: {sol.status} ({sol.info['iterations']} iterations, {time.time() - t0:.1f} s)")
    if sol.status != "solved":
        raise SystemExit("The optimizer did not converge; nothing is saved.")
    names = ("push", "rear push", "flight", "landing")
    print("Phase durations: " + ", ".join(f"{n} {d:.2f} s" for n, d in zip(names, sol.durations)))
    print(f"Jump time {sol.t[-1]:.2f} s, highest center of mass {sol.com[:, 1].max():.2f} m, "
          f"peak torque {np.abs(sol.torques).max():.1f} N m")  # fmt: skip
    report = check_jump(sol, robot, settings)
    print("Physics check (exact shapes, 5 moments per step):")
    if args.jump == "box_to_platform":
        from go2_box_climb.skills.jump.to.box_gap import edge_clearances

        lines = [f"smallest distance, {g} to the {f} edge and face: {100 * d:.1f} cm"
                 for (g, f), d in edge_clearances(sol, robot).items()]  # fmt: skip
        knee = sol.knees[:, :, 1] - sol.feet[:, :, 1]
        lines.append(f"knees above their feet while landing: at least {100 * knee[sol.phase == 3].min():.1f} cm")
    else:
        lines = check_edges(sol, robot).lines()
    for line in report.lines() + lines:
        print("  " + line)

    out = ROOT / "outputs" / "jump_to" / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "solution.pkl", "wb") as f:  # the full plan (forces, torques...), reused by simulate_mujoco.py
        pickle.dump(sol, f)
    ref = to_jump_reference(sol)
    ref.save(out / "reference.npz")
    print(f"Reference: {len(ref.t)} samples every {ref.t[1] - ref.t[0]:.2f} s -> {out / 'reference.npz'}")

    figs = [
        plots.plot_foot_paths(sol, robot, out / "foot_paths.png"),
        plots.plot_foot_timeline(sol, out / "foot_timeline.png"),
        plots.plot_feet_3d(sol, robot, out / "feet_3d.png"),
        plots.plot_jump_dynamics(sol, robot, out / "jump_dynamics.png"),
    ]
    if not args.no_animation:
        figs.append(plots.animate_jump(sol, robot, out / "jump_animation.gif"))
    if args.video:  # 1600 x 800 pixels, 30 frames per second, 3x slower than real time
        figs.append(plots.animate_jump(sol, robot, out / "jump_animation.mp4", dt=1 / 90, slowdown=3.0, dpi=200))
    for f in figs:
        print(f"Figure: {f}")

    if args.figures:
        dst = ROOT / "docs" / "figures"
        for f in figs:
            if f.suffix == ".png":
                shutil.copy(f, dst / f"jump_{name}_{f.name}")
        print(f"Copied the PNG figures to {dst}")
    if args.mujoco and args.jump == "box_to_platform":
        mujoco_check(sol, args.gap)
    if args.release:
        file = REFERENCE_FILES[task.name].with_name(f"jump_{name}.npz")
        ref.save(file)
        print(f"Released reference: {file}")


if __name__ == "__main__":
    main()
