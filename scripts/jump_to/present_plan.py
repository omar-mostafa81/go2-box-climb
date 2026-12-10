"""Presentation material for the trajectory-optimization part: both released jump plans, chained.

Jump 1 (ground -> box, references/jump_ground_to_box.npz) is placed on the box 6 cm before the
platform (as the tracking policy places it), then jump 2 (box -> platform,
references/jump_box_to_platform.npz). Between them the robot moves for BLEND s from jump 1's
end pose to jump 2's start pose (the two plans end / start in slightly different stances).

Isaac Sim is NOT started (CasADi, MuJoCo, matplotlib). Writes to --out (default videos/to_plan/, git-ignored):
    plan_strobe.png         side view of both jumps: robot snapshots, center-of-mass path colored by phase, foot paths
    plan_feasibility.png    every motor inside its torque-speed limit, every stance foot inside its friction cone
    plan_replay.mp4         the plan drawn with the real Go2 model (no physics), with the planned paths as trails

Examples (from the repository root):
    python scripts/jump_to/present_plan.py              # solves both plans once (~1 min), then reuses them
    python scripts/jump_to/present_plan.py --replan     # solve again
"""

import argparse
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import REFERENCE_FILES, JumpReference
from go2_box_climb.skills.jump.to import plots
from go2_box_climb.skills.jump.to.optimizer import (BOX_TO_PLATFORM_SETTINGS, JUMP2_BOX_GAP, JUMP_SETTINGS, PHASES,
                                                    box_to_platform_task, ground_to_box_task, jump1_end_pose,
                                                    place_on_box, solve_jump)  # fmt: skip
from go2_box_climb.skills.jump.to.reference import joints_12, to_jump_reference
from go2_box_climb.skills.jump.to.robot_params import jump_robot_params

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "jump_to" / "presentation"
JUMP1_EDGE = ROOT / "references" / "jump_ground_to_box_edge_clearance.npz"  # jump 2 was planned from this one's end
RELEASE_BOX_FRICTION = 0.5  # the box friction the released plans were solved with
BLEND = 0.4  # [s] jump 1 end pose -> jump 2 start pose
PHASE_COLORS = ("#7a7974", "#9b59b6", "#e0a100", "#1e8a5a")  # push, rear push, flight, landing


# ---------------------------------------------------------------- plans
def solve_plans(replan: bool):
    """(jump 1, jump 2) solutions, as released; cached in outputs/."""
    CACHE.mkdir(parents=True, exist_ok=True)
    robot = jump_robot_params()
    out = []
    for name in ("ground_to_box", "box_to_platform"):
        f = CACHE / f"{name}.pkl"
        if f.exists() and not replan:
            out.append(pickle.loads(f.read_bytes()))
            continue
        print(f"Solving {name} (about 30 s)...")
        if name == "ground_to_box":
            task = replace(ground_to_box_task(), friction_target=RELEASE_BOX_FRICTION)
            sol = solve_jump(task, robot, JUMP_SETTINGS["original"])
        else:
            task = replace(box_to_platform_task(JUMP2_BOX_GAP, jump1_end_pose(JUMP1_EDGE)), friction_start=RELEASE_BOX_FRICTION)
            sol = solve_jump(task, robot, BOX_TO_PLATFORM_SETTINGS)
        if sol.status != "solved":
            raise SystemExit(f"{name}: the optimizer did not converge")
        f.write_bytes(pickle.dumps(sol))
        out.append(sol)
    for name, sol in zip(("ground_to_box", "box_to_platform"), out):  # the same plan as the released file?
        ref, new = JumpReference.load(REFERENCE_FILES[name]), to_jump_reference(sol)
        n = min(len(ref.t), len(new.t))
        dq = np.abs(ref.joint_pos[:n] - new.joint_pos[:n]).max()
        dp = np.abs(ref.base_pos[:n] - new.base_pos[:n]).max()
        print(f"{name}: matches {REFERENCE_FILES[name].name} within {np.degrees(dq):.2f} deg, {100 * dp:.2f} cm")
    return out


class Chain:
    """Jump 1 (on the box at JUMP2_BOX_GAP), a BLEND-s move, then jump 2, as one timeline."""

    def __init__(self, sol1, sol2):
        self.j1, self.j2 = place_on_box(sol1, JUMP2_BOX_GAP), sol2
        self.t2 = self.j1.t[-1] + BLEND  # jump 2 starts here
        self.end = self.t2 + self.j2.t[-1]

    def _at(self, sol, t):
        base = np.array([np.interp(t, sol.t, sol.base[:, j]) for j in range(3)])
        joints = np.array([np.interp(t, sol.t, sol.joints[:, j]) for j in range(4)])
        com = np.array([np.interp(t, sol.t, sol.com[:, j]) for j in range(2)])
        k = int(np.clip(np.searchsorted(sol.t, t, side="right") - 1, 0, len(sol.t) - 1))
        return base, joints, com, int(sol.phase[k])

    def pose(self, t):
        """(base x z pitch, side joints, com x z, label, phase or -1)."""
        if t <= self.j1.t[-1]:
            b, q, c, p = self._at(self.j1, t)
            return b, q, c, f"jump 1 (ground to box): {PHASES[p][0]}", p
        if t >= self.t2:
            b, q, c, p = self._at(self.j2, t - self.t2)
            return b, q, c, f"jump 2 (box to platform): {PHASES[p][0]}", p
        s = (t - self.j1.t[-1]) / BLEND
        s = s * s * (3 - 2 * s)  # smooth start and stop
        a, b = self._at(self.j1, self.j1.t[-1]), self._at(self.j2, 0.0)
        return (1 - s) * a[0] + s * b[0], (1 - s) * a[1] + s * b[1], (1 - s) * a[2] + s * b[2], "on the box", -1


# ---------------------------------------------------------------- figures
def _scene(ax, x_max=2.75):
    ax.axhline(0.0, color=plots.AXIS, linewidth=1.2, zorder=1)
    box_front = C.PLATFORM_FRONT_X - JUMP2_BOX_GAP - C.BOX_SIZE[0]
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((box_front, 0), C.BOX_SIZE[0], C.BOX_SIZE[2], facecolor=plots.BOX_FILL, edgecolor=plots.MUTED, zorder=1))
    ax.add_patch(Rectangle((C.PLATFORM_FRONT_X, 0), x_max - C.PLATFORM_FRONT_X, C.PLATFORM_SIZE[2],
                           facecolor=plots.PLATFORM_FILL, edgecolor=plots.MUTED, zorder=1))  # fmt: skip
    ax.text(box_front + C.BOX_SIZE[0] / 2, 0.12, "box 0.25 m", ha="center", color=plots.INK_2, fontsize=10)
    ax.text((C.PLATFORM_FRONT_X + x_max) / 2, 0.25, "platform\n0.5 m", ha="center", color=plots.INK_2, fontsize=10)


def _stick(ax, base, joints, robot, shade):
    """The robot as a clean stick figure: trunk outline, head, and both side-view legs."""
    from matplotlib.patches import Circle, Polygon

    trunk, heads, legs = plots._robot_shapes(*base, joints, robot)
    ax.add_patch(Polygon(trunk, closed=True, facecolor=(*shade, 0.35), edgecolor=shade, linewidth=1.2, zorder=4))
    (c, r) = heads[1]
    ax.add_patch(Circle(c, r, facecolor=(*shade, 0.35), edgecolor=shade, linewidth=1.2, zorder=4))
    for leg, color in zip(legs, (plots.FRONT, plots.REAR)):
        ax.plot(leg[:, 0], leg[:, 1], color=color, linewidth=2.2, zorder=5, solid_capstyle="round")
        ax.plot(*leg[-1], "o", color=color, markersize=4, zorder=6)


def plot_strobe(chain: Chain, robot, path: Path):
    """One panel per jump: four numbered robot snapshots, the center of mass colored by phase, the foot paths."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plots._figure(1, 2, figsize=(16, 5.4))
    panels = ((axes[0], chain.j1, 0.0, "Jump 1: ground to box", (0.45, 2.35)),
              (axes[1], chain.j2, chain.t2, "Jump 2: box to platform", (1.25, 2.95)))  # fmt: skip
    for ax, sol, t0, title, xlim in panels:
        _scene(ax, x_max=xlim[1])
        ev = plots._events(sol)
        keys = ("start", "take-off", "apex", "end")
        for i, key in enumerate(keys):
            g = 0.78 - 0.55 * i / (len(keys) - 1)  # light (early) -> dark (late)
            base, q, _, _, _ = chain.pose(t0 + sol.t[ev[key]])
            _stick(ax, base, q, robot, (g, g, g))
            ax.text(base[0], base[1] + 0.13, str(i + 1), ha="center", va="center", fontsize=10, color="white", zorder=9,
                    bbox=dict(boxstyle="circle,pad=0.25", facecolor=plots.INK_2, edgecolor="none"))  # fmt: skip
        for ph in range(len(PHASES)):
            idx = np.where(sol.phase == ph)[0]
            idx = np.r_[idx, min(idx[-1] + 1, len(sol.t) - 1)]
            ax.plot(sol.com[idx, 0], sol.com[idx, 1], color=PHASE_COLORS[ph], linewidth=4, zorder=7, solid_capstyle="round")
        for leg, color in ((0, plots.FRONT), (1, plots.REAR)):
            ax.plot(sol.feet[:, leg, 0], sol.feet[:, leg, 1], color=color, linewidth=1.2, linestyle=":", zorder=3)
        names = {"start": "start", "take-off": "take-off", "apex": "top of flight", "end": "standing"}
        key = [f"({i + 1}) {names[k]} {sol.t[ev[k]]:.2f} s" for i, k in enumerate(keys)]
        ax.text(0.015, 0.975, "   ".join(key[:2]) + "\n" + "   ".join(key[2:]), transform=ax.transAxes, va="top",
                fontsize=9.5, color=plots.INK_2)  # fmt: skip
        ax.set_xlabel("forward position x [m]")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.02, 1.15)
        ax.set_aspect("equal")
        ax.set_title(f"{title}  ({sol.t[-1]:.2f} s)", loc="left", color=plots.INK, fontsize=12)
    axes[0].set_ylabel("height z [m]")
    handles = [Line2D([], [], color=c, linewidth=4, label=f"center of mass: {PHASES[p][0]}") for p, c in enumerate(PHASE_COLORS)]
    handles += [Line2D([], [], color=plots.FRONT, linewidth=2.2, label="front legs (foot path dotted)"),
                Line2D([], [], color=plots.REAR, linewidth=2.2, label="rear legs (foot path dotted)")]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_feasibility(chain: Chain, path: Path):
    import matplotlib.pyplot as plt

    fig, (ax_m, ax_f) = plots._figure(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": (1.1, 1)})
    w = np.linspace(-C.VELOCITY_LIMIT, C.VELOCITY_LIMIT, 200)
    up = np.minimum(C.EFFORT_LIMIT, C.EFFORT_LIMIT * (1 - w / C.VELOCITY_LIMIT))
    down = np.maximum(-C.EFFORT_LIMIT, C.EFFORT_LIMIT * (-1 - w / C.VELOCITY_LIMIT))
    ax_m.fill_between(w, down, up, color=plots.PHASE_BANDS[0], zorder=0)
    ax_m.plot(w, up, color=plots.MUTED, linewidth=1.4)
    ax_m.plot(w, down, color=plots.MUTED, linewidth=1.4)
    ax_m.plot(w, 0.9 * up, color=plots.MUTED, linewidth=1, linestyle="--")
    ax_m.plot(w, 0.9 * down, color=plots.MUTED, linewidth=1, linestyle="--")
    ax_m.text(29, -17, "solid: motor limit (DC-motor model)\ndashed: 90 %, what the plan may use", color=plots.INK_2,
              fontsize=9, ha="right", va="top")  # fmt: skip
    worst = 0.0
    for j, (color, ls, name) in enumerate(plots.JOINTS):
        for sol in (chain.j1, chain.j2):
            ax_m.scatter(sol.joint_vel[:, j], sol.torques[:, j], s=14, marker="o" if ls == "-" else "s",
                         facecolor=color if ls == "-" else plots.SURFACE, edgecolor=color, linewidth=1, zorder=3,
                         label=name if sol is chain.j1 else None)  # fmt: skip
            lim = np.where(sol.torques[:, j] >= 0, np.minimum(C.EFFORT_LIMIT, C.EFFORT_LIMIT * (1 - sol.joint_vel[:, j] / C.VELOCITY_LIMIT)),
                           np.minimum(C.EFFORT_LIMIT, C.EFFORT_LIMIT * (1 + sol.joint_vel[:, j] / C.VELOCITY_LIMIT)))  # fmt: skip
            worst = max(worst, float((np.abs(sol.torques[:, j]) / lim).max()))
    ax_m.set_xlabel("joint speed [rad/s]")
    ax_m.set_ylabel("motor torque [N m]")
    ax_m.legend(fontsize=9, frameon=False, loc="lower left")
    ax_m.set_title(f"Motors: every motor, every time step, both jumps (at most {100 * worst:.0f} % of the limit)",
                   loc="left", color=plots.INK, fontsize=11)  # fmt: skip

    # friction: share of the available friction each stance pair uses, |fx| / (mu fz)
    offset, peak = 0.0, 0.0
    for sol, settings, label in ((chain.j1, JUMP_SETTINGS["original"], "jump 1"), (chain.j2, BOX_TO_PLATFORM_SETTINGS, "jump 2")):
        t = sol.t + offset
        for leg, color, name in ((0, plots.FRONT, "front feet"), (1, plots.REAR, "rear feet")):
            fx, fz = sol.forces[:, 2 * leg], sol.forces[:, 2 * leg + 1]
            mu = np.where(sol.phase < 3, sol.task.friction_start, sol.task.friction_target) * settings.foot_friction
            use = np.where(fz > 1.0, np.abs(fx) / (mu * np.maximum(fz, 1e-9)), np.nan)
            peak = max(peak, float(np.nanmax(use)))
            ax_f.step(t, use, where="post", color=color, linewidth=2, label=name if label == "jump 1" else None)
        ax_f.hlines(settings.friction_margin, t[0], t[-1], color=plots.MUTED, linestyle="--", linewidth=1)
        mu_s, mu_t = sol.task.friction_start * settings.foot_friction, sol.task.friction_target * settings.foot_friction
        where = ("ground", "box") if label == "jump 1" else ("box", "platform")
        ax_f.text(t[0] + 0.02, settings.friction_margin + 0.02,
                  f"{label}: {where[0]} mu = {mu_s:.1f}, {where[1]} mu = {mu_t:.1f}\nmay use {100 * settings.friction_margin:.0f} % of it",
                  color=plots.INK_2, fontsize=9)  # fmt: skip
        offset = chain.t2
    ax_f.axvspan(chain.j1.t[-1], chain.t2, color=plots.PHASE_BANDS[0], zorder=0)
    ax_f.text((chain.j1.t[-1] + chain.t2) / 2, 0.5, "on the box", ha="center", rotation=90, color=plots.INK_2, fontsize=9)
    ax_f.set_ylim(0, 1.1)
    ax_f.set_xlabel("time [s] (jump 1, then jump 2)")
    ax_f.set_ylabel("friction used  |f_x| / (mu f_z)")
    ax_f.legend(fontsize=9, frameon=False, loc="upper right")
    ax_f.set_title("Feet: horizontal force inside the friction cone (mu = surface x foot friction 1.0)", loc="left", color=plots.INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Motors use at most {100 * worst:.0f} % of their limit; feet use at most {100 * peak:.0f} % of the friction")
    return path


# ---------------------------------------------------------------- video
def replay(chain: Chain, path: Path, slowdown: float, fps: int = 30, width: int = 1600, height: int = 800, hold: float = 1.0):
    """The chained plan drawn with the real Go2 meshes (forward kinematics only), with path trails."""
    import imageio_ffmpeg
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from go2_box_climb.skills.jump.to.mujoco_replay import SIDE_LEG, TRAIL_RGBA, _Pose, load_replay_scene

    model, data = load_replay_scene(JUMP2_BOX_GAP)
    ids = _Pose(model, chain.j1)  # joint, root and foot ids
    renderer = mujoco.Renderer(model, height, width)
    cam = mujoco.MjvCamera()
    model.vis.global_.fovy = 16  # narrow lens far away: almost a flat side view, so the drawn paths sit on the robot
    cam.type, cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, (1.62, 0, 0.5), 5.2, 90, -4
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 32)
    except OSError:
        font = ImageFont.load_default()
    times = np.arange(0.0, chain.end + 1e-9, 1.0 / (fps * slowdown))
    n = int(hold * fps)
    times = np.r_[np.zeros(n), times, np.full(n, chain.end)]
    plan_com = [chain.pose(t)[2] for t in np.arange(0.0, chain.end, 0.01)]  # the whole planned path, drawn faintly
    writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                         output_params=["-movflags", "+faststart", "-crf", "18"], macro_block_size=8)  # fmt: skip
    writer.send(None)
    trail = []  # (position, rgba) of the feet and the center of mass so far
    last = -1.0

    def add(scn, pos, rgba, size):
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), pos,
                                np.eye(3).ravel(), np.array(rgba, dtype=np.float32))  # fmt: skip
            scn.ngeom += 1

    for t in times:
        base, q, com, label, phase = chain.pose(t)
        x, z, pitch = base
        data.qpos[ids.root : ids.root + 7] = [x, 0.0, z, np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]
        data.qpos[ids.qadr] = joints_12(q[None])[0]
        data.qpos[ids.box : ids.box + 7] = model.qpos0[ids.box : ids.box + 7]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        if t > last + 1e-9:
            last = t
            trail += [(data.site_xpos[ids.feet[i]].copy(), TRAIL_RGBA[SIDE_LEG[i]], 0.006) for i in (0, 2)]  # one front, one rear (camera side)
            col = PHASE_COLORS[phase] if phase >= 0 else "#7a7974"
            trail.append((np.array([com[0], -0.25, com[1]]), (*[int(col[i : i + 2], 16) / 255 for i in (1, 3, 5)], 1.0), 0.011))
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene
        for c in plan_com[::3]:
            add(scn, np.array([c[0], -0.25, c[1]]), (0.2, 0.2, 0.2, 0.25), 0.005)
        for pos, rgba, size in trail[::2]:
            add(scn, pos, rgba, size)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.text((28, 20), "Planned jump from trajectory optimization (real Go2 model, no physics)", fill=(20, 20, 20), font=font)
        writer.send(np.asarray(img).tobytes())
    writer.close()
    renderer.close()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replan", action="store_true", help="solve both plans again")
    parser.add_argument("--slowdown", type=float, default=3.0, help="video: times slower than real time")
    parser.add_argument("--out", type=Path, default=ROOT / "videos" / "to_plan", help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    chain = Chain(*solve_plans(args.replan))
    robot = jump_robot_params()
    for f in (plot_strobe(chain, robot, args.out / "plan_strobe.png"), plot_feasibility(chain, args.out / "plan_feasibility.png"),
              replay(chain, args.out / "plan_replay.mp4", args.slowdown)):  # fmt: skip
        print(f"Saved {f}")


if __name__ == "__main__":
    main()
