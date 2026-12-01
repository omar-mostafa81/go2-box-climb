"""Check of the push planner without Isaac: closed-loop MPPI on the planar model.

The "world" is the same planar model the planner uses (model.step). The robot starts at
(0, 0) facing +x; the box and the goal come from scripts/push_mppi/scenarios.py (platform
scenarios A-E: env frame, default goal; open-floor scenarios L1-L8: relative to the area origin;
the platform is then far away, use --platform off).
The world advances one MPPI step (0.1 s) per replan. Hold mode and the end-of-skill rules are
the same as PushMPPISkill (PushMonitor, PushConfig thresholds; "fell" cannot happen here). The
robot speed and yaw rate are the command applied (the planar robot follows it exactly).
Open-floor scenarios use PushConfig.timeout_open (45 s).

Each episode uses its own seed (seed, seed+1, ...), the same seeds for every scenario.
--platform on|off switches the platform wall (x = 2 m) in both the world and the planner.

Output (ignored by git): logs/push_mppi_planar/
    <scenario>.png   top-down plot of the robot and box paths (first episode)
    summary.csv      one row per episode: end reason, time, errors vs the goal, time in hold mode,
                     final robot speed / yaw rate, final robot pose relative to the box, sides pushed

Examples (from the repository root, no simulator needed):
    python scripts/push_mppi/planar_scenarios.py --scenario open --platform off --episodes 5
    python scripts/push_mppi/planar_scenarios.py --scenario A --platform on
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.robot_geometry import go2_geometry  # noqa: E402
from go2_box_climb.skills.push_mppi import (  # noqa: E402
    DEFAULT_GOAL,
    MPPIConfig,
    MPPIPlanner,
    PushConfig,
    PushMonitor,
    body_box,
    box_errors_planar,
    robot_vs_box,
)
from go2_box_climb.skills.push_mppi import model  # noqa: E402
from go2_box_climb.skills.push_mppi.cost import goal_frame  # noqa: E402
from go2_box_climb.skills.push_mppi.model import SIDE_NAMES  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402
from scenarios import OPEN, PLATFORM, SCENARIOS, check_open_clearance  # noqa: E402  (scripts/push_mppi/scenarios.py)

OUT_DIR = REPO_ROOT / "logs" / "push_mppi_planar"
ROBOT_COLOR, BOX_COLOR, HEAD_COLOR, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"


def scenario_poses(name: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    """(box start (x, y, yaw [rad]), goal (x, y, yaw [rad])) of a scenario."""
    box, goal = SCENARIOS[name]
    goal = DEFAULT_GOAL if goal is None else (goal[0], goal[1], np.deg2rad(goal[2]))
    return np.array([box[0], box[1], np.deg2rad(box[2])]), tuple(map(float, goal))


def run(scenario: str, seed: int, platform: bool, horizon=None, samples=None, timeout=None,
        overrides: dict | None = None) -> dict:  # fmt: skip
    """One closed-loop episode. overrides: {name: value} for any CostWeights or PushConfig field
    (e.g. {"corner": 250, "contact_margin": 0.05}), applied before the planner is built (tuning)."""
    mppi = MPPIConfig(seed=seed)
    mppi.horizon = horizon or mppi.horizon
    mppi.num_samples = samples or mppi.num_samples
    box, goal = scenario_poses(scenario)
    cfg = PushConfig(mppi=mppi, goal=goal, platform=platform)
    for k, v in (overrides or {}).items():
        target = mppi.weights if hasattr(mppi.weights, k) else cfg
        if not hasattr(target, k):
            raise KeyError(f"unknown setting {k!r}")
        setattr(target, k, v)
    cfg.timeout = timeout or (cfg.timeout_open if scenario in OPEN else cfg.timeout)
    head_x = go2_geometry().head_lower_pos[0] + cfg.contact_margin  # same head point as the skill
    planner = MPPIPlanner(head_x, cfg.mppi, goal=cfg.goal, platform=cfg.platform, body=body_box(cfg))
    p = planner.params
    mon = PushMonitor(cfg, p)  # same hold mode and end rules as PushMPPISkill
    x = np.array([[0.0, 0.0, 0.0, *box]])
    u = np.zeros(3)
    path, touched = [x[0].copy()], np.zeros(4, dtype=int)
    left = False
    while (reason := mon.end_reason()) is None:
        if left:
            planner.reset()
        u = np.zeros(3) if mon.hold else planner.plan(x[0])
        x_prev = x
        x, info = model.step(x, u[None], p)
        path.append(x[0].copy())
        if info["contact"][0]:
            touched[info["side"][0]] += 1
        box_speed = np.linalg.norm(x[0, 3:5] - x_prev[0, 3:5]) / p.dt
        left = mon.update(x[0], box_speed, float(np.hypot(u[0], u[1])), float(u[2]), p.dt)
    pos, ex, ey, eyaw = box_errors_planar(x[0], goal)
    side, offset, heading = robot_vs_box(x[0], p)
    e_lat = float(goal_frame(x, p, cfg.mppi.weights)["e_lat"][0])
    return {"scenario": scenario, "seed": seed, "reason": reason, "time": mon.t, "pos": pos, "x": ex, "y": ey,
            "yaw": eyaw, "e_lat": e_lat, "touched": touched, "path": np.array(path), "head_x": head_x, "goal": goal,
            "platform": platform, "hold_time": mon.hold_time, "robot_speed": float(np.hypot(u[0], u[1])),
            "yaw_rate": float(u[2]), "side": side, "offset": offset, "heading": heading}  # fmt: skip


def box_outline(bx, by, byaw):
    h = C.BOX_SIZE[0] / 2
    corners = np.array([[h, h], [-h, h], [-h, -h], [h, -h], [h, h]])
    c, s = np.cos(byaw), np.sin(byaw)
    return bx + c * corners[:, 0] - s * corners[:, 1], by + s * corners[:, 0] + c * corners[:, 1]


def plot(r: dict):
    X = r["path"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if r["platform"]:
        ax.axvline(C.PLATFORM_FRONT_X, color=MUTED, lw=2)
        ax.text(C.PLATFORM_FRONT_X + 0.02, 0.85, "platform", color=MUTED, fontsize=8)
    ax.plot(*box_outline(*r["goal"]), color=MUTED, lw=1, ls="--", label="goal")
    ax.plot(*box_outline(*X[0, 3:6]), color=BOX_COLOR, lw=1, alpha=0.4, label="box start")
    ax.plot(*box_outline(*X[-1, 3:6]), color=BOX_COLOR, lw=2, label="box end")
    ax.plot(X[:, 3], X[:, 4], color=BOX_COLOR, lw=1, ls=":")
    ax.plot(X[:, 0], X[:, 1], color=ROBOT_COLOR, lw=2, label="robot base path")
    ax.plot(X[:, 0] + r["head_x"] * np.cos(X[:, 2]), X[:, 1] + r["head_x"] * np.sin(X[:, 2]),
            color=HEAD_COLOR, lw=1, label="head point path")  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlim(min(-0.3, X[:, [0, 3]].min() - 0.5), max(2.3, X[:, [0, 3]].max() + 0.5))
    ax.set_ylim(min(-1.0, X[:, [1, 4]].min() - 0.5), max(1.0, X[:, [1, 4]].max() + 0.5))
    ax.set_xlabel("x [m]"), ax.set_ylabel("y [m]")
    ax.set_title(f"Scenario {r['scenario']} (seed {r['seed']}): {r['reason']} in {r['time']:.1f} s", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.grid(alpha=0.25, lw=0.6)
    out = OUT_DIR / f"{r['scenario']}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def _job(a):
    return run(*a)


def main():
    parser = argparse.ArgumentParser(description="Closed-loop MPPI push scenarios on the planar model (no Isaac).")
    parser.add_argument("--scenario", default="open",
                        help="A scenario name, comma-separated names, 'open' (L1-L8), 'platform' (A-E) or 'all'.")  # fmt: skip
    parser.add_argument("--platform", choices=("on", "off"), default="on", help="Platform wall in world and planner.")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per scenario (seeds seed, seed+1, ...).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=None, help="MPPI horizon in steps of 0.1 s.")
    parser.add_argument("--samples", type=int, default=None, help="MPPI rollouts per replan (K).")
    parser.add_argument("--timeout", type=float, default=None, help="[s] (default: PushConfig.timeout).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel processes.")
    args = parser.parse_args()
    groups = {"open": list(OPEN), "platform": list(PLATFORM), "all": list(SCENARIOS)}
    names = groups.get(args.scenario) or args.scenario.split(",")
    check_open_clearance([n for n in names if n in OPEN])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    platform = args.platform == "on"
    jobs = [(n, args.seed + e, platform, args.horizon, args.samples, args.timeout)
            for n in names for e in range(args.episodes)]  # fmt: skip
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(_job, jobs))

    rows = []
    for r in results:
        sides = " ".join(f"{n}:{k}" for n, k in zip(SIDE_NAMES, r["touched"]) if k) or "none"
        rows.append([r["scenario"], r["seed"], r["reason"], round(r["time"], 1), round(100 * r["pos"], 1),
                     round(100 * r["x"], 1), round(100 * r["y"], 1), round(float(np.degrees(r["yaw"])), 1),
                     round(100 * r["e_lat"], 1), round(r["hold_time"], 1), round(r["robot_speed"], 3), round(r["yaw_rate"], 3), r["side"],
                     round(100 * r["offset"], 1), round(float(np.degrees(r["heading"])), 1), sides])  # fmt: skip
        if r["seed"] == args.seed:
            plot(r)
    with open(OUT_DIR / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "seed", "end_reason", "time_s", "err_pos_cm", "err_x_cm", "err_y_cm", "err_yaw_deg",
                    "e_lat_cm", "hold_time_s", "robot_speed_mps", "yaw_rate_radps", "robot_side", "robot_offset_cm",
                    "robot_heading_err_deg", "sides_pushed_steps"])  # fmt: skip
        w.writerows(rows)

    print(f"platform {args.platform}, {args.episodes} episode(s) per scenario, seeds {args.seed}..{args.seed + args.episodes - 1}")
    cfg = PushConfig()
    print(f"tolerance (hold mode and success): position {100 * cfg.tol_pos:.0f} cm, yaw {np.degrees(cfg.tol_yaw):.0f} deg")
    print(f"{'scenario':9} {'success':7} {'time s':>6} {'pos cm':>6} {'yaw deg':>7} {'e_lat cm':>8} {'hold s':>6} {'v m/s':>6} {'wz':>6}"
          "  end reasons / sides pushed (steps, mean)")
    for n in names:
        rs = [r for r in results if r["scenario"] == n]
        ok = sum(r["reason"] == "success" for r in rs)
        reasons = {}
        for r in rs:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        touched = np.mean([r["touched"] for r in rs], axis=0)
        sides = " ".join(f"{s}:{k:.0f}" for s, k in zip(SIDE_NAMES, touched) if k) or "none"
        print(f"{n:9} {ok}/{len(rs):<5} {np.mean([r['time'] for r in rs]):6.1f} "
              f"{100 * np.mean([r['pos'] for r in rs]):6.1f} {np.degrees(np.mean([abs(r['yaw']) for r in rs])):7.1f} "
              f"{100 * np.mean([r['e_lat'] for r in rs]):8.1f} "
              f"{np.mean([r['hold_time'] for r in rs]):6.1f} {np.mean([r['robot_speed'] for r in rs]):6.3f} "
              f"{np.mean([abs(r['yaw_rate']) for r in rs]):6.3f}  "
              + ", ".join(f"{k} {v}" for k, v in reasons.items()) + f" | {sides}")  # fmt: skip
    print(f"Plots and summary.csv: {OUT_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
