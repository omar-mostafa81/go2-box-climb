"""Study: compare push configurations on a set of scenarios.

Configurations (run_push.py --preset, see push_skill.PRESETS for every value):
  push study (the default --configs):
    mppi_planner    preset mppi_planner (= the PushConfig defaults): walking-distance field + Dubins box
                    path, gated push + near-goal relax, route heading 15, approach 15, walk_terminal_mult 50,
                    walk_clearance 0.10, relax_weights
    mppi_only       preset mppi_only (the baseline, no planner): straight distance head -> push
                    point (route direction head -> p_pre), direct box path, gated push + near-goal
                    relax, route heading 5, approach 5, walk_terminal_mult 0, walk_clearance 0.08

Each (configuration, scenario) is one ``run_push.py --mode headless`` process with
--episodes N and --seed S (episode k uses seed S + k), so every configuration sees the same
seeds, and a rerun repeats the same episodes. Output (ignored by git):
    <out>/<config>/<scenario>/      run_push.py output (episodes.csv, steps.csv, push.png) + run.log
    <out>/progress.txt              one line per finished run (watch it while the study runs)
    <out>/results.csv               all episodes: config, scenario, seed, success, end reason, sim time
    <out>/success.csv / .md         table a: successes per configuration and scenario
    <out>/time.csv / .md            table b: mean simulated time (all episodes, failures counted at
                                    the scenario timeout) and mean over successful episodes
    <out>/summary.md                both tables + best configuration + scenarios that differ most

Push-study tables (see run_push.py for the metrics), each as <out>/<name>.csv and in summary.md:
    main.csv       per scenario, per group (GROUPS) and in total, per configuration: successes,
                   mean sim time (successes; all episodes with failures at the timeout), failure reasons
    walk_around.csv  S3, S4: pokes, body touches, path ratio, time to ready, route heading error (means)
    accuracy.csv   per scenario and in total: arrival e_lat and |yaw| (box first within 0.30 m of the
                   goal), final position and |yaw| error, correction time (means)
    S3_trajectories.png  top view of the robot base and box center paths in S3 (all episodes), one
                   panel per configuration, from the logged poses (steps.csv)
The hesitation diagnoses (hesitation.csv of every run) are merged
into <out>/diagnosis.csv / .md: per configuration and scripted alternative, how often it was
cheaper than the MPPI plan, and which cost terms made it more expensive.

GPUs: one shared job queue, in --configs order (all runs of the first configuration first, the
last configuration last); every GPU in --gpus runs --per_gpu worker processes that take the next
job. Each process sees only its GPU (CUDA_VISIBLE_DEVICES), so Isaac Sim's physics and renderer
use it as device 0. CPU threads per process: nproc // (number of GPUs x per_gpu).

Run from the repository root with the Isaac Lab python (see scripts/push_mppi/STUDY_COMMANDS.md):
    python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/push2
    python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/push2 --tables_only
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scenarios import SCENARIOS  # noqa: E402  scripts/push_mppi/scenarios.py

REPO = Path(__file__).resolve().parents[2]
RUN_PUSH = REPO / "scripts" / "push_mppi" / "run_push.py"
ALL_CONFIGS = {  # name -> run_push.py options (presets: push_skill.PRESETS)
    "mppi_planner": ["--preset", "mppi_planner"],
    "mppi_only": ["--preset", "mppi_only"],
}
PUSH_STUDY = ["mppi_planner", "mppi_only"]  # the default --configs, in run order
GROUPS = {"walk-around": ["S3", "S4"], "turns": ["S1", "S8"], "long/close": ["S2", "S7"], "sideways": ["S5", "S6"]}
TRAJ_SCENARIO = "S3"  # top-view trajectory plot
CONFIGS: dict[str, list[str]] = {}  # the configurations of this run (set in main)
ROUTE_COLS = ["time_to_ready_s", "path_ratio", "route_heading_err_deg", "pokes", "box_moved_not_ready_m",
              "body_touches", "correction_time_s", "hesitation_windows", "ess_median", "arrival_lat_cm", "arrival_yaw_deg"]


def expand(spec: list[str]) -> list[str]:
    """Scenario names from e.g. ["S1-S8"], ["L1-L8"], ["S1", "S3", "L2-L4"]."""
    names = []
    for item in spec:
        for part in item.split(","):
            m = re.fullmatch(r"([A-Za-z]+)(\d+)-\1?(\d+)", part)
            names += [f"{m[1]}{i}" for i in range(int(m[2]), int(m[3]) + 1)] if m else [part]
    bad = [n for n in names if n not in SCENARIOS]
    if bad:
        raise SystemExit(f"Unknown scenarios: {bad}")
    return names


def run_one(cfg: str, scen: str, gpu: int, threads: int, args, log_lock) -> None:
    out = args.out / cfg / scen
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.csv").unlink(missing_ok=True)  # written last by run_push.py: marks a finished run
    cmd = [sys.executable, str(RUN_PUSH), "--mode", "headless", "--scenario", scen, "--episodes", str(args.episodes),
           "--seed", str(args.seed), *CONFIGS[cfg], "--out_dir", str(out)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}  # fmt: skip
    t0 = time.time()
    with open(out / "run.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    eps = read_episodes(out)
    ok = sum(e["result"] == "success" for e in eps)
    line = (f"{time.strftime('%H:%M:%S')} GPU {gpu} {cfg:14} {scen:4} "
            + (f"{ok}/{len(eps)} success" if eps else f"FAILED (exit {rc}, see {out / 'run.log'})")
            + f"  ({time.time() - t0:.0f} s wall)")  # fmt: skip
    with log_lock:
        print(line, flush=True)
        with open(args.out / "progress.txt", "a") as f:
            f.write(line + "\n")


def read_episodes(out: Path) -> list[dict]:
    f = out / "episodes.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []


def run_all(args, names: list[str]) -> None:
    gpus = [int(g) for g in args.gpus.split(",")]
    n_proc = len(gpus) * args.per_gpu
    threads = max(1, (os.cpu_count() or 1) // n_proc)
    jobs = Queue()  # shared by all GPUs, in configuration order
    for cfg in CONFIGS:
        for scen in names:
            jobs.put((cfg, scen))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "progress.txt").write_text(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} start: {len(CONFIGS) * len(names)} runs ({', '.join(CONFIGS)} x "
        f"{', '.join(names)}), {args.episodes} episodes, seeds {args.seed}..{args.seed + args.episodes - 1}, "
        f"GPUs {gpus} x {args.per_gpu}, {threads} CPU threads per process\n")
    print((args.out / "progress.txt").read_text(), end="", flush=True)
    lock = threading.Lock()

    def worker(g):
        while True:
            try:
                cfg, scen = jobs.get_nowait()
            except Empty:
                return
            run_one(cfg, scen, g, threads, args, lock)

    workers = [threading.Thread(target=worker, args=(g,)) for g in gpus for _ in range(args.per_gpu)]
    for w in workers:
        w.start()
        time.sleep(2)  # stagger Isaac Sim start-ups a little
    for w in workers:
        w.join()
    with open(args.out / "progress.txt", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} all runs finished\n")


# ---------------------------------------------------------------- tables
def merge(args, names: list[str]) -> list[dict]:
    rows = []
    for cfg in CONFIGS:
        for scen in names:
            for e in read_episodes(args.out / cfg / scen):
                rows.append({"config": cfg, "scenario": scen, "seed": int(e["seed"]),
                             "success": int(e["result"] == "success"), "end_reason": e["end_reason"],
                             "sim_time_s": float(e["time_s"]), "err_pos_cm": e["err_pos_cm"],
                             "err_yaw_deg": e["err_yaw_deg"], **{k: e.get(k, "") for k in ROUTE_COLS}})  # fmt: skip
    with open(args.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "scenario", "seed", "success", "end_reason", "sim_time_s",
                                          "err_pos_cm", "err_yaw_deg", *ROUTE_COLS])  # fmt: skip
        w.writeheader()
        w.writerows(rows)
    return rows


def write_table(path: Path, header: list[str], body: list[list[str]]) -> str:
    """Write a CSV and return the same table as markdown."""
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *body])
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(md)


def tables(args, names: list[str]) -> None:
    rows = merge(args, names)
    if not rows:
        raise SystemExit(f"No results under {args.out}")
    cell = {(c, s): [r for r in rows if r["config"] == c and r["scenario"] == s] for c in CONFIGS for s in names}
    timeout = {s: SCENARIOS[s].timeout for s in names}

    def t_all(rs):  # failures counted at the scenario timeout
        return float(np.mean([r["sim_time_s"] if r["success"] else timeout[r["scenario"]] for r in rs])) if rs else np.nan

    def t_ok(rs):
        ok = [r["sim_time_s"] for r in rs if r["success"]]
        return float(np.mean(ok)) if ok else np.nan

    fmt = lambda v: "–" if np.isnan(v) else f"{v:.1f}"  # noqa: E731
    head = ["config", *names, "total"]
    succ = {c: sum(r["success"] for s in names for r in cell[c, s]) for c in CONFIGS}
    n_ep = {c: sum(len(cell[c, s]) for s in names) for c in CONFIGS}
    md_a = write_table(args.out / "success.csv", head,
                       [[c, *(f"{sum(r['success'] for r in cell[c, s])}/{len(cell[c, s])}" for s in names),
                         f"{succ[c]}/{n_ep[c]}"] for c in CONFIGS])  # fmt: skip
    all_rows = {c: [r for s in names for r in cell[c, s]] for c in CONFIGS}
    md_b1 = write_table(args.out / "time.csv", head,
                        [[c, *(fmt(t_all(cell[c, s])) for s in names), fmt(t_all(all_rows[c]))] for c in CONFIGS])
    md_b2 = write_table(args.out / "time_success.csv", head,
                        [[c, *(fmt(t_ok(cell[c, s])) for s in names), fmt(t_ok(all_rows[c]))] for c in CONFIGS])

    best = min(CONFIGS, key=lambda c: (-succ[c], t_all(all_rows[c])))
    spread = []
    for s in names:
        ss = [sum(r["success"] for r in cell[c, s]) for c in CONFIGS]
        ts = [t_all(cell[c, s]) for c in CONFIGS]
        spread.append((max(ss) - min(ss), max(ts) - min(ts), s, ss, ts))
    spread.sort(key=lambda v: (-v[0], -v[1]))
    lines = [f"- **{s}**: successes {dict(zip(CONFIGS, ss))}, mean time "
             + ", ".join(f"{c} {t:.1f} s" for c, t in zip(CONFIGS, ts)) for ds, dt, s, ss, ts in spread[:3]]
    eps = max(len(v) for v in cell.values())
    summary = f"""# Push study: {', '.join(names)}

{len(CONFIGS)} configurations x {len(names)} scenarios, {eps} episodes each (Isaac Sim, headless).
Times are simulated time [s]. Raw episodes: `results.csv`.

## a) Successes

{md_a}

## b) Mean simulated time per episode [s] (failures counted at the scenario timeout)

{md_b1}

Mean simulated time over successful episodes only [s]:

{md_b2}

## Summary

- Best configuration: **{best}** ({succ[best]}/{n_ep[best]} successes, mean time {t_all(all_rows[best]):.1f} s).
- Totals: {', '.join(f'{c} {succ[c]}/{n_ep[c]}' for c in CONFIGS)}.
- Scenarios that differ most between configurations:
{chr(10).join(lines)}
"""
    summary += push_tables(args, names, cell, fmt, t_all, t_ok) + diagnosis_table(args, names)
    (args.out / "summary.md").write_text(summary)
    print(summary)


def push_tables(args, names, cell, fmt, t_all, t_ok) -> str:
    """The push-study tables (main, walk-around, accuracy) as CSV + markdown, and the S3 plot."""

    def mean(rs, k):
        v = [abs(float(r[k])) for r in rs if r.get(k, "") != ""]
        return float(np.mean(v)) if v else np.nan

    def fails(rs):
        reasons = [r["end_reason"] for r in rs if not r["success"]]
        return ", ".join(f"{k} {reasons.count(k)}" for k in sorted(set(reasons))) or "–"

    def f2(v):
        return "–" if np.isnan(v) else f"{v:.2f}"

    groups = [(s, [s]) for s in names] + [(f"{g} ({' '.join(ss)})", ss) for g, ss in GROUPS.items()
                                          if all(s in names for s in ss)] + [("TOTAL", names)]  # fmt: skip
    rows = {lbl: {c: [r for s in ss for r in cell[c, s]] for c in CONFIGS} for lbl, ss in groups}

    head = ["scenario"] + [f"{c} {k}" for c in CONFIGS for k in ("success", "time_success_s", "time_all_s", "failures")]
    body = [[lbl, *(v for c in CONFIGS for v in (f"{sum(r['success'] for r in rows[lbl][c])}/{len(rows[lbl][c])}",
                                                 fmt(t_ok(rows[lbl][c])), fmt(t_all(rows[lbl][c])), fails(rows[lbl][c])))]
            for lbl, _ in groups]  # fmt: skip
    md_main = write_table(args.out / "main.csv", head, body)

    walk = [s for s in GROUPS["walk-around"] if s in names]
    wk = [("pokes", fmt), ("body_touches", fmt), ("path_ratio", f2), ("time_to_ready_s", fmt), ("route_heading_err_deg", fmt)]
    head = ["scenario", "config", *(k for k, _ in wk)]
    body = [[lbl, c, *(f(mean(rows[lbl][c], k)) for k, f in wk)] for lbl in walk for c in CONFIGS]
    md_walk = write_table(args.out / "walk_around.csv", head, body) if walk else "- (no walk-around scenarios)"

    ak = ["arrival_lat_cm", "arrival_yaw_deg", "err_pos_cm", "err_yaw_deg", "correction_time_s"]
    head = ["scenario", "config", "arrival_lat_cm", "arrival_abs_yaw_deg", "final_err_pos_cm", "final_abs_err_yaw_deg",
            "correction_time_s"]  # fmt: skip
    acc_rows = [s for s in names] + ["TOTAL"]
    body = [[lbl, c, *(fmt(mean(rows[lbl][c], k)) for k in ak)] for lbl in acc_rows for c in CONFIGS]
    md_acc = write_table(args.out / "accuracy.csv", head, body)
    for name, md in (("main", md_main), ("walk_around", md_walk), ("accuracy", md_acc)):
        (args.out / f"{name}.md").write_text(md + "\n")

    plot = ""
    if TRAJ_SCENARIO in names:
        png = trajectory_plot(args, TRAJ_SCENARIO)
        plot = f"\n## {TRAJ_SCENARIO} trajectories\n\n![{TRAJ_SCENARIO}]({png.name})\n" if png else ""
    return f"""
## Push study: successes, mean sim time [s], failure reasons

Groups: {'; '.join(f"{g} {' '.join(ss)}" for g, ss in GROUPS.items())}. time_success: mean over the
successful episodes; time_all: all episodes, failures counted at the scenario timeout.

{md_main}

## Walk-around (means per episode; pokes = not-ready windows in which the box moved > 2 cm)

{md_walk}

## Final accuracy (means per episode; arrival = the box first within 0.30 m of the goal)

{md_acc}
{plot}"""


def trajectory_plot(args, scen: str) -> Path | None:
    """Top view of one scenario: robot base (blue) and box center (orange) paths of every episode,
    start and goal box outlines (gray), one panel per configuration. Returns the PNG path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scenarios import box_corners  # noqa: E402

    data = {}
    for c in CONFIGS:
        f = args.out / c / scen / "steps.csv"
        if f.exists():
            data[c] = list(csv.DictReader(open(f)))
    if not data:
        return None
    ROBOT, BOX, GRAY, TEXT = "#257de0", "#f47230", "#666666", "#191919"  # dataviz default palette slots 1, 2
    fig, axes = plt.subplots(1, len(data), figsize=(5.5 * len(data), 4.6), squeeze=False, sharex=True, sharey=True, layout="constrained")
    eps = {c: read_episodes(args.out / c / scen) for c in data}
    for ax, (c, rows) in zip(axes[0], data.items()):
        by_ep: dict[str, list[dict]] = {}
        for r in rows:
            by_ep.setdefault(r["episode"], []).append(r)
        for i, (ep, rs) in enumerate(by_ep.items()):
            rx, ry = [float(r["rx"]) for r in rs], [float(r["ry"]) for r in rs]
            bx, by = [float(r["bx"]) for r in rs], [float(r["by"]) for r in rs]
            ax.plot(rx, ry, color=ROBOT, lw=1.5, alpha=0.8, label="robot base" if i == 0 else None)
            ax.plot(bx, by, color=BOX, lw=2.0, alpha=0.8, label="box center" if i == 0 else None)
            ax.plot(rx[0], ry[0], "o", color=ROBOT, ms=8, mec="white", mew=2)
            ax.plot(bx[-1], by[-1], "s", color=BOX, ms=8, mec="white", mew=2)
            if i == 0:
                first = np.array([float(rs[0][k]) for k in ("bx", "by", "byaw")])
                start = np.vstack([box_corners(*first), box_corners(*first)[:1]])
                ax.plot(start[:, 0], start[:, 1], color=GRAY, lw=1.0, ls="--", label="box start")
        g = np.vstack([box_corners(*goal_of(scen)), box_corners(*goal_of(scen))[:1]])
        ax.plot(g[:, 0], g[:, 1], color=GRAY, lw=2.0, label="goal")
        ok = sum(e["result"] == "success" for e in eps[c])
        ax.set_title(f"{c}: {ok}/{len(eps[c])} success", color=TEXT)
        ax.set_aspect("equal")
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_xlabel("x [m] (env frame)", color=TEXT)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("y [m]", color=TEXT)
    axes[0][0].legend(loc="best", frameon=False, fontsize=9)
    fig.suptitle(f"{scen}: robot and box paths, all episodes (dot: robot start, square: box end)", color=TEXT)
    png = args.out / f"{scen}_trajectories.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def goal_of(scen: str) -> np.ndarray:
    """Goal box pose (x, y, yaw [rad]) of a scenario in the env frame (as logged in steps.csv)."""
    from go2_box_climb.skills.push_mppi.model import DEFAULT_GOAL
    from scenarios import OPEN_ORIGIN

    sc = SCENARIOS[scen]
    goal = np.array(DEFAULT_GOAL) if sc.goal is None else np.array([sc.goal[0], sc.goal[1], np.deg2rad(sc.goal[2])])
    return goal + (np.array([*OPEN_ORIGIN, 0.0]) if sc.area == "open" else 0.0)


def rows_of(cell) -> list[dict]:
    return [r for rs in cell.values() for r in rs]


def diagnosis_table(args, names) -> str:
    """Merge the hesitation diagnoses: per configuration x alternative, windows, how often cheaper than
    the plan, and how often each term made it more expensive (top 3)."""
    from collections import Counter

    rows = []
    for c in CONFIGS:
        for s in names:
            f = args.out / c / s / "hesitation.csv"
            rows += [{**r, "config": c, "scenario": s} for r in csv.DictReader(open(f))] if f.exists() else []
    if not rows:
        return "\n## Hesitation diagnosis\n\n- no hesitation windows logged\n"
    head = ["config", "windows", "ess_mean", "alternative", "cheaper_than_plan", "mean_diff_vs_plan", "terms_that_make_it_worse"]
    body = []
    for c in CONFIGS:
        rc = [r for r in rows if r["config"] == c]
        wins = {(r["scenario"], r["episode"], r["window"]) for r in rc}
        plan = [r for r in rc if r["candidate"] == "plan"]
        ess = f"{np.mean([float(r['ess_mean']) for r in plan]):.0f}/{plan[0]['num_samples']}" if plan else "–"
        for cand in ("push", "back_push", "side_left", "side_right"):
            rr = [r for r in rc if r["candidate"] == cand]
            if not rr:
                continue
            cnt = Counter(t.split(" +")[0] for r in rr for t in r["worse_terms"].split("; ") if t and t != "-")
            body.append([c, str(len(wins)), ess, cand, f"{sum(int(r['cheaper_than_plan']) for r in rr)}/{len(rr)}",
                         f"{np.mean([float(r['diff_vs_plan']) for r in rr]):+.0f}",
                         ", ".join(f"{t} ({k})" for t, k in cnt.most_common(3)) or "–"])  # fmt: skip
    md = write_table(args.out / "diagnosis.csv", head, body)
    (args.out / "diagnosis.md").write_text(md + "\n")
    return ("\n## Hesitation diagnosis (once per window; terms: how many windows each term made the "
            "alternative more expensive than the plan)\n\n" + md + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", required=True, help="e.g. S1-S8, L1-L8, or S1 S3 L2-L4")
    ap.add_argument("--out", type=Path, required=True, help="Output folder, e.g. logs/push_study/S")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="Seed of episode 0 (episode k: seed + k), same for all")
    ap.add_argument("--gpus", default="1,2", help="GPUs to use, e.g. 1,2")
    ap.add_argument("--per_gpu", type=int, default=2, help="Processes at a time per GPU")
    ap.add_argument("--configs", nargs="+", choices=ALL_CONFIGS, default=PUSH_STUDY,
                    help="Configurations, run in this order (default: mppi_planner mppi_only)")
    ap.add_argument("--tables_only", action="store_true", help="Only rebuild the tables from existing CSVs")
    args = ap.parse_args()
    args.out = args.out if args.out.is_absolute() else REPO / args.out
    CONFIGS.update({c: ALL_CONFIGS[c] for c in args.configs})
    names = expand(args.scenarios)
    if not args.tables_only:
        run_all(args, names)
    tables(args, names)


if __name__ == "__main__":
    main()
