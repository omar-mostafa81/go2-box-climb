"""Study: compare the 4 push configurations (path_mode x heading_mode) on a set of scenarios.

Configurations (everything else at the PushConfig defaults: walking-distance field approach,
no corner term, field_margin -0.07):
    direct_always   path direct, heading always   (the default)
    direct_near     path direct, heading near
    dubins_always   path dubins, heading always
    dubins_near     path dubins, heading near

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

GPUs: configurations are spread over --gpus in order (with 2 GPUs: the first two configurations
on the first GPU, the last two on the second). Each GPU runs at most --per_gpu processes at a
time. Each process sees only its GPU (CUDA_VISIBLE_DEVICES), so Isaac Sim's physics and renderer
use it as device 0. CPU threads per process: nproc // (number of GPUs x per_gpu).

Run from the repository root with the Isaac Lab python (see scripts/push_mppi/STUDY_COMMANDS.md):
    python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/S
    python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/S --tables_only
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
CONFIGS = {  # name -> (path_mode, heading_mode)
    "direct_always": ("direct", "always"),
    "direct_near": ("direct", "near"),
    "dubins_always": ("dubins", "always"),
    "dubins_near": ("dubins", "near"),
}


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
    path_mode, heading_mode = CONFIGS[cfg]
    out = args.out / cfg / scen
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.csv").unlink(missing_ok=True)  # written last by run_push.py: marks a finished run
    cmd = [sys.executable, str(RUN_PUSH), "--mode", "headless", "--scenario", scen, "--episodes", str(args.episodes),
           "--seed", str(args.seed), "--path_mode", path_mode, "--heading_mode", heading_mode, "--out_dir", str(out)]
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
    # configurations spread over the GPUs in order: config i -> gpus[i * len(gpus) // len(CONFIGS)]
    queues = {g: Queue() for g in gpus}
    for scen in names:  # interleave the configurations of each GPU, so all advance together
        for i, cfg in enumerate(CONFIGS):
            queues[gpus[i * len(gpus) // len(CONFIGS)]].put((cfg, scen))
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
                cfg, scen = queues[g].get_nowait()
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
                             "sim_time_s": float(e["time_s"])})  # fmt: skip
    with open(args.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "scenario", "seed", "success", "end_reason", "sim_time_s"])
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
    (args.out / "summary.md").write_text(summary)
    print(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", required=True, help="e.g. S1-S8, L1-L8, or S1 S3 L2-L4")
    ap.add_argument("--out", type=Path, required=True, help="Output folder, e.g. logs/push_study/S")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="Seed of episode 0 (episode k: seed + k), same for all")
    ap.add_argument("--gpus", default="1,2", help="GPUs to use, e.g. 1,2")
    ap.add_argument("--per_gpu", type=int, default=2, help="Processes at a time per GPU")
    ap.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS), help="Subset of configurations")
    ap.add_argument("--tables_only", action="store_true", help="Only rebuild the tables from existing CSVs")
    args = ap.parse_args()
    args.out = args.out if args.out.is_absolute() else REPO / args.out
    for c in [c for c in CONFIGS if c not in args.configs]:
        del CONFIGS[c]
    names = expand(args.scenarios)
    if not args.tables_only:
        run_all(args, names)
    tables(args, names)


if __name__ == "__main__":
    main()
