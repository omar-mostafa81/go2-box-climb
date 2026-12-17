"""Fit the value-based sequencer's success models (no Isaac) and check them.

Inputs: the wide-start jump logs from collect_jump_data.py (one per jump skill) and the full-task logs
(mean skill durations, and the real climbs as an extra check). Output in outputs/sequencer/:
value_model.pkl, fit.json (held-out scores) and fit.png (calibration and what the models learned).

    python scripts/sequencer/fit_value_model.py            # the default logs below
    python scripts/sequencer/fit_value_model.py --jump_logs a_trials.csv b_trials.csv --task_logs <run>/trials.csv
"""

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

from go2_box_climb.sequencer.value_model import FEATURES, ValueModel, fit, row_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / "logs/rsl_rl"
JUMP_LOGS = [
    L / "go2_jump_track_ground_to_box/2026-12-09_03-19-45_dr2_j1_landing/eval/model_1499_ground_to_box_2026-12-11_17-54-43_trials.csv",
    L / "go2_jump_track_box_to_platform/2026-12-09_03-21-16_dr2_j2_ft/eval/model_1998_box_to_platform_2026-12-10_19-18-49_trials.csv",
    L / "go2_jump_scratch_double/2026-12-09_18-12-03_land_double/eval/model_5000_double_nominal_2026-12-10_19-19-19_trials.csv",
]
TASK_LOGS = sorted(glob.glob(str(ROOT / "outputs/full_task/2026-12-10_05-58-*_mppi_*_fixed/trials.csv")))


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jump_logs", nargs="+", default=[str(p) for p in JUMP_LOGS])
    ap.add_argument("--task_logs", nargs="+", default=TASK_LOGS)
    ap.add_argument("--out", default=str(ROOT / "outputs/sequencer"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    models, scores, held = {}, {}, {}
    for path in args.jump_logs:
        rows = read(path)
        skill = rows[0]["skill"]
        X = np.array([row_features(r) for r in rows])
        y = np.array([int(r["success"]) for r in rows])
        test = rng.random(len(y)) < 0.2
        m = fit(X[~test], y[~test])
        p = m.predict_proba(X[test])[:, 1]
        scores[skill] = {"attempts": len(y), "success_rate": round(y.mean(), 3), "test_auc": round(roc_auc_score(y[test], p), 3),
                         "test_brier": round(brier_score_loss(y[test], p), 4),
                         "test_brier_constant": round(brier_score_loss(y[test], np.full(test.sum(), y[~test].mean())), 4)}
        held[skill] = (y[test], p)
        models[skill] = fit(X, y)  # the saved model uses every attempt

    task = [r for path in args.task_logs for r in read(path)]
    durations, outcomes = defaultdict(list), defaultdict(list)
    for r in task:
        durations[r["skill"]].append(float(r["duration_s"]))
        outcomes[r["skill"]].append(int(r["success"]))
    durations = {k: round(float(np.mean(v)), 2) for k, v in durations.items()}
    rates = {k: round(float(np.mean(v)), 3) for k, v in outcomes.items()}  # per attempt
    real = {}  # the full-task climbs: the starts the walk really leaves
    for skill in models:
        rs = [r for r in task if r["skill"] == skill]
        if rs:
            p = models[skill].predict_proba(np.array([row_features(r) for r in rs]))[:, 1]
            ok = np.array([int(r["success"]) for r in rs], bool)
            real[skill] = {"attempts": len(rs), "successes": int(ok.sum()), "p_mean_successes": round(p[ok].mean(), 3),
                           "p_failures": [round(x, 3) for x in p[~ok]]}

    ValueModel(models, durations, rates).save(out / "value_model.pkl")
    summary = {"held_out_20pct": scores, "full_task_climbs": real, "mean_durations_s": durations, "success_rate_per_attempt": rates}
    (out / "fit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    plot(models, held, out / "fit.png")


def plot(models, held, path):
    """Left: calibration (predicted vs. measured success, held-out). Right: P(success) along each input
    with the others at the trained nominal start."""
    nominal = dict(box_gap=0.06, box_offset_y=0.0, box_yaw=0.0, robot_back=0.49, robot_side=0.0, robot_heading=0.0)  # the full task's start
    sweeps = dict(box_gap=(0.0, 0.18), box_offset_y=(-0.15, 0.15), box_yaw=(-0.26, 0.26),
                  robot_back=(0.32, 0.71), robot_side=(-0.3, 0.3), robot_heading=(-0.6, 0.6))
    on_box = {"jump_box_platform": dict(robot_back=-0.245, robot_side=(-0.019, 0.019))}  # jump 2 starts on the box
    color = {skill: f"C{i}" for i, skill in enumerate(models)}  # the same skill keeps its color when a panel skips one
    fig, axes = plt.subplots(1, 1 + len(FEATURES), figsize=(4 * (1 + len(FEATURES)), 3.6))
    ax = axes[0]
    for skill, (y, p) in held.items():
        bins = np.clip((p * 10).astype(int), 0, 9)
        idx = [b for b in range(10) if (bins == b).sum() >= 10]
        ax.plot([p[bins == b].mean() for b in idx], [y[bins == b].mean() for b in idx], "o-", label=skill, color=color[skill])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="predicted P(success)", ylabel="measured success", title="calibration (held-out 20 %)")
    ax.legend(fontsize=7)
    for ax, f in zip(axes[1:], FEATURES):
        xs = np.linspace(*sweeps[f], 50)
        for skill, m in models.items():
            start = {**nominal, "robot_back": on_box.get(skill, {}).get("robot_back", nominal["robot_back"])}
            if skill in on_box and f.startswith("robot_") and f != "robot_heading":
                continue  # not varied in that data
            X = np.tile([start[k] for k in FEATURES], (50, 1))
            X[:, FEATURES.index(f)] = xs
            ax.plot(xs, m.predict_proba(X)[:, 1], label=skill, color=color[skill])
        ax.set(xlabel=f, ylim=(0, 1.02), title=f"P(success) vs {f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
