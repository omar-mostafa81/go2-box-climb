"""Isaac Lab vs MuJoCo, component by component, from the full-task trial logs (no simulator needed).

For each run: how many episodes reached each component and how many of those it completed (a push counts as
completed if one of its tries succeeded or the sequencer accepted the box). Prints a markdown table and saves
docs/figures/sim2sim_components.png.

    python scripts/sim2sim/compare.py --isaac <isaac run dirs...> --mujoco <mujoco run dirs...>
(the run directories hold trials.csv and episodes.csv; the labels come from their names)
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

COMPONENTS = [
    ("Push", ("push",), "push"),
    ("Walk to jump start", ("reposition_jump",), "reposition_jump"),
    ("Climb (both jumps)", ("jump_ground_box", "jump_double"), ("jump_box_platform", "jump_double")),
    ("Walk to way-down start", ("reposition_down",), "reposition_down"),
    ("Way down (both jumps)", ("jump_down",), "jump_down"),
]


def components(run: Path) -> dict:
    """{component: (reached, completed)} and the full-task count, over the run's episodes."""
    eps = list(csv.DictReader(open(run / "episodes.csv")))
    trials = defaultdict(list)
    for r in csv.DictReader(open(run / "trials.csv")):
        trials[int(r["trial_id"].split("-")[0])].append(r)
    out = {}
    for name, starts, ends in COMPONENTS:
        ends = (ends,) if isinstance(ends, str) else ends
        reached = done = 0
        for e in eps:
            rows = trials[int(e["episode"])]
            if not any(r["skill"] in starts for r in rows):
                continue
            reached += 1
            skills = e["skills"].split(" > ")
            later = {"push": "reposition_jump", "reposition_jump": None}.get(starts[0])
            if any(r["skill"] in ends and r["success"] == "1" for r in rows) or (later and later in skills):
                done += 1  # (a push the value sequencer accepted is followed by the walk)
        out[name] = (reached, done)
    out["Full task"] = (len(eps), sum(e["success"] == "1" for e in eps))
    return out


def label(run: Path, sim: str) -> str:
    jump = "TO" if "_to_" in run.name else "RL"
    seq = "value" if "_value" in run.name else "fixed"
    return f"{sim} {jump} {seq}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", nargs="+", required=True)
    ap.add_argument("--mujoco", nargs="+", required=True)
    ap.add_argument("--figure", default=str(REPO_ROOT / "docs/figures/sim2sim_components.png"))
    args = ap.parse_args()
    runs = [(label(Path(p), "Isaac"), components(Path(p))) for p in args.isaac]
    runs += [(label(Path(p), "MuJoCo"), components(Path(p))) for p in args.mujoco]
    names = [c[0] for c in COMPONENTS] + ["Full task"]
    print("| Component | " + " | ".join(r[0] for r in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for n in names:
        print(f"| {n} | " + " | ".join(f"{r[1][n][1]}/{r[1][n][0]}" for r in runs) + " |")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.8 / len(runs)
    for k, (lab, comp) in enumerate(runs):
        rate = [comp[n][1] / comp[n][0] if comp[n][0] else np.nan for n in names]
        color = {"Isaac TO": "#1f5fa8", "Isaac RL": "#7fb2e5", "MuJoCo TO": "#b8322a", "MuJoCo RL": "#f0a07a"}[" ".join(lab.split()[:2])]
        ax.bar(np.arange(len(names)) + (k - (len(runs) - 1) / 2) * w, rate, w, label=lab, color=color,
               hatch=None if "fixed" in lab else "//", edgecolor="white")
        for x, r in zip(np.arange(len(names)) + (k - (len(runs) - 1) / 2) * w, rate):
            if not r > 0:  # 0 = reached but never completed; "-" = never reached
                ax.text(x, 0.01, "0" if r == 0 else "–", ha="center", va="bottom", fontsize=7, color=color)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylabel("completed / reached")
    ax.set_ylim(0, 1.05)
    ax.set_title("Full task, 32 episodes per run: Isaac Lab (blue) vs MuJoCo (red); dark = TO jumps, light = RL jumps; hatched = value sequencer", fontsize=9)
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=130)
    print(f"Saved: {args.figure}")


if __name__ == "__main__":
    main()
