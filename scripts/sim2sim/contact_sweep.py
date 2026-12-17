"""How much each jump policy depends on contact softness: success in MuJoCo vs the contact time constant.

Runs eval_skills.py (climb_to, climb_rl, down) with --rigid_contact at several contact time constants (2 ms is about
as rigid as PhysX; 20 ms is MuJoCo's default softness) and, for reference, once with MuJoCo's default contacts.
Saves outputs/sim2sim/contact_sweep_<date_time>.json and docs/figures/sim2sim_contact_sweep.png.

    python scripts/sim2sim/contact_sweep.py --episodes 128 --workers 16
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

TESTS = {"climb_to": ("TO climb (jump 1 + jump 2)", "#1f5fa8"), "climb_rl": ("RL climb", "#b8322a"),
         "down": ("RL way down", "#e8a33d")}


def run(extra: list[str], episodes: int, workers: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).parent / "eval_skills.py"), "--tests", *TESTS, "--episodes", str(episodes),
           "--workers", str(workers), *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    folder = [ln.split("Saved:")[1].strip() for ln in out.splitlines() if "Saved:" in ln][-1]
    s = json.loads((Path(folder) / "summary.json").read_text())
    return {t: s[t]["successes"] / s[t]["episodes"] for t in TESTS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeconsts_ms", type=float, nargs="+", default=[2, 3, 5, 10, 20])
    a = ap.parse_args()
    res = {"episodes": a.episodes, "default_contacts": run([], a.episodes, a.workers), "rigid_contacts": {}}
    for tc in a.timeconsts_ms:
        res["rigid_contacts"][tc] = run(["--rigid_contact", "--contact_timeconst", str(tc / 1000)], a.episodes, a.workers)
        print(tc, res["rigid_contacts"][tc], flush=True)
    path = REPO_ROOT / "outputs" / "sim2sim" / f"contact_sweep_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    path.write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    tcs = a.timeconsts_ms
    for t, (label, color) in TESTS.items():
        ax.plot(tcs, [100 * res["rigid_contacts"][tc][t] for tc in tcs], "o-", color=color, label=label)
        ax.plot([tcs[-1] * 1.35], [100 * res["default_contacts"][t]], "s", color=color, ms=8, mfc="none")
    ax.set_xscale("log")
    ax.set_xticks([*tcs, tcs[-1] * 1.35], [*(f"{tc:g}" for tc in tcs), "MuJoCo\ndefault"])
    ax.set_xlabel("contact time constant [ms]  (2 ms: rigid like PhysX; larger: softer floor)")
    ax.set_ylabel(f"success in MuJoCo [%] ({a.episodes} starts)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Isaac Lab: 100 % for all three. Same policies in MuJoCo:", fontsize=10)
    fig.tight_layout()
    fig_path = REPO_ROOT / "docs" / "figures" / "sim2sim_contact_sweep.png"
    fig.savefig(fig_path, dpi=130)
    print(f"Saved: {path}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()
