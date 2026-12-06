"""Find the box position for jump 2 (box -> platform): plan and check the jump for many box gaps.

Isaac Sim is NOT needed (CasADi + MuJoCo). About 1-2 minutes per gap and CPU core.

Examples (from the repository root):
    python scripts/jump_to/box_gap_study.py                     # the default gaps, all CPU cores
    python scripts/jump_to/box_gap_study.py --gaps 0.08,0.10,0.12
    python scripts/jump_to/box_gap_study.py --figures           # also copy the figure to docs/figures/
    python scripts/jump_to/box_gap_study.py --replot            # only redraw the figure from the saved results

Output (ignored by git): outputs/jump_to/box_gap_study/
    results.txt (every clearance and contact), results.pkl, box_gap_study.png, jump2_gap_<cm>.pkl (each plan)
"""

import argparse
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "references" / "jump_ground_to_box_edge_clearance.npz"  # jump 2 starts where this one ends
GAPS = (0.0, 0.025, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.125, 0.15)


def _one(gap: float) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from go2_box_climb.skills.jump.to.box_gap import study_gap
    from go2_box_climb.skills.jump.to.robot_params import jump_robot_params

    return study_gap(gap, jump_robot_params(), REFERENCE)


def _figure(results, path: Path) -> Path:
    import matplotlib

    from go2_box_climb.skills.jump.to.optimizer import JUMP2_BOX_GAP

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from go2_box_climb.skills.jump.to.box_gap import CASES

    ok = [r for r in results if r["status"] == "solved"]
    g = np.array([100 * r["gap"] for r in ok])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, gridspec_kw={"width_ratios": [1, 1.1]})
    for ax in (a1, a2):
        ax.axvspan(100 * JUMP2_BOX_GAP - 0.4, 100 * JUMP2_BOX_GAP + 0.4, color="#2e9e4f", alpha=0.12, lw=0)  # chosen gap
    for (group, face), color in ((("head/trunk", "platform"), "#c0392b"), (("front legs", "box back"), "#2a7ae2"),
                                 (("rear legs", "platform"), "#e8702a"), (("front legs", "platform"), "#7d5ba6")):  # fmt: skip
        a1.plot(g, [100 * r["plan"][(group, face)] for r in ok], "o-", color=color, label=f"{group} to {face} edge")
    a1.plot(g, [100 * r["sim"]["nominal"].head_to_platform for r in ok], "s--", color="#c0392b", alpha=0.6,
            label="head to platform, MuJoCo nominal")  # fmt: skip
    a1.plot(g, [100 * min(s.head_to_platform for s in r["sim"].values()) for r in ok], "v:", color="#c0392b",
            alpha=0.6, label="head to platform, MuJoCo worst of the 5 cases")  # fmt: skip
    a1.axhline(3, color="0.4", lw=1, ls="--")
    a1.text(g[0], 3.3, "3 cm", color="0.4", fontsize=8)
    a1.set(xlabel="gap between box and platform [cm]", ylabel="smallest clearance [cm]",
           title="Smallest clearance to an edge or face (solid: plan)")
    a1.legend(fontsize=7)
    a1.grid(alpha=0.3)
    cases = list(CASES)
    for j, case in enumerate(cases):
        for i, r in enumerate(ok):
            s = r["sim"][case]
            color = ("#2e9e4f" if s.clean else "#f0b400") if s.no_bounce else ("#e8702a" if s.success else "#d62728")
            a2.scatter(g[i], j, s=170, color=color, marker="s")
    a2.set_yticks(range(len(cases)), cases)
    a2.set(xlabel="gap between box and platform [cm]",
           title="MuJoCo: green = lands, no bounce, no touch; yellow = lands, no bounce, a touch\n"
                 "orange = lands, but bounces (a landed foot off > 50 ms); red = fails")
    a2.title.set_fontsize(9)
    a2.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gaps", default=",".join(map(str, GAPS)), help="box-platform gaps to try [m], comma-separated")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes")
    parser.add_argument("--figures", action="store_true", help="copy the figure to docs/figures/")
    parser.add_argument("--replot", action="store_true", help="only redraw the figure from outputs/.../results.pkl")
    args = parser.parse_args()

    out = ROOT / "outputs" / "jump_to" / "box_gap_study"
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        with open(out / "results.pkl", "rb") as f:
            print(f"Figure: {_figure(pickle.load(f), out / 'box_gap_study.png')}")
        return
    gaps = [float(x) for x in args.gaps.split(",")]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(gaps))) as pool:
        results = list(pool.map(_one, gaps))
    with open(out / "results.pkl", "wb") as f:
        pickle.dump(results, f)

    lines = []
    for r in results:
        lines.append(f"gap {100 * r['gap']:5.2f} cm: plan {r['status']}")
        if r["status"] != "solved":
            continue
        with open(out / f"jump2_gap_{100 * r['gap']:05.2f}cm.pkl", "wb") as f:
            pickle.dump(r["solution"], f)
        lines.append("  plan, smallest gap to the face+edge: " + ", ".join(
            f"{grp} to {face} {100 * d:.1f} cm" for (grp, face), d in r["plan"].items()))  # fmt: skip
        for case, s in r["sim"].items():
            clips = "; ".join(f"{w} {1000 * dur:.0f} ms from {t0:.2f} s" for w, (t0, dur) in s.clips.items()) or "none"
            lines.append(f"  MuJoCo {case:34s} {'lands' if s.success else 'FAILS'}  feet off after landing "
                         f"{1000 * s.feet_off:4.0f} ms  head-platform "
                         f"{100 * s.head_to_platform:5.1f} cm  slip {100 * s.slip:4.1f} cm  contacts: {clips}"
                         + ("" if s.success else f"  ({s.reason})"))  # fmt: skip
    text = "\n".join(lines)
    (out / "results.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    fig = _figure(results, out / "box_gap_study.png")
    print(f"Figure: {fig}")
    if args.figures:
        shutil.copy(fig, ROOT / "docs" / "figures" / "jump_box_to_platform_box_gap_study.png")
        print("Copied the figure to docs/figures/")


if __name__ == "__main__":
    main()
