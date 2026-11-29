"""Stress test of the jump policy: list the sweep, or summarize it (Isaac-free, no simulator).

The sweep runs eval.py once per setting: the baseline (normal conditions), then each
harder condition of envs/jump_from_tracking/stress.py alone, at each of its levels.

    --plan        print the sweep, one ``--stress`` argument per line (for a shell loop)
    --dir <dir>   read the eval summaries in <dir> (<run>/eval/stress), print the success
                  table and draw <dir>/stress.png

Examples (from the repository root):
    for s in $(python scripts/jump_from_tracking/stress_report.py --plan); do
        python scripts/jump_from_tracking/eval.py --jump ground_to_box --stress $s --checkpoint <run>/model_1499.pt
    done
    python scripts/jump_from_tracking/stress_report.py --dir <run>/eval/stress
"""

import argparse
from pathlib import Path

from go2_box_climb.envs.jump_from_tracking.stress import STRESS_FACTORS, collect, plot_stress, sweep_plan

parser = argparse.ArgumentParser(description="Stress test of the jump policy: list or summarize the sweep.")
what = parser.add_mutually_exclusive_group(required=True)
what.add_argument("--plan", action="store_true", help="Print the sweep's --stress arguments, one per line.")
what.add_argument("--dir", type=str, help="Folder with eval.py's stress summaries (<run>/eval/stress).")
args = parser.parse_args()

if args.plan:
    print("\n".join(sweep_plan()))
else:
    rows = collect(args.dir)
    if not rows:
        raise SystemExit(f"No stress summaries (*_summary.json) in {args.dir}")
    print(f"{'condition':<20}{'level':>8}  {'unit':<16}{'success':>9}{'fall':>8}{'time out':>10}{'attempts':>10}")
    for r in rows:
        unit = STRESS_FACTORS[r["factor"]][2] if r["factor"] in STRESS_FACTORS else ""
        level = f"{r['level']:g}" if r["factor"] != "baseline" else "-"
        print(
            f"{r['factor']:<20}{level:>8}  {unit:<16}{r['success']:>9.1%}{r['fall']:>8.1%}"
            f"{r['time_out']:>10.1%}{r['attempts']:>10}"
        )
    out = plot_stress(rows, Path(args.dir) / "stress.png")
    print(f"\n[INFO] Saved: {out}")
