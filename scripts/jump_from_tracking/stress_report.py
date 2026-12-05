"""Stress test of the jump policy: list the sweep, or summarize it (Isaac-free, no simulator).

The sweep runs eval.py once per setting: the baseline (normal conditions), then each
harder condition of envs/jump_from_tracking/stress.py alone, at each of its levels.

    --plan --jump <jump> print the jump's sweep, one ``--stress`` argument per line (for a shell loop)
    --dir <dir>          read the eval summaries in <dir> (<run>/eval/stress), print the success
                         table and draw <dir>/stress.png; ``--base factor=level`` for a sweep run
                         on top of a setting (e.g. box_friction=1.0: stress_<setting>.png)
    --breakdown <csv>    success rate per start condition in one eval run's trial log
                         (which condition the failures come from)

Examples (from the repository root):
    for s in $(python scripts/jump_from_tracking/stress_report.py --plan --jump ground_to_box); do
        python scripts/jump_from_tracking/eval.py --jump ground_to_box --stress $s --checkpoint <run>/model_1499.pt
    done
    python scripts/jump_from_tracking/stress_report.py --dir <run>/eval/stress
    # the same sweep at box friction 1.0: add --stress box_friction=1.0 to every eval.py, then
    python scripts/jump_from_tracking/stress_report.py --dir <run>/eval/stress --base box_friction=1.0
    python scripts/jump_from_tracking/stress_report.py --breakdown <run>/eval/stress/<...>_range_scale-2_<...>_trials.csv
"""

import argparse
from pathlib import Path

from go2_box_climb.envs.jump_from_tracking.stress import (
    STRESS_FACTORS,
    breakdown,
    collect,
    parse_stress,
    plot_stress,
    stress_tag,
    sweep_plan,
)
from go2_box_climb.skills.jump.jump_from_tracking.reference import JUMPS

parser = argparse.ArgumentParser(description="Stress test of the jump policy: list or summarize the sweep.")
what = parser.add_mutually_exclusive_group(required=True)
what.add_argument("--plan", action="store_true", help="Print the sweep's --stress arguments, one per line.")
what.add_argument("--dir", type=str, help="Folder with eval.py's stress summaries (<run>/eval/stress).")
what.add_argument("--breakdown", type=str, help="One eval run's *_trials.csv: success rate per start condition.")
parser.add_argument("--jump", choices=JUMPS, help="--plan: the jump (some factors exist for one jump only).")
parser.add_argument(
    "--base", action="append", metavar="FACTOR=LEVEL", help="--dir: the setting the sweep ran on top of (repeatable)."
)
parser.add_argument("--bins", type=int, default=4, help="--breakdown: bins per condition.")
args = parser.parse_args()
if args.plan and not args.jump:
    parser.error("--plan needs --jump")
base = parse_stress(args.base)

if args.plan:
    print("\n".join(sweep_plan(args.jump)))
elif args.breakdown:
    table = breakdown(args.breakdown, bins=args.bins)
    if not table:
        raise SystemExit(f"No attempts in {args.breakdown}")
    for name, bins in table.items():
        print(f"\n{name}")
        for lo, hi, n, success in bins:
            print(f"  {lo:8.3f} .. {hi:8.3f}   {n:5d} attempts   success {success:6.1%}")
else:
    rows = collect(args.dir, base)
    if not rows:
        raise SystemExit(f"No stress summaries (*_summary.json) in {args.dir}" + (f" with {base}" if base else ""))
    if base:
        print(f"[INFO] Every setting on top of: {', '.join(f'{k}={v:g}' for k, v in base.items())}")
    print(f"{'condition':<20}{'level':>8}  {'unit':<16}{'success':>9}{'fall':>8}{'time out':>10}{'attempts':>10}")
    for r in rows:
        unit = STRESS_FACTORS[r["factor"]][2] if r["factor"] in STRESS_FACTORS else ""
        level = f"{r['level']:g}" if r["factor"] != "baseline" else "-"
        print(
            f"{r['factor']:<20}{level:>8}  {unit:<16}{r['success']:>9.1%}{r['fall']:>8.1%}"
            f"{r['time_out']:>10.1%}{r['attempts']:>10}"
        )
    name = f"stress_{stress_tag(base)}.png" if base else "stress.png"
    out = plot_stress(rows, Path(args.dir) / name, note=", ".join(f"{k} {v:g}" for k, v in base.items()))
    print(f"\n[INFO] Saved: {out}")
