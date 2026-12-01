"""Tune the push cost on the planar model: corner sweep (phase A), then a coordinate search (phase B).

Only PushConfig / CostWeights VALUES change (through planar_scenarios.run(overrides=...)); the
code of the planner and the cost does not.

Scoring (per setting, on a seed set, over scenarios L1-L8):
    score = number of successes (primary); tie-breakers: mean time, then mean final position error.
    Differences smaller than NOISE successes count as noise.
    tune set = seeds 0-9 (used for choosing), check set = seeds 10-19 (only for confirming).

Phase A: corner weight x corner_margin grid on the tune set. The best 2 are run on the check
         set; the winner is kept only if it also beats the current values on the check set.
Phase B: from phase A's result, each term at x0.5 and x2, one at a time. A change is kept only
         if it gains >= NOISE successes on the tune set and is not worse (by NOISE or more) on the
         check set. At most 2 passes; pass 2 only if pass 1 kept something.

"beats" (phase A check): >= NOISE more successes, or within noise and a lower mean time.

Output (ignored by git): logs/push_mppi_tune/
    episodes.csv   every episode: setting, seed, scenario, end reason, time, errors
    settings.csv   every (setting, seed set): successes per scenario, total, mean time, mean error
    summary.txt    the decisions of both phases

Run from the repository root:
    python scripts/push_mppi/tune_push.py --workers 30
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from planar_scenarios import run  # noqa: E402  (scripts/push_mppi/planar_scenarios.py)
from scenarios import OPEN  # noqa: E402

from go2_box_climb.skills.push_mppi import CostWeights  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "logs" / "push_mppi_tune"
TUNE, CHECK = list(range(0, 10)), list(range(10, 20))
NOISE = 3
SCEN = list(OPEN)  # L1-L8
CORNER_W = [0, 100, 250, 500, 1000, 2000]
CORNER_M = [0.05, 0.10, 0.15]
PHASE_B_TERMS = ["heading", "line", "yaw", "blend_length", "approach", "effort_wz", "box_speed", "aim",
                 "terminal_scale"]  # fmt: skip

_cache: dict = {}


def key(setting: dict) -> str:
    return json.dumps({k: round(float(v), 6) for k, v in sorted(setting.items())})


def _job(a):
    setting, seed, scen = a
    r = run(scen, seed, False, overrides=setting)
    return key(setting), seed, scen, r["reason"], r["time"], r["pos"], r["yaw"]


def evaluate(settings: list[dict], seeds: list[int], workers: int, label: str) -> list[dict]:
    """Score every setting on the seed set (all episodes of all settings in one parallel batch)."""
    jobs = [(s, sd, sc) for s in settings for sd in seeds for sc in SCEN if (key(s), sd, sc) not in _cache]
    t0 = time.time()
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            for k, sd, sc, reason, t, pos, yaw in ex.map(_job, jobs, chunksize=1):
                _cache[(k, sd, sc)] = (reason, t, pos, yaw)
                EP.writerow([k, sd, sc, reason, round(t, 1), round(100 * pos, 2), round(float(np.degrees(yaw)), 2)])
        EPF.flush()
    print(f"[{label}] {len(settings)} setting(s) x {len(seeds)} seeds x {len(SCEN)} scenarios "
          f"({len(jobs)} new episodes) in {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    out = []
    for s in settings:
        rows = [_cache[(key(s), sd, sc)] for sd in seeds for sc in SCEN]
        per = {sc: sum(_cache[(key(s), sd, sc)][0] == "success" for sd in seeds) for sc in SCEN}
        sc_ = {"setting": s, "set": "tune" if seeds == TUNE else "check", "succ": sum(per.values()), "per": per,
               "time": float(np.mean([r[1] for r in rows])), "err": float(np.mean([r[2] for r in rows]))}  # fmt: skip
        ST.writerow([label, key(s), sc_["set"], sc_["succ"], *per.values(), round(sc_["time"], 2),
                     round(100 * sc_["err"], 2)])  # fmt: skip
        out.append(sc_)
    STF.flush()
    return out


def rank(r):
    return (-r["succ"], r["time"], r["err"])


def beats(a, b) -> bool:
    d = a["succ"] - b["succ"]
    return d >= NOISE or (abs(d) < NOISE and a["time"] < b["time"])


def line(r) -> str:
    return " ".join(f"{sc}:{n}" for sc, n in r["per"].items()) + f" | total {r['succ']}/80, mean time {r['time']:.1f} s"


def main():
    global EP, EPF, ST, STF
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=30)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    EPF = open(OUT / "episodes.csv", "w", newline="")
    EP = csv.writer(EPF)
    EP.writerow(["setting", "seed", "scenario", "end_reason", "time_s", "err_pos_cm", "err_yaw_deg"])
    STF = open(OUT / "settings.csv", "w", newline="")
    ST = csv.writer(STF)
    ST.writerow(["step", "setting", "seed_set", "successes", *SCEN, "mean_time_s", "mean_err_pos_cm"])
    log = []

    def say(msg=""):
        print(msg, flush=True)
        log.append(msg)

    w0 = CostWeights()
    current = {"corner": w0.corner, "corner_margin": w0.corner_margin}  # the values in the code now
    say(f"Current values: {current}")
    base_t, base_c = evaluate([current], TUNE, args.workers, "baseline tune")[0], None

    # ---------------- phase A ----------------
    grid = [{"corner": float(cw), "corner_margin": cm} for cw in CORNER_W for cm in CORNER_M]
    res = evaluate(grid, TUNE, args.workers, "A tune")
    say("\nPHASE A (tune set, seeds 0-9)")
    say(f"  current {current}: {line(base_t)}")
    for r in sorted(res, key=rank):
        say(f"  corner {r['setting']['corner']:6.0f}, margin {r['setting']['corner_margin']:.2f}: {line(r)}")
    top2 = sorted(res, key=rank)[:2]
    chk = evaluate([t["setting"] for t in top2] + [current], CHECK, args.workers, "A check")
    base_c = chk[2]
    say(f"  check set (seeds 10-19): current: {line(base_c)}")
    for c in chk[:2]:
        say(f"  check set: {c['setting']}: {line(c)}")
    best = min(chk[:2], key=rank)
    if beats(best, base_c):
        a_setting, a_tune = dict(best["setting"]), next(t for t in top2 if t["setting"] == best["setting"])
        a_check = best
        say(f"  -> keep {a_setting} (beats the current values on the check set)")
    else:
        a_setting, a_tune, a_check = dict(current), base_t, base_c
        say(f"  -> keep the current values {current} (no candidate beats them on the check set)")

    # ---------------- phase B ----------------
    cur, cur_t, cur_c = dict(a_setting), a_tune, a_check
    summary = []
    for pas in (1, 2):
        kept_any = False
        say(f"\nPHASE B pass {pas} (start: tune {cur_t['succ']}/80, check {cur_c['succ']}/80)")
        for term in PHASE_B_TERMS:
            v0 = cur.get(term, getattr(w0, term))
            cands = [dict(cur, **{term: v0 * f}) for f in (0.5, 2.0)]
            rt = evaluate(cands, TUNE, args.workers, f"B{pas} {term} tune")
            ok = [r for r in rt if r["succ"] - cur_t["succ"] >= NOISE]
            msg = f"  {term} {v0:g} -> x0.5: {rt[0]['succ']}, x2: {rt[1]['succ']} (tune, now {cur_t['succ']})"
            kept = None
            if ok:
                rc = evaluate([r["setting"] for r in ok], CHECK, args.workers, f"B{pas} {term} check")
                good = [(t, c) for t, c in zip(ok, rc) if c["succ"] - cur_c["succ"] > -NOISE]
                msg += "; check " + ", ".join(f"{c['setting'][term]:g}: {c['succ']}" for c in rc) + f" (now {cur_c['succ']})"
                if good:
                    t, c = min(good, key=lambda tc: rank(tc[0]))
                    kept = t["setting"][term]
                    summary.append([pas, term, f"{v0 * 0.5:g}, {v0 * 2:g}", f"kept {kept:g}",
                                    f"{cur_t['succ']} -> {t['succ']}", f"{cur_c['succ']} -> {c['succ']}"])  # fmt: skip
                    cur, cur_t, cur_c, kept_any = dict(t["setting"]), t, c, True
            if kept is None:
                summary.append([pas, term, f"{v0 * 0.5:g}, {v0 * 2:g}", f"not kept ({v0:g})",
                                f"{cur_t['succ']} (x0.5 {rt[0]['succ']}, x2 {rt[1]['succ']})", f"{cur_c['succ']}"])  # fmt: skip
            say(msg + (f" -> KEEP {kept:g}" if kept is not None else " -> keep current"))
        if not kept_any:
            say("  nothing kept in this pass: stop")
            break

    say("\nSUMMARY (pass, term, values tried, decision, tune successes, check successes)")
    for row in summary:
        say("  " + " | ".join(map(str, row)))
    say(f"\nFinal setting: {cur}")
    say(f"Final: tune {cur_t['succ']}/80 ({line(cur_t)}); check {cur_c['succ']}/80 ({line(cur_c)})")
    say(f"Start: tune {base_t['succ']}/80, check {base_c['succ']}/80")
    with open(OUT / "summary_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pass", "term", "values_tried", "decision", "tune_successes", "check_successes"])
        w.writerows(summary)
    (OUT / "summary.txt").write_text("\n".join(log) + "\n")
    (OUT / "final_setting.json").write_text(json.dumps(cur, indent=2))
    EPF.close(), STF.close()


if __name__ == "__main__":
    main()
