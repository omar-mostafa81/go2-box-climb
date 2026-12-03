# Push study: commands

Compares 4 configurations (path_mode x heading_mode): `direct_always` (the default),
`direct_near`, `dubins_always`, `dubins_near`. Everything else is at the `PushConfig` defaults.
5 episodes per scenario, seeds 0-4 (episode k uses seed k) for every configuration, so a
rerun repeats the same episodes. GPUs 1 and 2, 2 processes per GPU, headless.
Launcher: `scripts/push_mppi/run_study.py`.

Run from the repository root, in the `isaaclab` conda env
(`conda activate isaaclab`; `OMNI_KIT_ACCEPT_EULA=yes` must be set, as in docs/installation.md).

```bash
# 1. Open-floor study scenarios S1-S8 -> logs/push_study/S/
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/S --episodes 5 --seed 0 --gpus 1,2 --per_gpu 2

# 2. Long open-floor scenarios L1-L8 -> logs/push_study/L/
python scripts/push_mppi/run_study.py --scenarios L1-L8 --out logs/push_study/L --episodes 5 --seed 0 --gpus 1,2 --per_gpu 2

# Watch progress (one line per finished run; Ctrl+C to stop watching)
tail -f logs/push_study/S/progress.txt
tail -f logs/push_study/L/progress.txt

# Rebuild the tables from the existing CSVs (no simulation)
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/S --tables_only
python scripts/push_mppi/run_study.py --scenarios L1-L8 --out logs/push_study/L --tables_only
```

Results in each output folder: `summary.md` (both tables + summary), `success.csv`,
`time.csv`, `time_success.csv`, `results.csv` (every episode), and per run
`<config>/<scenario>/` (run_push.py output + `run.log`).
