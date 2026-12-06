# Push study: commands

Launcher: `scripts/push_mppi/run_study.py`. Run from the repository root, in the `isaaclab` conda env
(`conda activate isaaclab`; `OMNI_KIT_ACCEPT_EULA=yes` must be set, as in docs/installation.md).
Each (configuration, scenario) is one headless `run_push.py` process; episode k uses seed k, so a
rerun repeats the same episodes. Results in the output folder: `summary.md` (all tables),
`results.csv` (every episode), and per run `<config>/<scenario>/` (run_push.py output, with the
cost terms of every control step in `steps.csv`, + `run.log`).

## mppi_planner vs mppi_only (the baseline)

2 configurations (the default `--configs`), run in this order; each is a preset
(`run_push.py --preset`, values in `push_skill.PRESETS`):
`mppi_planner` (= the PushConfig defaults): walking-distance field + Dubins box path, gated push +
near-goal relax, route heading 15, approach 15, walk_terminal_mult 50, walk_clearance 0.10, relax_weights.
`mppi_only`: straight distance head -> push point (route direction head -> p_pre), direct box path,
gated push + near-goal relax, route heading 5, approach 5, walk_terminal_mult 0, walk_clearance 0.08.
S1-S8, 5 episodes, seeds 0-4, headless, one shared job queue on GPUs 1 and 2 (never GPU 0).

```bash
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/push2 --episodes 5 --seed 0 --gpus 1,2 --per_gpu 2
tail -f logs/push_study/push2/progress.txt
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/push2 --tables_only
```

Extra outputs: `main.csv` / `.md` (successes per scenario, group and in total, mean sim time,
failure reasons), `walk_around.csv` / `.md` (S3, S4: pokes, body touches, path ratio, time to
ready, route heading error), `accuracy.csv` / `.md` (arrival lateral and yaw error when the box is
first within 0.30 m of the goal, final position and yaw error, correction time),
`S3_trajectories.png` (top view, one panel per configuration), all also in `summary.md`.
