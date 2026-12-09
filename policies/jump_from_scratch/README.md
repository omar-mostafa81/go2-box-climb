# Jump policies learned from scratch (released)

RL only, no reference motion (`go2_box_climb/envs/jump_from_scratch/`). Default policies of
`JumpScratchSkill` (`go2_box_climb/skills/jump/jump_from_scratch/`).

| File | What it does |
| --- | --- |
| `double.pt` | ground → box → platform in one attempt (default) |
| `double_smooth.pt` | the previous `double.pt`: same climb, lands front feet first |
| `downbox.pt` | platform → box → ground (default) |
| `downbox_prev.pt` | the previous `downbox.pt` (stage ending at iteration 3800) |

All read 108 inputs. Trained with commands delayed 0–40 ms, random ground and box
friction and shoves up to 1 m/s; the training stages (each `--load`s the previous one),
their settings and the results are in `docs/PROJECT_REPORT.md`, section 4.4.

Training of `double.pt`, two fine-tunes from the feet-low stage (git commit `c3c10c7`, iteration 4300), each
`--load`ing the one before:

1. `double_smooth.pt`, 501 iterations (`_smooth`, `_drs`): the TO jump's regularizers (action rate −0.01,
   joint acceleration −2.5e-7, joint limits −5) and box friction drawn from 0.5–1.0. Smaller leg swing:
   joint-target change per step 0.165 → 0.094 rad. Run `2026-12-09_04-45-11_smooth_double` (`model_4800.pt`).
2. `double.pt`, 200 more iterations (`_land`): in the 0.3 s after the first foot touches a top, a cost of 5 per
   second for each foot not yet down on it and of 25 per radian per second of nose-down pitch. All four feet now
   land on the platform within 60 ms instead of 200 ms, with the body level instead of 8° nose-down.
   Run `2026-12-09_18-12-03_land_double` (`model_5000.pt`).

```bash
python scripts/jump_from_scratch/train.py --jump double --variant leap_drs_low25_selfcol_s2r_hist_smooth \
    --delay_schedule 0:2 --seed 7 --max_iterations 501 --load <feet-low double.pt> --run_name smooth_double
python scripts/jump_from_scratch/train.py --jump double --variant leap_drs_low25_selfcol_s2r_hist_smooth_land \
    --delay_schedule 0:2 --seed 7 --max_iterations 500 --load double_smooth.pt --run_name land_double   # model_5000.pt
```

Training of `downbox.pt`: 300 iterations from `downbox_prev.pt` with `_smooth`, `_land` (feet part only: going
down, leaning nose-down is natural) and `_nohop` (a cost of 2 for each flight that lands back on the platform
before the jump; the `_land` fine-tune alone learned to hop in place first). All four feet land on the box within
80 ms (was 120 ms) and on the ground within 20 ms (was 80 ms), with no hops. Run
`logs/rsl_rl/go2_jump_scratch_downbox/2026-12-09_20-31-50_nohop_downbox` (`model_4100.pt`; later checkpoints
were less robust).

```bash
JUMP_STAND_MIN_Z=0.24 JUMP_STAND_MAX_Z=0.34 JUMP_STAND_CALF_MARGIN=0.1 JUMP_STAND_MAX_TILT=8 \
python scripts/jump_from_scratch/train.py --jump downbox --variant dr_safe_upright_selfcol_s2r_hist_smooth_land_nohop \
    --delay_schedule 0:2 --seed 32 --max_iterations 500 --load downbox_prev.pt --run_name nohop_downbox   # model_4100.pt
```

Results (`eval.py`, 1024 attempts): all four policies 100%. `downbox.pt` in the full task (32 episodes, with
`double.pt`, `--no-top_box`): 27/27 way downs succeeded. Full task (`scripts/full_task/run_task.py --jump rl`, 32 episodes,
friction 1.0): `double_smooth.pt` 31/32; `double.pt` 29/32. With `double.pt` the climb succeeded 32/32, but in 3
episodes the walk across the platform to the way-down start got stuck (the robot stood still, its base 4 cm low).

```bash
JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/eval.py --jump double --seed 2026 --condition nominal \
    --checkpoint policies/jump_from_scratch/double.pt
```
