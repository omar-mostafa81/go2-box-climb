# Jump learned from scratch

RL only, no reference motion, legs colliding from iteration 0. `jump1.pt` jumps ground → box (one clean leap);
`double.pt` jumps ground → box → platform in one attempt, trained on from `jump1.pt`; `downbox.pt` climbs back down by way of the box. `jump1.pt` reads 54 inputs and trained without delay or shoves; the other two read 108 inputs and
trained with commands delayed 0 to 40 ms, random ground and box friction and shoves of up to 1 m/s; the climb's last
stage adds a cost on each foot's height above its body, which lowered its feet's mean peak height from 0.17 m
above the body to 0.01 m below it. [Video](../../docs/jump_from_scratch.mp4): training from
iteration 0, then both policies in the warehouse, up and back down.

![Success by condition](../../docs/figures/jump_from_scratch_success.png)

Jump 1 alone, `jump1.pt`: 974 of 1024 attempts land on the box and stand (seed 2026, no delay), 971 with no foot on its side.

The climb, `double.pt`: 1024 attempts per condition, 95 % intervals; a double counts with one clean leap per jump. The way
down, `downbox.pt`, succeeds in 100 % of 1024 attempts without delay, 99.8 % at 20 ms, 96.2 % at 40 ms, 76.8 % on slippery
ground and box and 74.9 % and 41.1 % under 0.5 and 1 m/s shoves.

Stages run in order, each loading (`--load`) the previous one's last checkpoint; the way down loads 3300.
Every stage runs `scripts/jump_from_scratch/train.py`.

| Stage | `--jump` | `--variant` | `--seed` | `--max_iterations` | Ends at |
| --- | --- | --- | --- | --- | --- |
| Box, hip penalty | `ground_to_box` | `steps_selfcol_hipdev` | 5 | 2401 | 2400 |
| Clean landing, side-touch cost | `ground_to_box` | `steps_selfcol_hipdev_fch` | 7 | 751 | 3150 |
| One leap | `ground_to_box` | `steps_selfcol_hipdev_fch_gc` | 7 | 51 | 3200: `jump1.pt` |
| Double | `double` | `leap_selfcol` | 7 | 101 | 3300 |
| Delay | `double` | `leap_selfcol_s2r_hist` | 7 | 401 | 3700 |
| Friction and shoves | `double` | `leap_drfs_selfcol_s2r_hist` | 7 | 301 | 4000 |
| Feet low | `double` | `leap_drfs_low25_selfcol_s2r_hist` | 7 | 301 | 4300: `double.pt` |
| Way down | `downbox` | `safe_selfcol_s2r_hist` | 11 | 201 | 3500 |
| Stance band | `downbox` | `safe_selfcol_s2r_hist` | 7 | 201 | 3700 |
| Upright, tilt bar | `downbox` | `dr_safe_upright_selfcol_s2r_hist` | 32 | 101 | 3800: `downbox.pt` |

Delay, way down and stance band add `--delay_schedule 0:0,50:1,150:2`, friction and shoves, feet low and upright
`--delay_schedule 0:2`. Stance band
sets `JUMP_STAND_MIN_Z=0.24 JUMP_STAND_MAX_Z=0.34 JUMP_STAND_CALF_MARGIN=0.1`, upright adds `JUMP_STAND_MAX_TILT=8`;
evaluating `downbox.pt` uses all four.

```bash
JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/eval.py --jump double --seed 2026 --condition nominal \
    --checkpoint policies/jump_from_scratch/double.pt
JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/eval.py --jump ground_to_box --seed 2026 --condition nominal \
    --checkpoint policies/jump_from_scratch/jump1.pt
JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/play.py --jump double --checkpoint policies/jump_from_scratch/double.pt
```

Run from the repository root; results go to `logs/jump_from_scratch/eval/`. Conditions for `double.pt` and `downbox.pt`: `nominal`,
`delay_1`, `delay_2`, `fric_low` (slippery ground and box), `push_0.5`, `push_1.0`; `start_side` for `double.pt` only.
`jump1.pt` trained without delay: evaluate it at `nominal`.
