# Jump policies (released)

Two TorchScript actors, one per jump: 77 inputs → 12 joint actions, 50 Hz.
Each one tracks its reference trajectory from trajectory optimization (TO-guided PPO).
They are the default policies of `go2_box_climb.skills.jump.jump_from_tracking`
(`JumpTrackingSkill`, `JumpTrackingPolicy`).

| File | Jump | Reference it was trained on |
| --- | --- | --- |
| `ground_to_box.pt` | ground → box | `references/jump_ground_to_box.npz` |
| `box_to_platform.pt` | box → platform | `references/jump_box_to_platform.npz` |

A policy only works with its own reference: the observation contains the reference's next
poses (`observation.py`, the same function as in training).

## Use

```python
from go2_box_climb.skills.jump.jump_from_tracking import JumpTrackingSkill

jump1 = JumpTrackingSkill("ground_to_box")   # loads ground_to_box.pt + references/jump_ground_to_box.npz
jump1.reset(state)                           # the reference is placed at the robot's current pose
action = jump1.act(state)                    # joint targets = DEFAULT_JOINT_POS + ACTION_SCALE * action
status = jump1.status(state)                 # after each step: RUNNING / SUCCESS / FAILURE

jump2 = JumpTrackingSkill("box_to_platform") # reset it right where jump 1 ended (no walking or
                                             # default pose in between)
```

## Conditions they are made for

- **Box friction 1.0** (as grippy as the ground). The shared `BOX_FRICTION` is still 0.5; at 0.5
  both jumps succeed less often (see Evaluation). Evaluate with `--stress box_friction=1.0`
  until the shared value is changed.
- **Jump 1:** box against the platform with a gap of 0–15 cm, sideways ±15 cm, rotated ±15°;
  robot 0.35–0.60 m behind the box face, heading ±10° (the shared ranges in `common/constants.py`).
- **Jump 2:** box 6 cm from the platform face (`JUMP2_BOX_GAP`), square to it, sideways ±15 cm.
  The robot starts where jump 1 ends (the first pose of the jump-2 reference), within ±1 cm
  along x (`JUMP2_START_SHIFT`), heading ±10°.

## Training

PPO (rsl_rl), 4096 robots, `envs/jump_from_tracking/` (rewards, randomization and network:
report section 4.4).

| Policy | Run (`logs/rsl_rl/`) | Training |
| --- | --- | --- |
| `ground_to_box.pt` | `go2_jump_track_ground_to_box/2026-11-30_19-51-21_full_v7b` (`model_1499.pt`) | 1500 iterations from scratch at commit `8e04ae5`; landing rewards only after a real flight (`--rules landing` today) |
| `box_to_platform.pt` | `go2_jump_track_box_to_platform/2026-12-05_11-34-14_to6cm_feetstay_ft_landing` (`model_1998.pt`) | two stages, both `--rules landing`: 1500 iterations from scratch at commit `ab9fcbd`, then 500 more at commit `402d84e`, which adds the cost for feet that move after the robot lands (`feet_moved`) |

Reproduce:

```bash
# jump 1: at commit 8e04ae5 (later commits add the feet_moved cost)
python scripts/jump_from_tracking/train.py --jump ground_to_box --reference <jump_ground_to_box.npz> --run_name full_v7b
# jump 2, stage 1: at commit ab9fcbd (no feet_moved cost yet)
python scripts/jump_from_tracking/train.py --jump box_to_platform --reference <jump_box_to_platform.npz> --rules landing
# jump 2, stage 2: at commit 402d84e or later, from stage 1's model_1499.pt
python scripts/jump_from_tracking/train.py --jump box_to_platform --reference <jump_box_to_platform.npz> --rules landing \
    --max_iterations 500 --load <stage 1 run>/model_1499.pt --run_name to6cm_feetstay_ft
```

## Evaluation (`scripts/jump_from_tracking/eval.py`, 1024 attempts per policy)

Success: all four feet on the target top, upright, slower than 0.2 m/s, held for 1 s, within 3 s.

| Policy | Box friction 1.0 | Box friction 0.5 (today's shared value) |
| --- | --- | --- |
| `ground_to_box.pt` | 99.9% | 95.5% |
| `box_to_platform.pt` | 100% | 71.1% |

At box friction 1.0, the feet of `box_to_platform.pt` stay where they land: the front feet
move 1.5 cm on average after touch-down.

**Both jumps in a row** (`scripts/jump_from_tracking/chain.py`, box friction 1.0, 1024
attempts): 99.1% climb onto the platform. Jump 2 starts wherever jump 1 ended, with no
reset: on average 2.8 cm closer to the platform than jump 2's planned start.

- `eval.py` needs the training checkpoint (`model_<N>.pt`, not in git). The released files
  work with the skill and with `chain.py`:

```bash
python scripts/jump_from_tracking/chain.py --stress box_friction=1.0 --num_envs 1024 \
    --checkpoint1 policies/jump_from_tracking/ground_to_box.pt \
    --checkpoint2 policies/jump_from_tracking/box_to_platform.pt
```

## Where they stay reliable (stress test)

Each jump on its own, one condition changed at a time, box friction 1.0, 1024 attempts per
setting (`eval.py --stress`, `stress_report.py`):

| Condition | `ground_to_box.pt` | `box_to_platform.pt` |
| --- | --- | --- |
| Box friction, success ≥ 95% | 0.6–1.25 | 0.6–2.0 |
| All start/box ranges doubled | 96.8% | 100% |
| Robot start sideways, up to ±15 cm | ≥ 99.2% | – |
| Start off the plan's start along x, ±2 / ±4 / ±6 cm | – | 100 / 98.8 / 80.8% |
| Start joint noise 0.2 rad | 99.9% | 99.7% |
| Start speed 0.4 m/s | 97.7% | 100% |
| One push during the jump, 0.25 / 0.5 / 1.0 m/s | 98.9 / 93.8 / 47.8% | 99.7 / 94.1 / 64.5% |
| Sensor noise doubled | 99.7% | 98.9% |
| Base mass ±40% | ≥ 99.8% | 100% |
| Robot friction down to 0.2 | 99.9% | 95.9% |

Success ≥ 95% (from the doubled-ranges run):
- **Jump 1:** box gap 0–30 cm, box sideways ±25 cm, box rotated ±25°, robot heading ±10°
  (≥ 90% up to ±20°), robot 0.42–0.75 m behind the box face (≥ 90% from 0.35 m).
- **Jump 2:** robot 0.40–0.50 m from the platform face (planned: 0.437 m). Closer than about
  0.40 m the head hits the platform face and the jump fails.

## Known limits

- `ground_to_box.pt` follows the original jump-1 plan (`jump_ground_to_box.npz`), but the
  jump-2 plan starts where the edge-clearance plan (`jump_ground_to_box_edge_clearance.npz`)
  ends. In the chain, jump 2 therefore starts 2.8 cm closer to the platform than planned on
  average (5–95%: 1.8–3.4 cm closer), near the 0.40 m limit above. The chain still succeeds
  in 99.1% of attempts, but the robot leans forward for a moment after landing.
- By the strict check in `eval.py` (one flight, every foot first down on the box top, all four
  within 0.3 s, no leg touching), only 8.9% of the successes of `ground_to_box.pt` count as a
  "real jump", and a front thigh or calf touches something in about 10% of its attempts.
