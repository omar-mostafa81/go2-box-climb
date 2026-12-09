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

- **Box and robot-foot friction 1.0** (the shared `BOX_FRICTION` and `ROBOT_FRICTION`). Trained
  with box friction drawn from 0.5–1.0 and commands delayed 0–40 ms (0–2 control steps).
- **Jump 1:** box 4–9 cm from the platform, sideways ±5 cm, rotated ±5° (what the push leaves:
  `BOX_GAP_RANGE`, `BOX_LATERAL_RANGE`, `BOX_YAW_RANGE`); robot 0.38–0.55 m behind the box face,
  ±6 cm sideways, heading ±10°.
- **Jump 2:** the same box ranges; the robot starts where jump 1 ends, placed relative to the box,
  0–4 cm farther from the platform than planned (`JUMP2_START_SHIFT`).
- The box is square, so the skill folds its yaw to ±45° (`box_yaw_folded`): a box left turned
  by 90° is the same box.

## Training

PPO (rsl_rl), 4096 robots, `envs/jump_from_tracking/` (rewards, randomization and network:
report section 4.4). Both with `--rules landing` (landing rewards only after a real flight).

| Policy | Run (`logs/rsl_rl/`) | Training |
| --- | --- | --- |
| `ground_to_box.pt` | `go2_jump_track_ground_to_box/2026-12-09_03-19-45_dr2_j1_landing` (`model_1499.pt`) | 1500 iterations from scratch |
| `box_to_platform.pt` | `go2_jump_track_box_to_platform/2026-12-09_03-21-16_dr2_j2_ft` (`model_1998.pt`) | 1500 iterations from scratch (`2026-12-09_01-54-13_dr2_j2`), then 500 more from its `model_1499.pt` |

Reproduce (the released files are `<run>/exported/policy.pt`, written by `play.py`):

```bash
python scripts/jump_from_tracking/train.py --jump ground_to_box --rules landing --run_name dr2_j1_landing
python scripts/jump_from_tracking/train.py --jump box_to_platform --rules landing --run_name dr2_j2
python scripts/jump_from_tracking/train.py --jump box_to_platform --rules landing --max_iterations 500 \
    --load <dr2_j2 run>/model_1499.pt --run_name dr2_j2_ft
```

## Evaluation

Each jump on its own (`scripts/jump_from_tracking/eval.py`, 1024 attempts, box friction 1.0).
Success: all four feet on the target top, upright, slower than 0.2 m/s, held for 1 s, within 3 s.

| Policy | Success | Real jumps (one flight, every foot first down on the target top) |
| --- | --- | --- |
| `ground_to_box.pt` | 100% | 2.6% |
| `box_to_platform.pt` | 100% | 100% |

`ground_to_box.pt` also succeeds 100% when it starts from 47 stances recorded right after the
robot walked to the jump start in the full task (`eval.py --walk_starts <jump_starts.npz> --walk_start_prob 1`).

**Full task** (`scripts/full_task/run_task.py --jump to`, 32 episodes, friction 1.0): 32/32,
every jump on the first try.

`eval.py` needs the training checkpoint (`model_<N>.pt`, not in git); the released files work
with the skill, `chain.py` and `run_task.py`.

## Known limits

- Jump 1 makes a small rear hop: the rear feet leave the ground for 0.22–0.26 s and land back
  on it before the robot climbs on, so only 2.6% of its successes count as a "real jump".
- The stress test (`eval.py --stress`) has not been re-run for these policies.
