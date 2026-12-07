# Jump policies (released)

Two TorchScript actors, one per jump: 77 inputs → 12 joint actions, 50 Hz.
Each one tracks its reference trajectory from trajectory optimization (TO-guided PPO).
They are the default policies of `go2_box_climb.skills.jump.jump_from_tracking`
(`JumpTrackingSkill`, `JumpTrackingPolicy`).

| File | Jump | Reference it was trained on |
| --- | --- | --- |
| `ground_to_box.pt` | ground → box | `references/jump_ground_to_box_edge_clearance.npz` |
| `box_to_platform.pt` | box → platform | `references/jump_box_to_platform.npz` |

A policy only works with its own reference: the observation contains the reference's next
poses (`observation.py`, the same function as in training). These are the default references
of the skill and of every script (`DEFAULT_REFERENCE_FILES` in `reference.py`). For jump 1 that
is the edge-clearance plan, not the shared `REFERENCE_FILES["ground_to_box"]`
(`jump_ground_to_box.npz`, the original plan).

## Use

```python
from go2_box_climb.skills.jump.jump_from_tracking import JumpTrackingSkill

jump1 = JumpTrackingSkill("ground_to_box")   # loads ground_to_box.pt + references/jump_ground_to_box_edge_clearance.npz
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
| `ground_to_box.pt` | `go2_jump_track_ground_to_box/2026-12-05_21-41-09_v11` (`model_1999.pt`) | 2000 iterations from scratch at commit `84e81a1`, jump rules (the default: success and landing rewards need one real jump), plus the flight-look reward (`--flight_pose`) and two training-only early stops: body tilted more than 30° from the plan's tilt (`--tilt_stop`), rear feet hopping before the flight while a front foot stays down (`--rear_hop_stop`) |
| `box_to_platform.pt` | `go2_jump_track_box_to_platform/2026-12-05_11-34-14_to6cm_feetstay_ft_landing` (`model_1998.pt`) | two stages, both `--rules landing`: 1500 iterations from scratch at commit `ab9fcbd`, then 500 more at commit `402d84e`, which adds the cost for feet that move after the robot lands (`feet_moved`) |

Reproduce:

```bash
# jump 1: at commit 84e81a1 or later
python scripts/jump_from_tracking/train.py --jump ground_to_box --reference references/jump_ground_to_box_edge_clearance.npz \
    --flight_pose --tilt_stop --rear_hop_stop --max_iterations 2000 --run_name v11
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
| `ground_to_box.pt` | 100% | 78.4% |
| `box_to_platform.pt` | 100% | 71.1% |

At box friction 1.0:
- Every success of `ground_to_box.pt` is a real jump by the strict check in `eval.py --motion`
  (one flight, every foot first down on the box top, all four within 0.3 s, no leg touching).
- In its flight, the body pitch stays within 2.7° of the plan on average (largest 9.0°).
- The feet of `box_to_platform.pt` stay where they land: the front feet move 1.5 cm on
  average after touch-down.

**Both jumps in a row** (`scripts/jump_from_tracking/chain.py`, box friction 1.0, 1024
attempts): 100% climb onto the platform. Jump 2 starts wherever jump 1 ended, with no
reset: on average 0.1 cm from jump 2's planned start (5–95%: 1.2 cm closer to 1.7 cm farther).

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
| Box friction, success ≥ 95% | 0.6–2.0 | 0.6–2.0 |
| All start/box ranges doubled | 94.9% | 100% |
| Robot start sideways, up to ±15 cm | ≥ 99.4% | – |
| Start off the plan's start along x, ±2 / ±4 / ±6 cm | – | 100 / 98.8 / 80.8% |
| Start joint noise 0.2 rad | 100% | 99.7% |
| Start speed 0.4 m/s | 98.7% | 100% |
| One push during the jump, 0.25 / 0.5 / 1.0 m/s | 99.8 / 81.7 / 44.7% | 99.7 / 94.1 / 64.5% |
| Sensor noise doubled | 99.8% | 98.9% |
| Base mass ±40% | ≥ 99.9% | 100% |
| Robot friction down to 0.2 | 97.6% | 95.9% |

Success ≥ 95% (from the doubled-ranges run, every other condition also doubled):
- **Jump 1:** box gap 0–10 cm (≥ 94% up to 25 cm), box sideways ±15 cm (≥ 94% up to ±25 cm),
  box rotated ±20°, robot heading ±10° (≥ 92% up to ±20°), robot 0.42–0.68 m behind the box
  face (87% at 0.35–0.42 m, 92% at 0.68–0.75 m).
- **Jump 2:** robot 0.40–0.50 m from the platform face (planned: 0.437 m). Closer than about
  0.40 m the head hits the platform face and the jump fails.

## Known limits

- At today's shared box friction 0.5, `ground_to_box.pt` succeeds in only 78.4% of attempts
  (most failures are tilt falls) and drops below 95% under 0.6. It needs the grippier box.
- A 0.5 m/s push during the jump costs `ground_to_box.pt` more than it costs jump 2
  (81.7% vs 94.1% success).
- `ground_to_box.pt` jumps a little differently from its plan:
  - In flight it lifts the nose more: its largest nose-up pitch is 42.5° on average, against
    34.4° in the plan.
  - It tucks the rear legs higher: the lower rear foot passes 23 cm above the box top, against
    9 cm in the plan.
  - Before the front feet lift off, the rear feet move 9–13 cm forward (the plan keeps them in
    place), with both rear feet in the air for only 15–27 ms.
