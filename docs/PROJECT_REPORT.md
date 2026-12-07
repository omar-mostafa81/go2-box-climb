# Box-Assisted Platform Climbing for a Quadruped Robot: Project Report

This report explains how the project works, part by part, in simple words.
It is updated after each milestone. It holds only final design choices and
results, not the history of how we got there.

## 1. The task in short

A Unitree Go2 robot dog in a warehouse must get onto a 0.5 m staging platform.
That is too high to jump onto directly. A 0.25 m cardboard delivery box sits
nearby. The robot:

1. **Pushes** the box until it touches the platform.
2. **Jumps** from the ground onto the box.
3. **Jumps** from the box onto the platform.

Each step starts where the previous one ended, so a small mistake early on
(for example, the box left slightly crooked) can make a later jump fail.

## 2. System overview

| Layer | What it does | Method |
| --- | --- | --- |
| Sequencer | Picks the next skill (push again, reposition, jump) | Value function V(s) built from logged success rates |
| Push skill | Plans walking commands that move the box to the platform | MPPI (sampling-based MPC) on a simple planar model |
| Jump skills | Plan and execute each jump | Trajectory optimization (CasADi) → inverse kinematics → PPO tracking policy (compared with RL from scratch) |
| Base locomotion | Turns velocity commands (vx, vy, ωz) into joint targets | PPO velocity-tracking policy |
| Simulator | Physics for robot, box and platform | Isaac Lab |

## 3. Repository layout

| Path | Contents |
| --- | --- |
| `CLAUDE.md` | Team rules (for people and their AI agents) |
| `README.md` | Entry point; how to view the simulation (gui / headless / stream) |
| `pyproject.toml` | Makes `go2_box_climb` an installable Python package |
| `proposal/` | The project proposal (PDF) |
| `docs/PROJECT_REPORT.md` | This report |
| `docs/installation.md` | How to install the exact same Isaac Sim / Isaac Lab setup |
| `docs/figures/` | Plots and images used in this report |
| `env/isaaclab-requirements.lock.txt` | Exact versions of every Python package |
| `env/torch/` | Running on the NYU Torch cluster: container launcher (`shell.sh`), conda startup script (`env.sh`), Vulkan fix (`nvidia_icd.json`), setup steps (`README.md`) |
| `go2_box_climb/common/` | **Shared contracts** (Isaac-free): robot settings, scene geometry, state, skill interface, file formats |
| `go2_box_climb/utils/launch.py` | Starts Isaac Sim in `headless`, `gui` or `stream` mode; `--video` keeps a camera to record from, also headless |
| `go2_box_climb/utils/video.py` | `VideoRecorder`: saves what the camera sees as an MP4 in `videos/` (the `--video` option) |
| `go2_box_climb/utils/runs.py` | Where training runs are saved (`logs/rsl_rl/...` at the repository root) |
| `go2_box_climb/utils/training_plots.py` | Draws training curves (PNG) from a run's TensorBoard log; redrawn live during training |
| `go2_box_climb/assets/` | Robot, box and platform configurations; `warehouse.py` holds the warehouse look (delivery box, staging platform, decorations, building) and `spawners.py` the "cuboid physics, detailed look" spawner |
| `go2_box_climb/envs/scene/` | The shared scenes, picked with `--scene`: `basic` (plain floor; jump training) and `warehouse` (final test world) |
| `go2_box_climb/envs/locomotion/` | Walking training task: environment (stage A walking, stage B + steady push), PPO settings, push force and its ramp |
| `go2_box_climb/envs/jump_from_tracking/` | Training env of the TO-guided jump policy (basic scene): one config for both jumps, start conditions and reference anchor, rewards, success termination, PPO settings, jump training plot, stress test |
| `go2_box_climb/envs/jump_from_scratch/` | Training env of the from-scratch jump policy (basic scene) _(empty for now)_ |
| `go2_box_climb/skills/locomotion/` | Runs the walking policy without the simulator: `WalkingPolicy` (command + state → joint actions), `WalkSkill` |
| `go2_box_climb/skills/push_mppi/` | MPPI pusher _(empty for now)_ |
| `go2_box_climb/skills/jump/` | Jump skills: `to/` (trajectory optimization + IK, run once offline → reference files) _(empty for now)_; `jump_from_tracking/` (Isaac-free: reference lookup and placeholder, foot kinematics, start conditions, success checks, the policy observation, calm front-leg landing, left-right mirroring for training, motion measures for the evaluation, and `JumpTrackingSkill`); `jump_from_scratch/` _(empty for now)_ |
| `go2_box_climb/sequencer/` | Value-based sequencer _(empty for now)_ |
| `go2_box_climb/eval/` | Trial runner and logging for the studies, including the one jump evaluation that compares both jump policies _(empty for now)_ |
| `scripts/` | Runnable programs: `view_scene.py`; `plot_training.py` (plot or compare runs); `locomotion/train.py`, `play.py`, `eval.py`, `play_keyboard.py` (walking policy); `jump_from_tracking/make_placeholder_reference.py`, `train.py`, `play.py`, `eval.py`, `chain.py` (jump 1 then jump 2), `stress_report.py`, `reference_clearance.py` (TO-guided jump policy) |
| `tests/` | Fast tests that do not need the simulator (`pytest`) |
| `policies/` | Released policies — the only model files kept in git. `walking/policy.pt` (+ `README.md` training note) is the walking policy; `jump_from_tracking/ground_to_box.pt` and `box_to_platform.pt` (+ `README.md`) are the TO-guided jump policies |
| `references/` | Jump reference trajectories from trajectory optimization (`jump_ground_to_box.npz`, `jump_ground_to_box_edge_clearance.npz`, `jump_box_to_platform.npz`), computed once offline; committed like the policies |
| `logs/`, `outputs/`, `videos/` | Training/run output and recorded videos — ignored by git, never pushed |

## 4. Milestones

### 4.0 Project foundation: package, shared contracts, viewing modes

**What it is.** The base every teammate builds on: one Python package
(`go2_box_climb`), a set of shared "contracts", and one way to start Isaac Sim.

**The package.** All code lives in the `go2_box_climb` package, installed with
`pip install -e .`. "Editable" (`-e`) means Python uses the files in the repo
directly, so edits take effect without reinstalling.

**One robot model.** Every part takes robot geometry from the same Go2 USD file
the simulator uses, through `common/robot_geometry.py`, so all parts agree. It reads
the file with `pxr`, the USD library, which does not start Isaac Sim (that takes
about a minute and needs a GPU), so planning code and its tests stay fast.
Code that needs the running simulator (`assets/`, `envs/`, `utils/launch.py`)
may only be imported after the simulator is launched (an Isaac Lab requirement).

**Shared contracts (`go2_box_climb/common/`).** These are the agreements that
let separately built parts fit together:

| File | What it fixes |
| --- | --- |
| `constants.py` | Robot settings and scene geometry (tables below); the jump rules shared by both jump policies (failure and success limits, start and box-placement ranges) |
| `state.py` | `TaskState`: robot base pose/velocity, 12 joint angles/velocities, box pose/velocity, time — plain numpy |
| `skill.py` | `Skill` interface: `reset(state)`, `act(state)` → 12 actions, `status(state)` → RUNNING / SUCCESS / FAILURE. The sequencer only uses this, so jump variants are interchangeable |
| `formats.py` | `JumpReference` (TO output → jump policy input, `.npz`) and the trial-log CSV columns used by the studies and the sequencer |
| `robot_geometry.py` | `go2_geometry()`: link lengths, joint offsets, foot radius and head position, read from the simulator's own Go2 USD (downloaded once to `~/.cache/go2_box_climb/`) |

**Robot contract** (same as Isaac Lab's Go2 locomotion setup):

| Setting | Value | Meaning |
| --- | --- | --- |
| Physics step | 0.005 s (200 Hz) | How often the physics is updated |
| Decimation | 4 | Physics steps per policy decision |
| Policy step | 0.02 s (50 Hz) | How often a policy outputs a new action |
| Joint order | FL, FR, RL, RR hips → thighs → calves | Isaac Lab groups joints **by type**, not by leg |
| Default pose | hips ±0.1, thighs 0.8 (front) / 1.0 (rear), calves −1.5 rad | Standing pose |
| Action | `q_target = default_pose + 0.25 · a` | Every policy outputs 12 numbers `a` |
| PD gains | Kp = 25 N·m/rad, Kd = 0.5 N·m·s/rad | `torque = Kp (q_target − q) − Kd q̇` |
| Motor limits | 23.5 N·m, 30 rad/s | DC-motor model clips the torque |
| Quaternions | (x, y, z, w) | Isaac Lab 3.0 convention |

Why one contract: in the full task the walking policy and both jump policies
control the same robot one after another. If one of them were trained with
different gains or a different action scale, it would fail when chained.

**Three viewing modes.** Every script takes `--mode headless | gui | stream`
(see the README). `stream` uses WebRTC on the local network: the sim runs
without a window and you watch from another computer with NVIDIA's streaming
client, connecting to the IP address the script prints. The IP is detected
automatically, so the same command works on every teammate's machine.

**Recording videos (`--video`).** Watching live needs a screen or open network
ports, which a cluster often does not give you. So the playback scripts
(`scripts/locomotion/play.py` and `play_keyboard.py` for now) also take
`--video`: they save what the camera sees as an MP4 in `videos/` (ignored by
git). It works in every mode, also `--mode headless`. There the camera is
rendered off screen (no window is opened) and you copy the file to your laptop.
This is how we check a policy's movements while tuning its rewards.
- One frame is saved per policy step (50 per second), so the video plays at
  real speed. In `play_keyboard.py` the camera follows the robot.
- The frames come from Isaac Lab's own viewport capture: `render_rgb_array()`
  of the Kit visualizer, Isaac Lab's built-in viewer.
- The file is written with OpenCV, which is already installed. Isaac Lab's own
  recorder needs the `moviepy` package, which is not in our lock file, so using
  it would change everyone's install.
- Any script can record with three lines, using `VideoRecorder` from
  `utils/video.py`: create it, call `capture()` after every step, and `close()`
  at the end. If a script stops early (Ctrl+C), `close_app` still finishes the
  file.

```bash
python scripts/locomotion/play_keyboard.py --mode headless --video --auto "0.3,0,0,8,0.27;0,0,0,2"
python scripts/locomotion/play.py --stage a --mode headless --video --duration 10 --checkpoint logs/rsl_rl/go2_walk/<run>/model_999.pt
```

**How to test.** `python -m pytest -q` checks the contracts (6 tests).
`tests/test_video.py` checks the video recorder without the simulator: it writes
a short MP4 and reads it back (2 tests).

### 4.1 Isaac Lab scenes (basic and warehouse)

**What it is.** The world the robot lives in. There are two scenes with the
**same task geometry and physics**, picked by name with `--scene`:

| Scene | What you see | Used for |
| --- | --- | --- |
| `basic` | Plain grid floor, an orange block (box) and a gray block (platform) | Quick tests; a starting point for training scenes |
| `warehouse` | The same objects drawn as a cardboard delivery box and a concrete staging platform, inside NVIDIA's full warehouse (racks of boxes, pallets, forklift, signs) | **Final test, deployment of the trained policies, demos and videos** |

Training will use its own light scenes (for example a flat floor for walking, and
only the box and platform for jumping). The policies never see the warehouse,
because they observe joint states and object positions, not camera images. So a
policy trained in a light scene behaves the same in the warehouse.

**Layout** (both scenes, in the environment's own frame; x points forward, z up):

| Object | Size (x × y × z) | Position | Physics |
| --- | --- | --- | --- |
| Ground | infinite plane | z = 0 | friction 1.0 |
| Go2 | — | base starts at (0, 0, 0.4), facing +x | 12 joints, PD control |
| Box | 0.6 × 0.6 × 0.25 m, 5 kg | center (1.0, 0, 0.125) | movable rigid body, friction 0.5 |
| Platform | 2.0 × 3.0 × 0.5 m | front face at x = 2.0 | static (never moves), friction 1.0 |

The push goal is the box flush against the platform: box center at
(1.7, 0, 0.125). The box starts 0.7 m from that goal. The first 1.0 m of the
platform behind its front edge is always kept free of obstacles: this is the
landing zone of the last jump (`PLATFORM_CLEAR_DEPTH`).

All these numbers live in `go2_box_climb/common/constants.py`.

**Design choices.**
- *Two equal 0.25 m steps* (ground → box top → platform top): each jump has the
  same height, so the jump skills solve two similar problems. This is the
  proposal's 0.2 m / 0.4 m idea, made slightly bigger and more realistic for a
  warehouse. (Real truck loading docks are about 1.2 m high, which the Go2 cannot
  reach, so we use a lower "staging platform".)
- *Box 0.6 × 0.6 m:* the Go2's feet stand about 0.39 m apart front to back, so
  this leaves room for all four feet to land on the box. The cardboard model is
  0.5 × 0.5 m and is stretched to 0.6 × 0.6 m.
- *Box 5 kg, friction 0.5* (a parcel on concrete): about 25 N is needed to slide
  it (0.5 × 5 kg × 9.81 m/s²), which the Go2 can push. The values will be
  confirmed by driving the robot with the keyboard.
- *Platform 2.0 m deep:* room for a clear 1.0 m landing zone at the front plus
  pallets and boxes at the back.
- *Platform as a static collider:* it has a collision shape but no rigid body, so
  physics treats it as fixed ground.
- *Contact sensor on all robot bodies:* needed later for foot contacts and fall
  detection.

**How the warehouse scene is built.**
- *Simple physics, detailed look.* Everything the robot touches is still an exact
  block underneath. The box is an invisible cuboid (the physics body) with the
  cardboard 3D model attached as a child that is only drawn, never collides and
  adds no mass (`assets/spawners.py`). Two reasons: the MPPI and trajectory
  optimization models assume clean box shapes, and the cardboard model's origin
  is at its bottom while our contract says the box position is its **center**.
- *Staging platform:* the same block as in `basic`, with a concrete color and a
  yellow safety band on its front face (the band is visual only).
- *Decorations:* a pallet with stacked boxes at the back of the platform, boxes in
  its back corners, and a loaded pallet on the floor beside it. They are solid,
  so the robot cannot walk through them, and they stay out of the landing zone
  and out of the robot's path.
- *The building* (`full_warehouse.usd`) is loaded once for the whole world and
  rotated so the robot stands on the open floor looking down a rack aisle, with
  the racks about 3 m behind the platform. It is **visual only**: its own
  colliders are switched off, and the robot walks on an invisible ground plane
  with the contract's friction (1.0). The building surrounds one environment, so
  the warehouse scene runs with `--num_envs 1`.
- *3D models* come from NVIDIA's Isaac Sim asset library ("Simple_Warehouse").
  They are downloaded on first use (about 1,800 files) and cached in
  `/tmp/https/...`, so the first start takes several minutes and later starts are
  fast (until the computer is restarted and `/tmp` is emptied).

**Check.** Running each scene for 3 s with the robot holding its standing pose:
- the simulator's joint order matches the contract;
- the robot settles at about 0.28 m base height and the box stays exactly in place;
- both scenes give **identical** robot and box positions, so the warehouse's
  invisible ground and look-only models do not change the physics;
- the box mass is 5 kg (the cardboard model adds none) and no collider of the
  building is active.

![Warehouse scene](figures/warehouse_scene.png)

*The warehouse scene: Go2 (start), the delivery box, and the staging platform with
its yellow safety band and pallets, in front of a rack aisle.*

![Warehouse scene, wide view](figures/warehouse_scene_wide.png)

**How to run.**
```bash
python scripts/view_scene.py --scene warehouse --mode gui      # warehouse, Isaac Sim window
python scripts/view_scene.py --scene warehouse --mode stream   # warehouse, watch from another computer
python scripts/view_scene.py --mode gui                        # basic scene (default)
python scripts/view_scene.py --mode headless --duration 5      # no window, prints positions
python scripts/view_scene.py --num_envs 4                      # several copies (basic scene only)
```

**Code.**
- `go2_box_climb/assets/objects.py`: box and platform for the basic scene.
- `go2_box_climb/assets/warehouse.py`: delivery box, staging platform, safety
  band, decorations, building placement.
- `go2_box_climb/assets/spawners.py`: the "cuboid physics, detailed look" spawner.
- `go2_box_climb/envs/scene/box_climb_scene.py`: the `basic` scene.
- `go2_box_climb/envs/scene/warehouse_scene.py`: the `warehouse` scene.
- `go2_box_climb/envs/scene/__init__.py`: the list of scene names and
  `get_scene_cfg_class(name)`. To add a scene, add a name here.
- `scripts/view_scene.py`: opens any scene.

### 4.2 Walking policy (PPO velocity tracker)

**What it does.** Turns a command (forward speed vx, sideways speed vy, turn rate
ωz, body height h) into 12 joint targets at 50 Hz. MPPI drives it to push the box;
the sequencer uses it to walk and stand before the jumps. Body height is a command
so the push skill can lower the robot: at h = 0.27 m the head (center about 0.21 m)
meets the box face, below its 0.25 m top. Normal walking uses h = 0.32 m.

**Observations (49).** All in the robot's body frame, no scaling:

| Inputs | Size |
| --- | --- |
| base linear velocity [m/s], angular velocity [rad/s] | 3 + 3 |
| gravity direction (tilt) | 3 |
| command vx, vy [m/s], ωz [rad/s] | 3 |
| joint angles − default pose [rad], joint velocities [rad/s] | 12 + 12 |
| previous action | 12 |
| body-height command, as (h − 0.32 m) × 20 | 1 |

**Actions (12).** Joint targets = default pose + 0.25 × action, tracked by the
PD controller (Kp 25, Kd 0.5, 200 Hz). All robot settings come from `common/`.

**Rewards.** Tracking rewards use exp(−error²/std²); the others are penalties.

| Term | Weight | Purpose |
| --- | --- | --- |
| speed (vx, vy) / turn rate tracking, std 0.25 | +2.0 / +1.0 | follow the command |
| body height tracking, std 0.04 m | +1.5 | follow h |
| trot: diagonal feet in sync | +1.0 | clean trot |
| air time (0.3 s steps while moving, feet down when standing) | +0.5 | real steps, no shuffling |
| foot clearance (foot center 0.08 m while swinging) | +0.7 | lift the feet |
| foot slip, hip angle away from default | −0.25, −0.3 | no sliding, legs under the body |
| standing: joints away from the standing pose for h | −0.5 | stand still at any height |
| standing: feet off the ground (per foot) | −1.0 | feet planted |
| vertical speed², roll/pitch rate², tilt | −2.0, −0.05, −2.5 | steady body |
| action change², joint acceleration², torque² | −0.02, −2.5e-7, −2e-4 | smooth, low effort |

The standing pose for a height h is computed with leg geometry from the robot model
(`standing_pose.py`), so standing still does not fight the height command.

**Episode end.** Trunk or head touches the ground, or 20 s.

**Commands during training.** vx ±1 m/s, vy ±0.6 m/s, ωz ±1 rad/s; 20% "stand
still"; h from 0.25 to 0.34 m (30% exactly 0.32); new commands every 5 s.

**Randomization.** Foot friction 0.4–1.25; body mass ±25%; center of mass ±5 cm;
random start pose and velocity; shoves (±0.5 m/s every 10–15 s); a steady push on
the head, up to ±40 N forward/back and ±15 N sideways, re-drawn every 2–5 s (the box
pushing back).

**Training.** PPO (rsl_rl), 4096 robots on flat ground, 24 steps per robot per
update, actor and critic MLPs 512-256-128 (ELU), learning rate 1e-3 (adaptive,
target KL 0.01), γ 0.99, λ 0.95, clip 0.2, entropy 0.01, 5 epochs × 4 mini-batches.
Two stages:

- **Stage A** (1000 iterations, about 9 min on an RTX PRO 5000): walking, without
  the height command, the steady push and the feet-planted term (its standing pose
  is the default pose); commands every 10 s, 10% "stand still".
- **Stage B** (1500 iterations, about 15 min): continues from stage A with
  everything above. The new height input starts with zero weight, so stage B
  starts from stage A's behavior.

![Stage A training](figures/walking_stage_a_training.png)
![Stage B training](figures/walking_stage_b_training.png)

**Results** (`scripts/locomotion/eval.py --stage b`, 64 robots, 6 s per case, no
pushes):

| Command | Actual | Body height |
| --- | --- | --- |
| forward 0.3 / 0.6 / 1.0 m/s | 0.30 / 0.61 / 1.00 m/s | 0.32 m |
| backward 0.5 m/s | 0.49 m/s | 0.32 m |
| sideways 0.4 m/s | 0.40 m/s | 0.32 m |
| turn 0.8 rad/s (at 0.3 m/s) | 0.79 rad/s | 0.32 m |
| forward 0.3 m/s at h 0.27 m | 0.30 m/s | 0.27 m |

- No falls. Trot with low steps (about 2 cm foot clearance): on a flat floor a
  higher swing brings no benefit, and low steps keep more feet on the ground while
  pushing.
- Standing still, from rest or right after walking, at 0.25–0.32 m: feet planted
  (off the ground ≤0.1% of the time), joints still.

**Released policy.** `policies/walking/policy.pt` (training note in
`policies/walking/README.md`), the default of `WalkingPolicy` / `WalkSkill`.
Training checkpoints (not in git): stage A
`logs/rsl_rl/go2_walk/2026-11-17_04-53-24/model_999.pt`, stage B
`logs/rsl_rl/go2_walk_push/2026-11-17_05-04-18/model_2498.pt`.

**How to run.**
```bash
python scripts/locomotion/train.py --stage a --mode headless
python scripts/locomotion/train.py --stage b --mode headless --load logs/rsl_rl/go2_walk/<run>/model_999.pt
python scripts/locomotion/eval.py --stage b --checkpoint <run>/model_2498.pt   # speed, gait, standing
python scripts/locomotion/play.py --stage b --mode gui --checkpoint <run>/model_2498.pt
python scripts/locomotion/play_keyboard.py --scene warehouse --mode gui        # drive the released policy
python scripts/plot_training.py <run>                                          # training curves
```

**Code.** `go2_box_climb/envs/locomotion/` (environment, rewards, PPO settings,
standing pose), `go2_box_climb/skills/locomotion/` (wrapper and skill, no
simulator needed), `scripts/locomotion/`.


### 4.3 Jump trajectory optimization and inverse kinematics
_Not started._

### 4.4 Jump policies (TO-guided RL and RL from scratch)

#### TO-guided jump policy (jump from tracking)

**Status.** Both jumps are trained and released in `policies/jump_from_tracking/`, each
with a training note in its `README.md`. Jump 1 (ground → box) follows the edge-clearance
reference from 4.3 (`jump_ground_to_box_edge_clearance.npz`). On a box with friction 1.0 it
succeeds in all 1024 evaluation attempts, and every success is one clean jump (see Results).
Jump 2 (box → platform) uses the same pipeline and succeeds in all 1024 attempts on the
same box. Both jumps in a row also succeed in all 1024 attempts.

**What it does.** One PPO policy per jump (ground → box, box → platform) turns the
robot's state and the jump's **reference** into 12 joint targets at 50 Hz. The
reference is the jump planned by trajectory optimization + IK (a `JumpReference`
file in `references/`): base position and orientation, joint angles and foot
contacts over time, for the ideal case (box flush, centered, square). The policy is
trained to follow it from imperfect starts and to land. After training it jumps on
its own; trajectory optimization is not run at deployment.

**Design choices.**
- *Phase clock.* The reference time is the time since the attempt started
  (`episode_length × 0.02 s`). Every episode is one attempt and starts at reference
  time 0, with the robot placed in the reference's first pose. After the reference
  ends, its last pose is held, so the policy learns to settle.
- *Anchoring.* The reference is planned for the nominal scene, but in every attempt the
  robot starts somewhere else and the box sits somewhere else. So the reference's
  horizontal path is placed in the actual scene. At the start it begins where the robot
  actually stands (shifted and turned to its start position and heading). From the
  landing on, it is placed relative to the actual landing target: the box for jump 1
  (its position and rotation), the platform for jump 2 (it never moves). In between, it
  blends smoothly from one to the other until the planned touch-down. The heading stays
  the robot's own, and heights are not moved, because they are measured from the ground.
  *Why:* the planned jump has little room on the box and in front of the platform.
  Shifting the whole jump with the start, which varies by up to 15 cm, would ask the robot
  to land off the box or into the platform.
- *Calm landing* (`landing.py`). At the end of the flight the reference stretches the
  front legs far forward, so the front feet come onto the box from above. Right after the
  planned touch-down it swings them back under the body. A policy that copies this on a clock keeps
  sweeping when its front feet touch down a little early, which looks like a kick. So,
  once a front foot is down again after the front feet were really in the air, both
  front legs are asked for the reference's **final pose** (standing on the box) instead
  of the rest of the sweep. The rear legs keep following the reference. Each front leg is
  also scored on its own (reward "front legs hold the final pose" below): one score over
  all 12 joints hardly changes when a single leg swings, so it cannot tell a calm leg
  from a kicking one.
  *Why only rewards:* a penalty that starts at the landing makes landing costly, so the
  policy learns to avoid landing. A reward that starts at the landing makes landing more
  attractive instead.
- *One real jump* (`landing.py`). A robot can also reach the box without jumping: it can
  put its front feet on the box and crawl the rear legs up after them, or hop and lunge
  onto it. So the success bonus and the landing rewards are paid only after one real
  jump: one flight from the ground straight onto the box top, every foot's first touch on
  the box top, all four feet down within 0.3 s, and no leg or body part touching anything.
  In training, an attempt that breaks this rule ends at once (see Training aids).
  Jump 2 trains with looser *landing rules* (`train.py --rules landing`): the landing
  rewards need a flight whose every first touch is on the platform top, the success bonus
  is paid for any success, and no attempt ends for breaking a rule. *Why:* a jump-2 policy
  trained with the strict rule did not learn to land (0% success, it fell after landing).
  The evaluation judges both jumps by the same shared success rule and reports the strict
  rule for each attempt.
- *Feet stay where they land* (`landing.py`). After the landing, the base-position reward
  still pulls the robot toward the plan's final position. A robot that lands a little
  short could step its front feet forward to get there. So from the robot's front landing
  on, a cost grows with how far each foot has moved from where it came down (`feet_moved`),
  and a reward pays feet that touch something and do not slide (`feet_planted`).
- *Flight look* (`train.py --flight_pose`). During the plan's flight (about 18 policy
  steps), a reward pays for body pitch and rear thigh/calf angles close to the plan's at
  the same time. The other rewards judge mostly where the body goes, so a policy could
  land well while flying differently from the plan (for example nose-down, rear legs not
  tucked). This reward is worth at most about 1.8 per attempt, a third of the success
  bonus, so it never pays to lose a success for it.
- *Left-right mirroring* (`mirror.py`). The jump is left-right symmetric: the robot, the
  reference (planned in a side view, so the left and right legs move the same way), the
  box and platform, and the random start ranges. A policy can still learn a one-sided
  habit, such as kicking with one front leg only. So PPO also trains on the mirror image
  of every sample: the same situation reflected left to right (y → −y), with the
  mirrored action. Vectors become (x, −y, z), angular velocities (−x, y, −z), the left
  and right legs swap and the hip angles change sign, and the left and right feet swap.
  `train.py` checks that the reference really is mirror-symmetric before it trains this way.
- *One observation function.* The observation is built by one Isaac-free function,
  used both in training and by the skill that runs the policy, so the two always match.
- *Placeholder.* Until the real references exist, `make_placeholder_reference.py`
  writes a smooth fake jump in the same format to the git-ignored `outputs/`: crouch,
  push off, flight, land, settle. The feet sit exactly on the start and target surfaces
  (from the leg geometry of the Go2 model). It is not physically planned; it only lets
  every part be built and checked.

**Start conditions** (every attempt, ranges from `common/constants.py`; jump 1's are the
same as the box-placement study):

| What | Jump 1 (ground → box) | Jump 2 (box → platform) |
| --- | --- | --- |
| Box gap to the platform face (to the box's nearest corner, so a rotated box never overlaps the platform) | 0–0.15 m | 6 cm, fixed |
| Box sideways offset | ±0.15 m | ±0.15 m |
| Box rotation | ±15° | none (square to the platform) |
| Robot heading, relative to the jump direction | ±10° | ±10° |
| Robot start | base 0.35–0.60 m behind the middle of the box's front face | on the box, where jump 2's plan starts (the final pose of jump 1's plan), moved along x by up to ±1 cm and sideways with the box |

The robot starts in the reference's first pose (joint angles, base height, body tilt),
standing still. *Why jump 2's start is so narrow:* the box position and the start come
from the TO part's box-position study (4.3). At 6 cm every checked case lands without a
bounce. Starting closer, the head meets the platform face while the robot crouches;
starting farther, the jump is longer than the motors can push for. Jump 2 therefore
needs jump 1 to end where its plan ends, and the push skill to leave the box 6 cm from
the platform, square to it (the team leader still has to approve this box position).

**Observations (77).** No scaling; "body frame" = the robot's current base frame.

| Inputs | Size |
| --- | --- |
| base linear velocity [m/s], angular velocity [rad/s], gravity direction (body frame) | 3 + 3 + 3 |
| joint angles − default pose [rad], joint velocities [rad/s], previous action | 12 + 12 + 12 |
| phase: time / reference duration, clipped to [0, 1] | 1 |
| reference at the next step: joint angles − default pose [rad] | 12 |
| reference at the next step: base position − current base position (body frame) [m] | 3 |
| reference at the next step: orientation relative to the current one (quaternion) | 4 |
| reference at the next step: planned foot contacts (1 = on a surface) | 4 |
| box center relative to the base (body frame) [m]; box heading relative to the robot (cos, sin) | 3 + 2 |
| platform front edge relative to the base (body frame) [m] | 3 |

"Next step" (0.02 s ahead): the action chosen now is applied until then, and the
tracking rewards compare the robot with the reference at that time.

**Actions (12).** Joint targets = default pose + 0.25 × action, PD control (Kp 25,
Kd 0.5, 200 Hz): the shared robot contract.

**Rewards** (the same for both jumps, except where the table says otherwise). Tracking
terms are exp(−error²/std²), 1 when perfect.

| Term | Weight | std | Purpose |
| --- | --- | --- | --- |
| base height | +2.0 | 0.15 m | actually jump: leave the ground, land at the right height |
| base horizontal position | +2.0 | 0.3 m | follow the path onto the actual box |
| base orientation (rotation angle) | +1.0 | 0.4 rad | keep the planned body attitude |
| joint angles (sum of the 12 squared errors; after the front landing, the front legs' target is the final pose) | +1.0 | 0.6 rad | follow the planned leg motion |
| front legs hold the final pose, after the front landing (one score per front leg, averaged) | +1.0 | 0.5 rad per leg | calm landing, each front leg on its own |
| foot contacts match the plan (fraction of feet) | +0.5 | — | take off and land on time |
| feet on the target surface (fraction), from the planned landing on | +1.0 | — | be on the box (platform) after the landing |
| feet that touch something do not slide (their horizontal speed) | +1.0 | 0.2 m/s | no sliding feet |
| feet moved from where they came down, from the robot's front landing on (jump 2: second training stage only) | −3.0 | 0.1 m | no step forward after the landing |
| flight look: body pitch and rear thigh/calf angles close to the plan, in the plan's flight (`--flight_pose`; jump 1 only) | +5.0 | 0.35 rad (pitch), 1.0 rad (rear legs) | fly like the plan |
| success (once, only after one real jump) | +250 | — | land and settle |
| fall (once) | −250 | — | avoid falls |
| action change², torque², joint acceleration², joint limits | −0.01, −2e-4, −2.5e-7, −5.0 | — | smooth, low effort |

Isaac Lab multiplies every term by 0.02 s, so the one-time success bonus and fall
penalty are worth ±5. The body's path weighs more than the joint angles and its widths
are generous: copying the leg motion while staying on the ground must not pay off, and
getting closer to the planned path must still be rewarded when the robot is far from it.

**Training aids** (training only; evaluation and playback switch them off with
`eval_mode()` and judge with the shared rules alone):
- *Early stops:* an attempt ends at once when
  - the base is more than 0.3 m from the reference (it has given up on the jump and would
    only collect tracking reward for its legs);
  - it breaks the jump rule (*One real jump* above), so it can no longer earn the success
    bonus;
  - the body's tilt (roll and pitch together, heading left out) is more than 30° away from
    the plan's at the same time (`--tilt_stop`). A plan-like jump stays within about 17°;
    a jump that skips the planned nose-up at the take-off and dives later is 52–66° off;
  - before the flight, both rear feet have been in the air while a front foot is down for
    more than 0.08 s in total (`--rear_hop_stop`). The plan keeps the rear feet down until
    the flight.

  *Why early stops:* a reward that only scores a wrong motion a bit lower still lets the
  policy keep it if it succeeds. Ending the attempt removes all its later rewards, so the
  wrong motion stops paying.
- *Starts part-way through the jump* (reference state initialization): half of the
  attempts start at a random time of the reference, in its pose and with its velocities
  (2 cm higher, so never inside the box). The policy practices the flight and the landing
  from the beginning instead of having to discover the take-off first.
- *Curriculum:* the start and box ranges below grow from the nominal values (planned
  start, box flush, centered, square, robot straight) to the full shared ranges between
  iterations 200 and 1000. The plan has little room for error, so the policy first learns
  the nominal jump.

**Episode end** (shared jump rules in `common/constants.py`, the same as the
from-scratch policy):
- *Success:* for 1.0 s without a break, the body tilt stays below 20°, the base speed
  below 0.2 m/s, and all 4 feet are on the target surface (box top or platform top):
  within 3 cm of its height and inside its outline. "All 4 feet" is this part's reading
  of the shared rule.
- *Fall:* trunk or head touches anything, or the body tilts more than 60°.
- *Time limit:* 3.0 s.

**Randomization.** Start conditions above (with the curriculum); body friction
0.4–1.25 (as in walking) and base mass ±10%. The mass range is narrower than walking's
±25%, because the TO part's MuJoCo check found the planned jump sensitive to the mass.
The ground and the platform have friction 1.0, so the feet get 0.4–1.25 there. The box's
material multiplies the two values. In training, the box friction is drawn from 0.5–2.0,
so the feet get 0.2–2.5 on the box top (the plan uses up to 0.4 there). Evaluation uses the
box's own friction: the shared 0.5 (`BOX_FRICTION`), where the feet get only 0.2–0.63, or
another value with `eval.py --stress box_friction=<level>`. The released jumps are made
for box friction 1.0 (as grippy as the ground). Making 1.0 the shared value needs the team
leader's approval.

**Training.** PPO (rsl_rl) with the walking policy's settings as the start: 4096 robots,
24 steps per robot per update, actor and critic MLPs 512-256-128 (ELU), learning rate
1e-3 (adaptive, target KL 0.01), γ 0.99, λ 0.95, clip 0.2, entropy 0.01, exploration noise
(action std) starting at 1.0, 5 epochs × 4 mini-batches. Jump 1 trains for 2000 iterations
from scratch (about 2.2 h on one A100), with the flight-look reward and the tilt and
rear-hop stops on (`train.py --flight_pose --tilt_stop --rear_hop_stop --max_iterations 2000`).
Jump 2 trains in two stages, both with the landing rules and without the flight-look
reward or the tilt and rear-hop stops: 1500 iterations from scratch, then 500 more from
that policy with the cost for feet that move after the landing (`feet_moved`) added.
*Why two stages:* after the first stage the front feet landed early and then moved about
41 cm forward on the platform, and only about 61% of the attempts succeeded. The extra
500 iterations fixed both (see Results).
Every update also uses the mirror
image of each sample (rsl_rl's symmetry data augmentation, see *Left-right mirroring*), so
it learns from twice the samples. Episodes are not started at random
lengths, because each one must begin at its own reference time. Besides the shared plots,
each run draws `plots/jump.png`: how the attempts end (success, contact fall, tilt fall,
time limit, early stop), the curriculum level, the joint and base tracking errors, and the
episode length. The training success rate includes the attempts started part-way through
the jump; the real measure is `eval.py`.

**Checks without training.** `play.py --open_loop` and `eval.py --open_loop` drive the
motors straight from the reference's joint angles, with no policy. This tests the
environment end to end, shows what the reference alone achieves, and checks the leg
kinematics (`kinematics.py`) against the simulator's foot positions.

**Results: jump 1 (ground → box).** Trained on the edge-clearance reference
`jump_ground_to_box_edge_clearance.npz` from 4.3. Final checkpoint `model_1999.pt` (run
`2026-12-05_21-41-09_v11`), released as `policies/jump_from_tracking/ground_to_box.pt`.

*Evaluation* (`eval.py`): 1024 attempts per box friction, with new random start conditions
every round, the full start and box ranges, no training aids, and the policy's mean action
(no random exploration).

| Outcome | Box friction 1.0 (what the jumps are made for) | Box friction 0.5 (today's shared value) |
| --- | --- | --- |
| Success | 100% | 78.4% |
| Tilt fall | 0% | 14.4% |
| Contact fall or time limit | 0% | 7.2% |

On a box with friction 0.5 the feet get only 0.2–0.63 friction on the box top, and about one
attempt in five fails, mostly by tipping over. The friction sweep in the stress test below
gives 64.6% at 0.5 and at least 98.5% from 0.6 up, so the jump needs a box at least that
grippy.

*Training curves.* The success rate during training stays low and almost every attempt
reaches the time limit. This is most likely because training actions include PPO's random
exploration noise: the body shakes, so it rarely stays below 0.2 m/s for a full second.
The same policy without the noise succeeds in every attempt, so `eval.py` is the measure.
Late in training the tilt and rear-hop stops end fewer than 0.1% of the attempts each, and
breaking the jump rule ends about 1.4%: the policy has learned to avoid the motions they
stop.

![Jump 1: how attempts end, curriculum level, tracking errors](figures/jump_tracking_ground_to_box_attempts.png)
![Jump 1: reward, losses, entropy, action noise, learning rate](figures/jump_tracking_ground_to_box_training.png)
![Jump 1: reward terms](figures/jump_tracking_ground_to_box_rewards.png)

*Motion check* (`eval.py --motion`, box friction 1.0, 1024 attempts). "Flight" is the plan's
flight, from its take-off to its landing:

| Measure | Policy | Plan |
| --- | --- | --- |
| Real jumps: one flight, every foot first down on the box top, all four within 0.3 s, no leg touching | 1024 of 1024 successes | – |
| Take-off speed, up / forward | 1.81 / 1.29 m/s | 1.83 / 1.32 m/s |
| Body pitch in flight: error to the plan at the same time, mean / largest | 2.7° / 9.0° | – |
| Rear thigh and calf angles in flight: error to the plan | 0.19 rad | – |
| Largest nose-down / nose-up pitch in flight | 5.8° / 42.5° | 5.7° / 34.4° |
| How high the lower rear foot passes above the box top | 23 cm | 9 cm |
| Before the planned front lift-off: both rear feet in the air | 15–27 ms | 0 ms |
| Before the planned front lift-off: how far the rear feet move forward | 8.7–13.1 cm | 0 cm |

What this means:
- *One clean jump every time.* Every success is one flight straight onto the box top, with
  no leg touching the box edge: with the edge-clearance plan, the rear calves no longer
  brush the box's near edge.
- *It flies like the plan.* The take-off speed is within 3% of the plan's, and the body
  pitch stays within 2.7° of the plan's on average during the flight.
- *Two visible differences.* The robot lifts its nose about 8° more than planned, and it
  tucks its rear legs higher, so the rear feet pass 23 cm above the box top instead of
  9 cm. Neither costs any success.
- *The rear feet still move before the take-off.* Before the front feet lift off, the rear
  feet move 9–13 cm forward, while the plan keeps them in place. Both rear feet are off the
  ground together for only 15–27 ms (about one policy step), so this is no longer a hop.

*Video check* (`play.py --video`, rendered on an L40S GPU, because the A100s cannot
render): the video shows the same clean jump as the numbers: one flight onto the box top,
no leg touching the edge, and a calm stand.

*Limits.* Simulation only, with the same start/box ranges and friction/mass
randomization as in training. The stress test below measures harder conditions.

**Stress test.** The normal evaluation uses the shared ranges and a robot that starts
standing still in the reference's first pose, centered on the box, with perfect sensing
and no disturbances. The stress test (`stress.py`) makes one of these harder at a time,
at growing levels, and measures the success rate (1024 attempts per level, evaluation
rules, box friction 1.0). It shows which condition breaks the jump first and how much
margin there is. The push comes only during the jump (crouch, take-off or flight): nobody
pushes the robot in the task, and a push during the 1 s of standing still that success
needs would only restart that second. `stress_report.py --breakdown` splits one run's
attempts by start condition, to show which condition the failures come from.

| Condition | Normal | Levels tested |
| --- | --- | --- |
| Start/box ranges widened around their nominal values (gap never below 0, start never closer than 0.35 m) | 1× | 1.25×, 1.5×, 2× |
| Robot off-center sideways on the box face (as after an imperfect push) | 0 | ±0.05, ±0.10, ±0.15 m |
| Start joint angles off the reference's first pose | 0 | ±0.05, ±0.10, ±0.20 rad |
| Robot already moving at the start (x and y) | 0 | ±0.1, ±0.2, ±0.4 m/s |
| One sudden push (velocity change in a random horizontal direction) at a random time during the jump, before the planned landing | none | 0.25, 0.5, 1.0 m/s |
| Sensor noise on the observation: × (lin. vel. 0.1 m/s, ang. vel. 0.2 rad/s, gravity 0.05, joint angle 0.01 rad, joint vel. 1.5 rad/s, box and platform position 2 cm) | 0 | 0.5×, 1×, 2× |
| Base mass range (1/level to level) | 1.1 | 1.15, 1.25, 1.4 |
| Lowest robot friction (top stays 1.25) | 0.4 | 0.3, 0.2 |
| Box friction (separate sweep, every other condition normal) | 1.0 | 0.5 to 2.0 |

*Stress-test results* (jump 1, `model_1999.pt`, 1024 attempts per setting; the normal
evaluation, with every condition at "Normal", succeeds 100%):

| Condition | Success at each level |
| --- | --- |
| Start/box ranges widened | 1.25×: 99.9%, 1.5×: 99.6%, 2×: 94.9% |
| Robot off-center sideways | 0.05 m: 100%, 0.10 m: 99.6%, 0.15 m: 99.4% |
| Start joint angles off the first pose | 0.05 rad: 100%, 0.10 rad: 100%, 0.20 rad: 100% |
| Robot already moving at the start | 0.1 m/s: 100%, 0.2 m/s: 100%, 0.4 m/s: 98.7% |
| One push during the jump | 0.25 m/s: 99.8%, 0.5 m/s: 81.7%, 1.0 m/s: 44.7% |
| Sensor noise | 0.5×: 100%, 1×: 100%, 2×: 99.8% |
| Base mass range | 1.15: 100%, 1.25: 100%, 1.4: 99.9% |
| Lowest robot friction | 0.3: 99.9%, 0.2: 97.6% |
| Box friction | 0.5: 64.6%, 0.6: 98.5%, 0.7 to 1.5: 100%, 2.0: 99.9% |

![Jump 1 stress test: success rate when one condition gets harder](figures/jump_tracking_ground_to_box_stress.png)

What this means:
- The jump does not care about a robot that starts off-center, in a slightly different
  pose or already moving, about a lighter or heavier body, about slippery feet, or about
  sensor noise: every level stays at 97.6% or more.
- The box must be grippy enough: at least 98.5% from box friction 0.6 to 2.0, but only
  64.6% at 0.5 (78.4% in the normal evaluation above).
- Pushes are the weak point. A 0.25 m/s push hardly matters (99.8%). A 0.5 m/s push fails
  18% of the attempts (10.9% falls, 7.3% time limits), and a 1.0 m/s push fails more than
  half (51.8% falls).
- Widening every start/box range to 1.5× still gives 99.6%, and 2× gives 94.9%.

*Which conditions the 2× failures come from* (`--breakdown` of the 2× run; each value is a
sixth of that condition's range, from the smallest to the largest, with all other
conditions also at 2×):

| Condition (shared range) | Success per sixth of the 2× range |
| --- | --- |
| Box gap to the platform (0–0.15 m) | 0–5 cm: 96.9%, 5–10: 97.2%, 10–15: 94.7%, 15–20: 94.8%, 20–25: 94.4%, 25–30: 91.9% |
| Box sideways offset (±0.15 m) | 0–5 cm: 96.1%, 5–10: 95.6%, 10–15: 96.8%, 15–20: 94.0%, 20–25: 97.6%, 25–30: 90.3% |
| Box rotation (±15°) | 0–5°: 98.3%, 5–10°: 98.8%, 10–15°: 98.9%, 15–20°: 95.7%, 20–25°: 92.6%, 25–30°: 84.9% |
| Robot heading (±10°) | 0–3.3°: 96.7%, 3.3–6.7°: 96.4%, 6.7–10°: 95.9%, 10–13.3°: 93.8%, 13.3–16.6°: 94.6%, 16.6–20°: 92.6% |
| Robot heading relative to the box | 0–8°: 97.9%, 8–16°: 96.5%, 16–25°: 96.2%, 25–33°: 96.9%, 33–41°: 84.8%, 41–49°: 73.5% |
| Start distance behind the box face (0.35–0.60 m) | 0.35–0.42 m: 86.6%, 0.42–0.48: 95.8%, 0.48–0.55: 97.2%, 0.55–0.62: 98.7%, 0.62–0.68: 100%, 0.68–0.75: 92.4% |

The failures are spread over all conditions: no single one causes them. Success falls
most when the box is turned by more than 25°, when the robot is turned by more than 33°
relative to the box, and when the robot starts closer than 0.42 m to the box face.
The first two are outside the shared ranges; the last one is inside them (they start at
0.35 m), but there every other condition is also doubled.

*Limits of the stress test.* Each condition is made harder alone, never several at once
(except in the widened-range rows, where all start/box ranges grow together). All of it
is at box friction 1.0, the value the released jumps are made for; the shared value is
still 0.5.

**Results: jump 2 (box → platform).** Trained on the reference `jump_box_to_platform.npz`
from 4.3 (box 6 cm from the platform face; it starts in the final pose of the edge-clearance
jump 1). Stage 1: run `2026-12-04_00-32-06_to6cm_landing` (`model_1499.pt`). Stage 2:
run `2026-12-05_11-34-14_to6cm_feetstay_ft_landing`, final checkpoint `model_1998.pt`,
released as `policies/jump_from_tracking/box_to_platform.pt`.

*Evaluation* (`eval.py`, 1024 attempts per box friction, the same rules as for jump 1):

| Policy | Box friction 1.0 | Box friction 0.5 (today's shared value) |
| --- | --- | --- |
| After stage 1 (1500 iterations, no `feet_moved` cost) | about 61% | about 61% |
| After stage 2 (the released policy) | 100% | 71.1% |

*Feet after the landing* (`eval.py --motion`, box friction 1.0): after the first stage the
front feet land early and then move about 41 cm forward on the platform. After the second
stage they move 1.5 cm on average after touch-down, about as much as they slide (1.6 cm):
the robot no longer steps after the landing, it stays where it lands.

*Training curves.* In stage 1, most early attempts end by the early stop (base more than
0.3 m from the reference). From about iteration 300 on, almost every attempt reaches the
time limit, for the same reason as in jump 1 (the exploration noise keeps the body
shaking). By the end of stage 1 the base tracking error falls from about 0.10 m to about
0.04 m, and the joint error from about 1.0 to 0.32 rad. Stage 2 starts with the full start
ranges. Adding the `feet_moved` cost unsettles the policy for its first 30 or so
iterations (base error up to 0.13 m), after which the base error settles at about
0.025 m, lower than at the end of stage 1.

![Jump 2, stage 1: how attempts end, curriculum level, tracking errors](figures/jump_tracking_box_to_platform_attempts_stage1.png)
![Jump 2, stage 1: reward, losses, entropy, action noise, learning rate](figures/jump_tracking_box_to_platform_training_stage1.png)
![Jump 2, stage 2: how attempts end, tracking errors](figures/jump_tracking_box_to_platform_attempts_stage2.png)

*Stress test* (`stress.py`, box friction 1.0, 1024 attempts per setting). The conditions
are the same as for jump 1, with two differences. Jump 2's box always sits 6 cm from the
platform, square to it, so widening the ranges only widens the box's sideways offset and
the robot heading. And instead of starting off-center on the box face, the start moves
along x, as after a jump 1 that lands short or long.

| Condition | Success |
| --- | --- |
| Start/box ranges widened 1.25× / 1.5× / 2× | 100% each |
| Start off the plan's start along x, ±2 / ±4 / ±6 cm (normal: ±1 cm) | 100 / 98.8 / 80.8% |
| Start joint angles off the first pose, 0.20 rad | 99.7% |
| Robot already moving at the start, 0.4 m/s | 100% |
| One push during the jump, 0.25 / 0.5 / 1.0 m/s | 99.7 / 94.1 / 64.5% |
| Sensor noise 2× | 98.9% |
| Base mass range 1.4 | 100% |
| Lowest robot friction 0.2 | 95.9% |
| Box friction | at least 95% from 0.6 to 2.0, 75.6% at 0.5 |

![Jump 2 stress test: success rate when one condition gets harder](figures/jump_tracking_box_to_platform_stress.png)

What this means:
- Jump 2 does not care about the start pose, a moving start, the body mass or sensor noise,
  and it handles pushes better than jump 1 (94.1% at 0.5 m/s).
- Its one sensitive condition is where it starts. The stress breakdown shows at
  least 95% success while the robot starts 0.40–0.50 m from the platform face (planned:
  0.437 m). Closer than about 0.40 m, the head hits the platform face and the jump fails.
- The box must be grippy enough, as for jump 1: at least 95% from box friction 0.6 up, but
  only 71.1–75.6% at 0.5.

*Limits.* Jump 2 is trained only with the box 6 cm from the platform and square to it,
so the push skill must leave the box exactly there.

**Results: both jumps in a row** (`chain.py`, box friction 1.0, 1024 attempts). The box
sits where jump 2 needs it (6 cm from the platform, square to it). Jump 1 runs first; jump 2
starts wherever jump 1 ended, with no reset or walking in between. 100% of the attempts end
on the platform. Jump 1 ends on average 0.1 cm from where jump 2's plan starts (5–95%:
1.2 cm closer to the platform to 1.7 cm farther), well inside the ±2 cm where jump 2 always
succeeds, because jump 2's plan starts in the final pose of jump 1's edge-clearance plan.
The video of the chain (`chain.py --video`, L40S) shows both jumps one after the other.

**How to run.**
```bash
python -m pytest -q tests/test_jump_from_tracking.py                       # fast checks, no simulator
# Every script uses the released policy's reference by default (DEFAULT_REFERENCE_FILES in reference.py);
# --reference <file.npz> picks another one, e.g. a placeholder from make_placeholder_reference.py (-> outputs/)
python scripts/jump_from_tracking/play.py --jump ground_to_box --open_loop --mode headless --duration 6
python scripts/jump_from_tracking/eval.py --jump ground_to_box --open_loop --rounds 1
python scripts/jump_from_tracking/train.py --jump ground_to_box --flight_pose --tilt_stop --rear_hop_stop \
    --max_iterations 2000 --run_name v11                                   # --max_iterations 20 for a quick check
CK=logs/rsl_rl/go2_jump_track_ground_to_box/<run>/model_1999.pt
python scripts/jump_from_tracking/eval.py --jump ground_to_box --stress box_friction=1.0 --motion --checkpoint $CK   # + motion measures
python scripts/jump_from_tracking/eval.py --jump ground_to_box --checkpoint $CK                                   # today's shared box friction 0.5
python scripts/jump_from_tracking/reference_clearance.py --jump ground_to_box   # the plan's rear knees and calves at the box edge (no simulator)
python scripts/jump_from_tracking/play.py --jump ground_to_box --stress box_friction=1.0 --mode headless --video --duration 6 --checkpoint $CK
# both jumps in a row, with the released policies (add --num_envs 16 --mode headless --video for a video)
python scripts/jump_from_tracking/chain.py --stress box_friction=1.0 --num_envs 1024 \
    --checkpoint1 policies/jump_from_tracking/ground_to_box.pt --checkpoint2 policies/jump_from_tracking/box_to_platform.pt
# stress test at box friction 1.0: one eval per setting, then the table and plot
for s in $(python scripts/jump_from_tracking/stress_report.py --plan --jump ground_to_box); do
  python scripts/jump_from_tracking/eval.py --jump ground_to_box --stress $s --stress box_friction=1.0 --checkpoint $CK
done
python scripts/jump_from_tracking/stress_report.py --dir <run>/eval/stress --base box_friction=1.0
python scripts/jump_from_tracking/stress_report.py --breakdown <run>/eval/stress/<...>_range_scale-2_<...>_trials.csv --bins 6
for f in 0.5 0.6 0.7 1.0 1.5 2.0; do   # box friction sweep
  python scripts/jump_from_tracking/eval.py --jump ground_to_box --stress box_friction=$f --checkpoint $CK
done
python scripts/jump_from_tracking/play.py --jump ground_to_box --num_envs 1 --stress push=0.5 --stress box_friction=1.0 --mode headless --video --duration 20 --checkpoint $CK
```
The same commands with `--jump box_to_platform` check jump 2 (its stress sweep moves the
start along x, `jump2_shift`, instead of `robot_lateral`). Jump 2 trains in two stages:
```bash
# stage 1 at commit ab9fcbd (before the feet_moved cost existed; later code always adds it)
python scripts/jump_from_tracking/train.py --jump box_to_platform --rules landing
# stage 2 at commit 402d84e or later, from stage 1's last checkpoint
python scripts/jump_from_tracking/train.py --jump box_to_platform --rules landing \
    --max_iterations 500 --load <stage 1 run>/model_1499.pt --run_name to6cm_feetstay_ft
```
`eval.py` writes
one shared trial-log row per attempt (`common/formats.py`) to `<run>/eval/`, plus a
summary JSON; stress runs go to `<run>/eval/stress/`, with the setting in the file names.
With `--motion` it also writes `<...>_motion.csv` (`motion_check.py`), one row per attempt:
how far the anchoring shifts the planned path, how long both rear feet are in the air
and how far they move forward before the planned front lift-off, each front leg's
joint error to the final pose after landing (mean and maximum), how long a front or rear
thigh or calf touches anything (only the feet should), and where each rear foot first
touches after the front landing (how far inside the target's near edge, and whether it is
on the target top), and how close each rear calf comes to that edge after the front
landing. That one is the shortest side-view distance from the edge to the calf's
center line (knee to foot), without the calf's thickness. It also measures each foot's slip
after the landing: from its first touch to the end of the attempt, how far it slid while
it stayed down, and how far it moved in all (more than it slid means it stepped). For the
flight it measures the take-off speed, the flight height, the body pitch and rear thigh/calf errors
to the plan during the plan's flight, the largest nose-down and nose-up pitch and how high
the rear feet pass, each next to the plan's own value. It also prints a short summary,
including how many successes are real jumps.
`reference_clearance.py` computes the same distances for the reference itself (from its
joint angles, in the nominal scene), so the plan and the policy can be compared.

**Code.**
- `go2_box_climb/envs/jump_from_tracking/`: `jump_env_cfg.py` (environment, reward
  weights), `mdp.py` (reference and start-condition command, observation, rewards,
  success termination, open-loop actions), `agents.py` (PPO), `plots.py` (jump plot),
  `stress.py` (stress-test conditions and the sweep summary, Isaac-free).
- `go2_box_climb/skills/jump/jump_from_tracking/` (Isaac-free): `reference.py`,
  `start.py`, `kinematics.py`, `checks.py`, `observation.py`, `jump_math.py`,
  `landing.py` (calm front-leg landing), `mirror.py` (left-right mirror image for training),
  `motion_check.py` (motion measures for `eval.py --motion`),
  `jump_policy.py` and `jump_skill.py` (`JumpTrackingSkill`, the `Skill` for the sequencer).
- `scripts/jump_from_tracking/`, `tests/test_jump_from_tracking.py`.

#### RL from scratch
_Not started._

### 4.5 Push skill (MPPI)
_Not started._

### 4.6 Full chain: push → jump → jump
_Not started._

### 4.7 Sequencer
_Not started._

### 4.8 Evaluation tools
_Not started._

## 5. Studies and results

### 5.1 Box placement study
_Not started._

### 5.2 Sequencer vs. fixed order
_Not started._

### 5.3 TO-guided RL vs. RL from scratch
_Not started._
