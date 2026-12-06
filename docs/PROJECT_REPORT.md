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

**Status.** Jump 1 (ground → box) is trained on the real reference from 4.3. In
simulation it succeeds in 2047 of 2048 evaluation attempts, with no falls and no
front-leg kick after landing (see Results). Jump 2 (box → platform) uses the same
pipeline and waits for its reference.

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
  *Why:* the planned jump has little room on the box (rear feet 7 cm inside its front
  edge, head 1 cm from the platform face). Shifting the whole jump with the start, which
  varies by up to 15 cm, would ask the robot to land off the box or into the platform.
- *Calm landing* (`landing.py`). At the end of the flight the reference stretches the
  front legs far forward, so the front feet come onto the box from above. Right after the
  planned touch-down it swings them back under the body (front thigh angle about 0 rad
  at landing, about 0.87 rad 0.16 s later). A policy that copies this on a clock keeps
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

**Start conditions** (every attempt, ranges from `common/constants.py`, the same as
the box-placement study):

| What | Range |
| --- | --- |
| Box gap to the platform face (to the box's nearest corner, so a rotated box never overlaps the platform) | 0–0.15 m |
| Box sideways offset / rotation | ±0.15 m / ±15° |
| Robot heading: jump 1 relative to +x (the jump direction); jump 2 relative to the box (so all feet stay on a rotated box) | ±10° |
| Jump 1: base behind the middle of the box's front face | 0.35–0.60 m |
| Jump 2: base on the box, where the reference starts relative to the box | — |

The robot starts in the reference's first pose (joint angles, base height, body tilt),
standing still.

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

**Rewards** (the values of the trained jump-1 policy). Tracking terms are
exp(−error²/std²), 1 when perfect.

| Term | Weight | std | Purpose |
| --- | --- | --- | --- |
| base height | +2.0 | 0.15 m | actually jump: leave the ground, land at the right height |
| base horizontal position | +2.0 | 0.3 m | follow the path onto the actual box |
| base orientation (rotation angle) | +1.0 | 0.4 rad | keep the planned body attitude |
| joint angles (sum of the 12 squared errors; after the front landing, the front legs' target is the final pose) | +1.0 | 0.6 rad | follow the planned leg motion |
| front legs hold the final pose, after the front landing (one score per front leg, averaged) | +1.0 | 0.5 rad per leg | calm landing, each front leg on its own |
| foot contacts match the plan (fraction of feet) | +0.5 | — | take off and land on time |
| feet on the target surface (fraction), from the planned landing on | +1.0 | — | be on the box (platform) after the landing |
| success (once) | +250 | — | land and settle |
| fall (once) | −250 | — | avoid falls |
| action change², torque², joint acceleration², joint limits | −0.01, −2e-4, −2.5e-7, −5.0 | — | smooth, low effort |

Isaac Lab multiplies every term by 0.02 s, so the one-time success bonus and fall
penalty are worth ±5. The body's path weighs more than the joint angles and its widths
are generous: copying the leg motion while staying on the ground must not pay off, and
getting closer to the planned path must still be rewarded when the robot is far from it.

**Training aids** (training only; evaluation and playback switch them off with
`eval_mode()` and judge with the shared rules alone):
- *Early stop:* an attempt ends when the base is more than 0.3 m from the reference.
  An attempt that has given up on the jump ends at once instead of collecting tracking
  reward for its legs.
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
The ground and the platform have friction 1.0, so the feet get 0.4–1.25 there. The box
has friction 0.5 (shared contract) and its material multiplies the two values, so the feet
get only 0.2–0.63 on the box top. `eval.py --stress box_friction=<level>` evaluates with a
grippier box (feet on the box: robot friction × level).

**Training.** PPO (rsl_rl) with the walking policy's settings as the start: 4096 robots,
24 steps per robot per update, actor and critic MLPs 512-256-128 (ELU), learning rate
1e-3 (adaptive, target KL 0.01), γ 0.99, λ 0.95, clip 0.2, entropy 0.01, 5 epochs × 4
mini-batches, 1500 iterations (about 1.6 h on one A100). Every update also uses the mirror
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

**Results: jump 1 (ground → box).** Trained on the reference `jump_ground_to_box.npz`
from 4.3, final checkpoint `model_1499.pt` (run `2026-11-29_19-35-02_full_v5`).

*Evaluation* (`eval.py`): two evaluations of 1024 attempts each (4 rounds × 256 robots,
new random start conditions every round), full start and box ranges, no training aids,
and the policy's mean action (no random exploration).

| Outcome | Evaluation 1 | Evaluation 2 |
| --- | --- | --- |
| Success | 99.9% | 100% |
| Fall (contact or tilt) | 0% | 0% |
| Time limit | 0.1% (1 attempt) | 0% |

*Training curves.* During training the success rate stays below 1% and almost every
attempt reaches the time limit. This is most likely because training actions include
PPO's random exploration noise: the body shakes, so it rarely stays below 0.2 m/s for a
full second. The same policy without the noise succeeds in almost every attempt, so
`eval.py` is the measure. At the end of training the base is 3.4 cm from the reference on
average and the joint error is 0.38 rad (length of the 12-joint error vector, about
0.11 rad per joint), both measured with the exploration noise on. The symmetry loss stays
small (0.007 at the end). It measures how far the policy's action in the mirrored
situation is from the mirrored action, so a small value means the policy acts the same
to both sides.

![Jump 1: how attempts end, curriculum level, tracking errors](figures/jump_tracking_ground_to_box_attempts.png)
![Jump 1: reward, losses, entropy, action noise, learning rate](figures/jump_tracking_ground_to_box_training.png)
![Jump 1: reward terms](figures/jump_tracking_ground_to_box_rewards.png)

*Motion check* (`eval.py --motion`, the two evaluations above; each row names the
evaluation it comes from):

| Measure | Result |
| --- | --- |
| Front legs after landing: joint error to the final pose, mean and largest per attempt (averaged over the attempts; evaluation 1) | left 0.10 and 0.22 rad, right 0.11 and 0.23 rad |
| Kicks: a front leg more than 0.8 rad from the final pose after landing (evaluations 1 and 2) | 0 of 1024 in each, on either leg |
| A thigh or calf touches anything (evaluation 2) | front legs: 0 of 1024 attempts; rear legs: 766 of 1024, about 57 ms each |
| Rear feet at their first touch after the front landing (evaluation 2) | on average 5.4 cm inside the box's near edge (plan: 7 cm); 2043 of 2048 on the box top, 5 short of the edge |
| Rear feet before the planned front lift-off (evaluation 1) | both in the air for 74–125 ms, 18–26 cm forward (plan: on the ground) |

The 0.8 rad kick threshold lies between a calm leg (largest error about 0.2–0.4 rad,
mostly the touch-down itself) and a leg that swings forward after landing (about 1.2 rad).

What this means:
- *Calm, symmetric landing.* Both front legs land and stay in the final pose, the left
  and right legs alike. Their largest error after landing is about 0.2 rad, far below
  the kick threshold. With 0 kicks in 1024 attempts, the chance of a kick in one
  attempt is below about 0.3% (95% confidence).
- *A short hop before the take-off.* The reference keeps the rear feet on the ground
  until the flight, but the policy makes a quick hop that brings them 18–26 cm closer to
  the box first. It happens even when the anchoring hardly moves the path (21 cm for
  shifts within ±5 cm), and it grows with the forward shift (correlation 0.97 between
  the shift and the distance). So it is the policy's own way of starting the jump closer
  to the box. It is quick and does not cost any success.
- *A brief rear-calf touch.* In 3 of 4 attempts a rear calf brushes the box's near edge
  for about 57 ms right after touch-down; the robot then stands with all four feet on
  the box. The cause is the plan's tight landing, which the policy's small landing error
  then uses up. The Go2's rear knees point backwards. In the reference the rear feet land
  7.2 cm inside the near edge, while the rear knees hang 14 cm behind it and only 3.5–4.5 cm
  above the box top, so each rear calf lies almost flat across the edge.
  - *Plan* (`reference_clearance.py`): the calf's center line passes only 2.6–3.2 cm from
    the edge during the first 0.12 s after the landing.
  - *Policy* (`eval.py --motion`): it lands the rear feet about 2 cm closer to the edge
    (5.4 cm inside), and the calf's center line comes within 0.4 cm of the edge on average.
    It is 0.1 cm in the attempts with a touch and 1.0 cm in those without, so a calf touches
    once its center line is within about 1 cm (about the calf's radius).

  The plan therefore leaves only about 1.5 cm of free space, less than the policy's landing
  error. Removing the touch needs more room in the reference (4.3): rear feet further inside
  the box, or rear legs folded less so the knees stay higher.

*Video check* (`play.py --video`, rendered on an L40S GPU, because the A100s cannot
render): the robot lands on the box, a rear calf briefly touches the box's near edge,
and the robot then settles with all four feet on the box.

*Limits.* Simulation only, with the same start/box ranges and friction/mass
randomization as in training. The stress test below measures harder conditions.

**Stress test.** The normal evaluation uses the shared ranges and a robot that starts
standing still in the reference's first pose, centered on the box, with perfect sensing
and no disturbances. The stress test (`stress.py`) makes one of these harder at a time,
at growing levels, and measures the success rate (1024 attempts per level, evaluation
rules). It shows which condition breaks the jump first and how much margin there is.
The push comes only during the jump (crouch, take-off or flight): nobody pushes the robot
in the task, and a push during the 1 s of standing still that success needs would only
restart that second. `stress_report.py --breakdown` splits one run's attempts by start
condition, to show which condition the failures come from.

| Condition | Normal | Levels tested |
| --- | --- | --- |
| Start/box ranges widened around their nominal values (gap never below 0, start never closer than 0.35 m) | 1× | 1.25×, 1.5×, 2× |
| Robot off-center sideways on the box face (as after an imperfect push) | 0 | ±0.05, ±0.10, ±0.15 m |
| Start joint angles off the reference's first pose | 0 | ±0.05, ±0.10, ±0.20 rad |
| Robot already moving at the start (x and y) | 0 | ±0.1, ±0.2, ±0.4 m/s |
| One sudden push (velocity change in a random horizontal direction) at a random time during the jump, before the planned landing | none | 0.25, 0.5, 1.0 m/s |
| Sensor noise on the observation: × (lin. vel. 0.1 m/s, ang. vel. 0.2 rad/s, gravity 0.05, joint angle 0.01 rad, joint vel. 1.5 rad/s, box and platform position 2 cm) | 0 | 0.5×, 1×, 2× |
| Base mass range (1/level to level) | 1.1 | 1.15, 1.25, 1.4 |
| Lowest friction (top stays 1.25) | 0.4 | 0.3, 0.2 |

*Stress-test results* (jump 1, `model_1499.pt`, 1024 attempts per setting; the normal
evaluation, with every condition at "Normal", succeeds 100%):

| Condition | Success at each level |
| --- | --- |
| Start/box ranges widened | 1.25×: 99.7%, 1.5×: 95.8%, 2×: 73.9% |
| Robot off-center sideways | 0.05 m: 100%, 0.10 m: 100%, 0.15 m: 99.2% |
| Start joint angles off the first pose | 0.05 rad: 100%, 0.10 rad: 100%, 0.20 rad: 99.8% |
| Robot already moving at the start | 0.1 m/s: 99.8%, 0.2 m/s: 100%, 0.4 m/s: 99.5% |
| One push during the jump | 0.25 m/s: 99.7%, 0.5 m/s: 98.3%, 1.0 m/s: 52.4% |
| Sensor noise | 0.5×: 99.9%, 1×: 99.9%, 2×: 96.7% |
| Base mass range | 1.15: 100%, 1.25: 100%, 1.4: 100% |
| Lowest friction | 0.3: 99.7%, 0.2: 99.8% |

![Jump 1 stress test: success rate when one condition gets harder](figures/jump_tracking_ground_to_box_stress.png)

What this means:
- The jump does not care about a robot that starts off-center, in a slightly different
  pose or already moving, about a lighter or heavier body, or about slippery feet: every
  level stays at 99% or more.
- Sensor noise at the level used by Isaac Lab's walking tasks (1×) does not matter. At
  2× the success drops to 96.7%, mostly by the time limit: the noisy actions make the
  robot shake, so it rarely stands still for the full second.
- Pushes up to 0.5 m/s during the jump hardly matter (98.3%). A 1.0 m/s push fails about
  half the attempts: 28% falls and 19% time limits.
- Widening the start/box ranges to 1.5× still gives 95.8%, and 2× gives 73.9%.

*Which conditions the 2× failures come from* (`--breakdown` of the 2× run; each row is
a quarter of that condition's values, with all other conditions also at 2×):

| Condition (shared range) | Success, from the smallest to the largest quarter |
| --- | --- |
| Box gap to the platform (0–0.15 m) | 0–0.075 m: 98.0%, 0.075–0.15 m: 96.5%, 0.15–0.22 m: 75.2%, 0.22–0.30 m: 27.3% |
| Box rotation (±15°) | 0–7.5°: 90.6%, 7.5–15°: 81.1%, 15–22.5°: 71.5%, 22.5–30°: 53.9% |
| Box sideways offset, robot heading, start distance | 70–78% in every quarter |

The failures come from two conditions outside the shared ranges: a box more than
0.15 m from the platform, and a box turned by more than 15°. While the gap stays inside
its shared range, the jump succeeds 96.5–98% even with every other condition at 2×.
Sideways offset, robot heading and start distance make no difference.

*Limits of the stress test.* Each condition is made harder alone, never several at once
(except in the widened-range rows, where all start/box ranges grow together). The jump
is only robust inside the gap and rotation ranges it was trained on, so a push skill
that leaves the box farther than 0.15 m from the platform or turned by more than 15°
needs a jump trained on wider ranges.

**How to run.**
```bash
python -m pytest -q tests/test_jump_from_tracking.py                       # fast checks, no simulator
python scripts/jump_from_tracking/make_placeholder_reference.py            # placeholder references -> outputs/
REF=outputs/jump_from_tracking/placeholder_jump_ground_to_box.npz          # omit --reference once references/ has the real file
python scripts/jump_from_tracking/play.py --jump ground_to_box --open_loop --mode headless --duration 6 --reference $REF
python scripts/jump_from_tracking/eval.py --jump ground_to_box --open_loop --rounds 1 --reference $REF
python scripts/jump_from_tracking/train.py --jump ground_to_box --reference $REF       # --max_iterations 20 for a quick check
python scripts/jump_from_tracking/eval.py --jump ground_to_box --reference $REF --checkpoint logs/rsl_rl/go2_jump_track_ground_to_box/<run>/model_1499.pt
python scripts/jump_from_tracking/eval.py --jump ground_to_box --reference $REF --motion --checkpoint <run>/model_1499.pt   # + motion measures
python scripts/jump_from_tracking/reference_clearance.py --jump ground_to_box --reference $REF   # the plan's rear knees and calves at the box edge (no simulator)
python scripts/jump_from_tracking/play.py --jump ground_to_box --reference $REF --mode headless --video --duration 6 --checkpoint <run>/model_1499.pt
# stress test: one eval per setting, then the table and plot
for s in $(python scripts/jump_from_tracking/stress_report.py --plan); do
  python scripts/jump_from_tracking/eval.py --jump ground_to_box --reference $REF --num_envs 512 --rounds 2 --stress $s --checkpoint <run>/model_1499.pt
done
python scripts/jump_from_tracking/stress_report.py --dir <run>/eval/stress
python scripts/jump_from_tracking/stress_report.py --breakdown <run>/eval/stress/<...>_range_scale-2_<...>_trials.csv
python scripts/jump_from_tracking/play.py --jump ground_to_box --reference $REF --num_envs 1 --stress push=0.5 --mode headless --video --duration 20 --checkpoint <run>/model_1499.pt
```
The same commands with `--jump box_to_platform` train and check jump 2. `eval.py` writes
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
it stayed down, and how far it moved in all (more than it slid means it stepped). It also
prints a short summary.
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
