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
| `go2_box_climb/common/` | **Shared contracts** (Isaac-free): robot settings, scene geometry, state, skill interface, file formats |
| `go2_box_climb/utils/launch.py` | Starts Isaac Sim in `headless`, `gui` or `stream` mode |
| `go2_box_climb/utils/runs.py` | Where training runs are saved (`logs/rsl_rl/...` at the repository root) |
| `go2_box_climb/utils/training_plots.py` | Draws training curves (PNG) from a run's TensorBoard log; redrawn live during training |
| `go2_box_climb/assets/` | Robot, box and platform configurations; `warehouse.py` holds the warehouse look (delivery box, staging platform, decorations, building) and `spawners.py` the "cuboid physics, detailed look" spawner |
| `go2_box_climb/envs/scene/` | The shared scenes, picked with `--scene`: `basic` (plain floor; jump training) and `warehouse` (final test world) |
| `go2_box_climb/envs/locomotion/` | Walking training task: environment (stage A walking, stage B + steady push), PPO settings, push force and its ramp |
| `go2_box_climb/envs/jump_from_tracking/` | Training env of the TO-guided jump policy (basic scene) _(empty for now)_ |
| `go2_box_climb/envs/jump_from_scratch/` | Training env of the from-scratch jump policy (basic scene) _(empty for now)_ |
| `go2_box_climb/skills/locomotion/` | Runs the walking policy without the simulator: `WalkingPolicy` (command + state → joint actions), `WalkSkill` |
| `go2_box_climb/skills/push_mppi/` | MPPI push skill (no simulator needed): planar robot-box model, cost, walking-distance field, MPPI planner, Dubins box path, `PushMPPISkill` and its two presets (`mppi_planner`, `mppi_only`) |
| `go2_box_climb/skills/jump/` | Jump skills: `to/` (trajectory optimization + IK, run once offline → reference files), `jump_from_tracking/`, `jump_from_scratch/` (run the trained jump policies) _(empty for now)_ |
| `go2_box_climb/sequencer/` | Value-based sequencer _(empty for now)_ |
| `go2_box_climb/eval/` | Trial runner and logging for the studies, including the one jump evaluation that compares both jump policies _(empty for now)_ |
| `scripts/` | Runnable programs: `view_scene.py`; `plot_training.py` (plot or compare runs); `locomotion/train.py`, `play.py`, `eval.py`, `play_keyboard.py` (walking policy); `push_mppi/run_push.py` (run and evaluate the push skill in Isaac Sim), `push_mppi/scenarios.py` (the test scenarios: box start, goal, area, platform, timeout), `push_mppi/debug_viz.py` (debug markers for `run_push.py --debug_viz`), `push_mppi/hesitation.py` (stall diagnosis for `run_push.py`), `push_mppi/run_study.py` (parallel study: `mppi_planner` vs `mppi_only`) and `push_mppi/STUDY_COMMANDS.md` (its commands) |
| `tests/` | Fast tests that do not need the simulator (`pytest`) |
| `policies/` | Released policies — the only model files kept in git. `walking/policy.pt` (+ `README.md` training note) is the walking policy |
| `references/` | Jump reference trajectories from trajectory optimization (`jump_ground_to_box.npz`, `jump_box_to_platform.npz`), computed once offline; committed like the policies _(empty for now)_ |
| `logs/`, `outputs/` | Training/run output — ignored by git, never pushed |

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

**How to test.** `python -m pytest -q` checks the contracts (6 tests).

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
_Not started._

### 4.5 Push skill (MPPI)

**What it does.** Pushes the box to a **goal pose** (x, y, yaw), then stands still. In
the full task the goal is the default one: flush against the platform face (box center
at x = 1.7 m, y = 0, square to the platform), where the two jumps expect it. Any other
goal can be given (`PushConfig.goal` or `set_target((x, y, yaw))`), for example on open
floor. The box is square (0.6 × 0.6 m), so **any of its four sides may be pushed** and
box yaw errors are taken modulo 90°. The skill does not move the legs itself: it plans
walking commands (vx, vy, ωz) and the walking policy (4.2) turns them into joint targets.

**Two configurations.** The skill comes in two named settings (presets, `PRESETS` in
`push_skill.py`; `run_push.py --preset NAME`):

| Preset | Idea | Robot's way to the push point | Box path |
| --- | --- | --- | --- |
| `mppi_planner` (**default**) | MPPI helped by two planners | walking-distance field around the box (Dijkstra) | Dubins path, MPPI follows a moving target on it |
| `mppi_only` (baseline) | MPPI alone, no planner | straight line to the push point | straight at the goal |

Both share the same MPPI, planar model, end rules and most of the cost; they differ in the
approach distance, the walking direction, the box path and a few weights (table under *Cost*).
`PushConfig()` gives `mppi_planner`, so the full task uses it.

**Platform switch.** `PushConfig.platform` (on by default) tells the planner whether the
platform is there. Off (open floor): the planar model has no wall, and the cost has no
platform term. In `run_push.py` each test scenario sets it (on for A–E, off for S1–S8).

**Method: MPPI.** MPPI (Model Predictive Path Integral control) is a sampling-based
form of MPC (model predictive control: plan a short future, apply only the first
step, plan again). Every 0.1 s it:

1. takes the current plan (30 steps of (vx, vy, ωz) = 3 s), warm-started from the
   last replan (shifted one step);
2. makes K = 512 noisy copies of it (Gaussian noise, std 0.15 m/s, 0.1 m/s,
   0.3 rad/s), clipped to the allowed commands; copy 0 is the plan itself;
3. simulates every copy on a simple planar model and adds up its cost S;
4. averages the copies with weights exp(−(S − min S)/λ), λ = 1: cheap futures
   count much more;
5. sends the first command and holds it until the next replan (5 policy steps).

One replan takes about 45 ms (`mppi_planner`, including the ~8 ms field build) or 31 ms
(`mppi_only`, no field) on the CPU (numpy, all K rollouts at once), inside the 0.1 s budget. The 3 s horizon
is long enough to "see" walking around the box to another side.

**Why MPPI on a simple model.** Box contact is hard to differentiate (contact on/off,
corners), and MPPI needs no gradients: it only has to *simulate* candidates. A
planar model is fast enough to simulate 512 × 30 steps every 0.1 s, and the walking
policy already hides the leg dynamics, so the planner only reasons about where the
body and the box go.

**Planar model** (`model.py`). State [robot x, y, yaw, box x, y, yaw]:

- Robot: holonomic (can move in any direction); the body-frame command is rotated
  into the world frame and integrated. This works because the walking policy tracks
  slow commands closely.
- Contact: a single "head point" 0.338 m ahead of the base. This is the head frame read
  from the Go2 USD (0.293 m, via `go2_geometry()`) plus `contact_margin` = 0.045 m for the
  head's collision shape, found in simulation. Only this point pushes the box.
- Body: a rectangle around the base, rotated with the robot's yaw, that covers the body and
  legs (`body_box()` in `push_skill.py`; hip and thigh sizes from `go2_geometry()`):

  | Edge | Position (base frame) | Value |
  | --- | --- | --- |
  | front | +(hip x 0.193 + `body_front_margin` 0.05) | +0.243 m |
  | rear | −(hip x 0.193 + `body_rear_margin` 0.20) | −0.393 m |
  | sides | ±(hip y 0.047 + thigh offset 0.096 + `body_side_margin` 0.05) | ±0.193 m |

  The rear margin is larger because the hind legs reach further back. The head point
  (0.338 m) stays 9.5 cm ahead of the front edge. The body does not push the box; it is
  only used by the `body` cost.
- Push: when the head point is inside the box outline, the robot pushes the side it is
  nearest to. The box slides along that side's inward normal by the same amount. An
  off-center push also turns it: Δyaw = −d·p / (c² + d²), with d the offset from the side
  center, p the push distance and c the box's radius of gyration. A push through the
  center only moves the box; a push near a corner mostly turns it.
- Wall (platform on only): the box's front-most point cannot pass the platform face
  (x = 2.0 m); a crooked box pressed against the wall straightens toward the nearest
  multiple of 90°.
- The head cannot go into the box from any side.

**Box path: the target pose.** The goal terms of the cost measure errors from a **target
pose**:

- `mppi_only` (`path_mode` "direct"): the target is the goal itself.
- `mppi_planner` (`path_mode` "dubins", `path_planner.py`): a **Dubins path** for the box is
  planned once at the start (the shortest path between two poses with a smallest turning
  radius, here ρ = 0.59 m = 1.2 × the tightest turn the planar model can make). The 16
  combinations of start side × goal side (the box is square) are scored by path length +
  the robot's distance to the first push point, and the best is kept. The target is a
  "carrot" 0.4 m ahead of the box's closest point on the path. The path is replanned when the
  box drifts more than 10 cm from it (a new side pair only if it is ≥ 20 % better). Within
  0.5 m of the goal there is no replanning, and near the path's end the carrot is the goal.

**Goal frame and blend.** Errors near the target are measured in its own axes:
e = R(−target yaw)(box xy − target xy) = (e1, e2), e_long = max(\|e1\|, \|e2\|) (distance along
the axis the box is mostly off on), e_lat = min(\|e1\|, \|e2\|) (distance off that axis).
The **blend** s = exp(−e_long / 0.5 m) goes smoothly from 0 far from the target to 1 at it.
Several terms are weighted by s or (1 − s), so nothing switches on or off suddenly.
The **lane** a is the target axis with the larger \|e_k\|, pointing toward the target: close
to it, the box should be on one of the axes (e_lat = 0) and pushed straight along it.

**Push direction and push point ("shopping cart" rule).** To move a box in some direction,
stand on the opposite side and push. At every predicted state the push direction is
d = normalize((1 − s)·u + s·a), with u the unit vector from the box to the target: far away
it points at the target, close to it along the lane. d is always defined (at the target,
u = a; on an exact tie the target's x axis is used). The **push point** p* is where the line
from the box center along −d leaves the box outline (0.30 m from the center through a side,
up to 0.42 m through a corner). There is always a push point, also at the goal.

**Approach distance W and walking direction r.** The approach term pulls the head to the
push point; the heading term (below) makes the robot face its walking direction while it walks.

- `mppi_planner` (`approach_mode` "field"): the **walking-distance field**
  (`distance_field.py`). A straight line from the head to the push point goes *through* the
  box when the push point is on the far side, so the planner uses the walking distance around
  the obstacles. At every replan it builds a map of it on a grid:
  1. A square grid, 6 × 6 m, cell 5 cm (`field_size`, `field_cell`), centered between the
     head and the box.
  2. Blocked cells: the box and (platform on) the platform, both grown by the body
     half-width (0.19 m) + `field_margin` (−0.07 m), so by 0.12 m. The margin is negative so
     the route may pass close to the box; the `body` cost keeps the body out of the box.
  3. Target: the **pre-push point** p_pre = p* − 0.15 m·d (`field_standoff`), just behind the
     push point. A free "push lane" (half-width 0.10 m) is cut through the grown box from
     p_pre straight to the push point.
  4. Dijkstra's algorithm (shortest paths on a graph; `scipy`) from p_pre over the free
     cells, 8 neighbours per cell, no cutting of blocked corners. Cells in the grown band
     still get a value (the walk out of the band, then the free route), so the cost stays
     finite and smooth. Values between cells are read by bilinear interpolation.

  W = field(head) + 0.15 m, or the straight distance \|head − p*\| once the head is within
  0.20 m of the push point (pushing: the box moves during the rollout, but the field was
  built for the box at the start of the plan). The **walking direction** r is the field's
  downhill direction at the head (toward the lower neighbouring cell), which leads around
  the box. One build takes about 8 ms.
- `mppi_only` (`approach_mode` "straight"): W = \|head − p*\| everywhere, and r = the unit
  vector from the head to p_pre (= p* − 0.15 m·d). No field is built (the planner keeps only
  p_pre, `StraightGuide`). Nothing tells the robot to go around the box; only the `body` cost
  and MPPI's random samples find a way around it.

**Readiness and near-goal relax.** Two smooth 0-to-1 weights, used by several terms:

- **Readiness** g = clip((0.40 m − W) / (0.40 m − 0.20 m), 0, 1) (`gate_far`, `gate_near`):
  0 while the robot walks to the push point, 1 once the head is within 0.20 m of it (ready
  to push).
- **Near-goal relax** n = clip((0.40 m − e_box) / (0.40 m − 0.15 m), 0, 1) (`relax_far`,
  `relax_near`), e_box = distance from the box center to the target: 0 far away, 1 with the
  box within 0.15 m. Close to the goal the robot must make small corrections from any side,
  so the walking rules below are switched off there.

**Controls.** (vx, vy, ωz) only, clipped to vx −0.3…0.4 m/s, vy ±0.3 m/s,
ωz ±0.6 rad/s (inside the walking policy's training range; slow, so the policy tracks
them well). Body height h is not planned: it is the push height 0.27 m (low, so the head
hits the box face below its top) for the whole skill, from the first step.

**Cost** (`cost.py`; plain weights in `CostWeights`, preset values in `PushConfig`; SI units).
The running cost is summed over the 30 steps, and the terminal cost is added once for the last
predicted state. The box is square, so every box yaw error is taken modulo 90° (wrap90, in ±45°).
C_box = `box_pos` + `aim` + `yaw` + `line` (the four goal terms), C_box(0) its value at the start
state of the plan.

| Term | Formula (plain words) | `mppi_planner` | `mppi_only` |
| --- | --- | --- | --- |
| *Running cost (every step)* | | | |
| `box_pos` | e² + \|e\|, e = distance from box center to target center [m]; the linear part keeps pulling when only a few cm off | 50; 20 | 50; 20 |
| `aim` | (1 − s)·wrap90(box yaw − angle of d)² [rad²]: far away, point a box side along the push direction | 20 | 20 |
| `yaw` | s·wrap90(box yaw − target yaw)² [rad²]: close by, turn to the target yaw | 40 | 40 |
| `line` | s·e_lat² [m²]: close by, get onto one of the target's axes | 50 | 50 |
| `gate` | (1 − g)(1 − n)·max(0, C_box(0) − C_box): while not ready, moving the box closer earns nothing (no "poking" the box on the way to the push point) | 1 | 1 |
| `approach` | W [m] | 15, fades to 5 as n → 1 | 5 |
| `heading` | wrap(robot yaw − angle of h)² [rad²], h = normalize((1 − b)·r + b·d), b = max(g, n): face the walking direction while walking, the push direction once ready or near the goal | 15, fades to 5 as n → 1 | 5 |
| `box_speed` | (box speed)² [m²/s²], only with the box center within 3 cm of the goal: arrive gently | 5 | 5 |
| `effort` | vx², vy², ωz² | 0.5, 0.5, 0.3 | 0.5, 0.5, 0.3 |
| `smooth` | (change of command between steps)² | 2 | 2 |
| `platform` | 1 if the head is at or past the platform face (platform on only) | 1000 | 1000 |
| `body` | δ² [m²], δ = overlap depth of the body rectangle with the box grown by c·(1 − g): while walking, the body keeps c of extra room | 1000, c = 0.10 m (fades to 0 as n → 1) | 1000, c = 0.08 m |
| *Terminal cost (last state only)* | | | |
| `terminal` | 50·C_box + 50·(1 − g)(1 − n)·max(0, C_box(0) − C_box) + M·(approach weight)·W | M = 50, fades to 0 as n → 1 | M = 0 |

"Fades as n → 1" (`relax_weights`, `mppi_planner` only): the strong walking weights are
blended back to the plain values with the near-goal weight n, so for the final corrections the
cost is the same simple cost as far from any walk. Why the presets differ in weights: a strong
pull along the walking distance is safe in `mppi_planner`, because the field's route goes
around the box. The same pull along a straight line (`mppi_only`) would press the robot into
the box, so the baseline keeps the pull weak and lets MPPI's samples find the way around.

The running cost also returns each term separately; `run_push.py` logs them every step.
The weights were tuned on the planar model and checked in Isaac Sim.

**Body overlap** (`model.body_overlap`). The overlap depth δ of the body rectangle and the
(grown) box square comes from the separating axis test: for each of the 4 edge normals n (the
robot's x and y axes, the box's x and y axes), o(n) = ρ_robot(n) + ρ_box(n) − \|(box center −
robot center)·n\|, with ρ(n) = half-length·\|n·x′\| + half-width·\|n·y′\| the shape's
half-extent along n. δ = min over the 4 normals of o(n); the shapes overlap only if δ > 0,
and then δ is the smallest move that would separate them.

**Hold mode and end of the skill** (`PushMonitor` in `push_skill.py`; all thresholds in
`PushConfig`). Errors vs the goal: position error = distance from box center to goal
center, yaw error = wrap90(box yaw − goal yaw).

- **Tolerance:** position error ≤ 5 cm and \|yaw error\| ≤ 5° (`tol_pos`, `tol_yaw`). One
  tolerance is used for both hold mode and success.
- **Hold mode.** While the box is within the tolerance, MPPI stops and the robot is
  commanded to stand still (zero velocity, push height). If the box leaves the tolerance,
  MPPI takes over again with a fresh plan.
- **Still** means: box speed < 1 cm/s, robot base speed < 0.05 m/s and \|yaw rate\| < 0.1 rad/s.

| End reason | Result | When |
| --- | --- | --- |
| `success` | SUCCESS | box within the tolerance (5 cm, 5°) and still, for 1 s in a row |
| `stuck` | FAILURE | box outside the tolerance and still, for 3 s in a row |
| `no_contact` | FAILURE | the head has not touched the box after 40 s |
| `fell` | FAILURE | the robot fell (same check as the walking skill) |
| `timeout` | FAILURE | none of the above after the scenario's timeout (40 s by default; `run_push.py` takes it from the scenario: 45 s on open floor, 60 s for S2, S3, S4) |

The robot's orientation does not matter for success. The tolerance is provisional until
the box placement study (5.1) shows what the jumps really need. `PushMonitor` works on
plain numbers, so its rules are unit-tested without the simulator.

**Randomization.** None inside the skill. Test start poses and goals are set by the
scripts (scenarios below). Each episode uses its own MPPI noise seed.

**Test scenarios** (`scripts/push_mppi/scenarios.py`; box start → goal, as x [m], y [m],
yaw [°]). They are only for testing; the skill does not know about them. Each scenario
holds everything a run needs: box start, goal, area, platform on/off and timeout, so
`run_push.py` only needs `--scenario NAME`.

- *Platform scenarios* (area "normal", platform on, timeout 40 s, default goal (1.7, 0, 0°),
  robot at its normal start): A (1.0, 0, 0°), B (1.4, 0, 60°), C (1.0, 0, 45°),
  D (1.3, 0.10, 0°), E (1.1, 2.40, 0°).
- *Open-floor scenarios* (area "open", platform off): in Isaac Sim the scene loads as usual;
  after each reset the robot and the box are teleported to an empty part of the floor around
  the **area origin** (−5, 0) (env frame). Poses are relative to that origin, with the robot
  at (0, 0) facing +x. On teleport the robot gets zero velocity and the default standing joint
  pose, and stands still for 0.5 s before the push starts. Before a run, every robot start, box
  start and goal is checked to be more than 1 m from the platform (the closest is S2's goal,
  2.7 m); during the run the distance is checked every step and logged.
  `python scripts/push_mppi/scenarios.py` prints these checks for every open-floor scenario.

*Study scenarios S1–S8* (timeout 45 s; S2, S3, S4 60 s): different push layouts, used to
compare the two presets. Groups: walk-around (S3, S4), big turns (S1, S8), long / close (S2,
S7), sideways (S5, S6).

| Name | Box start | Goal | What it tests |
| --- | --- | --- | --- |
| S1 | (1.0, 0, 0°) | (1.3, 0, 40°) | short move, big turn |
| S2 | (1.0, 0, 0°) | (4.0, 0.5, 0°) | very long push (3 m) |
| S3 | (1.0, 0, 0°) | (−1.0, 0, 0°) | robot between box and goal: walk around the box first |
| S4 | (−1.0, 0, 0°) | (−2.5, 0.5, 0°) | box behind the robot |
| S5 | (0.0, 1.0, 0°) | (1.5, 1.0, 0°) | box beside the robot |
| S6 | (1.0, 0, 0°) | (1.0, 1.0, 0°) | pure sideways move |
| S7 | (0.70, 0, 0°) | (2.0, 0, 0°) | box very close: head starts 6 cm from it |
| S8 | (1.0, 0, 30°) | (2.5, 0.5, −30°) | rotated box and rotated goal |

**Results: `mppi_planner` vs `mppi_only`** (`run_study.py`; Isaac Sim, headless; S1–S8,
5 episodes per scenario, seeds 0–4, the same for both presets). Successes, mean simulated time
of the successful episodes, and the end reasons of the failures:

| Scenario | `mppi_planner` | time [s] | failures | `mppi_only` | time [s] | failures |
| --- | --- | --- | --- | --- | --- | --- |
| S1 big turn | 3/5 | 38.3 | timeout 2 | 3/5 | 28.7 | timeout 2 |
| S2 long | 5/5 | 13.3 | – | 5/5 | 19.7 | – |
| S3 walk around | **5/5** | 18.1 | – | 3/5 | 38.3 | no_contact 1, timeout 1 |
| S4 box behind | **4/5** | 12.3 | timeout 1 | 3/5 | 30.7 | timeout 2 |
| S5 beside | **5/5** | 10.8 | – | 3/5 | 21.3 | timeout 2 |
| S6 sideways | **4/5** | 8.6 | timeout 1 | 1/5 | 45.0 | timeout 4 |
| S7 close | 5/5 | 6.5 | – | 5/5 | 7.1 | – |
| S8 rotated | 2/5 | 11.3 | timeout 3 | 2/5 | 31.1 | timeout 3 |
| walk-around (S3, S4) | **9/10** | 15.5 | | 6/10 | 34.5 | |
| big turns (S1, S8) | 5/10 | 27.5 | | 5/10 | 29.7 | |
| long / close (S2, S7) | 10/10 | 9.9 | | 10/10 | 13.4 | |
| sideways (S5, S6) | **9/10** | 9.8 | | 4/10 | 27.2 | |
| **Total** | **33/40** | **14.1** | timeout 7 | 25/40 | 23.9 | timeout 14, no_contact 1 |

How well the robot walks around the box (S3), measured the same way for both presets (with the
walking-distance field, from the real robot): path ratio = head path while not ready / walking
distance at the start (1.0 = the shortest route); body touches = control steps with the body
within 2 cm of the box while not ready; pokes = times the box was moved > 2 cm while not ready.

| S3 | path ratio | body touches | pokes | time to ready [s] | heading vs the walking route |
| --- | --- | --- | --- | --- | --- |
| `mppi_planner` | **1.27** | **10.8** | **0.6** | **8.9** | **15°** |
| `mppi_only` | 2.31 | 105.6 | 1.8 | 21.6 | 66° |

Accuracy (means over all 40 episodes): arrival = the moment the box first comes within 0.30 m
of the goal; correction time = from then to the end of the episode.

| | lateral offset at arrival [cm] | \|yaw\| at arrival | final position error [cm] | final \|yaw\| | correction time [s] |
| --- | --- | --- | --- | --- | --- |
| `mppi_planner` | **5.7** | **14.5°** | **6.6** | **3.3°** | **11.6** |
| `mppi_only` | 10.0 | 24.3° | 9.1 | 6.1° | 22.2 |

![S3: robot and box paths of all episodes, both presets](figures/push_mppi_S3_trajectories.png)

What this means:

- **`mppi_planner` is better overall**: 33/40 against 25/40 successes, and its successful
  pushes take 14.1 s against 23.9 s.
- **Walking around the box** (S3, S4) is where the planner helps most: the field's route leads
  around the box, so the robot walks a near-shortest path (ratio 1.27) and is ready to push in
  9 s. Without it, the robot rubs along the box (10× more body touches), walks about twice as
  far and once never reaches the far side (`no_contact`). The plot shows it: `mppi_planner`
  walks a clean loop and pushes the box straight to the goal; `mppi_only` circles the box and
  pushes it along a wide curve.
- **Sideways moves** (S5, S6): 9/10 against 4/10. The Dubins path brings the box in lined up
  with the goal (lateral offset at arrival 1.5–1.7 cm against 7–15 cm, yaw 3–5° against 23–24°),
  so the last 0.3 m is a short straight push; without it the final corrections take about twice as long and often run out
  of time.
- **Same for both**: long and close pushes (S2, S7: all succeed) and the big turns (S1, S8: 5/10
  each).
- **Why episodes fail**: 5 of the 7 `mppi_planner` failures and 12 of the 15 `mppi_only`
  failures are timeouts with the box already within about 5 cm of the goal but 5–21° off in yaw (the
  logged cost is then mostly `terminal` and `yaw`, and the box no longer moves). Turning the
  box in place needs an off-center push, which also moves it, and MPPI rarely finds one that
  pays off within its 3 s horizon. This limits S1 and S8 for both presets. The other failures
  are a box left far from the goal (`mppi_planner`: S1, S6 once each; `mppi_only`: S6 twice)
  and one `no_contact` (`mppi_only`, S3).

Full tables: `logs/push_study/push2/summary.md` (ignored by git; rebuild with `--tables_only`).

**Example episode in Isaac Sim** (open-floor scenario L2: a long diagonal push of the box from
(1.0, 0, 0°) to (2.8, 1.0, 0°), timeout 45 s; preset `mppi_planner`;
`run_push.py --scenario L2 --seed 0`). Top: box error vs the goal.
Middle: the commands sent to the walking policy. Bottom: the largest cost terms of the followed
plan (log scale).

![Scenario L2: box error, commands, cost terms](figures/push_mppi_episode.png)

The robot is behind the box at the start, so it is ready to push after 0.9 s and the box starts
moving at 1.4 s. The box then follows the Dubins path: it turns up to about 35° away from the goal
yaw to drive along the curved diagonal, while the x and y errors fall together at close to the
top speed (vx 0.4 m/s). From about 7 s the path straightens the box toward the goal yaw. At about
8.8 s the robot steps to a new push point for the last part (the jump in `approach` and
`heading`), and from there the push straightens the box onto the goal lane. At about 13.0 s the
box is within the tolerance: hold mode starts, MPPI stops and the command is zero (the cost lines
after that are the last plan's values, not new ones). Success is declared at 14.3 s (final error
4.5 cm, +1.9°).

**How to run.** Each scenario carries its own area, platform setting and timeout, so a run
needs only the scenario name. Optional: `--preset mppi_planner|mppi_only` (default
`mppi_planner`), `--mode headless|gui|stream` (default headless), `--debug_viz`, `--episodes N`
(default 1), `--seed S` (MPPI noise seed of episode 0; episode k uses S + k), `--out_dir DIR`.
Single settings of the preset can be overridden (for example `--walk_clearance 0.08`,
`--path_mode direct`, `--no-relax_weights`; see `run_push.py --help`).
```bash
# Isaac Sim, evaluate without a window
python scripts/push_mppi/run_push.py --scenario S3 --episodes 10                                        # mppi_planner (default)
python scripts/push_mppi/run_push.py --scenario S3 --episodes 10 --preset mppi_only                     # baseline

# Isaac Sim, watch over the stream (connect while it runs), with the debug markers
python scripts/push_mppi/run_push.py --scenario S3 --mode stream --episodes 3 --debug_viz                # mppi_planner (default)
python scripts/push_mppi/run_push.py --scenario S3 --mode stream --episodes 3 --debug_viz --preset mppi_only   # baseline

# Study: mppi_planner vs mppi_only on S1-S8, GPUs 1 and 2; see scripts/push_mppi/STUDY_COMMANDS.md
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/push2 --episodes 5 --seed 0 --gpus 1,2 --per_gpu 2
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/push2 --tables_only
```
Scenario names: A, B, C, D, E (platform) and S1–S8 (open floor). In stream mode the app closes
as soon as the last episode ends, so run several episodes to have time to connect the client.

**Debug view** (`--debug_viz`, `scripts/push_mppi/debug_viz.py`; visual only, no physics,
updated every planner step; it does not change the planner or the cost):

| Marker | Look | Meaning |
| --- | --- | --- |
| goal pose | green semi-transparent box outline | where the box must end |
| push point + d | cyan dot and cyan arrow, drawn just above the box top | where the head should push, and the push direction d |
| head point | small sphere, yellow → green | the head contact point of the planar model (0.338 m ahead of the base), colored by readiness g (yellow: walking, green: ready) |
| walking route | magenta line | the route the heading follows, from the head to p_pre: the field's route (`mppi_planner`) or the straight line (`mppi_only`) |

**Output.** Each `run_push.py` run writes to `logs/push_mppi/<date_time>/` (ignored by
git):

- `steps.csv`: per policy step: pose, errors vs the goal, command, every cost term, the box
  side the head touches, approach distance W, readiness g.
- `episodes.csv`: per episode: result, end reason, final errors vs the goal, time in hold mode,
  final robot speed, yaw rate and pose relative to the box, touched sides, closest distance to
  the platform, field build time, and the walking metrics: time to ready, path ratio, heading
  error vs the walking route, pokes, body touches, arrival lateral and yaw error, correction
  time, hesitation windows, median MPPI effective sample size.
- `hesitation.csv`: when the robot stalls near the push point (box and robot still for 1 s, or
  vx flipping sign back and forth), the cost of the MPPI plan is compared once with simple
  scripted pushes, and the terms that make them more expensive are listed (logging only).
- `push.png`: the plot above, for episode 0.

The settings used (preset and overrides) are printed at the start, with the start and goal poses.

**Code.** `go2_box_climb/skills/push_mppi/` (`model.py` planar model, `cost.py` cost,
`distance_field.py` walking-distance field, `mppi.py` planner, `path_planner.py` Dubins
box path, `push_skill.py` `PushConfig`, the presets and the skill; no simulator needed),
`scripts/push_mppi/` (`run_push.py`, `scenarios.py`, `debug_viz.py`, `hesitation.py` stall
diagnosis, `run_study.py` study launcher and tables, `STUDY_COMMANDS.md` the study commands),
`tests/test_push_mppi.py`.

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
