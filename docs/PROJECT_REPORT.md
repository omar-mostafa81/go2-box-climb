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
| `go2_box_climb/skills/push_mppi/` | MPPI push skill (no simulator needed): planar robot-box model, cost, walking-distance field, MPPI planner, Dubins box path (experimental), `PushMPPISkill` |
| `go2_box_climb/skills/jump/` | Jump skills: `to/` (trajectory optimization + IK, run once offline → reference files), `jump_from_tracking/`, `jump_from_scratch/` (run the trained jump policies) _(empty for now)_ |
| `go2_box_climb/sequencer/` | Value-based sequencer _(empty for now)_ |
| `go2_box_climb/eval/` | Trial runner and logging for the studies, including the one jump evaluation that compares both jump policies _(empty for now)_ |
| `scripts/` | Runnable programs: `view_scene.py`; `plot_training.py` (plot or compare runs); `locomotion/train.py`, `play.py`, `eval.py`, `play_keyboard.py` (walking policy); `push_mppi/run_push.py` (run and evaluate the push skill in Isaac Sim), `push_mppi/scenarios.py` (the test scenarios: box start, goal, area, platform, timeout), `push_mppi/debug_viz.py` (debug markers for `run_push.py --debug_viz`), `push_mppi/run_study.py` (parallel study of the path / heading modes) and `push_mppi/STUDY_COMMANDS.md` (its commands) |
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

**Platform switch.** `PushConfig.platform` (on by default) tells the planner whether the
platform is there. Off (open floor): the planar model has no wall, and the cost has no
platform term. In `run_push.py` each test scenario sets it (on for A–E, off for L1–L8).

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

One replan takes about 20 ms on the CPU (numpy, all K rollouts at once), inside the
0.1 s budget. The 3 s horizon is long enough to "see" walking around the box to another side.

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

**Goal frame and blend.** Errors near the goal are measured in the goal's own axes:
e = R(−goal yaw)(box xy − goal xy) = (e1, e2), e_long = max(\|e1\|, \|e2\|) (distance along the
goal axis the box is mostly off on), e_lat = min(\|e1\|, \|e2\|) (distance off that axis).
The **blend** s = exp(−e_long / 0.5 m) goes smoothly from 0 far from the goal to 1 at the
goal. Several terms are weighted by s or (1 − s), so nothing switches on or off suddenly.
The **lane** a is the goal axis with the larger \|e_k\|, pointing toward the goal: close to
the goal, the box should be on one of the goal's axes (e_lat = 0) and pushed straight along it.

**Push direction and push point ("shopping cart" rule).** To move a box in some direction,
stand on the opposite side and push. At every predicted state the push direction is
d = normalize((1 − s)·u + s·a), with u the unit vector from the box to the goal: far away
it points at the goal, close to it along the lane. d is always defined (at the goal, u = a;
on an exact tie the goal x axis is used). The **push point** is where the line from the box
center along −d leaves the box outline (0.30 m from the center through a side, up to
0.42 m through a corner). From the normal start it is the center of the back side; for a
box flush but shifted to +y it is the center of the +y side, with the robot facing −y.
There is always a push point, also at the goal.

**Controls.** (vx, vy, ωz) only, clipped to vx −0.3…0.4 m/s, vy ±0.3 m/s,
ωz ±0.6 rad/s (inside the walking policy's training range; slow, so the policy tracks
them well). Body height h is not planned: it is the push height 0.27 m (low, so the head
hits the box face below its top) for the whole skill, from the first step.

**Cost** (`cost.py`; weights in `CostWeights`, SI units). The running cost is summed over
the 30 steps, and the terminal cost is added once for the last predicted state. Every error
is measured from the goal pose (gx, gy, gyaw) (or, in the experimental `dubins` path mode,
from the current carrot, see below). The box is square, so every box yaw error is taken
modulo 90° (wrap90, in ±45°). This is the final cost:

| Term | Formula (plain words) | Weight | When active |
| --- | --- | --- | --- |
| *Running cost (every step)* | | | |
| `box_pos` | e² + \|e\|, e = distance from box center to goal center [m] | 50; 20 | always (main goal; the linear part keeps pulling when only a few cm off) |
| `aim` | (1 − s)·wrap90(box yaw − angle of d)² [rad²] | 20 | mostly far from the goal: point a box side along the push direction, so pushing straight also fixes the sideways error |
| `yaw` | s·wrap90(box yaw − goal yaw)² [rad²] | 40 | mostly close to the goal: turn to the goal yaw |
| `line` | s·e_lat² [m²] | 50 | mostly close to the goal: get onto one of the goal's axes before arriving |
| `approach` | walk = walking distance from the head to the push point, around the box and the platform [m] (distance field, below) | 5 | always |
| `heading` | wrap(robot yaw − angle of d)² [rad²] | 5 | always: face the way the box must move (with `heading_mode` "near": × exp(−walk / 0.5 m), see below) |
| `box_speed` | (box speed)² [m²/s²] | 5 | box center within 3 cm of the goal: arrive gently |
| `effort` | vx², vy², ωz² | 0.5, 0.5, 0.3 | always (turning is the cheapest, so the robot can turn freely to face the push point) |
| `smooth` | (change of command between steps)² | 2 | always |
| `platform` | 1 if the head is at or past the platform face, else 0 | 1000 | platform on only: never walk into the platform |
| `body` | δ² [m²], δ = how deep the body rectangle overlaps the box (0 if apart) | 1000 | always: keep the body and legs out of the box; pushing with the head costs nothing |
| *Terminal cost (last state only)* | | | |
| `terminal` | `box_pos` + `aim` + `yaw` + `line` of the last predicted state | × 50 | once per rollout: the plan is judged mostly by where the box ends at the end of the horizon |

The running cost also returns each term separately, so it can be logged;
`run_push.py` logs them every step. The weights were tuned on the planar model and checked
in Isaac Sim.

**Approach cost: walking-distance field** (`distance_field.py`). A straight line from the
head to the push point goes *through* the box when the push point is on the far side. With
a straight-line cost MPPI (3 s horizon) walks into the box and stays there (a "local
minimum": every short move makes the cost worse first). So the approach term uses the
**walking distance** around the obstacles instead. At every replan (0.1 s) the planner
builds a map of it on a grid:

1. A square grid, 6 × 6 m, cell 5 cm (`field_size`, `field_cell`), centered between the
   head and the box.
2. Blocked cells: the box and (platform on) the platform, both grown by the body
   half-width (0.19 m) + `field_margin` (−0.07 m), so by 0.12 m. The margin is negative so
   the route may pass close to the box: the robot's legs may brush the box corners, and the
   `body` cost keeps the body out of the box anyway.
3. Target: the **pre-push point** p_pre = push point − 0.15 m·d (`field_standoff`), just
   behind the push point. A free "push lane" (half-width 0.10 m, `field_lane_half`) is cut
   through the grown box from p_pre straight to the push point.
4. Dijkstra's algorithm (shortest paths on a graph; `scipy`) from p_pre over the free
   cells, 8 neighbours per cell, no cutting of blocked corners.
5. Cells in the grown band around the box still get a value (the walk out of the band, then
   along the free route), so a head that touches the box gets a smooth, finite cost.
   Values between cells are read by bilinear interpolation.

approach = field(head) + 0.15 m. When the head is within 0.20 m of the push point
(`field_switch`, i.e. pushing), the straight distance is used instead: the box moves during
the rollout, but the field was built for the box at the start of the plan. One build takes
about 4–9 ms.

**Heading mode** (`PushConfig.heading_mode`).

| Mode | Heading term | Use |
| --- | --- | --- |
| `always` (default) | full weight everywhere | the robot faces d the whole time |
| `near` (for experiments) | weighted by c = exp(−walk / 0.5 m) (`heading_length`): 1 at the push point, ≈ 0 far from it | the robot may walk around the box in any direction (forward, sideways, turned) and must face d only when it gets close |

**Path mode** (`PushConfig.path_mode`).

| Mode | What MPPI aims at | Status |
| --- | --- | --- |
| `direct` (default) | the goal pose itself | final |
| `dubins` | a "carrot" 0.4 m ahead on a planned Dubins path for the box (shortest path with a smallest turning radius, here ρ = 0.59 m = 1.2 × the tightest turn the planar model can make) (`path_planner.py`) | **experimental**: in the mode study below it was not better than `direct` |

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
| `timeout` | FAILURE | none of the above after the scenario's timeout (40 s by default; `run_push.py` takes it from the scenario: 45 s on open floor, 60 s for L7) |

The robot's orientation does not matter for success. The tolerance is provisional until
the box placement study (5.1) shows what the jumps really need. `PushMonitor` works on
plain numbers, so its rules are unit-tested without the simulator.

Logged at the end of every episode: end reason, final errors vs the goal, time spent in
hold mode, final robot speed and yaw rate, and the robot's final pose relative to the box
(the box side nearest the head, the head's offset from that side's center, and the heading
error = robot yaw − push direction into that side).

**Randomization.** None inside the skill. Test start poses and goals are set by the
scripts (scenarios below).

**Test scenarios** (`scripts/push_mppi/scenarios.py`; box start → goal, as x [m], y [m],
yaw [°]). They are only for testing; the skill does not know about them. Each scenario
holds everything a run needs: box start, goal, area, platform on/off and timeout, so
`run_push.py` only needs `--scenario NAME`.

- *Platform scenarios* (area "normal", platform on, timeout 40 s, default goal (1.7, 0, 0°),
  robot at its normal start): A (1.0, 0, 0°), B (1.4, 0, 60°), C (1.0, 0, 45°),
  D (1.3, 0.10, 0°), E (1.1, 2.40, 0°).
- *Open-floor scenarios* (area "open", platform off, timeout 45 s, L7 60 s): long pushes,
  the box travels at least 2 m. In Isaac Sim the scene loads as usual; after each reset the robot and the box
  are teleported to an empty part of the floor around the **area origin** (−5, 0) (env
  frame). Poses are relative to that origin, with the robot at (0, 0) facing +x. On
  teleport the robot gets zero velocity and the default standing joint pose, and stands
  still for 0.5 s before the push starts. Before a run, every robot start, box start and
  goal is checked to be more than 1 m from the platform (the closest is S2's goal, 2.7 m);
  during the run the distance is checked every step and logged.
  `python scripts/push_mppi/scenarios.py` prints these checks for every open-floor scenario,
  together with the gap between the box start and the robot's head point and body box.

| Name | Box start | Goal | What it tests |
| --- | --- | --- | --- |
| L1 | (1.0, 0, 0°) | (3.0, 0, 0°) | long straight |
| L2 | (1.0, 0, 0°) | (2.8, 1.0, 0°) | long diagonal |
| L3 | (1.0, 0, 0°) | (2.8, 1.0, 30°) | diagonal + rotate |
| L4 | (1.0, 0, 0°) | (3.0, 0, 45°) | straight + the largest rotation (45°) |
| L5 | (1.0, 0, 0°) | (1.5, 2.0, 0°) | mostly sideways |
| L6 | (−1.0, 0, 45°) | (3.0, 0.5, 0°) | box behind the robot and turned: 4 m push, straighten it |
| L7 | (1.0, 0, 0°) | (−1.0, 0.3, 0°) | backward: walk around the box first |
| L8 | (1.6, 0, 0°) | (−1.5, 2.0, 0°) | goal behind the robot and to the side: 3.1 m back, 2 m sideways |

*Study scenarios S1–S8* (open floor, same frame, timeout 45 s; S2, S3, S4 60 s): shorter or
awkward layouts used to compare the path and heading modes.

| Name | Box start | Goal | What it tests |
| --- | --- | --- | --- |
| S1 | (1.0, 0, 0°) | (1.3, 0, 40°) | short move, big turn |
| S2 | (1.0, 0, 0°) | (4.0, 0.5, 0°) | very long push (3 m) |
| S3 | (1.0, 0, 0°) | (−1.0, 0, 0°) | robot between box and goal |
| S4 | (−1.0, 0, 0°) | (−2.5, 0.5, 0°) | box behind the robot |
| S5 | (0.0, 1.0, 0°) | (1.5, 1.0, 0°) | box beside the robot |
| S6 | (1.0, 0, 0°) | (1.0, 1.0, 0°) | pure sideways move |
| S7 | (0.70, 0, 0°) | (2.0, 0, 0°) | box very close: head starts 6 cm from it |
| S8 | (1.0, 0, 30°) | (2.5, 0.5, −30°) | rotated box and rotated goal |

**Body overlap** (`model.body_overlap`). The overlap depth δ of the body rectangle and the
box square comes from the separating axis test: for each of the 4 edge normals n (the
robot's x and y axes, the box's x and y axes), o(n) = ρ_robot(n) + ρ_box(n) − \|(box center −
robot center)·n\|, with ρ(n) = half-length·\|n·x′\| + half-width·\|n·y′\| the shape's
half-extent along n. δ = min over the 4 normals of o(n); the shapes overlap only if δ > 0,
and then δ is the smallest move that would separate them.

**Results.**

*Mode study: path mode × heading mode* (`run_study.py`; Isaac Sim, headless; 5 episodes
per scenario, seeds 0–4, the same for every configuration; all other settings at the
defaults). Successes, and in brackets the mean simulated time over all episodes, with failures
counted at the scenario timeout:

| Configuration | S1–S8 | L1–L8 | Total |
| --- | --- | --- | --- |
| direct + always (default) | 30/40 (29.1 s) | **33/40** (25.7 s) | **63/80** |
| direct + near | 27/40 (29.6 s) | 24/40 (29.1 s) | 51/80 |
| dubins + always | 29/40 (25.2 s) | 31/40 (26.3 s) | 60/80 |
| dubins + near | 28/40 (25.1 s) | 24/40 (29.4 s) | 52/80 |

Per scenario (successes out of 5):

| Configuration | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct + always | 5 | 4 | 4 | 4 | 4 | 3 | 4 | 2 | 5 | 4 | 4 | 4 | 5 | 3 | 4 | 4 |
| direct + near | 3 | 4 | 2 | 4 | 3 | 2 | 5 | 4 | 5 | 4 | 4 | 1 | 5 | 1 | 2 | 2 |
| dubins + always | 2 | 5 | 3 | 5 | 4 | 3 | 5 | 2 | 5 | 3 | 4 | 5 | 5 | 4 | 3 | 2 |
| dubins + near | 1 | 5 | 3 | 5 | 2 | 3 | 5 | 4 | 5 | 2 | 4 | 3 | 5 | 1 | 1 | 3 |

What this means:

- **Heading "always" is better than "near"**: 60–63/80 against 51–52/80. With "near", the
  robot walks around the box without facing it and often arrives badly placed: most `stuck`
  and `no_contact` failures (L6, L7, S3) are "near" runs. So "always" stays the default.
- **direct and dubins are close** with heading "always" (63 vs 60 of 80; with 5 episodes per
  cell, a few successes are within noise). dubins wins on long pushes and on a box behind the
  robot (S2, S4, L4) and its successful pushes are a bit faster, but it fails on a short move
  with a big turn (S1: 2/5 vs 5/5), because a Dubins path cannot turn the box on the spot. So
  `direct` stays the default and `dubins` stays experimental.
- Hard for every configuration: S3 (robot between the box and the goal), S6 (pure sideways
  move), L7 and L8 (goal behind the robot). Easy for all: L1, L5, S7.
- Most failures are timeouts with the box close to the goal but outside 5 cm / 5°.

Full tables (also the mean time over successful episodes): `logs/push_study/S/summary.md`
and `logs/push_study/L/summary.md` (ignored by git; rebuild with `--tables_only`).

**Example episode in Isaac Sim** (scenario L1, a 2 m straight push to (3.0, 0, 0°); default
settings: heading "always", path "direct"; `run_push.py --scenario L1 --seed 0`). Top: box error
vs the goal. Middle: the commands sent to the walking policy. Bottom: the largest cost terms of
the followed plan (log scale).

![Scenario L1: box error, commands, cost terms](figures/push_mppi_episode.png)

The robot reaches the back side of the box in about 1.4 s and then pushes it 2 m at close to
the top speed (vx 0.4 m/s), with small ωz and vy corrections that keep the sideways error under
10 cm and the yaw within a few degrees. The cost falls with the box error. The cost is summed
over the whole 3 s plan, so it stays at about 10–20 even when the box is only a few cm off. At
about 7.7 s the box is within the tolerance: hold mode starts, MPPI stops and the command is zero.
The cost lines after that are the last plan's values, not new ones. Success is declared at 9.5 s
(final error 4.0 cm, −0.9°).

**How to run.** Each scenario carries its own area, platform setting and timeout, so a run
needs only the scenario name. Optional: `--mode headless|gui|stream` (default headless),
`--debug_viz`, `--episodes N` (default 1), `--seed S` (MPPI noise seed of episode 0; episode
k uses S + k), `--out_dir DIR`, `--heading_mode
always|near` (default always), `--path_mode direct|dubins`. Everything else uses the defaults in
`PushConfig` / `MPPIConfig` / `CostWeights`.
```bash
python -m pytest -q tests/test_push_mppi.py                                  # fast tests, no simulator

# Isaac Sim, evaluate without a window
python scripts/push_mppi/run_push.py --scenario A --episodes 10
python scripts/push_mppi/run_push.py --scenario L7 --episodes 10

# Isaac Sim, watch over the stream (connect while it runs) or in a window, with the debug markers
python scripts/push_mppi/run_push.py --scenario B --mode stream --episodes 5 --debug_viz
python scripts/push_mppi/run_push.py --scenario L2 --mode gui --debug_viz

# Check the open-floor scenarios (no simulator)
python scripts/push_mppi/scenarios.py

# Mode study: 4 configurations x S1-S8 (or L1-L8), GPUs 1 and 2; see scripts/push_mppi/STUDY_COMMANDS.md
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/S --episodes 5 --seed 0 --gpus 1,2 --per_gpu 2
python scripts/push_mppi/run_study.py --scenarios S1-S8 --out logs/push_study/S --tables_only

# Options
python scripts/push_mppi/run_push.py --scenario L4 --heading_mode near --seed 3 --episodes 5
python scripts/push_mppi/run_push.py --scenario L4 --path_mode dubins --episodes 5        # experimental
```
Scenario names: A, B, C, D, E (platform), L1–L8 and S1–S8 (open floor). In stream mode the app closes
as soon as the last episode ends, so run several episodes to have time to connect the client.

**Debug view** (`--debug_viz`, `scripts/push_mppi/debug_viz.py`; visual only, no physics,
updated every planner step; it does not change the planner or the cost). Three markers:

| Marker | Look | Meaning |
| --- | --- | --- |
| goal pose | green semi-transparent box outline | where the box must end |
| push point + d | cyan dot and cyan arrow, drawn just above the box top | where the head should push, and the push direction d |
| head point | small yellow sphere | the head contact point of the planar model (0.338 m ahead of the base) |

**Output.** Each `run_push.py` run writes to `logs/push_mppi/<date_time>/` (ignored by
git): `steps.csv` (per policy step: pose, errors vs the goal, command, cost terms, the box
side the head touches, walking distance to the push point and heading closeness),
`episodes.csv` (per episode: result, end reason, final errors vs the goal, time in hold
mode, final robot speed and yaw rate, final robot pose relative to the box, steps per
touched side, closest distance to the platform, mean field build time) and `push.png`
(episode 0). The settings used are printed at the start, with the start and goal poses.

**Code.** `go2_box_climb/skills/push_mppi/` (`model.py` planar model, `cost.py` cost,
`distance_field.py` walking-distance field, `mppi.py` planner, `path_planner.py` Dubins
path (experimental), `push_skill.py` `PushConfig` and the skill; no simulator needed),
`scripts/push_mppi/` (`run_push.py`, `scenarios.py`, `debug_viz.py`, `run_study.py` mode
study launcher, `STUDY_COMMANDS.md` the study commands),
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
