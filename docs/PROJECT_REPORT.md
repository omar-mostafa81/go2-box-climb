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
| `go2_box_climb/skills/push_mppi/` | MPPI push skill (no simulator needed): planar robot-box model, cost, MPPI planner, `PushMPPISkill` |
| `go2_box_climb/skills/jump/` | Jump skills: `to/` (trajectory optimization + IK, run once offline → reference files), `jump_from_tracking/`, `jump_from_scratch/` (run the trained jump policies) _(empty for now)_ |
| `go2_box_climb/sequencer/` | Value-based sequencer _(empty for now)_ |
| `go2_box_climb/eval/` | Trial runner and logging for the studies, including the one jump evaluation that compares both jump policies _(empty for now)_ |
| `scripts/` | Runnable programs: `view_scene.py`; `plot_training.py` (plot or compare runs); `locomotion/train.py`, `play.py`, `eval.py`, `play_keyboard.py` (walking policy); `push_mppi/run_push.py` (run and evaluate the push skill in Isaac Sim), `push_mppi/planar_scenarios.py` (the same scenarios on the planar model, no simulator), `push_mppi/scenarios.py` (the test scenarios: box start + goal), `push_mppi/debug_viz.py` (debug markers for `run_push.py --debug_viz`) and `push_mppi/tune_push.py` (cost-weight tuning on the planar model) |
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

**Platform switch.** `PushConfig.platform` (on by default; `--platform on|off` in the
scripts) tells the planner whether the platform is there. Off (open floor): the planar
model has no wall, and the cost has no platform term.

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
is measured from the goal pose (gx, gy, gyaw). The box is square, so every box yaw error is
taken modulo 90° (wrap90, in ±45°).

| Term | Formula (plain words) | Weight | When active |
| --- | --- | --- | --- |
| *Running cost (every step)* | | | |
| `box_pos` | e² + \|e\|, e = distance from box center to goal center [m] | 50; 20 | always (main goal; the linear part keeps pulling when only a few cm off) |
| `aim` | (1 − s)·wrap90(box yaw − angle of d)² [rad²] | 20 | mostly far from the goal: point a box side along the push direction, so pushing straight also fixes the sideways error |
| `yaw` | s·wrap90(box yaw − goal yaw)² [rad²] | 40 | mostly close to the goal: turn to the goal yaw |
| `line` | s·e_lat² [m²] | 50 | mostly close to the goal: get onto one of the goal's axes before arriving |
| `approach` | distance from the head to the push point [m] | 5 | always |
| `heading` | wrap(robot yaw − angle of d)² [rad²] | 5 | always: face the way the box must move |
| `box_speed` | (box speed)² [m²/s²] | 5 | box center within 3 cm of the goal: arrive gently |
| `effort` | vx², vy², ωz² | 0.5, 0.5, 0.3 | always (turning is the cheapest, so the robot can turn freely to face the push point) |
| `smooth` | (change of command between steps)² | 2 | always |
| `corner` | (how far the head is inside the 0.05 m corner zone of the side it touches)² [m²] | 250 | head within 5 cm of a box side: do not push the corner |
| `platform` | 1 if the head is at or past the platform face, else 0 | 1000 | platform on only: never walk into the platform |
| `body` | δ² [m²], δ = how deep the body rectangle overlaps the box (0 if apart) | 1000 | always: keep the body and legs out of the box; pushing with the head costs nothing |
| *Terminal cost (last state only)* | | | |
| `terminal` | `box_pos` + `aim` + `yaw` + `line` of the last predicted state | × 50 | once per rollout: the plan is judged mostly by where the box ends at the end of the horizon |

The running cost also returns each term separately, so it can be logged and tuned;
`run_push.py` logs them every step.

**Tuning.** We tried several rounds of tuning the cost weights on the planar model
(`tune_push.py`); the weights above are the final ones.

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
| `timeout` | FAILURE | none of the above after 40 s (45 s on open floor, `timeout_open`) |

The robot's orientation does not matter for success. The tolerance is provisional until
the box placement study (5.1) shows what the jumps really need. The same `PushMonitor` is
used in Isaac Sim (speeds from the simulator) and in the planar test script (speeds = the
command applied), so both apply exactly the same rules.

Logged at the end of every episode: end reason, final errors vs the goal, time spent in
hold mode, final robot speed and yaw rate, and the robot's final pose relative to the box
(the box side nearest the head, the head's offset from that side's center, and the heading
error = robot yaw − push direction into that side).

**Randomization.** None inside the skill. Test start poses and goals are set by the
scripts (scenarios below).

**Test scenarios** (`scripts/push_mppi/scenarios.py`; box start → goal, as x [m], y [m],
yaw [°]). They are only for testing; the skill does not know about them.

- *Platform scenarios* (`--area normal`, platform on, default goal (1.7, 0, 0°), robot at
  its normal start): A (1.0, 0, 0°), B (1.4, 0, 60°), C (1.0, 0, 45°), D (1.3, 0.10, 0°),
  E (1.1, 2.40, 0°).
- *Open-floor scenarios* (`--area open`, platform off): long pushes, the box travels at
  least 2 m. In Isaac Sim the scene loads as usual; after each reset the robot and the box
  are teleported to an empty part of the floor around the **area origin** (−5, 0) (env
  frame). Poses are relative to that origin, with the robot at (0, 0) facing +x. On
  teleport the robot gets zero velocity and the default standing joint pose, and stands
  still for 0.5 s before the push starts. Before a run, every robot start, box start and
  goal is checked to be more than 1 m from the platform (the closest is L8's goal, 3.1 m);
  during the run the distance is checked every step and logged.

| Name | Box start | Goal | What it tests |
| --- | --- | --- | --- |
| L1 | (1.0, 0, 0°) | (3.0, 0, 0°) | long straight |
| L2 | (1.0, 0, 0°) | (2.8, 1.0, 0°) | long diagonal |
| L3 | (1.0, 0, 0°) | (2.8, 1.0, 30°) | diagonal + rotate |
| L4 | (1.0, 0, 0°) | (3.0, 0, 45°) | straight + the largest rotation (45°) |
| L5 | (1.0, 0, 0°) | (1.5, 2.0, 0°) | mostly sideways |
| L6 | (1.0, 0, 45°) | (3.0, 0.5, 0°) | box starts turned |
| L7 | (1.0, 0, 0°) | (−1.0, 0.3, 0°) | backward: walk around the box first |
| L8 | (1.6, 0, 0°) | (3.6, 0, 0°) | robot starts further from the box |

**Body overlap** (`model.body_overlap`). The overlap depth δ of the body rectangle and the
box square comes from the separating axis test: for each of the 4 edge normals n (the
robot's x and y axes, the box's x and y axes), o(n) = ρ_robot(n) + ρ_box(n) − \|(box center −
robot center)·n\|, with ρ(n) = half-length·\|n·x′\| + half-width·\|n·y′\| the shape's
half-extent along n. δ = min over the 4 normals of o(n); the shapes overlap only if δ > 0,
and then δ is the smallest move that would separate them.

**Results: open floor, planar model** (`planar_scenarios.py --scenario open --platform off
--episodes 20`; the "world" is the planner's own planar model; 20 episodes per scenario,
planner seeds 0–19; tolerance 5 cm / 5°; errors are means over the 20 episodes):

| Scenario | What it does | Success | Mean time | Position error | Yaw error | Fails |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | push 2 m straight ahead | 20/20 | 7.7 s | 3.4 cm | 1.4° | – |
| L2 | push 1.8 m ahead and 1 m to the side | 13/20 | 23.1 s | 4.3 cm | 4.6° | 7 timeouts |
| L3 | as L2, and turn the box 30° | 19/20 | 9.8 s | 3.4 cm | 2.6° | 1 timeout |
| L4 | push 2 m straight and turn the box 45° | 18/20 | 14.4 s | 3.2 cm | 2.5° | 2 timeouts |
| L5 | push mostly sideways (0.5 m ahead, 2 m to the side) | 19/20 | 10.8 s | 3.1 cm | 3.0° | 1 timeout |
| L6 | box starts turned 45°, push 2 m and straighten it | 19/20 | 9.7 s | 3.8 cm | 2.3° | 1 timeout |
| L7 | goal behind the robot: walk around the box, push it back 2 m | 20/20 | 20.0 s | 3.5 cm | 2.7° | – |
| L8 | as L1, robot starts further from the box | 20/20 | 9.2 s | 3.4 cm | 2.1° | – |

What this means:

- 148/160 runs (93%) succeed. Every failure is a timeout with the box near the goal
  (mostly 4–6 cm off, 5–12° yaw), just outside the tolerance.
- L2 (diagonal) is the weakest case: the box often stops about 3.5 cm short in both x and y.
- The planar model only checks the plan. Isaac Sim adds the walking policy's tracking errors
  and the real contact, so the success rate there is expected to be lower.

**Example episode in Isaac Sim** (scenario A, platform on, final weights): success in 5.0 s,
box 4.7 cm short of the goal with 1.9° yaw error. Top: box error vs the goal. Middle: the
commands sent to the walking policy. Bottom: the largest cost terms of the followed plan
(after about 3.5 s the box is within the tolerance, hold mode starts and the robot stands still).

![Scenario A: box error, commands, cost terms](figures/push_mppi_episode.png)

**Next steps.**

1. Add a higher-level planner on top of MPPI and test how it behaves, and whether it
   improves on MPPI alone (success rate, time), especially on the long pushes (L2).

**How to run.**
```bash
python -m pytest -q tests/test_push_mppi.py                                  # fast tests, no simulator

# Planar model, no simulator: open-floor scenarios L1-L8, 20 episodes each (seeds 0-19)
python scripts/push_mppi/planar_scenarios.py --scenario open --platform off --episodes 20 --workers 30

# Planar model: cost-weight tuning (writes logs/push_mppi_tune/)
python scripts/push_mppi/tune_push.py --workers 30

# Isaac Sim, evaluate one scenario without a window (default: the normal start)
python scripts/push_mppi/run_push.py --mode headless --scenario A --episodes 1

# Isaac Sim, watch the platform scenarios over the stream (connect while it runs)
python scripts/push_mppi/run_push.py --mode stream --scenario A --episodes 7 --timeout 40
python scripts/push_mppi/run_push.py --mode stream --scenario B --episodes 7 --timeout 40
python scripts/push_mppi/run_push.py --mode stream --scenario C --episodes 7 --timeout 40
python scripts/push_mppi/run_push.py --mode stream --scenario D --episodes 7 --timeout 40
python scripts/push_mppi/run_push.py --mode stream --scenario E --episodes 7 --timeout 40

# Isaac Sim, watch the open-floor scenarios (timeout 45 s by default here)
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L1 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L2 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L3 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L4 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L5 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L6 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L7 --episodes 7
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L8 --episodes 7

# Same, with the debug markers (any scenario)
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L2 --episodes 7 --debug_viz
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L4 --episodes 7 --debug_viz
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L5 --episodes 7 --debug_viz
python scripts/push_mppi/run_push.py --mode stream --area open --platform off --scenario L7 --episodes 7 --debug_viz
```
**Debug markers** (`--debug_viz`, `scripts/push_mppi/debug_viz.py`; visual only, no physics,
updated every planner step; they do not change the planner or the cost): the body box (flat,
semi-transparent, the size used by the `body` cost; red when it overlaps the box, else
purple), the head point (yellow dot), the goal pose (green box outline), and the push point
with the push direction d (cyan dot and arrow, drawn just above the box top).
In stream mode the app closes as soon as the last episode ends, so run several episodes
to have time to connect the client.

`run_push.py` options: `--scenario` (any name in `scenarios.py`), `--area normal|open`,
`--area_origin X Y` (default −5 0), `--platform on|off`, `--debug_viz`, `--horizon` (planner steps of
0.1 s), `--samples` (rollouts per replan), `--timeout` (s), `--contact_margin`, `--scene`.
The horizon, samples and timeout default to the `MPPIConfig` / `PushConfig` values (30, 512,
40 s, or 45 s with `--area open`); the values used are printed at the start, together with the start and goal poses
(relative and world). Each run writes `steps.csv` (pose, errors vs the goal, command, cost
terms and the box side the head touches, per step), `episodes.csv` (result, end reason,
final errors vs the goal, time in hold mode, final robot speed and yaw rate, final robot pose
relative to the box, steps per touched side, closest distance to the platform) and
`push.png` to `logs/push_mppi/<date_time>/`. `planar_scenarios.py` writes one top-down plot
per scenario and `summary.csv` to `logs/push_mppi_planar/`. `tune_push.py` writes every
setting tried and its scores (`settings.csv`, `episodes.csv`, `summary.txt`) to
`logs/push_mppi_tune/`.

**Code.** `go2_box_climb/skills/push_mppi/` (`model.py`, `cost.py`, `mppi.py`,
`push_skill.py`; no simulator needed), `scripts/push_mppi/` (`run_push.py`,
`planar_scenarios.py`, `scenarios.py`, `debug_viz.py`, `tune_push.py`), `tests/test_push_mppi.py`.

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
