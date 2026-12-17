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
| `docs/method/` | `method.tex` and its compiled `method.pdf`: the method document with the rewards, costs, randomization and training of each finalized part, equations ready to copy into slides (`latexmk -pdf method.tex` to rebuild) |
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
| `go2_box_climb/envs/jump_from_scratch/` | Training env of the from-scratch jump policies (basic scene): env config (`scratch_env_cfg.py`) for jump 1, the double jump and the way down, rewards and terminations (`mdp.py`), PPO settings (`agents.py`) |
| `go2_box_climb/skills/locomotion/` | Runs the walking policy without the simulator: `WalkingPolicy` (command + state → joint actions), `WalkSkill` |
| `go2_box_climb/skills/push_mppi/` | MPPI push skill (no simulator needed): planar robot-box model, cost, walking-distance field, MPPI planner, Dubins box path, `PushMPPISkill` and its two presets (`mppi_planner`, `mppi_only`) |
| `go2_box_climb/skills/push/` | The final push skill used in the full task (`--push mppi`): `PushSkill` (MPPI with the push planner: square the box, slide it onto the target line, push it in), its planar model, costs and settings (`config.py`, including `TOP_BOX_PARAMS` for the box on the platform) |
| `go2_box_climb/skills/jump/to/` | Jump trajectory optimization (side-view model, CasADi + IPOPT), an independent physics check, a MuJoCo check (Go2 built from the same USD), conversion to `JumpReference`, plots and animation, and the box-position study for jump 2 (`box_gap.py`); runs on a laptop, no Isaac Sim needed |
| `go2_box_climb/skills/jump/` | Jump skills: `jump_from_tracking/` (Isaac-free: reference lookup and placeholder, foot kinematics, start conditions, success checks, the policy observation, calm front-leg landing, left-right mirroring for training, motion measures for the evaluation, and `JumpTrackingSkill`); `jump_from_scratch/` (Isaac-free: start conditions, success checks, the policy observation, rotations, command delay and observation history) |
| `go2_box_climb/skills/reposition/` | `RepositionSkill`: walks the robot (walking commands only) to the start pose of the next jump: behind the box, or on the platform facing it |
<<<<<<< HEAD
| `go2_box_climb/sequencer/` | Chooses the next skill when one ends: `FixedSequencer` (the plan in order, re-pushing a failed push), the push target `BOX_TARGET` (box 6 cm from the platform), `ValueSequencer` (`value.py`) and its success models (`value_model.py`); `episode.py` holds the simulator-independent episode logic (starts, skills, trial log) shared by the Isaac and MuJoCo full-task runners |
| `go2_box_climb/sim2sim/` | Sim-to-sim transfer: `MujocoTaskEnv` (`mujoco_env.py`), the full-task scene in MuJoCo with the same skill interface as Isaac Lab (default or rigid contacts), and `video.py` (MP4 recorder) (section 4.9) |
| `go2_box_climb/eval/` | Trial runner and logging for the studies, including the one jump evaluation that compares both jump policies _(empty for now)_ |
| `scripts/` | Runnable programs: `view_scene.py`; `plot_training.py` (plot or compare runs); `locomotion/train.py`, `play.py`, `eval.py`, `play_keyboard.py` (walking policy); `push_mppi/run_push.py` (run and evaluate the push skill in Isaac Sim), `push_mppi/scenarios.py` (the test scenarios: box start, goal, area, platform, timeout), `push_mppi/debug_viz.py` (debug markers for `run_push.py --debug_viz` and the video), `push_mppi/record_swarm.py` (presentation video: many pushes at once, grid or ghost overlay, with replay), `push_mppi/hesitation.py` (stall diagnosis for `run_push.py`), `push_mppi/run_study.py` (parallel study: `mppi_planner` vs `mppi_only`) and `push_mppi/STUDY_COMMANDS.md` (its commands); `push/eval_push.py` (the final push skill on many random starts in parallel, with or without its planner); `jump_to/plan_jump.py` (plan a jump, save the reference and plots); `jump_to/replay_mujoco.py` (draw the plan with the real Go2, no physics); `jump_to/simulate_mujoco.py` (run the plan in MuJoCo); `jump_from_tracking/make_placeholder_reference.py`, `train.py`, `play.py`, `eval.py`, `chain.py` (jump 1 then jump 2), `stress_report.py`, `reference_clearance.py` (TO-guided jump policy); `jump_from_scratch/train.py`, `eval.py`, `play.py` (from-scratch jump policies); `full_task/run_task.py` (the whole task from random starts, with the sequencer; `--push`, `--jump`, `--sequencer`); `sequencer/collect_jump_data.py`, `fit_value_model.py` (value-based sequencer data and models); `sim2sim/eval_skills.py`, `run_task_mujoco.py`, `compare.py` (each skill and the full task in MuJoCo, and the comparison with Isaac Lab), `sim2sim/record_isaac_jump.py`, `compare_jump.py`, `contact_sweep.py` (why the jumps differ: one jump step by step in both simulators, success vs contact softness) |
=======
| `go2_box_climb/sequencer/` | Chooses the next skill when one ends: `FixedSequencer` (the plan in order, re-pushing a failed push), the push target `BOX_TARGET` (box 6 cm from the platform) _(value-based sequencer: to come)_ |
| `go2_box_climb/eval/` | Trial runner and logging for the studies, including the one jump evaluation that compares both jump policies |
| `go2_box_climb/eval/compute_time/` | CPU timing of each skill and the full control loop, with MPPI in the loop or running separately |
| `scripts/` | Runnable programs: `view_scene.py`; `plot_training.py` (plot or compare runs); `locomotion/train.py`, `play.py`, `eval.py`, `play_keyboard.py` (walking policy); `push_mppi/run_push.py` (run and evaluate the push skill in Isaac Sim), `push_mppi/scenarios.py` (the test scenarios: box start, goal, area, platform, timeout), `push_mppi/debug_viz.py` (debug markers for `run_push.py --debug_viz` and the video), `push_mppi/record_swarm.py` (presentation video: many pushes at once, grid or ghost overlay, with replay), `push_mppi/hesitation.py` (stall diagnosis for `run_push.py`), `push_mppi/run_study.py` (parallel study: `mppi_planner` vs `mppi_only`) and `push_mppi/STUDY_COMMANDS.md` (its commands); `jump_to/plan_jump.py` (plan a jump, save the reference and plots); `jump_to/replay_mujoco.py` (draw the plan with the real Go2, no physics); `jump_to/simulate_mujoco.py` (run the plan in MuJoCo); `jump_from_tracking/make_placeholder_reference.py`, `train.py`, `play.py`, `eval.py`, `chain.py` (jump 1 then jump 2), `stress_report.py`, `reference_clearance.py` (TO-guided jump policy); `jump_from_scratch/train.py`, `eval.py`, `play.py` (from-scratch jump policies); `full_task/run_task.py` (the whole task from random starts, with the sequencer; `--push`, `--jump`, `--sequencer`) |
>>>>>>> origin/timing-compute
| `tests/` | Fast tests that do not need the simulator (`pytest`) |
| `policies/` | Released policies — the only model files kept in git. `walking/policy.pt` (+ `README.md` training note) is the walking policy; `jump_from_tracking/ground_to_box.pt` and `box_to_platform.pt` (+ `README.md`) are the TO-guided jump policies; `jump_from_scratch/double.pt` and `downbox.pt` (+ `README.md`) are the from-scratch jump policies; `sequencer/value_model.pkl` (+ `README.md`) holds the value-based sequencer's success models |
| `references/` | Jump reference trajectories from trajectory optimization (`jump_ground_to_box.npz`, `jump_box_to_platform.npz`), computed once offline; committed like the policies. `jump_ground_to_box.npz`, `jump_ground_to_box_edge_clearance.npz` (more room at the box edge) and `jump_box_to_platform.npz` (box 6 cm before the platform) are released |
| `final_results/` | The team's final deliverables, one section per part in `README.md`: jump planning, jump from scratch and sim-to-sim summaries. The videos it names are kept locally and shared separately (videos are not in git) |
| `logs/`, `outputs/`, `videos/` | Training/run output and recorded videos — ignored by git, never pushed (all `*.mp4` files are ignored too) |
| `Report/` | The course report (LaTeX and PDF) — kept outside git |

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

**What it does.** Plans each jump once, offline, before any training. Trajectory
optimization (TO) finds a motion that a real Go2 can do: where the trunk goes, how
every joint moves, when each foot lifts off and lands, and how hard each foot pushes.
The result is saved as a `JumpReference` (`common/formats.py`), which the TO-guided
jump policy (4.4) learns to follow. Jump 1 (ground → box) is released in two
versions: the original, `references/jump_ground_to_box.npz`, and the edge-clearance version,
`references/jump_ground_to_box_edge_clearance.npz`, with more room for the rear calves and
the head (its own part below). The numbers in this section are for the original unless it
says otherwise. Jump 2 (box → platform) is released as `references/jump_box_to_platform.npz`,
planned for the box standing 6 cm before the platform (its own part below).

**Exact dimensions used.** Nothing is typed in by hand. The robot comes from the
simulator's Go2 USD (rule 13), and the scene from `common/constants.py`, the same
values the simulator's box and platform are built from (`assets/objects.py`).

| Robot (Go2 USD) | Value |
| --- | --- |
| Mass | 15.02 kg: trunk 6.92 kg + 4 legs × 2.02 kg (hip motor 0.68, thigh 1.15, calf 0.15, foot 0.04) |
| Leg links | thigh 0.213 m, calf 0.213 m (knee → foot center); hips 0.193 m in front of / behind the base origin |
| Collision shapes | trunk box 0.376 × 0.094 × 0.114 m; head: cylinder r 0.05 m + sphere r 0.047 m; hip motors r 0.046 m; thigh bar 0.034 m thick; calf r ≤ 0.016 m; foot sphere r 0.022 m |
| Joint limits | thigh −90° to 200° (front), −30° to 260° (rear); calf −156° to −48° |
| Motors (`assets/robot.py`) | DC-motor model: 23.5 N m when still, falling to 0 at 30 rad/s (see constraints) |

| Scene (`constants.py`) | Value |
| --- | --- |
| Box | 0.6 × 0.6 × 0.25 m, front face at x = 1.4 m, back face at x = 2.0 m (flush with the platform) |
| Platform | 0.5 m tall, front face at x = 2.0 m |
| Friction | ground 1.0, box 0.5, multiplied with the foot's own friction (Isaac Lab "multiply" mode) |

**The model: a side view of the robot.** The jump goes straight forward, so it is
planned in the x-z plane (x forward, z up):
- All 15.02 kg move as one rigid body: position of the **center of mass** (x, z)
  and pitch angle θ (+ = nose down). In the default pose the center of mass is 2.0 cm
  below and 0.3 cm behind the base origin. The pitch inertia, 0.49 kg m², is added
  up link by link (each link's own inertia plus mass × distance²).
- The two front legs move together and act as one leg, and so do the two rear legs.
  Each leg has two links (thigh and calf).
- *The hips' default sideways angle is included:* the default pose turns each hip
  0.1 rad sideways. The thigh joint sits 9.55 cm to the side of the hip axis, so this
  lifts it 9.5 mm (0.0955 × sin 0.1), and the leg's plane leans out, so the leg reaches
  cos(0.1) as far down. Without this, the real 3D robot's feet would hover 11 mm above
  the planned ground (found with the 3D replay below).
- *Why the legs' mass can ride with the trunk:* of each leg's 2.02 kg, 1.83 kg is the
  hip and thigh motors, which sit within 4 cm of the hip. Only the calf and foot
  (0.19 kg) swing far. Swinging a leg still costs motor torque: the thigh motor swings
  at most 0.032 kg m² (leg straight), the knee motor 0.005 kg m².
- *The legs' momentum still turns the trunk:* swinging the legs forward in the air
  turns the trunk nose-down (the total angular momentum stays the same). Each leg
  counts with 0.021 kg m² about its hip (default knee angle) and 0.005 kg m² about its
  knee. Without this, the MuJoCo check showed the trunk pitching 27° further nose-down
  in flight than planned, which made the front feet hit the box.

*Why a side view:* the jump is symmetric left/right, so the full 3D problem would add
work without changing the answer. With 4 joint angles instead of 12, the optimizer
solves in about 30 s on a laptop.

**Phases.** The contact order is fixed; the optimizer chooses each phase's length:

| Phase | Feet on a surface | Time steps | Allowed length | Planned length |
| --- | --- | --- | --- | --- |
| push | all four on the ground | 20 | 0.2–1.0 s | 0.36 s |
| rear push | rear feet only (the nose pitches up) | 12 | 0.05–0.4 s | 0.08 s |
| flight | none | 20 | 0.1–0.6 s | 0.19 s |
| landing | all four on the box | 20 | 0.3–1.0 s | 0.41 s |

**Decision variables.** At each of 73 time nodes: center of mass x, z, pitch θ and
their speeds; the 4 side-view joint angles (front thigh, front calf, rear thigh, rear
calf) [rad] and their speeds [rad/s]. On each time step: the 4 joint accelerations
[rad/s²] and the ground force on the front pair and on the rear pair (forward and
vertical) [N]. Plus the 4 phase lengths [s].

**Constraints.**
- *Dynamics:* Newton's law for the center of mass (forces → acceleration) and for the
  pitch: I θ̈ = Σ (lever arm × foot force) − Σ over the 4 legs (I_hip q̈_thigh +
  I_knee q̈_calf), so swinging the legs turns the trunk the other way. Joints:
  acceleration → speed → angle. Both stepped with semi-implicit Euler.
- *Contacts:* a foot in contact sits on its surface and does not slide. It can only
  push (vertical force ≥ 0) and stays inside 80% of the friction cone. The cone is the
  surface friction × the foot friction, as Isaac Lab multiplies them (foot friction
  1.0 is assumed; the jump environment may randomize it). A foot in the air has zero
  force.
- *Motors, the same model the simulator uses:* Isaac Lab's DC motor gives at most
  23.5 × (1 − ω/30) N m in the direction the joint turns (ω = joint speed, rad/s), at
  most 23.5 × (1 + ω/30) N m against it, and never more than 23.5 N m. The plan uses
  90% of this. When a foot is on a surface, the motor holds the ground force
  (τ = −Jᵀf, half the pair's force per leg; J is the leg Jacobian). When a foot is in
  the air, the motor accelerates the leg (τ = inertia × joint acceleration). The two
  are never added: adding them would let them cancel and hide a torque that is too big.
- *Limits:* joint angles 0.05 rad inside the USD limits; |pitch| ≤ 0.6 rad.
- *No collisions:* the scene is a height profile (ground at 0 m, box top 0.25 m from
  x = 1.4 m, platform top 0.5 m from x = 2.0 m), with each step a steep smooth curve
  (95.8% up at its edge) so the solver can use gradients. Every collision shape of the
  robot is a circle in the side view: the trunk box (a chain of 7 circles as tall as
  the box plus its two bottom corners), both head shapes, the hip motors, the middle of
  each thigh, the knees, and the middle of each calf. Each circle stays 1 cm clear of
  the scene, a swinging foot 3 cm, and the head 2.5 cm (the soft motors let the body
  sag 1–2 cm below the plan, see the MuJoCo check). Feet and knees in the air are also
  checked halfway between nodes, so a fast leg cannot cut a corner between two nodes.
  Just before touch-down, a foot is already above the box top and over it, so it lands
  from above.
- *Start:* standing still in the default joint pose with all feet on the ground, the
  base 0.45 m behind the box front face (the middle of `JUMP1_START_DISTANCE`).
- *End:* standing still and balanced (no speed and no acceleration) with all feet on
  the box top, at least 7.2 cm (5 cm + foot radius) inside its edges. The final pose is
  free. *Why:* in the default pose, with its rear feet that close to the box's front
  edge, the robot's head would reach 8 cm past the platform face. So it has to stand a
  little differently. The cost keeps the final pose close to the default one.

**Cost.** Low effort, smooth motion and a natural final stance, each term summed over
the time steps (dt = step length):
- forces: Σ dt (f / mg)²
- force changes while the contacts stay the same: 10⁻³ Σ (Δf / mg)² / dt
- joint speed and acceleration: 10⁻³ Σ dt q̇² and 10⁻⁶ Σ dt q̈²
- pitch rate: 10⁻² Σ dt θ̇²
- final pose: (q_end − q_default)²

**Solver.** CasADi `Opti` with IPOPT (an interior-point solver for nonlinear
problems), in two stages. The first stage uses softened box edges, and the second
stage, the real edges, starts from the first answer. Together they take about 220
iterations and 30 s. The problem is not convex, so another setting can land in another
(worse) answer. The script therefore prints the physics check below after every solve.

**Three checks, and what each one proves.**

| Check | Runs a physics simulation? | What it proves |
| --- | --- | --- |
| Physics check (`physics_check.py`) | no | the plan obeys the planner's own model exactly: forces inside the friction cone, torques inside the motor curve, no part inside the scene |
| Replay with the real Go2 (`mujoco_replay.py`) | no, poses are only drawn | the planned poses fit the real 3D robot (feet on their surfaces, nothing inside the scene) |
| MuJoCo physics (`mujoco_sim.py`) | **yes**: gravity, contacts, all 17 links, the project's joint control | a real robot driven by joint targets can do the jump, and how closely it follows the plan |

Only the last one shows the jump is physically possible. The first two show the plan
is self-consistent and fits the robot.

**Independent physics check (`physics_check.py`).** It does not reuse the
optimizer's shortcuts. It uses the exact rectangles of the ground, box and platform,
5 moments inside every time step, and every collision shape (trunk outline, head, hip
motors, the whole thigh and calf), and compares the motors with the DC-motor curve and
the forces with the friction cone. For the released jump:

| Check | Result |
| --- | --- |
| Robot inside the ground, box or platform | never (closest: a 2 mm gap) |
| DC-motor torque-speed curve | 90% used at most (the planned margin) |
| Fastest joint | 20.0 rad/s (limit 30) |
| Friction | 80% of the cone at most (the planned margin) |

**From plan to reference.** The joint angles come straight out of the optimizer,
which already keeps them consistent with the foot positions. So no separate inverse
kinematics (IK) solve is needed. `reference.py` copies the front leg to FL/FR and the
rear leg to RL/RR, keeps the hip (sideways) joints at their default angles, resamples
everything every 0.02 s (the policy rate; the last sample is the end of the plan, less than
0.02 s after the one before), turns the pitch into a quaternion, and
marks each foot's contact. `leg_ik` is the exact inverse of the leg geometry and is
used in the tests.

**Results (ground → box, nominal box placement).**

| Quantity | Value |
| --- | --- |
| Total jump time | 1.04 s (54 reference samples at 50 Hz) |
| Crouch before the push | center of mass 0.30 m → 0.22 m |
| Take-off speed (center of mass) | 1.60 m/s forward, 1.39 m/s up |
| Landing speed | 0.50 m/s downward |
| Largest nose-up pitch | 34° at take-off (the 0.6 rad limit) |
| Peak ground force | 221 N on the rear pair, 164 N on the front pair (robot weight 147 N) |
| Peak motor torque | 21.1 N m (rear thigh, catching the landing) |
| Landed feet | front at x = 1.83 m, rear at x = 1.47 m (box top 1.40–2.00 m) |
| Final stance | base at (1.64, 0.56) m, pitched 5° nose-up; head front 1.2 cm before the platform face |

What this means:
- The jump uses all the friction, all the nose-up pitch and all the motor margin it is
  allowed (90% of the torque-speed curve, reached while catching the landing).
- It pushes long and deep (0.36 s, 8 cm crouch) rather than short and hard. The DC
  motor loses torque as it spins faster, so a slower push gives more lift.
- There is little room on the box. The rear feet land 7.2 cm inside its front edge,
  and the robot stands with its head just short of the platform face. Errors in where
  the box ends up matter, which is what study 5.1 measures.

![Foot paths, side view](figures/jump_ground_to_box_foot_paths.png)

*Foot paths over the box. Blue: front feet. Orange: rear feet. Open circle: lift-off.
Filled circle: touch-down. Dotted: center of mass. Gray: the robot drawn with its real
collision shapes (trunk box, head, hip motors, legs) at the start, at the top of the
flight and at the end.*

![Foot motion over time](figures/jump_ground_to_box_foot_timeline.png)

*Foot height, forward position and contacts over time. Gray bands are the phases.
Left and right feet overlap because they move together in the side-view plan.*

![All four feet in 3D](figures/jump_ground_to_box_feet_3d.png)

![Trunk, forces, torques and joints](figures/jump_ground_to_box_jump_dynamics.png)

*Top: center of mass height, pitch, joint angles with the calf limits. Bottom: ground
forces on each pair (solid: vertical, dashed: forward), motor torques, and every
motor's torque against its speed. The gray area there is what the DC motor can
deliver, and every planned point lies inside it.*

The script also saves an animation of the jump (`jump_animation.gif`, or an MP4
video with `--video`) in `outputs/jump_to/ground_to_box/`, which is not in git.

**Using the reference in the jump policy (4.4).**
- *Load it:* `JumpReference.load(REFERENCE_FILES["ground_to_box"])` (from
  `go2_box_climb.common.formats`).
- *What is inside* (54 samples, one every 0.02 s = `POLICY_DT`, the last step shorter, from 0 to 1.04 s, env frame):

  | Field | Shape | Meaning |
  | --- | --- | --- |
  | `t` | (54,) | time [s] |
  | `base_pos` | (54, 3) | base position [m]: starts at (0.95, 0, 0.32), ends at (1.64, 0, 0.56) |
  | `base_quat` | (54, 4) | base orientation (x, y, z, w); pitch only |
  | `joint_pos` | (54, 12) | joint angles [rad] in `JOINT_NAMES` order; hips stay at their default angles |
  | `foot_contact` | (54, 4) | FL, FR, RL, RR touching a surface |

- *Timeline:* samples 0–18 all feet down; front feet leave at sample 19 (0.38 s), rear
  feet at sample 22 (0.44 s); all four land on the box at sample 32 (0.64 s); standing
  still at the end.
- *The final pose is not the default pose:* the robot ends with its head just short of
  the platform face (thighs 0.84 / 0.84 rad, calves −1.45 / −1.66 rad, front / rear).
  A success check should not require the default pose.
- *Scene for this reference:* box at the push target (`BOX_TARGET_POS`: flush,
  centered, square), robot standing in `DEFAULT_JOINT_POS` with its base 0.45 m
  behind the box front face, facing +x. The training environment can randomize around
  this with the ranges in `constants.py` (start distance, yaw, box placement).
- *Why a policy is needed, not a replay:* the motors are position-controlled with a
  soft spring (Kp = 25 N m/rad). Making the planned torques (up to 21 N m) needs the
  joint target to lead the actual angle by up to 0.85 rad. The MuJoCo check below
  confirms this: sending `joint_pos` as targets, the robot never moves forward. Even
  with the planned torques added, it falls short without feedback. With feedback on
  the trunk it lands. The policy has to learn that feedback.
- *What the policy must cope with:* in MuJoCo the planned jump with feedback still lands
  with foot friction 1.0 and 1.2 and with the trunk mass 5% off. It fails with foot
  friction 0.4, 0.6 and 0.8, and with the trunk mass 10% off. These limits belong to this
  simple controller; a trained policy can do better.
- *Not in the file:* the planned forces and torques. They are shown in the dynamics
  figure above, and saved with the full plan in `outputs/jump_to/ground_to_box/solution.pkl`.

**Replay with the real Isaac Sim Go2 (no physics).** To see the plan on the real
robot without a GPU, it is drawn in MuJoCo as a pure *kinematic replay*. No physics is
run: no time stepping, no motors, no controller. At every frame the robot is put in the
planned pose (base position, pitch, and the 12 joint angles), MuJoCo only computes
where each link is (forward kinematics), and the robot is drawn with its **real visual
meshes from the Isaac Sim Go2 USD**. That is 33 colored parts with about 400,000
triangles, exported once into `~/.cache/go2_box_climb/go2_visual_meshes/`. The box and
platform come from `constants.py`. A dotted trail follows each foot (blue front, orange
rear).

The replay also checks the plan in 3D with the real robot:

| 3D check | Result |
| --- | --- |
| Stance feet on their surface | within 0.6 mm |
| Closest robot collision shape (USD) to the ground, box or platform | 0.9 cm (front calf passing the box edge at landing) |

This check found the hip-angle error described above. Before that fix, the 3D robot's
stance feet were 11 mm off.

Videos: `outputs/jump_to/ground_to_box/replay_side.mp4` and `replay_three_quarter.mp4`
(H.264, 3× slow motion; not in git).

**Check in a second simulator: MuJoCo.** Isaac Sim needs an NVIDIA GPU, so the plan
is also tested in MuJoCo (a free physics engine that runs on a laptop). To compare
like with like:
- *Same robot:* the MuJoCo Go2 is built automatically from the same USD Isaac Sim
  loads: every link's mass, center of mass and inertia, every joint's position, axis
  and limits, and every collision shape. The box and the platform come from
  `constants.py`. The physics step is 0.005 s.
- *Same motors:* every 0.02 s a controller picks 12 joint targets. Every 0.005 s the
  motors apply τ = 25 (target − q) − 0.5 q̇, clipped by Isaac Lab's DC-motor curve.
- *Same contact rules:* no collisions between the robot's own parts (as in Isaac). The
  friction of every contact is the product of the two surfaces, as in Isaac: foot × 1.0 on
  the ground, foot × 0.5 on the box, 0.5 between box and ground. Friction uses an
  elliptic cone with `impratio` 100, so feet stick as in PhysX. MuJoCo's default
  contacts let the feet slowly creep sideways.
- *Same success rules:* the shared jump rules in `constants.py`. The attempt fails if
  the trunk or head touches anything, or if the body tilts past 60°. It succeeds when,
  during the last 1.0 s of the 3.0 s attempt, all feet are on the box top, the body is
  upright (< 20°) and nearly still (< 0.2 m/s).
- *Check that the two simulators agree:* holding the default pose, the MuJoCo Go2
  settles at 0.279 m. The Isaac Sim Go2 settles at about 0.28 m (4.1).

Three controllers turn the plan into joint targets. All of them only output targets,
like a policy:

| Controller | Joint target | Result in MuJoCo |
| --- | --- | --- |
| replay | the planned joint angle | **fails**: too weak to move forward; kicks its rear up, tips nose-first, and the head hits the ground at 0.84 s |
| feedforward | planned angle + (planned torque + 0.5 × planned joint speed) / 25 | **fails**: the front feet reach the box, but the rear feet come up short of its edge and the trunk hits the box at 0.81 s |
| feedback | as feedforward, but while feet are down the planned ground forces are corrected from the measured center of mass and pitch (spring-damper, stiffness 100 s⁻², damping 20 s⁻¹), kept in the friction cone, and turned into torques for all 3 joints of each leg with the foot's 3D Jacobian | **succeeds**: lands and settles on the box |

With feedback, the simulated trunk stays within 3.2 cm (forward), 2.3 cm (height) and
5.5° (pitch) of the plan for the whole jump. The joints are typically within 0.025 rad
(median; 0.33 rad at worst, briefly), and the feet within 7 cm of their planned paths
while swinging. The trunk ends within 0.1 cm of the planned stance, but the feet slide
forward and end 1.4 cm (front) and 2.1 cm (rear) from their planned spots. The box moves
0.02 cm. The touch-down is not clean: the plan brings the feet down at 3.1 m/s and does
not model the impact, so in simulation they bounce and slip before they hold. The motors stay inside the DC-motor curve. The 3D Jacobian matters: it gives the hip (sideways)
joints the torque they need. Without it, the legs splay out by 0.1 rad and the body
sags 2.5 cm, which is something the side-view plan cannot see.

![The plan in MuJoCo](figures/jump_ground_to_box_mujoco_comparison.png)

*The plan (dashed) against MuJoCo with each controller: trunk path (an X marks where a
run failed), forward position, height and pitch over time, and the feedback run's
motor torques against the DC-motor limit.*

![The jump under full physics in MuJoCo](figures/jump_ground_to_box_mujoco_frames.png)

*The feedback run under full physics (gravity, contacts, joint control), drawn with the
real Isaac Sim Go2: standing, crouched, take-off, flight over the box edge, landing,
and settled on the box. Faint dots: planned foot paths. Solid dots: simulated foot
paths (blue front feet, orange rear feet).*

The simulation videos (`outputs/jump_to/ground_to_box/mujoco_<controller>.mp4`, not in
git) draw the robot with its real Isaac Sim meshes. The meshes are visual only (no mass,
no collisions), so the physics is unchanged: same mass, inertia and standing height. The
planned foot paths are faint dots and the simulated ones solid dots.

MuJoCo is not PhysX: contacts and joint solvers differ, so this check does not replace
the test in Isaac Sim. It uses the same robot, motors and rules. The two
engines have only been compared on the standing height, so the jump itself still has to
be tested in Isaac Sim.

**Edge-clearance version of jump 1.** In Isaac Sim the tracking policy lands about 2 cm
closer to the box edge than planned, and a rear calf brushes the edge (4.4). This version
of the plan leaves more room there and at the platform. It uses the same model, motors and
friction, with eight more limits (`EDGE_CLEARANCE_SETTINGS` in `optimizer.py`):

| Limit | Value | Why |
| --- | --- | --- |
| Rear calf surface to the box's near top edge, flight and landing | ≥ 5 cm | the calf touch |
| Head surface to the platform face, box flush (the tightest case) | ≥ 3 cm | head contact counts as a fall |
| Rear feet inside the near edge | ≥ 12 cm | room for the policy's landing error |
| Pitch around and after touch-down | ≤ 0.1 rad | a nose-down landing pulls the rear legs back toward the edge |
| Front feet and front calves to that edge, in the air | ≥ 10 cm | the soft motors lag behind the leg swing; with less, the front feet clip the edge |
| Rear feet to that edge, in the air | ≥ 8.5 cm | the same |
| Motor curve used to swing a leg in the air | ≤ 50% (others 90%) | the soft motors can follow the swing |
| Base height in the crouch | ≥ 0.17 m | keeps the belly off the ground |

Plan values (exact shapes, 10 moments per step; the saved 50 Hz file agrees):

| Quantity | Original | Edge-clearance |
| --- | --- | --- |
| Rear calf surface to the box edge, flight / landing | 1.6 / 1.0 cm | 6.1 / 5.2 cm |
| The same to the calf's center line, 50 Hz file (the measure in 4.4) | 3.0 / 2.6 cm | 7.3 / 6.7 cm |
| Head to the platform face, box flush | 1.2 cm | 3.2 cm |
| Rear feet inside the near edge | 7.2 cm | 12.0 cm |
| Feet's downward speed at touch-down | 3.1 m/s | 2.2 m/s |
| Take-off speed, forward / up | 1.60 / 1.39 m/s | 1.40 / 1.87 m/s |
| Peak motor torque | 21.1 N m | 18.1 N m |
| Lowest base height in the crouch | 0.24 m | 0.17 m |
| Jump time, samples | 1.04 s, 54 | 1.11 s, 57 |
| Feet leave (front / rear) and land, sample times | 0.38 / 0.44, 0.64 s | 0.48 / 0.54, 0.82 s |

*Box gap in MuJoCo.* The jump environment places the box 0–0.15 m from the platform
(`BOX_GAP_RANGE`). The MuJoCo scene uses the middle, 0.075 m (`--gap` changes it). The jump
moves with the box, as in 4.4 (`place_on_box`). The plan itself is made for a flush box, so
the head has room at every gap.

MuJoCo with the feedback controller (new version). Distances are the smallest of the whole
run from the surface to the box's near top edge. "Touches" means anything but a foot on the
box top or the ground:

| Case (gap 0.075 m unless given) | Lands | Front feet | Rear feet | Rear calf | Head to platform | Touches | Slip, front / rear feet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gap 0 | yes | 5.2 cm | 4.8 cm | 2.7 cm | 4.0 cm | none | 8.9 / 3.3 cm |
| Gap 0.075 m | yes | 5.2 cm | 4.8 cm | 2.7 cm | 11.4 cm | none | 8.9 / 3.3 cm |
| Gap 0.15 m | yes | 5.2 cm | 4.8 cm | 2.7 cm | 18.9 cm | none | 8.9 / 3.3 cm |
| Landing 2 cm closer to the edge | yes | 5.3 cm | 2.9 cm | 1.8 cm | 13.4 cm | none | 8.9 / 3.3 cm |
| Landing 2 cm farther in, gap 0 | yes | 4.9 cm | 5.1 cm | 3.6 cm | 2.0 cm | none | 8.9 / 3.3 cm |
| Foot friction 0.8 | yes | 5.5 cm | 4.8 cm | 2.1 cm | 9.0 cm | none | 20.2 / 14.7 cm |
| Foot friction 1.2 | yes | 5.0 cm | 4.4 cm | 2.6 cm | 11.8 cm | none | 7.2 / 1.9 cm |
| Trunk mass −5% | yes | 4.7 cm | 3.1 cm | 2.3 cm | 6.9 cm | rear calves touch the box top, 0.83 s | 15.1 / 8.3 cm |
| Trunk mass +5% | yes | 5.8 cm | 4.4 cm | 2.3 cm | 14.5 cm | none | 6.4 / 1.8 cm |
| Trunk mass −10% | yes | 3.2 cm | 0.4 cm | none left | 4.0 cm | rear calves touch the box | 23.5 / 13.0 cm |
| Trunk mass +10% | yes | 6.1 cm | 1.5 cm | 1.2 cm | 17.9 cm | none | 4.7 / 1.7 cm |
| Foot friction 0.6 or 0.4 | no | – | – | – | – | – | – |

The original plan in the same simulation: 0.1 cm between rear calf and edge in the nominal
case, 25 ms of calf contact when it lands 2 cm closer, slip 6.1 / 8.3 cm.

What this means:
- Nothing touches the box's edge in the nominal case, or with the landing 2 cm off. The
  simulated robot keeps about half of the planned room, because the soft motors make it sag
  and lag behind. A larger calf margin (6.5–8 cm) made the jump fail more often.
- With foot friction 0.6 or less the jump fails. The plan still lands at the friction
  limit, as the original does, and nothing in it was changed to reduce slip.
- Costs: a higher, longer jump with a deeper crouch, and the front feet slip more while
  landing (8.9 cm against 6.1 cm in the original; the rear feet less, 3.3 against 8.3 cm).
- The policy has to be retrained (or at least evaluated) on this reference. It has not
  been run in Isaac Sim.

![Edge-clearance jump: foot paths](figures/jump_ground_to_box_edge_clearance_foot_paths.png)

![Edge-clearance jump: trunk, forces, torques and joints](figures/jump_ground_to_box_edge_clearance_jump_dynamics.png)

![Edge-clearance jump in MuJoCo, box 0.075 m from the platform](figures/jump_ground_to_box_edge_clearance_mujoco_comparison.png)

**Using the edge-clearance reference for RL (4.4).**
- *Select it:* pass `--reference references/jump_ground_to_box_edge_clearance.npz` to
  `train.py`, `eval.py` and `play.py`. Without it the scripts load `REFERENCE_FILES`
  (`common/formats.py`), which still points to the original.
- *Same format as the original:* 57 samples, one every 0.02 s (the last step is 0.007 s),
  from 0 to 1.107 s.
- *Contacts:* all feet down for samples 0–23, rear feet only 24–26 (from 0.48 s), no feet
  27–40 (from 0.54 s), all feet on the box from sample 41 (0.82 s).
- *Base:* from (0.95, 0, 0.318) to (1.623, 0, 0.559) m, starting in the default pose, 0.45 m
  behind the box. Lowest in the crouch: 0.17 m.
- *Joints at the landing sample* (front / rear): thigh 0.29 / −0.18, calf −1.62 / −1.03 rad.
  *Final pose:* thigh 0.824 / 0.601, calf −1.462 / −1.627 rad. The front legs therefore
  sweep back 0.5 rad after landing (0.8 rad in the original).
- *Box gap:* planned for a flush box (gap 0). Place it relative to the box, as 4.4 does.
- *Known limits* (MuJoCo, simple controller): front feet slip 8.9 cm at landing, it fails at
  foot friction 0.6 and below, and the rear calves touch the box when the trunk is 5–10%
  lighter. To be checked in Isaac Sim: calf touch rate, foot slip and success rate.

**Jump 2 (box → platform).** The robot stands on the box in jump 1's final pose and jumps
onto the 0.5 m platform. It lands with all four feet on the platform, the rear feet 22 cm in
from the edge, and ends standing. Released as `references/jump_box_to_platform.npz`.
Jump 2 starts exactly where jump 1 ends (`jump1_end_pose`, read from
`references/jump_ground_to_box_edge_clearance.npz`). That start pose moves with the box, and
jump 1 itself is unchanged: it is also placed relative to the box. The platform never moves,
so the gap between box and platform decides how far and how fast jump 2 must be.

*Goal.* Land on the platform normally, without a bounce, with room between every robot part
and the platform edge (the rear calves above all, as in jump 1). In MuJoCo every touch other
than a foot standing on a flat top is recorded, named ("RL_calf on the platform edge") and
marked in the videos. A touch is explained, not just counted as a failure.

*Where the box stands: its back face 6 cm before the platform face* (box center at
x = 1.64 m instead of 1.70 m; `JUMP2_BOX_GAP` in `optimizer.py`). This was found with the
box-position study (`box_gap.py`, `scripts/jump_to/box_gap_study.py`). For every gap, jump 2 is
planned again with the settings below, measured in the plan, and run in MuJoCo under 5 cases:
nominal, trunk mass −5% and +5%, the robot starting 2 cm closer to the platform, and foot
friction 0.8. In the plan the gap is treated as filled up to the box top: every robot part
then stays above box height there, which can only be more careful. The feet may stand only on
the real box, and the MuJoCo check uses the real gap.

![Jump 2: clearances and MuJoCo results for each box gap](figures/jump_box_to_platform_box_gap_study.png)

*Left: the smallest distance to an edge or face in the plan (solid), and between the head and
the platform in MuJoCo (dashed: nominal; dotted: the worst of the 5 cases). Right: each MuJoCo
case. A bounce means a foot that has landed on the platform is off it again for more than
50 ms. The shaded band is the chosen gap.*

| Gap | Take-off speed up (plan) | Rear calf top speed (plan) | MuJoCo: lands without a bounce (of 5) | What goes wrong |
| --- | --- | --- | --- | --- |
| 0 cm (flush) | – | – | – | no plan: the head has no room beside the platform face in the crouch |
| 2.5 cm | 1.87 m/s | 23.9 rad/s | 0 | the head hits the platform face |
| 4 cm | 1.88 m/s | 22.9 rad/s | 4 | trunk +5% bounces (415 ms) |
| 5 cm | 1.91 m/s | 23.1 rad/s | 4 | trunk +5% bounces (405 ms) |
| **6 cm** | **1.92 m/s** | **23.3 rad/s** | **5** | **none; some calf touches (below)** |
| 7 cm | 1.94 m/s | 23.5 rad/s | 2 | 3 cases bounce (115–420 ms) |
| 8 cm | 1.97 m/s | 24.1 rad/s | 0 | every case bounces (105–165 ms) |
| 10 cm | 2.00 m/s | 24.6 rad/s | 0 | nominal bounces (375 ms); the other 4 fail |
| 12.5 / 15 cm | 2.04 / 2.07 m/s | 25.2 / 25.7 rad/s | 0 | lands short, the head hits the platform top |

What this means:
- *Why a far box bounces.* The farther the platform, the faster the robot must leave the box,
  and the faster the rear calf motors must turn while pushing. A motor gives less torque the
  faster it turns (the DC-motor curve, 4.0). At 10 cm the rear calf motors in MuJoCo sit at
  that limit for most of the push. The robot leaves about 0.2 m/s too slowly and flies about
  5 cm lower than planned. Its front feet land about 0.1 s early and 24 cm short, and the
  "bounce" is the robot stepping its feet forward. The same plan with 15–20% stronger motors
  lands on time, which confirms the cause.
- *Why a close box hits the head.* While the robot crouches on the box, its head is beside
  the platform face, under the top edge. With less than about 4 cm of gap there is no room.
- *6 cm is the only gap where all 5 cases land without a bounce.* The push is slow enough for
  the motors to follow, so MuJoCo lands on time, where the plan says. The box may stand
  ±1.25 cm off this spot (tested below).
- *Not decided here:* where the box should stand is a shared contract (`BOX_TARGET_POS` and
  `BOX_GAP_RANGE` in `common/constants.py`, now flush and 0–15 cm). 6 cm is a proposal:
  changing it needs the team leader's approval, the push skill (4.5) to aim for it, and the
  jump policies (4.4) to train around it.

*Planner settings* (`BOX_TO_PLATFORM_SETTINGS`): jump 1's edge-clearance settings, plus:

| Setting | Value | Why |
| --- | --- | --- |
| Rear feet inside the platform edge after landing | ≥ 22 cm | the whole rear leg lands on the top, not on the edge |
| Rear feet / rear calves to the platform edge, in the air | ≥ 15 cm / ≥ 9 cm | the soft motors lag behind the leg swing; this keeps the calves off the edge |
| Head height above the scene outline | ≥ 6 cm | with less, the head hits the platform edge in MuJoCo when the trunk is 5% lighter |
| Knees above their feet while landing | ≥ 13 cm | no calf lies flat on the top or swings back to the edge when the legs give way |
| Friction used while pushing | ≤ 70% | the feet slip little on the box |
| Landing phase | ≥ 0.6 s | slower braking, so the robot does not tip forward onto its head |

The head limit is a height margin over the smoothed step outline the planner uses, not a
distance to the platform face. In the crouch the head still passes 2.5 cm in front of the
platform face, below its top edge (3.4 cm in MuJoCo).

*The plan at 6 cm.*

![Jump 2: planned foot paths](figures/jump_box_to_platform_foot_paths.png)

![Jump 2: foot contact timeline](figures/jump_box_to_platform_foot_timeline.png)

![Jump 2: forces, torques and joint speeds](figures/jump_box_to_platform_jump_dynamics.png)

![Jump 2: feet in 3D](figures/jump_box_to_platform_feet_3d.png)

- *Phases:* push 0.50 s (all four feet on the box), rear push 0.07 s (rear feet only),
  flight 0.28 s, landing 0.60 s; 1.45 s in all.
- *Take-off* at 0.57 s: 1.58 m/s forward and 1.92 m/s up. Body pitched 34° nose-up.
  Top of the flight: center of mass 0.88 m high at 0.77 s.
- *Touch-down* at 0.85 s: front feet 60 cm in from the platform edge, rear feet 22 cm in.
- *Limits reached:* 90% of the motor torque curve (rear calf up to 21.1 N m, 23.3 rad/s)
  and 70% of the friction. The independent physics check finds no overlap with the scene.
- *Room in the plan:* rear legs 13.7 cm from the platform edge; front legs 6.9 cm from the
  platform edge and 8.8 cm from the box's back edge; head 2.5 cm from the platform face;
  knees at least 13 cm above their feet while landing.

*Results in MuJoCo* (feedback controller, 11 cases):

| Case | Lands | Feet off the platform after landing | Touch-down (plan 0.85 s) | Touches |
| --- | --- | --- | --- | --- |
| nominal | yes | 0 ms | 0.84 s | none |
| trunk mass −3% / −5% | yes / yes | 0 / 0 ms | 0.86 / 0.84 s | rear calves on the platform top (90 ms) / rear calves on the platform edge (25 ms), then on the top (90 ms) |
| trunk mass +3% / +5% | yes / yes | 0 / 0 ms | 0.86 / 0.85 s | none / rear calves on the box top while crouching (110 ms) |
| foot friction 0.8 / 1.2 | yes / yes | 0 / 0 ms | 0.84 / 0.85 s | rear calves on the platform top (about 140 ms) / none |
| start 2 cm closer / farther | yes / yes | 0 / 0 ms | 0.85 / 0.84 s | none |
| box 1.25 cm closer / farther | yes / yes | 0 / 0 ms | 0.85 / 0.84 s | none |

Every case lands on time (within 0.02 s of the plan) and no landed foot leaves the platform
again. After touch-down the body rises at most 2.2 cm more than planned. In
the nominal run nothing but the feet touches, and the closest parts to the platform's top edge
are the head (3.4 cm), the front feet (6.3 cm) and the rear calves (7.9 cm).

![Jump 2 in MuJoCo, trunk 5% lighter: the rear calves touch the platform edge](figures/jump_box_to_platform_calf_touch_mujoco.png)

*Trunk 5% lighter, at 0.78 s (6x slower video). The "touches" row marks the calf touches in
magenta.*

*Why the rear calves touch in some cases:*
- *Lighter trunk or less friction (−3%, −5%, friction 0.8).* The robot leaves the box tilted
  further nose-up than planned: at 0.70 s the body is 25–30° nose-up, against 20° in the plan
  and 22° in the nominal run. With less friction the rear feet slide back about 8 cm on the box
  during the push, so they cannot give the planned nose-down turn. With a 5% lighter trunk the
  body keeps turning nose-up in the air (−56°/s), while the nominal run turns nose-down
  (+85°/s). A body tilted back carries its rear hips lower, so the rear knees cross the edge
  about 10 cm lower than in the nominal run: at the height of the platform top. The knee (the
  top of the calf) grazes the edge. Then, while the body levels out, the calves rest on the
  top for 0.05–0.15 s.
- *Heavier trunk (+5%).* The body sinks deeper in the crouch on the box, and the rear knees
  touch the box top for 0.11 s.
- *Not fixed in the plan:* more room for the rear calves leaves the plan unchanged (that limit
  is not the one shaping the jump). Landing the rear feet farther in makes every case fail. A
  gentler push (60% friction) lets the head hit the platform at −5%. These touches come from
  the robot leaving the box differently from the plan, not from too little room in the plan.
  The tracking policy (4.4), trained with these disturbances, can react to the actual tilt.

*Limits:* MuJoCo with a simple controller, not Isaac Sim. The head is the tight spot: it passes
0.3 cm from the platform when the trunk is 5% lighter. To check in Isaac Sim: calf touch rate,
head clearance and landing without a bounce under the jump environment's randomization.

**How to run.** It needs CasADi, matplotlib and the USD library, plus MuJoCo and a
video encoder for the MuJoCo check (`pip install casadi matplotlib usd-core mujoco
imageio-ffmpeg`), but not Isaac Sim. It runs on any computer.
```bash
python scripts/jump_to/plan_jump.py                         # edge-clearance plan, draft + plots to outputs/jump_to/ground_to_box_edge_clearance/
python scripts/jump_to/plan_jump.py --version original      # the original plan, to outputs/jump_to/ground_to_box/
python scripts/jump_to/plan_jump.py --start-distance 0.40   # another start distance (0.35-0.60 m)
python scripts/jump_to/plan_jump.py --figures               # also copy the PNG figures to docs/figures/
python scripts/jump_to/plan_jump.py --release               # also write references/jump_ground_to_box_edge_clearance.npz
python scripts/jump_to/plan_jump.py --video                 # also write an MP4 animation for phones
python scripts/jump_to/replay_mujoco.py                     # draw the plan with the real Isaac Sim Go2 (no physics) + 3D check + videos
python scripts/jump_to/replay_mujoco.py --viewer            # also loop it in MuJoCo's 3D window
python scripts/jump_to/simulate_mujoco.py                   # run the plan in MuJoCo (3 controllers, box 0.075 m from the platform) + figure + MP4 videos
python scripts/jump_to/simulate_mujoco.py --gap 0           # another box-platform gap [m]; --version original for the old plan
python scripts/jump_to/simulate_mujoco.py --viewer          # also watch it in MuJoCo's 3D window
python scripts/jump_to/plan_jump.py --jump box_to_platform --mujoco   # jump 2 at the 6 cm gap, to outputs/jump_to/box_to_platform/, + MuJoCo cases
python scripts/jump_to/plan_jump.py --jump box_to_platform --release  # also write references/jump_box_to_platform.npz (--figures: copy the PNGs)
python scripts/jump_to/plan_jump.py --jump box_to_platform --gap 0.05 # jump 2 for another box gap [m]
python scripts/jump_to/box_gap_study.py --figures           # jump 2: plan + MuJoCo check for every box gap (~10 min, all cores)
python -m pytest -q tests/test_jump_to.py                # leg math, scene, physics check, full solves, MuJoCo (~4 min)
```
Every planning run prints the physics check. Without Isaac Lab, `robot_params.py`
reads the Go2 USD from the Isaac Sim 6.0 asset server address that Isaac Lab itself
uses.

**Code.** `go2_box_climb/skills/jump/to/`:
- `robot_params.py`: robot numbers from the Go2 USD (geometry, link masses, center
  of mass, inertia, collision shapes, joint limits).
- `planar_model.py`: side-view leg math (forward and inverse kinematics, Jacobian,
  torques, rotations).
- `optimizer.py`: the jump problem and the solver.
- `physics_check.py`: the independent physics check.
- `reference.py`: solution → `JumpReference`.
- `plots.py`: figures and animation.
- `mujoco_model.py`: the MuJoCo Go2, box and platform, built from the USD and
  `constants.py`, plus the export of the real visual meshes.
- `mujoco_replay.py`: kinematic replay with the real meshes, the 3D check, and the videos.
- `mujoco_sim.py`: the motor contract, the three controllers, the jump rules and the video.
- `box_gap.py`: the jump-2 checks and box-position study: edge clearances in the plan; in
  MuJoCo every touch (named), bounce after landing, and distances to the platform edge.

Also `scripts/jump_to/plan_jump.py`, `scripts/jump_to/replay_mujoco.py`,
`scripts/jump_to/simulate_mujoco.py`, `scripts/jump_to/box_gap_study.py` and `tests/test_jump_to.py`.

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

RL only, no reference motion, legs colliding from iteration 0. `policies/jump_from_scratch/double.pt` jumps
ground → box → platform in one attempt; `downbox.pt` climbs back down by way of the box. Both read 108 inputs and
trained with commands delayed 0 to 40 ms, random ground and box friction and shoves of up to 1 m/s; the climb's last
stage adds a cost on each foot's height above its body, which lowered its feet's mean peak height from 0.17 m
above the body to 0.01 m below it. Video (`final_results/jump_from_scratch.mp4`, not in git): training from
iteration 0, then both policies in the warehouse, up and back down.

![Success by condition](figures/jump_from_scratch_success.png)

The climb, `double.pt`: 1024 attempts per condition, 95 % intervals; a double counts with one clean leap per jump. The way
down, `downbox.pt`, succeeds in 100 % of 1024 attempts without delay, 99.8 % at 20 ms, 96.2 % at 40 ms, 76.8 % on slippery
ground and 74.9 % and 41.1 % under 0.5 and 1 m/s shoves.

Stages run in order, each loading (`--load`) the previous one's last checkpoint; the way down loads 3300.
Every stage runs `scripts/jump_from_scratch/train.py`.

| Stage | `--jump` | `--variant` | `--seed` | `--max_iterations` | Ends at |
| --- | --- | --- | --- | --- | --- |
| Box, hip penalty | `ground_to_box` | `steps_selfcol_hipdev` | 5 | 2401 | 2400 |
| Clean landing, side-touch cost | `ground_to_box` | `steps_selfcol_hipdev_fch` | 7 | 751 | 3150 |
| One leap | `ground_to_box` | `steps_selfcol_hipdev_fch_gc` | 7 | 51 | 3200 |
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
JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/play.py --jump double --checkpoint policies/jump_from_scratch/double.pt
```

Conditions: `nominal`, `delay_1`, `delay_2`, `fric_low`, `push_0.5`, `push_1.0`, `start_side`.

**Code.** `go2_box_climb/envs/jump_from_scratch/`, `go2_box_climb/skills/jump/jump_from_scratch/`, `scripts/jump_from_scratch/`, `tests/test_jump_from_scratch.py`. Released policies: `policies/jump_from_scratch/`.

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

**Presentation video** (`scripts/push_mppi/record_swarm.py`). Many pushes at once, each robot
with its own `PushMPPISkill` (`mppi_planner`) and a random start: the box anywhere in a square in
front of the platform (x −0.8…0.6 m, y ±1.2 m, yaw ±30°), the robot 0.9–1.3 m behind it. All
boxes go to the full task's `BOX_TARGET`. Two layouts:

- `grid` (default, 64 environments, 8 × 8, 9 m apart): every scene draws the debug markers
  above, 3× thicker. The camera starts close on one scene and rises to a view of the whole grid.
- `overlay`: every environment on the same spot (`env_spacing` 0). Isaac Lab does not let
  environments collide, so each robot only touches its own box and platform. One robot keeps
  its normal look; the others are see-through "ghosts".

The robots plan one after another on the CPU, so recording is slow (64 robots: ~45 min for 30 s).
Each run also saves every frame's poses and markers to `logs/push_mppi/swarm/*.npz`;
`--replay` plays them back without any planning (~1 min) to change the look, the camera or the
main robot. Result of the recorded grid run (seed 0): 43 of 64 pushes succeeded within 30 s; the
others were still correcting the box near the goal.

```bash
python scripts/push_mppi/record_swarm.py --mode headless --video                         # 64-env grid
python scripts/push_mppi/record_swarm.py --mode headless --video --layout overlay --num_envs 20
python scripts/push_mppi/record_swarm.py --mode headless --video --replay logs/push_mppi/swarm/<name>.npz
```

**Code.** `go2_box_climb/skills/push_mppi/` (`model.py` planar model, `cost.py` cost,
`distance_field.py` walking-distance field, `mppi.py` planner, `path_planner.py` Dubins
box path, `push_skill.py` `PushConfig`, the presets and the skill; no simulator needed),
`scripts/push_mppi/` (`run_push.py`, `scenarios.py`, `debug_viz.py`, `record_swarm.py` presentation video, `hesitation.py` stall
diagnosis, `run_study.py` study launcher and tables, `STUDY_COMMANDS.md` the study commands),
`tests/test_push_mppi.py`.

### 4.6 Full chain: push → jump → jump
_Not started._

### 4.7 Sequencer

**What it does.** The sequencer picks the next skill each time one ends. The order is always push → walk
to the jump start → climb → walk to the way-down start → way down.

**Fixed sequencer** (`FixedSequencer`, `fixed.py`). Runs the plan in order. A failed push is retried up to
three times; any other failure ends the episode. The push target is `BOX_TARGET` (box 6 cm from the platform).

**Value-based sequencer** (`ValueSequencer`, `value.py`). Same order, but two choices compare values

    V = P(the climb succeeds) − 0.002 × (extra time in s)      (10 s cost as much as 2 % success)

1. *After a failed push* (not a fall): accept the box where it is, or push again?
   accept = P(climb | box as it is); push again = P(push) × P(climb | box at the target) − 0.002 × mean push time.
   Only accepted inside the box placements the models were fitted on (gap 0–18 cm, ±15 cm, ±15°).
2. *When the walk to the jump start ends*: jump now, or walk there again?
   Walks again only if this raises V by at least 0.05 (smaller gains are within the models' error),
   at most twice per episode.

**Success models** (`value_model.py`). One per jump skill: P(success | start). Inputs (6): the box gap to
the platform, its sideways offset and yaw, and the robot's distance behind the box, sideways offset and
heading, all in the box's frame. Model: logistic regression on these inputs and their squares and products
(so it can learn "too close" and "too far"). For the TO climb, P = P(jump 1) × P(jump 2 from where jump 1
lands). Data: `collect_jump_data.py` runs the normal jump evaluation with start ranges wider than training
(box gap 0–18 cm, ±15 cm, ±15°; robot 0.36–0.70 m behind, ±15 cm, ±20°), 4096 attempts per jump, so it
contains failures. Held-out (20 %) results:

| Jump | Success in the data | AUC (ranking) | Brier score (model / constant) |
| --- | --- | --- | --- |
| TO jump 1 (ground → box) | 95 % | 0.95 | 0.024 / 0.045 |
| TO jump 2 (box → platform) | 92 % | 0.91 | 0.048 / 0.058 |
| RL climb (ground → platform) | 67 % | 0.94 | 0.093 / 0.222 |

![Value model: calibration and what it learned](figures/value_model_fit.png)

What the models learned: inside the covered range the box placement hardly matters. The RL climb fails when
the robot starts more than about 20 cm to the side or turned more than about 15–20°; TO jump 1 fails when
the robot starts closer than about 0.38 m behind the box.

**How to run.**
```bash
python scripts/sequencer/collect_jump_data.py --method to --jump ground_to_box --checkpoint <run>/model_1499.pt --num_envs 1024 --rounds 4
python scripts/sequencer/collect_jump_data.py --method rl --jump double --checkpoint <run>/model_5000.pt --num_envs 1024 --rounds 4
python scripts/sequencer/fit_value_model.py        # -> outputs/sequencer/value_model.pkl, fit.json, fit.png; copy the .pkl to policies/sequencer/
python scripts/full_task/run_task.py --push mppi --jump to --sequencer value [--hard] --mode headless
python -m pytest tests/test_sequencer.py
```

**Where the code is.** `go2_box_climb/sequencer/` (`fixed.py`, `value.py`, `value_model.py`, `episode.py`),
`scripts/sequencer/`, `scripts/full_task/run_task.py`, `tests/test_sequencer.py`; the released model is
`policies/sequencer/value_model.pkl`.


### 4.8 Evaluation tools

#### Can the controller keep up with the robot?

At 50 Hz the robot needs a new action every 20 ms. The push controller in
`run_task.py --push mppi` plans once every five steps. MPPI tests 256 command
sequences over the next 2 s. It has 100 ms between plans, but if it runs inside
`PushSkill.act`, the walking policy has to wait for it on that step.

We timed the released policies on an Intel Xeon Platinum 8592+ with one policy
thread. Times are in ms. The **p99** is the time that 99% of calls finish within.
The table shows one run per setup. Both ways to climb use the same full task,
including the top box and the way down.

| Call | Budget | Mean | p99 |
| --- | ---: | ---: | ---: |
| Walking | 20 | 0.13 | 0.15 |
| Tracking: ground to box | 20 | 0.72 | 0.78 |
| Tracking: box to platform | 20 | 0.74 | 0.81 |
| From scratch: climb | 20 | 0.45 | 0.49 |
| From scratch: way down | 20 | 0.46 | 0.50 |
| Choose the next skill | 20 | <0.01 | <0.01 |
| MPPI: box | 100 | 21.79 | 27.67 |
| MPPI: top box | 100 | 25.09 | 29.80 |
| Push step that runs MPPI | 20 | 22.17 | **28.09** |
| Loop with tracking, MPPI inline | 20 | 3.00 | **27.18** |
| Loop from scratch, MPPI inline | 20 | 2.92 | **26.58** |
| Push step with a separate process, both boxes | 20 | 0.38 | 0.50 |
| Loop with tracking, separate process | 20 | 0.61 | 1.80 |
| Loop from scratch, separate process | 20 | 0.58 | 1.35 |

**Why separate the planner?** Across three runs, 79% to 93% of the steps that
replanned for the lower box took more than 20 ms. In the timing test we gave
MPPI its own process on another CPU. The policy sends the robot and box poses
and uses the newest finished velocity command, or zero before the first reply.
None of 49,308 push steps exceeded 20 ms, compared with 19% inline on the same
starts. A separate thread was less reliable: in one run six steps started more
than 20 ms late. The task script itself still runs MPPI inline.

**What the test covers.** The fixed sequencer runs the real skills. We time
status checks, skill changes and actions, not the world update. We integrate
walking commands between pushes and replay synthetic jumps, advancing the
sequence if the replay does not trigger a landing. This measures computation,
not jump success. We did not time Isaac Sim or the Go2's onboard computer.

Plans were about 75 ms old on average and 120 ms old at p99. The planar push
model takes one command per 100 ms, so it misses changes within that window.
All 12 lower-box and 6 top-box pushes succeeded both inline and with the process.
Mean position errors were 2.2 cm and 1.9 cm. Feeding the model the previous
window's command instead also gave 18 successes, with errors of 2.0 cm and 1.3 cm.

**Run it** from the repository root in the project environment on Linux with
at least two available CPUs:

```bash
python -m go2_box_climb.eval.compute_time
```

`go2_box_climb/eval/compute_time/` contains the measurements (`__main__.py`),
planner comparison (`worker.py`) and synthetic inputs (`world.py`). The first
episode is a warm-up. We time 40 lower-box and 20 top-box pushes inline, then
compare the three setups on the same 12 and 6 starts. Each climb method runs
12 full episodes inline and 5 per worker setup at 50 Hz. `paired` is the inline
comparison and `delayed` is the extra 100 ms check. The summary and raw samples
go to `outputs/compute_time/full/`. Add `--smoke` for one measured episode per
condition in `outputs/compute_time/smoke/`.

### 4.9 Sim-to-sim transfer (MuJoCo)

**What it does.** We run the finished system, unchanged, in a second physics engine (MuJoCo). The skills,
policies, push controller and both sequencers are the same files and the same weights. Only the simulator
changes. This tests how much each part depends on the details of Isaac Lab's physics (PhysX), which is a
cheap first look at how it might do on the real robot. Nothing was retrained or tuned for MuJoCo.

**Design.**
- *Same interface.* Every skill already takes a `TaskState` and returns 12 joint actions, so only the
  simulator side is new. `MujocoTaskEnv` (`go2_box_climb/sim2sim/mujoco_env.py`) has `reset(robot pose, box
  pose)`, `step(12 actions)` and `state() → TaskState`.
- *Same robot.* The scene is the TO part's MuJoCo model: the Go2 is read from the same USD file Isaac Sim
  loads (masses, inertias, joints, collision shapes); box and platform come from `common/constants.py`.
  Friction is combined as PhysX does (multiplied), with an elliptic friction cone so feet do not creep.
- *Same motors.* One step = one policy step (20 ms): joint target = default pose + 0.25 × action, held for
  four 5 ms physics steps; at each one the Isaac Lab DC-motor torque is applied (PD 25 / 0.5, at most
  23.5 N·m, falling to 0 at 30 rad/s). Isaac's Go2 has no joint armature or joint friction, so neither has MuJoCo.
- *Same sensors.* Velocities in the world frame, quaternions (x, y, z, w), foot centers, and foot contact =
  more than 1 N on the foot (largest value over the policy step, as Isaac's contact sensor is read).
  The legs collide with each other for the RL jumps, as in Isaac.
- *Same episodes.* The episode logic (starts, skills, trial log) lives in `sequencer/episode.py` and is
  used by both runners, so episode *n* starts from the same robot and box pose in both simulators and the
  logs have the same format.
- Checks (`tests/test_sim2sim.py`): standing height 0.28 m as in Isaac, feet do not slide, the foot forces
  carry the robot's weight, joint order, velocity frames, box sliding distance with friction 1, no box creep
  below its sliding force, and (rigid contacts) feet that do not sink.

**Two contact settings.** MuJoCo's default contacts are *soft*: a foot pushing hard sinks into the floor
(2.4–3 cm during a jump push-off) and springs back. PhysX contacts are *rigid*: the foot stays on the
surface. `MujocoTaskEnv(rigid_contact=True)` (`--rigid_contact`) makes MuJoCo's contacts rigid too. A
MuJoCo contact cannot be stiffer than its time step allows, so this mode runs MuJoCo at 1 ms steps with a
2 ms contact time constant (the default is 20 ms). The motor torque is still computed once per 5 ms, as in
Isaac. Friction is unchanged; a "per-direction" friction model was rejected because it lets a pushed box
creep below its sliding force (a test checks this).

**Results, each skill alone** (`eval_skills.py`, 64 starts each; jumps from starts in the trained range):

| Skill | MuJoCo, default contacts | MuJoCo, rigid contacts | Isaac Lab |
| --- | --- | --- | --- |
| Walking: forward 0.3 / 0.6 / 1.0 m/s | 0.31 / 0.61 / 1.00 m/s | 0.30 / 0.61 / 1.01 m/s | 0.30 / 0.61 / 1.00 m/s |
| Walking: sideways 0.4 m/s, turning 0.8 rad/s | 0.42 m/s, 0.78 rad/s | 0.41 m/s, 0.79 rad/s | 0.40 m/s, 0.79 rad/s |
| Push | 61/64 | 60/64 | 63/64 |
| TO climb (jump 1 → jump 2) | 43/64 | 63/64 | 100 % |
| RL climb | 0/64 | 15/64 | 100 % |
| RL way down | 0/64 | 11/64 | 100 % |

**Results, full task** (32 episodes from the same seed-0 starts as the Isaac runs, fixed sequencer,
`run_task_mujoco.py`). Each cell is "completed / reached". With the value sequencer the MuJoCo results with
default contacts are the same (0/32), except that it accepts the two overshot boxes.

| Component | Isaac TO | Isaac RL | MuJoCo default, TO | MuJoCo default, RL | MuJoCo rigid, TO | MuJoCo rigid, RL |
| --- | --- | --- | --- | --- | --- | --- |
| Push | 31/32 | 31/32 | 30/32 | 30/32 | 29/32 | 29/32 |
| Walk to the jump start | 31/31 | 31/31 | 30/30 | 30/30 | 29/29 | 29/29 |
| Climb (both jumps) | 31/31 | 28/31 | 10/30 | 0/30 | 29/29 | 6/29 |
| Walk to the way-down start | 31/31 | 28/28 | 10/10 | – | 29/29 | 6/6 |
| Way down (RL in both) | 31/31 | 28/28 | 0/10 | – | 5/29 | 2/6 |
| **Full task** | 31/32 | 28/32 | 0/32 | 0/32 | 5/32 | 2/32 |

![Isaac Lab vs MuJoCo per component](figures/sim2sim_components.png)

**Why the jumps fail: the same jump in both simulators.** `record_isaac_jump.py` records one jump in Isaac
at every 5 ms physics step. `compare_jump.py` puts MuJoCo in Isaac's exact state at the start of the jump
and sends it Isaac's motor commands in the same order, so every difference comes from the physics. It
compares the robot's whole-body momentum, which only contact forces and gravity can change. Findings for
the RL climb (figure below):
- The motor torques are identical for the same state (difference 0.0 N·m). The motors are not the cause.
- With default contacts, the rear feet sink into the floor (2.4 cm in the first hop, 1.3 cm in the main
  push-off). When the legs
  start to lift, the sunken feet spring back and keep pushing for about 30 ms longer than in Isaac (Isaac
  unloads them at 0.27 s, MuJoCo at 0.31 s). This push acts behind the centre of mass. At take-off the
  robot has 31 % more upward momentum (24.2 vs 18.5 N·s) and 3.7 times more nose-down angular momentum
  (1.74 vs 0.47 N·m·s) than in Isaac, so it rotates nose-down and falls.
- With rigid contacts the feet stay on the surface, and most of the gap closes (upward 21.0 N·s, nose-down
  0.84 N·m·s). A gap of about 4 N·s in forward momentum remains. It builds up through friction while the
  feet leave the ground. Isaac's contact sensor reports only the forces normal to the surface, so this
  last difference cannot be split further from Isaac's side.
- The way-down jump shows the same: with default contacts the feet sink 3 cm when hopping off the
  platform; with rigid contacts the first hop matches Isaac, but a 10 % larger push makes the robot land
  on the box 40 ms later, and from there the motion is different.

![Same start and motor commands: RL climb in Isaac and MuJoCo](figures/sim2sim_jump_double.png)

**How sensitive each jump policy is to the contact.** `contact_sweep.py` repeats the jump tests (128
starts) from rigid (2 ms) to soft (20 ms) contacts. The TO climb stays at 88–99 % over the whole range.
The RL climb drops to 0 % as soon as the floor is a little soft (10 ms), and the RL way down changes
erratically (16 %, 29 %, 2 %) between nearby settings.

![Jump success vs contact softness](figures/sim2sim_contact_sweep.png)

**What the results mean.**
- *Walking and pushing transfer almost unchanged.* Their contacts are gentle and slow, so the floor's
  softness hardly matters. The walking policy was also trained with random friction, mass and shoves, and
  the push controller replans every 0.1 s with its own model, correcting whatever the physics does differently.
- *The jumps fail mainly because the contacts differ.* A jump depends on a short, very hard push (up to
  ~350 N per foot pair for 0.1 s). That is where soft and rigid contacts differ most. With contacts like
  PhysX's, the TO climb works again (63/64).
- *The TO-tracking policy is robust, the RL policies are not.* The TO policy follows a reference plan that
  respects the motor and friction limits, and it learned to correct deviations from that plan. When the
  physics pushes it off course, it steers back to the plan. The RL policies found their own jump in Isaac
  by trial and error, and nothing in training made it robust to the contact itself (only friction, mass
  and shoves were randomized). Their motion relies on the exact timing of PhysX's contact forces: even the
  small differences left with rigid contacts (a few ms of extra push, some extra friction) make 75–85 % of
  the RL jumps fail. The more freedom a policy had to exploit one simulator, the less it transfers.
- The whole task in MuJoCo is limited by the RL way-down jump, which both methods use.

**How to run** (no Isaac Sim needed, except for `record_isaac_jump.py`; `MUJOCO_GL=egl` is set automatically for videos):
```bash
python -m pytest tests/test_sim2sim.py
python scripts/sim2sim/eval_skills.py --episodes 64 --workers 16 [--rigid_contact]       # each skill alone
python scripts/sim2sim/eval_skills.py --episodes 3 --video 3 --speed 1.5                # one video per skill, 3 attempts each, 1.5x speed
python scripts/sim2sim/run_task_mujoco.py --jump to --sequencer fixed --episodes 32 [--rigid_contact]  # full task (also --jump rl, --sequencer value, --hard)
python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 1 --mode gui             # watch in the MuJoCo viewer
python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 1 --workers 1 --video 1  # record to videos/sim2sim/
python scripts/sim2sim/compare.py --isaac <Isaac run dirs> --mujoco <MuJoCo run dirs>    # component table + figure
python scripts/sim2sim/record_isaac_jump.py --skill double --mode headless              # one jump in Isaac (also downbox, ground_to_box)
python scripts/sim2sim/compare_jump.py outputs/sim2sim/jump_compare/isaac_double_0.npz   # same jump in MuJoCo, momentum figure
python scripts/sim2sim/contact_sweep.py --episodes 128 --workers 16                     # success vs contact softness
```
Output: `outputs/sim2sim/` (logs, jump recordings), `videos/sim2sim/` (full-task videos, real speed, side view) and `videos/sim2sim/skills/` (one video per skill).

**Where the code is.** `go2_box_climb/sim2sim/mujoco_env.py` (environment), `go2_box_climb/sim2sim/video.py`
(video recorder), `go2_box_climb/sequencer/episode.py`, `scripts/sim2sim/` (`eval_skills.py`,
`run_task_mujoco.py`, `compare.py`, `record_isaac_jump.py`, `compare_jump.py`, `contact_sweep.py`),
`tests/test_sim2sim.py`.

## 5. Studies and results

### 5.1 Box placement study
_Not started._

### 5.2 Sequencer vs. fixed order

Full task in Isaac Lab, 32 episodes per run, same starts. *Hard*: the walk to the jump start ends with a
random error (up to 15 cm short or 10 cm too far, ±20 cm sideways, ±20°), as an imprecise walk would
(`run_task.py --hard`).

| | TO, fixed | TO, value | RL, fixed | RL, value |
| --- | --- | --- | --- | --- |
| Full task, normal starts | 31/32 | 32/32 | 28/32 | 29/32 |
| Boxes accepted after a failed push | 0 | 1 | 0 | 3 |
| Full task, hard starts | 31/32 | 30/32 | 20/32 | 21/32 |
| Climb, hard starts | 31/31 | 31/31 | 20/30 | 23/31 |
| Extra walks, hard starts | 0 | 7 | 0 | 8 |
| Mean time, hard starts | 42.1 s | 43.0 s | 41.1 s | 43.2 s |

- Normal starts: one more success per jump method. It comes from choice 1: an overshot box was often still
  in a place the jump handles, so the sequencer accepted it instead of pushing again.
- Hard starts: it walked again before 7 and 8 risky jumps. The RL climb rises from 20/30 to 23/31; two of
  those episodes then fail on the way down (timeouts), so the task rises from 20 to 21. The TO climb
  succeeds every time with both sequencers; its two failures with the value sequencer are a push and a
  way-down timeout, not a sequencer choice.
- The extra walks cost 1–2 s per episode. With 32 episodes, one episode is within chance: the value
  sequencer helps mainly by turning failed pushes into usable boxes and by avoiding risky jump starts.


### 5.3 TO-guided RL vs. RL from scratch
_Not started._
