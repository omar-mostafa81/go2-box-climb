# go2-box-climb

A Unitree Go2 in a warehouse climbs onto a 0.5 m staging platform by pushing a
0.25 m cardboard delivery box against it and jumping ground → box → platform. Simulated in Isaac Lab. Course project for
ROB-GY 6323.

- **Install:** [docs/installation.md](docs/installation.md)
- **How everything works:** [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
- **Rules for everyone (and every AI agent):** [CLAUDE.md](CLAUDE.md)

## Viewing the simulation

Every script that starts Isaac Sim has the same `--mode` option:

| Mode | What happens | Use it for |
| --- | --- | --- |
| `--mode gui` (default) | Opens the Isaac Sim window on this computer | Working at the computer that runs the sim |
| `--mode headless` | No window at all; fastest | Training, batch evaluation |
| `--mode stream` | No local window; the view is streamed over WebRTC | Watching from another computer (laptop) |

Example (from the repository root, `conda activate isaaclab`, and
`export OMNI_KIT_ACCEPT_EULA=yes` once per terminal):

```bash
python scripts/view_scene.py --mode gui
python scripts/view_scene.py --mode stream
python scripts/view_scene.py --mode headless --duration 5
```

### Choosing the world (`--scene`)

| Scene | What it is |
| --- | --- |
| `--scene basic` (default) | Box and platform on a plain floor. Loads fast. |
| `--scene warehouse` | Same task inside a full warehouse: cardboard delivery box, staging platform with pallets, racks, forklift. The final test world. |

```bash
python scripts/view_scene.py --scene warehouse --mode gui
```

The first warehouse start downloads about 1,800 3D-model files from NVIDIA
(several minutes). They are cached in `/tmp`, so later starts are fast.

### Streaming to another computer

1. On the viewing computer, install the **Isaac Sim WebRTC Streaming Client**
   (download it from NVIDIA's Isaac Sim documentation, "Livestream Clients" page).
2. On the simulation computer, run a script with `--mode stream`. It prints:
   `[STREAM] ... connect to: <IP address>`. This is the IP of the computer
   running the simulation, detected automatically, so nobody needs to configure
   it. Each teammate simply uses the IP their own script prints.
3. Wait until the script prints `Scene running`, then open the client, enter
   that IP and connect.

Both computers must be on the same network (or VPN). If the client cannot
connect, check that the firewall on the simulation computer allows ports
**49100 (TCP)** and **47998 (UDP)**. Only one client can be connected at a time.

### Recording a video (`--video`)

When you cannot watch live (for example on a cluster), add `--video` to a
playback script. It saves what the camera sees as an MP4 in `videos/` (ignored
by git). It also works with `--mode headless`: no window is opened.

```bash
python scripts/locomotion/play_keyboard.py --mode headless --video --auto "0.3,0,0,8,0.27;0,0,0,2"
python scripts/locomotion/play.py --stage a --mode headless --video --duration 10 --checkpoint logs/rsl_rl/go2_walk/<run>/model_999.pt
```

The script prints `[VIDEO] Saved ... to: .../videos/<name>_<date_time>.mp4`.
Copy that file to your computer to watch it, for example with
`scp <user>@<cluster>:<path to repo>/videos/*.mp4 .`. Recording works in
`scripts/locomotion/play.py` and `play_keyboard.py` so far. Other scripts accept
the flag but do not record yet.

## Push skill (MPPI)

Each test scenario (`scripts/push_mppi/scenarios.py`: A–E at the platform, L1–L8 on open
floor) sets the box start, goal, area, platform and timeout, so only its name is needed:

```bash
python scripts/push_mppi/run_push.py --scenario A                          # headless, 1 episode
python scripts/push_mppi/run_push.py --scenario L7 --mode gui --debug_viz  # watch, with markers
python scripts/push_mppi/run_push.py --scenario B --mode stream --episodes 5
```

Optional: `--episodes N`, `--seed S`, `--heading_mode always|near`,
`--path_mode direct|dubins` (dubins is experimental). Details: section 4.5 of the
[project report](docs/PROJECT_REPORT.md).

## Jump learned from scratch

RL only, no reference motion, legs colliding from iteration 0. `policies/jump_from_scratch/double.pt` jumps
ground → box → platform in one attempt; `downbox.pt` climbs back down by way of the box. Both read 108 inputs and
trained with commands delayed 0 to 40 ms, random ground and box friction and shoves of up to 1 m/s; the climb's last
stage adds a cost on each foot's height above its body, which lowered its feet's mean peak height from 0.17 m
above the body to 0.01 m below it. [Video](docs/jump_from_scratch.mp4): training from
iteration 0, then both policies in the warehouse, up and back down.

![Success by condition](docs/figures/jump_from_scratch_success.png)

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

## Repository layout

See "Repository layout" in [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md).
