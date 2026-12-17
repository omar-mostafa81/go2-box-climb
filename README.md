# go2-box-climb

A Unitree Go2 climbs a 0.5 m warehouse platform, about twice its height, in Isaac Lab. It pushes a
0.25 m box against the platform, jumps ground → box → platform, and later jumps back down.
Course project for ROB-GY 6323 (NYU, Fall 2026).

| Part | Method |
| --- | --- |
| Walking | PPO policy following velocity and body-height commands |
| Pushing the box | MPPI on top of the walking policy, guided by a push planner |
| Jumping | two methods: a PPO policy tracking a trajectory-optimization plan, and PPO from scratch |
| Sequencer | fixed order, or value-based choices from learned success models |
| Sim-to-sim | the unchanged system run in MuJoCo |

Results (Isaac Lab, 32 random starts): the full task succeeds 31/32 with the tracking jumps and 28/32
with the jumps learned from scratch. Details in [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md).

## Start here

- **Install:** [docs/installation.md](docs/installation.md)
- **How every part works, results, commands:** [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
  (its "Repository layout" section maps every folder)
- **Team rules (people and AI agents):** [CLAUDE.md](CLAUDE.md)
- **Released policies:** [policies/](policies) · **Jump plans:** [references/](references) ·
  **Final result summaries:** [final_results/README.md](final_results/README.md)

## Run it

From the repository root, after `conda activate isaaclab` and `export OMNI_KIT_ACCEPT_EULA=yes`:

```bash
# Look at the scene (--scene basic | warehouse)
python scripts/view_scene.py --scene warehouse --mode gui

# The full task (--jump to | rl, --sequencer fixed | value, --hard for imprecise jump starts)
python scripts/full_task/run_task.py --jump to --sequencer fixed --episodes 32 --num_envs 8 --mode headless
python scripts/full_task/run_task.py --jump rl --scene warehouse --episodes 1 --mode gui

# The push skill alone, on many random starts
python scripts/push/eval_push.py --set task --num_envs 64 --mode headless

# The same system in MuJoCo (no Isaac Sim needed); --rigid_contact for PhysX-like contacts
python scripts/sim2sim/eval_skills.py --episodes 64 --workers 16
python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 32

# Fast tests (no simulator)
python -m pytest tests/
```

Results go to `outputs/` and training runs to `logs/`; both are ignored by git.

## Viewing modes

Every script that starts Isaac Sim takes `--mode`:

| Mode | What happens |
| --- | --- |
| `gui` | Isaac Sim window on this computer |
| `headless` | no window; fastest (training, evaluation) |
| `stream` | WebRTC livestream: run with `--mode stream`, then connect the Isaac Sim WebRTC Streaming Client to the IP the script prints (ports 49100/TCP and 47998/UDP must be open) |

Add `--video` to record an MP4 to `videos/` (also headless). Videos are never committed.
The first `--scene warehouse` start downloads about 1,800 asset files (cached in `/tmp`).
