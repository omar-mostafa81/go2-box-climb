# Jump policies learned from scratch (released)

RL only, no reference motion (`go2_box_climb/envs/jump_from_scratch/`).

| File | What it does |
| --- | --- |
| `double.pt` | ground → box → platform in one attempt (training stage ending at iteration 4300) |
| `downbox.pt` | platform → box → ground (stage ending at iteration 3800) |

Both read 108 inputs. Trained with commands delayed 0–40 ms, random ground and box
friction and shoves up to 1 m/s; the training stages (each `--load`s the previous one),
their settings and the results are in `docs/PROJECT_REPORT.md`, section 4.4.

```bash
JUMP_SELF_COLLISION=1 python scripts/jump_from_scratch/eval.py --jump double --seed 2026 --condition nominal \
    --checkpoint policies/jump_from_scratch/double.pt
```
