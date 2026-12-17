# Value-based sequencer model (released)

`value_model.pkl`: the success models and skill statistics the value-based sequencer
(`go2_box_climb/sequencer/value.py`) scores its choices with. Loaded by
`ValueModel.load` (`go2_box_climb/sequencer/value_model.py`); the default of
`run_task.py --sequencer value` and `run_task_mujoco.py --sequencer value`.

## What is inside

- One model per jump skill (`jump_ground_box`, `jump_box_platform`, `jump_double`):
  P(success | start). Inputs: box gap to the platform, box sideways offset and yaw, and the
  robot's distance behind the box, sideways offset and heading (box frame). Model: scaled
  inputs → degree-2 terms → logistic regression (scikit-learn).
- Mean duration and success rate per attempt of every skill, from the fixed-sequencer
  full-task runs (push: 91 % per attempt, 22.5 s).

## How it was trained

1. Data: each released jump policy ran 4096 times in Isaac Lab from start ranges wider than
   its training (box gap 0–18 cm, ±15 cm, ±15°; robot 0.36–0.70 m behind, ±15 cm, ±20°),
   one success/failure row per attempt (`scripts/sequencer/collect_jump_data.py`).
2. Fit on 80 %, check on the held-out 20 % (`scripts/sequencer/fit_value_model.py`):

| Jump | Success in the data | AUC | Brier (model / constant) |
| --- | --- | --- | --- |
| `jump_ground_box` (TO jump 1) | 95 % | 0.95 | 0.024 / 0.045 |
| `jump_box_platform` (TO jump 2) | 92 % | 0.91 | 0.048 / 0.058 |
| `jump_double` (RL climb) | 67 % | 0.94 | 0.093 / 0.222 |

To refit: run the two scripts above, then copy `outputs/sequencer/value_model.pkl` here.
Details and results: `docs/PROJECT_REPORT.md`, sections 4.7 and 5.2.
