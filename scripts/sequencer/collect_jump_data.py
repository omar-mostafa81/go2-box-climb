"""Jump attempts from wide start ranges: the data the value-based sequencer learns P(jump succeeds | start) from.

The jump evaluations draw every attempt's box placement and robot start from the shared ranges in
common/constants.py when the attempt starts. This script widens those ranges for its own process only
(nothing is changed on disk), then runs the unchanged evaluation script. Wider than the trained ranges on
purpose, so the data also covers starts where a jump fails:

    box gap to the platform   0 - 18 cm       (trained 4 - 9 cm)
    box sideways / yaw        +-15 cm / +-15 deg   (trained +-5 cm / +-5 deg)
    robot start distance      0.36 - 0.70 m   (trained 0.38 - 0.55 m)
    robot start sideways      +-15 cm         (TO trained +-6 cm; RL: either side, 0 - 15 cm)
    robot start heading       +-20 deg        (trained +-10 deg)

Every attempt is one row of the shared trial log (common/formats.py): box_gap, box_offset_y, box_yaw,
robot_x, robot_y, robot_yaw, success. The evaluation writes it next to the checkpoint (<run>/eval/).

    python scripts/sequencer/collect_jump_data.py --method to --jump ground_to_box \\
        --checkpoint logs/rsl_rl/go2_jump_track_ground_to_box/<run>/model_1499.pt --num_envs 1024 --rounds 4
    python scripts/sequencer/collect_jump_data.py --method rl --jump double \\
        --checkpoint logs/rsl_rl/go2_jump_scratch_double/<run>/model_5000.pt --num_envs 1024 --rounds 4
(--method and the evaluation's own options; --mode headless is the default.)
"""

import runpy
import sys
from pathlib import Path

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.sequencer.value_model import BOX_DATA_RANGE

ROOT = Path(__file__).resolve().parents[2]
EVAL = {"to": ROOT / "scripts/jump_from_tracking/eval.py", "rl": ROOT / "scripts/jump_from_scratch/eval.py"}
WIDE = {
    "BOX_GAP_RANGE": BOX_DATA_RANGE["box_gap"],
    "BOX_LATERAL_RANGE": BOX_DATA_RANGE["box_offset_y"],
    "BOX_YAW_RANGE": BOX_DATA_RANGE["box_yaw"],
    "JUMP1_START_DISTANCE": (0.36, 0.70),
    "JUMP1_START_LATERAL": (-0.15, 0.15),
    "JUMP_START_YAW": (-np.deg2rad(20.0), np.deg2rad(20.0)),
}
RL_START_SIDE = (0.0, 0.15)  # [m] the RL env's only sideways start option: either side, this far


def main():
    argv = sys.argv[1:]
    if "--method" not in argv:
        raise SystemExit("--method to|rl is required")
    i = argv.index("--method")
    method = argv[i + 1]
    rest = argv[:i] + argv[i + 2 :]
    if "--mode" not in rest:
        rest += ["--mode", "headless"]
    for name, value in WIDE.items():
        setattr(C, name, value)
    if method == "rl":  # its env only moves the start sideways through start_side; patched before the env imports it
        from go2_box_climb.skills.jump.jump_from_scratch import start

        nominal = start.sample_start
        start.sample_start = lambda task, n, device, scale, box_size, start_side=None: nominal(
            task, n, device, scale, box_size, start_side if task == "downbox" else RL_START_SIDE)
    print("[DATA] wide start ranges: " + ", ".join(f"{k} {np.round(v, 3).tolist()}" for k, v in WIDE.items()), flush=True)
    sys.argv = [str(EVAL[method])] + rest
    runpy.run_path(str(EVAL[method]), run_name="__main__")


if __name__ == "__main__":
    main()
