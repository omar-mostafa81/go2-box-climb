"""Where the reference puts the rear feet, knees and calves relative to the target's near edge.

No simulator. From the reference's base path and joint angles (forward kinematics,
kinematics.py, with the Go2 geometry from the USD), in the nominal scene the reference is
planned for (box centered and square; flush against the platform for jump 1, JUMP2_BOX_GAP
in front of it for jump 2: reference.planned_box_pos), it prints for the rear legs:
    * how far the foot center is inside the near edge [cm] (negative: short of it),
    * where the knee is: inside the near edge [cm] and above the target top [cm],
    * the calf clearance: shortest side-view distance from the near top edge to the calf's
      center line (knee to foot center) [cm], calf thickness not subtracted
      (motion_check.calf_edge_clearance, the same measure eval.py --motion reports for the policy).
So the plan's clearance can be compared with the policy's.

    python scripts/jump_from_tracking/reference_clearance.py --jump ground_to_box --reference <file.npz>
"""

import argparse

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET, JumpReference
from go2_box_climb.skills.jump.jump_from_tracking.kinematics import foot_positions, knee_positions
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import (
    REAR_FEET,
    calf_edge_clearance,
    inside_near_edge,
    target_top,
)
from go2_box_climb.skills.jump.jump_from_tracking.reference import (
    JUMPS,
    landing_time,
    planned_box_pos,
    reference_file,
)

parser = argparse.ArgumentParser(description="Rear feet, knees and calves of the reference at the target's edge.")
parser.add_argument("--jump", choices=JUMPS, required=True)
parser.add_argument("--reference", type=str, default=None, help="Reference .npz (default: references/).")
parser.add_argument("--every", type=float, default=0.04, help="Time step of the printed table [s].")
args = parser.parse_args()


def main():
    path = reference_file(args.jump, args.reference)
    ref = JumpReference.load(str(path))
    t = np.asarray(ref.t, dtype=float)
    contact = np.asarray(ref.foot_contact, dtype=bool)
    pos = torch.as_tensor(np.asarray(ref.base_pos), dtype=torch.float64)
    quat = torch.as_tensor(np.asarray(ref.base_quat), dtype=torch.float64)
    q = torch.as_tensor(np.asarray(ref.joint_pos), dtype=torch.float64)
    n = len(t)
    # the nominal scene the reference is planned for: box centered, square (env frame)
    box_pos = torch.tensor([planned_box_pos(args.jump)], dtype=torch.float64).expand(n, 3)
    box_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64).expand(n, 4)
    rear = list(REAR_FEET)
    feet = foot_positions(pos, quat, q)[:, rear]
    knees = knee_positions(pos, quat, q)[:, rear]
    cm = {
        "foot in": inside_near_edge(args.jump, feet, box_pos, box_quat).numpy() * 100,
        "knee in": inside_near_edge(args.jump, knees, box_pos, box_quat).numpy() * 100,
        "knee up": (knees[..., 2] - target_top(args.jump, box_pos)).numpy() * 100,
        "calf clear": calf_edge_clearance(args.jump, knees, feet, box_pos, box_quat).numpy() * 100,
    }
    names = [FEET[i] for i in rear]

    airborne = ~contact.any(axis=1)
    t_air = float(t[np.argmax(airborne)]) if airborne.any() else float(t[-1])
    t_land = landing_time(t, contact)
    k_land = int(np.argmin(np.abs(t - t_land)))
    gap = C.PLATFORM_FRONT_X - C.BOX_SIZE[0] / 2 - box_pos[0, 0].item()
    print(f"Reference: {path} ({args.jump}; nominal scene: box {gap * 100:.1f} cm from the platform, centered, square)")
    print(f"All feet in the air from {t_air:.2f} s, planned landing (all feet down) at {t_land:.2f} s")
    for j, name in enumerate(names):
        print(
            f"{name} at the landing: foot {cm['foot in'][k_land, j]:.1f} cm inside the near edge, knee "
            f"{cm['knee in'][k_land, j]:.1f} cm inside and {cm['knee up'][k_land, j]:.1f} cm above the top"
        )
    for label, window in (("in the flight", (t >= t_air) & (t < t_land)), ("from the landing on", t >= t_land)):
        if not window.any():
            continue
        idx = np.nonzero(window)[0]
        for j, name in enumerate(names):
            k = idx[np.argmin(cm["calf clear"][idx, j])]
            print(f"{name} calf, {label}: closest to the near edge {cm['calf clear'][k, j]:.1f} cm at {t[k]:.2f} s")

    print("\nAround the landing [cm] (time [s]):")
    print(f"{'t':>6}" + "".join(f"{name + ' ' + key:>15}" for name in names for key in cm))
    for target in np.arange(max(t_land - 2 * args.every, 0.0), min(t_land + 0.5, t[-1]) + 1e-9, args.every):
        k = int(np.argmin(np.abs(t - target)))
        print(f"{t[k]:>6.2f}" + "".join(f"{cm[key][k, j]:>15.1f}" for j in range(len(names)) for key in cm))


if __name__ == "__main__":
    main()
