"""Make a jump-2 reference (box -> platform) from a jump-1 plan (ground -> box), and check it.

Both jumps rise by the box height, so jump 1's planned motion is reused: moved up by the box
height and forward from the box face to the platform face (reference.jump2_from_jump1). Timing,
joint angles, orientation and foot contacts stay the same. No simulator (the Go2 geometry is
read from its USD with pxr, like the tests).

Checks, in the scene jump 2 starts in (box JUMP2_BOX_GAP in front of the platform, centered,
square; reference.planned_box_pos):
    * before the flight, every foot the plan has down stands on the box top: not over the gap
      to the platform, not off the back of the box. Prints how close the feet come to the box's
      front and back edges [cm];
    * at the end, all four feet stand on the platform top.
If both pass, writes outputs/jump_from_tracking/jump_box_to_platform_from_<source name>.npz
(git-ignored), to use with --jump box_to_platform --reference in train.py, eval.py and play.py.
Exit code 1 (and no file) if a check fails.

Example (from the repository root):
    python scripts/jump_from_tracking/jump2_from_jump1.py \
        --source outputs/jump_from_tracking/jump_ground_to_box_edge_clearance_eb90637.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET, JumpReference
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.skills.jump.jump_from_tracking.checks import feet_on_target
from go2_box_climb.skills.jump.jump_from_tracking.kinematics import foot_positions
from go2_box_climb.skills.jump.jump_from_tracking.landing import flight_start_time
from go2_box_climb.skills.jump.jump_from_tracking.reference import PLACEHOLDER_DIR, jump2_from_jump1, planned_box_pos

parser = argparse.ArgumentParser(description="Jump-2 reference from a jump-1 plan (moved onto the box), checked.")
parser.add_argument("--source", type=str, required=True, help="Jump-1 reference .npz (ground -> box).")
parser.add_argument("--out", type=str, default=None, help="Output .npz (default: outputs/jump_from_tracking/...).")
args = parser.parse_args()


def main() -> int:
    source = Path(args.source)
    ref = jump2_from_jump1(JumpReference.load(str(source)))
    t = np.asarray(ref.t, dtype=float)
    contact = np.asarray(ref.foot_contact, dtype=bool)
    n = len(t)
    pos, quat, q = (
        torch.as_tensor(np.asarray(a), dtype=torch.float64) for a in (ref.base_pos, ref.base_quat, ref.joint_pos)
    )
    feet = foot_positions(pos, quat, q)  # (T, 4, 3) foot centers, env frame
    r = go2_geometry().foot_radius
    box = torch.tensor([planned_box_pos("box_to_platform")], dtype=torch.float64).expand(n, 3)
    square = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64).expand(n, 4)

    # before the flight: the feet the plan has down must stand on the box top
    t_flight = flight_start_time(t, contact)
    down = torch.as_tensor(contact) & torch.as_tensor(t < t_flight).unsqueeze(-1)  # (T, 4)
    off_box = down & ~feet_on_target("ground_to_box", feet, box, square, r)
    x = feet[..., 0]
    front_edge, back_edge = box[0, 0] + C.BOX_SIZE[0] / 2, box[0, 0] - C.BOX_SIZE[0] / 2
    # at the end: all four feet on the platform top
    on_platform = feet_on_target("box_to_platform", feet[-1:], box[-1:], square[-1:], r)[0]

    gap = C.PLATFORM_FRONT_X - front_edge.item()
    print(f"Source (jump 1): {source}")
    print(f"Jump 2 scene: box {gap * 100:.1f} cm in front of the platform face, centered, square")
    start = (C.PLATFORM_FRONT_X - ref.base_pos[0, 0]) * 100
    print(f"Base at the start: {start:.1f} cm behind the platform face; all feet in the air from {t_flight:.2f} s")
    for i, name in enumerate(FEET):
        xs = x[:, i][down[:, i]]
        if len(xs) == 0:
            print(f"  {name}: never down before the flight")
            continue
        front, back = (front_edge - xs.max()).item() * 100, (xs.min() - back_edge).item() * 100
        line = f"  {name} before the flight: closest {front:.1f} cm to the box's front edge (platform side), "
        line += f"{back:.1f} cm to its back edge"
        if off_box[:, i].any():
            line += f"; OFF the box top at {t[off_box[:, i].numpy()].round(2).tolist()} s"
        print(line)
    print(f"At the end on the platform top: {dict(zip(FEET, on_platform.tolist()))}")

    ok = not off_box.any() and bool(on_platform.all())
    if not ok:
        print("[FAIL] This jump-1 plan does not fit jump 2 as it is: no file written.")
        return 1
    out = Path(args.out) if args.out else PLACEHOLDER_DIR / f"jump_box_to_platform_from_{source.stem}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    ref.save(str(out))
    print(f"[OK] Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
