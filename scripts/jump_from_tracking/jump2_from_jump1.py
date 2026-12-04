"""Make a jump-2 reference (box -> platform) from a jump-1 plan (ground -> box), and check it.

Both jumps rise by the box height, so jump 1's planned motion is reused: moved up by the box
height and placed so that its base starts in the middle of JUMP2_START_DISTANCE behind the
platform face (reference.jump2_from_jump1). Jump 1's own start distance (0.45 m behind the
box face) does not fit: on the 60 cm box the rear feet would stand past its back end. Timing,
joint angles, orientation and foot contacts stay the same: the robot starts in the default
pose, where the orchestrator puts it back after jump 1. No simulator (the Go2 geometry is read
from its USD with pxr, like the tests).

Checks, in the scene jump 2 starts in (box JUMP2_BOX_GAP in front of the platform, centered,
square; reference.planned_box_pos):
    * the start fits: for every start training and evaluation can draw (base anywhere in
      JUMP2_START_DISTANCE, heading anywhere in JUMP_START_YAW), every foot the plan has down
      before the flight stands fully on the box top (its center at least one foot radius
      inside every edge). Prints the smallest margin per edge and the start distances that
      would fit;
    * at the end all four feet stand on the platform top.
It also prints, next to the same measures of the jump-1 plan at its own target (the box), how
close the head frames and the rear calves' center lines come to the target (the platform):
the head at the nominal start and at the closest start (the whole path moved forward: an upper
bound, the anchoring blends the start offset out by the landing).
If both checks pass, writes outputs/jump_from_tracking/jump_box_to_platform_from_<source name>.npz
(git-ignored), to use with --jump box_to_platform --reference in train.py, eval.py and play.py.
Exit code 1 (and no file) if a check fails.

Example (from the repository root):
    python scripts/jump_from_tracking/jump2_from_jump1.py \
        --source outputs/jump_from_tracking/jump_ground_to_box_edge_clearance_eb90637.npz
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET, JumpReference
from go2_box_climb.common.robot_geometry import go2_geometry
from go2_box_climb.skills.jump.jump_from_tracking.checks import feet_on_target
from go2_box_climb.skills.jump.jump_from_tracking.kinematics import foot_positions, head_positions, knee_positions
from go2_box_climb.skills.jump.jump_from_tracking.landing import flight_start_time
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import (
    REAR_FEET,
    calf_edge_clearance,
    target_block_clearance,
)
from go2_box_climb.skills.jump.jump_from_tracking.reference import PLACEHOLDER_DIR, jump2_from_jump1, planned_box_pos

parser = argparse.ArgumentParser(description="Jump-2 reference from a jump-1 plan (moved onto the box), checked.")
parser.add_argument("--source", type=str, required=True, help="Jump-1 reference .npz (ground -> box).")
parser.add_argument("--out", type=str, default=None, help="Output .npz (default: outputs/jump_from_tracking/...).")
args = parser.parse_args()


def tensors(ref: JumpReference) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copies (torch.tensor, not as_tensor: changing them must not change the plan) of base_pos, base_quat, joint_pos."""
    return tuple(torch.tensor(np.asarray(a), dtype=torch.float64) for a in (ref.base_pos, ref.base_quat, ref.joint_pos))


def clearances(jump: str, ref: JumpReference, forward: float = 0.0) -> tuple[float, float]:
    """Smallest side-view distance [cm] of the head frames and of the rear calves' center lines to the jump's
    target (box for jump 1, platform for jump 2, at planned_box_pos), over the whole plan moved ``forward`` [m]."""
    pos, quat, q = tensors(ref)
    pos[:, 0] += forward
    n = len(pos)
    box = torch.tensor([planned_box_pos(jump)], dtype=torch.float64).expand(n, 3)
    square = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64).expand(n, 4)
    rear = list(REAR_FEET)
    head = target_block_clearance(jump, head_positions(pos, quat), box, square).min().item()
    knees, feet = knee_positions(pos, quat, q)[:, rear], foot_positions(pos, quat, q)[:, rear]
    calf = calf_edge_clearance(jump, knees, feet, box, square).min().item()
    return head * 100, calf * 100


def main() -> int:
    source = Path(args.source)
    src = JumpReference.load(str(source))
    lo, hi = (float(v) for v in C.JUMP2_START_DISTANCE)
    nominal = (lo + hi) / 2
    ref = jump2_from_jump1(src, start_distance=nominal)
    t = np.asarray(ref.t, dtype=float)
    contact = np.asarray(ref.foot_contact, dtype=bool)
    pos, quat, q = tensors(ref)
    feet = foot_positions(pos, quat, q)  # (T, 4, 3) foot centers, env frame
    r = go2_geometry().foot_radius
    bx, by, _ = planned_box_pos("box_to_platform")
    half_x, half_y = C.BOX_SIZE[0] / 2, C.BOX_SIZE[1] / 2

    # --- 1. the start fits on the box: every planted foot before the flight, for every start that can be drawn
    t_flight = flight_start_time(t, contact)
    down = torch.as_tensor(contact) & torch.as_tensor(t < t_flight).unsqueeze(-1)  # (T, 4)
    rel = (feet - pos[:1].unsqueeze(1))[down][:, :2]  # (M, 2) planted feet relative to the start base, xy
    y0 = float(ref.base_pos[0, 1])  # the robot moves sideways with the box: the plan's own offset to it
    margins = {"front (platform side)": math.inf, "back": math.inf, "left": math.inf, "right": math.inf}
    ahead = behind = 0.0  # farthest planted foot ahead of / behind the base, over the heading range [m]
    for yaw in np.linspace(*C.JUMP_START_YAW, 21):
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]
        ahead, behind = max(ahead, dx.max().item()), max(behind, (-dx).max().item())
        y = y0 + dy
        margins["left"] = min(margins["left"], (by + half_y - y).min().item())
        margins["right"] = min(margins["right"], (y - (by - half_y)).min().item())
        for d in (lo, hi):
            x = C.PLATFORM_FRONT_X - d + dx
            margins["front (platform side)"] = min(margins["front (platform side)"], (bx + half_x - x).min().item())
            margins["back"] = min(margins["back"], (x - (bx - half_x)).min().item())
    fit_lo = C.PLATFORM_FRONT_X - (bx + half_x) + r + ahead  # nearest start whose front feet stay on the box
    fit_hi = C.PLATFORM_FRONT_X - (bx - half_x) - r - behind  # farthest start whose rear feet stay on it
    fits = all(m >= r for m in margins.values())

    # --- 2. the end: all four feet on the platform top
    n = len(t)
    box = torch.tensor([planned_box_pos("box_to_platform")], dtype=torch.float64).expand(n, 3)
    square = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64).expand(n, 4)
    on_platform = feet_on_target("box_to_platform", feet[-1:], box[-1:], square[-1:], r)[0]

    # --- 3. clearances, next to the jump-1 plan's own (information)
    head2, calf2 = clearances("box_to_platform", ref)
    head2_close, _ = clearances("box_to_platform", ref, forward=nominal - lo)
    head1, calf1 = clearances("ground_to_box", src)

    print(f"Source (jump 1): {source}")
    print(f"Jump 2 scene: box {C.JUMP2_BOX_GAP * 100:.1f} cm in front of the platform face, centered, square")
    yaw_lo, yaw_hi = (math.degrees(v) for v in C.JUMP_START_YAW)
    print(f"Start: base {nominal * 100:.1f} cm behind the platform face (JUMP2_START_DISTANCE "
          f"{lo * 100:.1f}-{hi * 100:.1f} cm), heading {yaw_lo:.0f} to {yaw_hi:.0f} deg; "
          f"all feet in the air from {t_flight:.2f} s")
    print(f"Planted feet before the flight, smallest margin over every such start (needed: >= {r * 100:.1f} cm, "
          "the foot radius):")
    print("  " + ", ".join(f"{name} {m * 100:.1f} cm" for name, m in margins.items()))
    print(f"  Start distances where they fit, for this heading range: {fit_lo * 100:.1f} to {fit_hi * 100:.1f} cm")
    print(f"At the end on the platform top: {dict(zip(FEET, on_platform.tolist()))}")
    print("Clearance to the target (side view; head frames, rear calves' center lines), jump 2 vs the jump-1 plan:")
    print(f"  head: {head2:.1f} cm at the nominal start, {head2_close:.1f} cm at the closest start; "
          f"jump-1 plan to the box {head1:.1f} cm")
    print(f"  rear calves to the top edge: {calf2:.1f} cm; jump-1 plan to the box edge {calf1:.1f} cm")
    for part, two, one in (("head", head2_close, head1), ("rear calves", calf2, calf1)):
        if two < one - 1.0:
            print(f"[WARN] The {part} come(s) more than 1 cm closer to the platform than in the jump-1 plan to the box.")

    if not (fits and bool(on_platform.all())):
        print("[FAIL] This jump-1 plan does not fit jump 2 with these start ranges: no file written.")
        return 1
    out = Path(args.out) if args.out else PLACEHOLDER_DIR / f"jump_box_to_platform_from_{source.stem}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    ref.save(str(out))
    print(f"[OK] Written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
