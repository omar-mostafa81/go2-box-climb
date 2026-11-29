"""Calm front-leg landing: what the front legs are asked to do once they are down (Isaac-free).

Why. At the end of the flight the reference reaches far forward with the front legs (so
the front feet come onto the target from above) and swings them back under the body
right after the planned touch-down (front thigh about 0 rad at landing, back to about
0.87 rad 0.16 s later). The tracking policy follows the reference on a clock. When its
front feet touch down a little earlier than planned, or the soft motors lag behind, the
rest of that forward reach happens with the feet already down and looks like a kick.
The open-loop replay (no policy, no reward) shows the same motion, so it comes from the
reference.

Fix (training rewards only; the reference and the observation do not change). Once a
front foot touches a surface again after the front feet were really in the air, the
front legs (FL, FR: hip, thigh, calf) are asked for the reference's FINAL pose (standing
on the target) instead of the rest of its sweep. The rear legs keep following the
reference. "Really in the air": both front feet off any surface after the reference's
front lift-off time. Without this, a robot whose front feet are still on the start
surface (just before take-off) would count as landed.

No extra penalty is tied to the landing. A cost that only starts once the robot has
landed teaches it not to land: with a front-leg speed penalty of this kind, the policy
kept its front feet on the ground so the landing never counted, and never jumped. Here
landing only swaps the sweep for a still pose, which is easier to follow, so there is
nothing to avoid. The always-on smoothness penalties (action rate, joint acceleration)
still slow the legs down.
"""

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET

#: Indices of the front legs' joints (FL and FR: hip, thigh, calf) in JOINT_NAMES order.
FRONT_LEG_JOINTS = tuple(i for i, name in enumerate(C.JOINT_NAMES) if name.startswith(("FL_", "FR_")))

#: Indices of the front feet in FEET order.
FRONT_FEET = (FEET.index("FL"), FEET.index("FR"))


def front_liftoff_time(t, foot_contact) -> float:
    """First time both front feet of the reference are off every surface [s] (end time if never)."""
    t = np.asarray(t, dtype=np.float64)
    up = ~np.asarray(foot_contact, dtype=bool)[:, list(FRONT_FEET)].any(axis=1)
    return float(t[int(np.argmax(up))]) if up.any() else float(t[-1])


def update_front_landing(
    airborne: torch.Tensor,
    landed: torch.Tensor,
    time: torch.Tensor,
    liftoff_time: float,
    front_contact: torch.Tensor,
    fresh: torch.Tensor,
) -> torch.Tensor:
    """Update the per-robot landing flags IN PLACE and return ``landed`` (N,) bool.

    airborne, landed: (N,) bool, kept from step to step (both False at a reset).
    time: (N,) reference time [s]; front_contact: (N, 2) bool, FL and FR touching a surface.
    fresh: (N,) bool, False where the contact data is not from this attempt yet (reset step).
    Both flags stay True until the next reset (a bouncing foot does not undo the landing).
    """
    down = front_contact.any(dim=-1)
    now_up = fresh & (time > liftoff_time) & ~down
    landed.logical_or_(airborne & fresh & down)  # down again after being in the air (earlier steps)
    airborne.logical_or_(now_up)
    return landed


def landing_joint_targets(
    ref_joint_pos: torch.Tensor, final_joint_pos: torch.Tensor, landed: torch.Tensor
) -> torch.Tensor:
    """(N, 12) the reference's joint angles, with the front legs set to the final pose where ``landed``."""
    out = ref_joint_pos.clone()
    idx = list(FRONT_LEG_JOINTS)
    final = final_joint_pos[idx].to(out).expand(out.shape[0], -1)
    out[:, idx] = torch.where(landed.unsqueeze(-1), final, out[:, idx])
    return out
