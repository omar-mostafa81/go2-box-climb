"""Left-right mirror image of the jump policy's observation and action (Isaac-free, torch).

Why. The jump is left-right symmetric: the Go2, the reference (planned in a side view:
hips at their default angles, base at y = 0, pitch only, left and right feet in contact
together), the centered box and platform, and random start ranges that are the same to
both sides. A policy trained without knowing this can still become one-sided (one front
leg kicked after landing while the other stayed calm). Training with mirrored copies of
every sample (rsl_rl's symmetry data augmentation, ``augment_with_mirror``) teaches it that
the mirrored situation calls for the mirrored action, so in a straight jump both sides
move the same way.

Mirror = reflection across the robot's own x-z plane (y -> -y), in the body frame:
    positions, linear velocity, gravity:   (x, y, z)    -> (x, -y, z)
    angular velocity (an axis):            (x, y, z)    -> (-x, y, -z)
    orientation quaternion (x, y, z, w):                -> (-x, y, -z, w)
    heading (cos, sin):                                 -> (cos, -sin)
    joints (12, JOINT_NAMES order):  left and right legs swapped (FL <-> FR, RL <-> RR),
                                     hip angles negated, thigh and calf angles kept
    feet (4, FEET order):            FL <-> FR, RL <-> RR
    phase:                           unchanged
Joint values relative to DEFAULT_JOINT_POS (observation, actions) mirror the same way,
because the default pose is itself mirror-symmetric (hips +0.1 left, -0.1 right).
"""

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.common.formats import FEET, JumpReference

from .observation import OBS_DIM, OBS_SLICES

_OTHER_SIDE = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def _joint_mirror() -> tuple[tuple[int, ...], tuple[float, ...]]:
    names = list(C.JOINT_NAMES)
    index, sign = [], []
    for name in names:
        leg, rest = name.split("_", 1)  # e.g. "FL", "hip_joint"
        index.append(names.index(f"{_OTHER_SIDE[leg]}_{rest}"))
        sign.append(-1.0 if rest.startswith("hip") else 1.0)
    return tuple(index), tuple(sign)


#: Mirrored joint vector: out[i] = JOINT_SIGN[i] * x[JOINT_INDEX[i]] (JOINT_NAMES order).
JOINT_INDEX, JOINT_SIGN = _joint_mirror()
#: Mirrored foot vector: out[i] = x[FEET_INDEX[i]] (FEET order).
FEET_INDEX = tuple(FEET.index(_OTHER_SIDE[f]) for f in FEET)

_VECTOR = (1.0, -1.0, 1.0)
_AXIS = (-1.0, 1.0, -1.0)
_QUAT = (-1.0, 1.0, -1.0, 1.0)
_HEADING = (1.0, -1.0)
#: How each part of the observation (observation.py) is mirrored.
_OBS_MIRROR = {
    "base_lin_vel": _VECTOR,
    "base_ang_vel": _AXIS,
    "gravity": _VECTOR,
    "joint_pos": "joints",
    "joint_vel": "joints",
    "last_action": "joints",
    "phase": None,
    "ref_joint_pos": "joints",
    "ref_base_pos": _VECTOR,
    "ref_orientation": _QUAT,
    "ref_foot_contact": "feet",
    "box_pos": _VECTOR,
    "box_heading": _HEADING,
    "platform_edge": _VECTOR,
}
if set(_OBS_MIRROR) != set(OBS_SLICES):  # a new observation part must say how it mirrors
    raise RuntimeError(f"mirror.py does not cover the observation parts {set(OBS_SLICES) ^ set(_OBS_MIRROR)}")


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    """(..., 12) joint values (angles, speeds, actions) of the mirrored robot."""
    return x[..., list(JOINT_INDEX)] * torch.tensor(JOINT_SIGN, dtype=x.dtype, device=x.device)


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """(N, OBS_DIM) observation of the mirrored situation (see the module docstring)."""
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"Expected {OBS_DIM} observation numbers, got {obs.shape[-1]}")
    out = obs.clone()
    for name, how in _OBS_MIRROR.items():
        part = obs[..., OBS_SLICES[name]]
        if how == "joints":
            out[..., OBS_SLICES[name]] = mirror_joints(part)
        elif how == "feet":
            out[..., OBS_SLICES[name]] = part[..., list(FEET_INDEX)]
        elif how is not None:
            out[..., OBS_SLICES[name]] = part * torch.tensor(how, dtype=obs.dtype, device=obs.device)
    return out


def augment_with_mirror(env=None, obs=None, actions=None):
    """rsl_rl symmetry data augmentation (PPO ``symmetry_cfg.data_augmentation_func``).

    obs: TensorDict of observation groups, each (B, OBS_DIM), or None; actions: (B, 12) or
    None. Returns (obs, actions) with 2B samples: the originals first, then their mirror
    images (rsl_rl repeats the old log-probabilities, values, advantages and returns in
    that order). ``env`` is passed by rsl_rl and not needed.
    """
    if obs is not None:
        mirrored = obs.clone()
        for key in obs.keys():
            mirrored[key] = mirror_obs(obs[key])
        obs = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        actions = torch.cat([actions, mirror_joints(actions)], dim=0)
    return obs, actions


def reference_is_mirror_symmetric(ref: JumpReference, tol: float = 1e-4) -> bool:
    """True if the reference is its own mirror image, the condition for training with mirroring.

    Base at y = 0, no roll or yaw (quaternion x = z = 0), joint angles equal to their mirror
    image, and the left and right feet of each pair touching at the same times.
    """
    quat = np.asarray(ref.base_quat, dtype=np.float64)
    q = torch.as_tensor(np.asarray(ref.joint_pos, dtype=np.float64))
    contact = np.asarray(ref.foot_contact, dtype=bool)
    return bool(
        np.abs(np.asarray(ref.base_pos)[:, 1]).max() <= tol
        and np.abs(quat[:, [0, 2]]).max() <= tol
        and torch.allclose(mirror_joints(q), q, atol=tol)
        and (contact == contact[:, list(FEET_INDEX)]).all()
    )
