"""The policy's observation, its mirror image and checkpoint widening, Isaac-free so the tests check them directly."""

import torch

from go2_box_climb.common import constants as C

from .rotations import quat_from_yaw, quat_rotate_inverse, wrap_angle, yaw_of

# body frame, no scaling; jump 1 policies read the first 54, the double and the way down 60, the _hist variant 48 more
OBS_SLICES = {
    "base_lin_vel": slice(0, 3),
    "base_ang_vel": slice(3, 6),
    "gravity": slice(6, 9),
    "joint_pos": slice(9, 21),  # minus DEFAULT_JOINT_POS
    "joint_vel": slice(21, 33),
    "last_action": slice(33, 45),  # the pair actions as 12 joint actions
    "clock": slice(45, 46),  # time since the current jump started / JUMP_TIME_LIMIT_S
    "box_pos": slice(46, 49),  # the step ahead: box center, its heading (cos, sin), the platform edge
    "box_heading": slice(49, 51),
    "platform_edge": slice(51, 54),
    "jump2": slice(54, 55),  # 1 past the first landing
    "support_pos": slice(55, 58),  # the real box and its heading
    "support_heading": slice(58, 60),
    "last_action_2": slice(60, 72),  # _hist: the commands two and three steps back, the joint angles of the two reads before
    "last_action_3": slice(72, 84),
    "joint_pos_1": slice(84, 96),
    "joint_pos_2": slice(96, 108),
}
JUMP1_OBS_DIM, OBS_DIM, OBS_DIM_HIST = 54, 60, 108
PLATFORM_EDGE = (C.PLATFORM_FRONT_X, C.PLATFORM_POS[1], C.PLATFORM_SIZE[2])
# past jump 1 the platform's rise shows as jump 1 saw the box: a virtual box flush with a virtual platform one step higher,
# so the jump 1 skill applies to jump 2 from its first step
NEXT_BOX_X = C.PLATFORM_FRONT_X + C.BOX_SIZE[0] / 2
NEXT_BOX_Z = C.PLATFORM_SIZE[2] - C.BOX_SIZE[2] / 2
NEXT_EDGE = (C.PLATFORM_FRONT_X + C.BOX_SIZE[0], C.PLATFORM_POS[1], C.PLATFORM_SIZE[2] + C.BOX_SIZE[2])


def scratch_observation(*, time, base_pos, base_quat, base_lin_vel, base_ang_vel, joint_pos, joint_vel, last_action, box_pos,
                        box_quat, jump2=None, flag=None, down=False, box_bias=None, platform_bias=None, width=OBS_DIM):
    """(N, width) observation; positions env frame, velocities world frame. jump2 (N,) bool: past jump 1; down with flag: the
    way down, whose box slots stay the real box; box_bias (N, 3) and platform_bias (N, 2): the poses as read (s2r)."""
    n, dev, dt = base_pos.shape[0], base_pos.device, base_pos.dtype
    if jump2 is None:
        jump2 = torch.zeros(n, dtype=torch.bool, device=dev)
    if box_bias is not None:  # new tensors: the true pose stays as it is
        box_pos = box_pos + torch.cat((box_bias[:, :2], torch.zeros_like(box_bias[:, :1])), dim=-1)
        box_quat = quat_from_yaw(yaw_of(box_quat) + box_bias[:, 2])
    shift = torch.zeros(n, 3, dtype=dt, device=dev)
    if platform_bias is not None:
        shift[:, :2] = platform_bias
    j = jump2.unsqueeze(-1)
    vbox = torch.stack((torch.full((n,), NEXT_BOX_X, dtype=dt, device=dev) + shift[:, 0], box_pos[:, 1],
                        torch.full((n,), NEXT_BOX_Z, dtype=dt, device=dev)), dim=-1)
    square = torch.zeros_like(box_quat)
    square[:, 3] = 1.0
    step_pos, step_quat = torch.where(j, vbox, box_pos), torch.where(j, square, box_quat)
    real_edge = torch.tensor(PLATFORM_EDGE, dtype=dt, device=dev).expand(n, 3) + shift
    edge = torch.where(j, torch.tensor(NEXT_EDGE, dtype=dt, device=dev).expand(n, 3) + shift, real_edge)
    if down:  # the front edge in line with the base, where the platform drops away
        front = C.PLATFORM_FRONT_X + (0.0 if platform_bias is None else platform_bias[:, 0])
        top = torch.full_like(base_pos[:, 0], C.PLATFORM_SIZE[2])
        edge = torch.stack((torch.zeros_like(base_pos[:, 0]) + front, base_pos[:, 1], top), dim=-1)

    def heading(q):
        a = wrap_angle(yaw_of(q) - yaw_of(base_quat))
        return torch.stack((torch.cos(a), torch.sin(a)), dim=-1)

    gravity = torch.tensor([0.0, 0.0, -1.0], dtype=dt, device=dev).expand_as(base_pos)
    parts = [
        quat_rotate_inverse(base_quat, base_lin_vel),
        quat_rotate_inverse(base_quat, base_ang_vel),
        quat_rotate_inverse(base_quat, gravity),
        joint_pos - torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=dt, device=dev),
        joint_vel,
        last_action,
        (time / C.JUMP_TIME_LIMIT_S).clamp(0.0, 1.0).unsqueeze(-1).to(dt),
        quat_rotate_inverse(base_quat, step_pos - base_pos),
        heading(step_quat),
        quat_rotate_inverse(base_quat, edge - base_pos),
    ]
    if width > JUMP1_OBS_DIM:
        parts += [(jump2 if flag is None else flag).to(dt).unsqueeze(-1), quat_rotate_inverse(base_quat, box_pos - base_pos),
                  heading(box_quat)]
    return torch.cat(parts, dim=-1)


_OTHER_SIDE = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
JOINT_INDEX = [list(C.JOINT_NAMES).index(f"{_OTHER_SIDE[n[:2]]}{n[2:]}") for n in C.JOINT_NAMES]
JOINT_SIGN = [-1.0 if n[3:].startswith("hip") else 1.0 for n in C.JOINT_NAMES]
# reflection across the robot's x-z plane, per part: joints swap sides (hips negated), vectors flip y, axes flip x and z
_MIRROR = {"base_lin_vel": (1.0, -1.0, 1.0), "base_ang_vel": (-1.0, 1.0, -1.0), "gravity": (1.0, -1.0, 1.0), "clock": None,
           "box_pos": (1.0, -1.0, 1.0), "box_heading": (1.0, -1.0), "platform_edge": (1.0, -1.0, 1.0), "jump2": None,
           "support_pos": (1.0, -1.0, 1.0), "support_heading": (1.0, -1.0)}  # fmt: skip


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    return x[..., JOINT_INDEX] * torch.tensor(JOINT_SIGN, dtype=x.dtype, device=x.device)


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """The observation of the mirrored situation (54, 60 or 108 numbers); the default pose is itself mirror-symmetric."""
    out = obs.clone()
    for name, s in OBS_SLICES.items():
        how = _MIRROR.get(name, "joints")
        if s.stop > obs.shape[-1] or how is None:
            continue
        part = obs[..., s]
        out[..., s] = mirror_joints(part) if how == "joints" else part * torch.tensor(how, dtype=obs.dtype, device=obs.device)
    return out


PAIR_ACTION_DIM = 6  # (hip, thigh, calf) of the front pair, then the hind pair: a bound or pronk by construction
PAIR_EXPANSION = torch.zeros(len(C.JOINT_NAMES), PAIR_ACTION_DIM)  # joint actions = PAIR_EXPANSION @ pair action
for _i, (_leg, _joint) in enumerate(n.split("_")[:2] for n in C.JOINT_NAMES):
    PAIR_EXPANSION[_i, 3 * (_leg[0] == "R") + ("hip", "thigh", "calf").index(_joint)] = -1.0 if _leg[1] == "R" and _joint == "hip" else 1.0


def expand_pair_actions(a: torch.Tensor) -> torch.Tensor:
    """(..., 6) pair actions to (..., 12) joint actions, the right legs mirroring the left."""
    return a @ PAIR_EXPANSION.to(dtype=a.dtype, device=a.device).T


def augment_with_mirror(env=None, obs=None, actions=None):
    """rsl_rl symmetry augmentation: originals first, then mirror images; a pair action is its own mirror image."""
    if obs is not None:
        mirrored = obs.clone()
        for key in obs.keys():
            mirrored[key] = mirror_obs(obs[key])
        obs = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        actions = torch.cat([actions, actions], dim=0)
    return obs, actions


def widen_checkpoint(ckpt, old_dim: int, new_dim: int) -> int:
    """New inputs with zero weights on every 2-D tensor of old_dim columns, so the policy acts as before; returns the count.
    Adam's exp_avg_sq gets each row's mean instead: zero would make each new weight's first steps several learning rates."""
    count = 0

    def walk(x):
        nonlocal count
        if isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            for k, v in x.items():
                if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == old_dim:
                    pad = v.mean(dim=1, keepdim=True) if k == "exp_avg_sq" else v.new_zeros(v.shape[0], 1)
                    x[k] = torch.cat((v, pad.expand(v.shape[0], new_dim - old_dim)), dim=1)
                    count += 1
                else:
                    walk(v)

    walk(ckpt)
    return count
