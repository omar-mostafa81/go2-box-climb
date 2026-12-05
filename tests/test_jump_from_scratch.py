"""The from-scratch jump logic a mistake would break silently: the jump rule, mirroring, the jump-2 view, widening, delay."""

import torch

from go2_box_climb.common import constants as C
from go2_box_climb.skills.jump.jump_from_scratch.checks import Attempt, JumpPhase, on_box
from go2_box_climb.skills.jump.jump_from_scratch.observation import (
    JUMP1_OBS_DIM, OBS_DIM, OBS_DIM_HIST, OBS_SLICES, PAIR_ACTION_DIM, expand_pair_actions, mirror_joints, mirror_obs,
    scratch_observation, widen_checkpoint,
)  # fmt: skip
from go2_box_climb.skills.jump.jump_from_scratch.rotations import quat_from_yaw
from go2_box_climb.skills.jump.jump_from_scratch.s2r import ActionDelay, parse_delay_schedule

T, F = True, False
NONE = torch.zeros(1, 4, dtype=torch.bool)


def feet(*v):
    return torch.tensor([v])


def world(n=1, sign=1.0, **kw):
    """A random world, or its mirror image across the x-z plane (sign -1)."""
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    flip = torch.tensor([1.0, sign, 1.0])
    yaw, box_yaw = r(n) * 0.3, r(n) * 0.2
    q = torch.stack((torch.zeros(n), torch.zeros(n), torch.sin(sign * yaw / 2), torch.cos(sign * yaw / 2)), dim=-1)
    axis = torch.tensor([-1.0, 1.0, -1.0]) if sign < 0 else torch.ones(3)
    side = (lambda x: x) if sign > 0 else mirror_joints
    q0 = torch.as_tensor(C.DEFAULT_JOINT_POS, dtype=torch.float32)
    return dict(time=torch.rand(n, generator=g), base_pos=r(n, 3) * flip, base_quat=q, base_lin_vel=r(n, 3) * flip,
                base_ang_vel=r(n, 3) * axis, joint_pos=q0 + side(r(n, 12)), joint_vel=side(r(n, 12)), last_action=side(r(n, 12)),
                box_pos=r(n, 3) * flip, box_quat=quat_from_yaw(sign * box_yaw), **kw)  # fmt: skip


def test_real_jump_needs_flight_then_a_landing_on_the_top():
    p = JumpPhase.zeros(1, "cpu")
    for _ in range(5):
        assert not p.update(NONE, NONE, NONE).any()
    assert not p.update(feet(T, T, F, F), feet(T, T, F, F), feet(T, T, F, F)).any() and p.jumped.all()
    short = JumpPhase.zeros(1, "cpu")
    for _ in range(4):
        short.update(NONE, NONE, NONE)
    assert short.update(feet(T, F, F, F), feet(T, F, F, F), feet(T, F, F, F)).all() and not short.jumped.any()  # a climb


def test_double_jump_counts_jump_2_from_the_first_landing():
    a = Attempt.zeros(1, "cpu")
    step = lambda c, r, b, p, t: a.update("double", feet(*c), feet(*r), feet(*b), feet(*p), feet(*t))  # noqa: E731
    for _ in range(5):
        step((F,) * 4, (F,) * 4, (F,) * 4, (F,) * 4, (F,) * 4)
    ev = step((T,) * 4, (T,) * 4, (T,) * 4, (F,) * 4, (F,) * 4)
    assert a.jump1.jumped.all() and a.landing1_steps.item() == 6 and not any(v.any() for v in ev.values())
    for _ in range(5):
        step((F,) * 4, (T,) * 4, (F,) * 4, (F,) * 4, (F,) * 4)
    ev = step((T,) * 4, (T,) * 4, (F,) * 4, (T,) * 4, (T,) * 4)
    assert a.jump2.jumped.all() and not ev["early_platform"].any()
    ev = step((T,) * 4, (T,) * 4, (F,) * 4, (T,) * 4, (T, T, T, F))
    assert ev["box_touch"].all()  # a raised touch off the platform after jump 2's landing


def test_way_down_spoils_on_a_foot_off_the_platform_before_the_box():
    a = Attempt.zeros(1, "cpu")
    ev = a.update("downbox", feet(T, F, F, F), feet(T, F, F, F), feet(F, F, F, F), feet(F, F, F, F), NONE)
    assert ev["early_touch"].all()


def test_feet_on_the_box_top_need_the_outline_and_the_height():
    box = torch.tensor([[1.0, 0.0, C.BOX_SIZE[2] / 2]])
    size, r = torch.tensor([C.BOX_SIZE]), 0.02
    z = C.BOX_SIZE[2] + r
    pts = torch.tensor([[[1.0, 0.0, z], [1.0 + C.BOX_SIZE[0] / 2 + 0.01, 0.0, z], [1.0, 0.0, z + 0.05], [1.0, 0.29, z]]])
    assert on_box(pts, box, quat_from_yaw(torch.zeros(1)), r, size).tolist() == [[True, False, False, True]]


def test_mirror_of_the_observation_is_the_observation_of_the_mirrored_world():
    for width in (JUMP1_OBS_DIM, OBS_DIM):
        a = scratch_observation(**world(4, width=width))
        b = scratch_observation(**world(4, sign=-1.0, width=width))
        assert torch.allclose(mirror_obs(a), b, atol=1e-5), width
    h = torch.randn(3, OBS_DIM_HIST)
    assert torch.equal(mirror_obs(mirror_obs(h)), h)
    assert torch.equal(mirror_obs(h)[:, OBS_SLICES["joint_pos_2"]], mirror_joints(h[:, OBS_SLICES["joint_pos_2"]]))


def test_pair_actions_move_the_legs_of_a_pair_as_mirror_images():
    a = torch.randn(5, PAIR_ACTION_DIM)
    j = expand_pair_actions(a)
    assert torch.equal(mirror_joints(j), j)
    assert torch.equal(j[:, [0, 4, 8]], a[:, :3]) and torch.equal(j[:, [3, 7, 11]], a[:, 3:] * torch.tensor([-1.0, 1.0, 1.0]))


def test_past_jump_1_the_platform_looks_as_the_box_did():
    w = world(2)
    w["box_quat"] = quat_from_yaw(torch.zeros(2))
    w["base_quat"] = quat_from_yaw(torch.zeros(2))
    rise = torch.tensor([C.BOX_SIZE[0], 0.0, C.BOX_SIZE[2]])
    on_ground = dict(w, box_pos=torch.tensor([[C.PLATFORM_FRONT_X - C.BOX_SIZE[0] / 2, w["box_pos"][i, 1], C.BOX_SIZE[2] / 2] for i in range(2)]))
    on_box_top = dict(on_ground, base_pos=w["base_pos"] + rise, jump2=torch.ones(2, dtype=torch.bool))
    a, b = scratch_observation(**on_ground), scratch_observation(**on_box_top)
    for name in ("box_pos", "box_heading", "platform_edge"):
        assert torch.allclose(a[:, OBS_SLICES[name]], b[:, OBS_SLICES[name]], atol=1e-6), name


def test_widening_keeps_the_policy():
    w = torch.randn(8, JUMP1_OBS_DIM)
    ckpt = {"actor": {"0.weight": w.clone()}, "optimizer": {"state": {0: {"exp_avg_sq": w.abs()}}, "param_groups": [{"lr": 1e-3}]}}
    assert widen_checkpoint(ckpt, JUMP1_OBS_DIM, OBS_DIM) == 2
    x = torch.randn(3, OBS_DIM)
    assert torch.equal(x @ ckpt["actor"]["0.weight"].T, x[:, :JUMP1_OBS_DIM] @ w.T)
    assert torch.allclose(ckpt["optimizer"]["state"][0]["exp_avg_sq"][:, -1], w.abs().mean(dim=1))


def test_action_delay_and_its_schedule():
    zero = torch.zeros(2, 3)
    d = ActionDelay(zero, (2, 2))
    d.reset()
    outs = [d(torch.full((2, 3), float(k + 1))) for k in range(4)]
    assert [o[0, 0].item() for o in outs] == [0.0, 0.0, 1.0, 2.0]
    assert parse_delay_schedule("50:1,0:0,150:2") == ((0, 0), (50, 1), (150, 2))
