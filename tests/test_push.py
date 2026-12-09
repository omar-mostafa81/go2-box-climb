"""Unit tests of the push skill (go2_box_climb/skills/push): model, planner, cost, and a closed loop on the model."""

import numpy as np
import torch

from go2_box_climb.common import constants as C
from go2_box_climb.sequencer import BOX_TARGET
from go2_box_climb.skills.push.config import PushParams
from go2_box_climb.skills.push.controller import PushController
from go2_box_climb.skills.push.cost import push_terms
from go2_box_climb.skills.push.model import box_speed, step
from go2_box_climb.skills.push.planner import fits, plan_legs, push_pose, walk_map

PRM = PushParams()


def _touching(box=(1.0, 0.0, 0.0), offset=0.0):
    """Robot with its head on the -x face of the box at the given offset along the face."""
    return torch.tensor([[box[0] - PRM.box_half - PRM.head_reach + 0.005, box[1] + offset, 0.0, *box]])


def test_box_speed_matches_measurements():
    v = torch.tensor([0.15, 0.24, 0.3, 0.4])
    s = box_speed(v, PRM)
    assert s[0] == 0  # sticks
    assert s[1] < 0.1  # creeps
    assert abs(s[2] - 0.2) < 0.03 and abs(s[3] - 0.3) < 0.03  # ~ v - 0.1


def test_push_moves_box_along_face_normal_and_turns_off_center():
    x = _touching()
    for _ in range(10):
        x = step(x, torch.tensor([[0.3, 0.0, 0.0]]), PRM)
    assert x[0, 3] > 1.15 and abs(x[0, 4]) < 1e-3 and abs(x[0, 5]) < 1e-3
    x = _touching(offset=0.15)  # head left of the center: the box turns clockwise (as measured)
    for _ in range(10):
        x = step(x, torch.tensor([[0.3, 0.0, 0.0]]), PRM)
    assert x[0, 5] < -0.1
    # the robot never ends inside the box, and nothing moves below the sticking speed
    x = step(_touching(), torch.tensor([[0.15, 0.0, 0.0]]), PRM)
    assert x[0, 3] == 1.0


def test_box_stops_at_platform():
    x = _touching((C.PLATFORM_FRONT_X - PRM.box_half - 0.02, 0.0, 0.0))
    for _ in range(20):
        x = step(x, torch.tensor([[0.4, 0.0, 0.0]]), PRM)
    assert x[0, 3] + PRM.box_half <= C.PLATFORM_FRONT_X + 1e-5


def test_plan_legs_kinds():
    legs = plan_legs((1.2, 0.0, 0.0), BOX_TARGET, PRM)  # on the lane, square: straight in
    assert len(legs) == 1 and legs[0].final and np.cos(legs[0].heading) > 0.99
    legs = plan_legs((1.2, 0.3, 0.0), BOX_TARGET, PRM)  # off the lane: sideways first
    assert len(legs) == 2 and not legs[0].turn and np.sin(legs[0].heading) < -0.99 and abs(legs[0].end[1]) < 1e-9
    legs = plan_legs((1.2, 0.3, np.deg2rad(40)), BOX_TARGET, PRM)  # turned: turn first
    assert legs[0].turn


def test_push_poses_fit_for_task_starts():
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(500):
        b = (rng.uniform(1.0, 1.4), rng.uniform(-0.5, 0.5), np.deg2rad(rng.uniform(-60, 60)))
        g = plan_legs(b, BOX_TARGET, PRM)[0]
        bad += not fits(push_pose(b, g.heading, PRM), PRM)
    assert bad <= 10  # ~0.75 %: a box at ~45 deg right at the platform


def test_walk_map_goes_around_the_box():
    box = (0.0, 0.0, 0.0)
    goal = push_pose(box, np.pi, PRM)  # behind the +x face (push toward -x)
    m = walk_map(goal[:2], box, PRM, (0.0, 0.0))
    start = np.array([-1.0, 0.0])  # on the other side
    assert m.at(start) > np.linalg.norm(start - goal[:2]) + 0.3


def test_slow_term_only_near_the_end():
    ctx = {"leg_end": torch.tensor([[1.64, 0.0]]), "leg_dir": torch.tensor([[1.0, 0.0]]), "leg_yaw": torch.tensor([0.0]),
           "turn": torch.tensor([0.0])}
    u = torch.zeros(1, 1, 3)
    far0, far1 = _touching((1.0, 0.0, 0.0))[:, None], _touching((1.03, 0.0, 0.0))[:, None]  # 0.3 m/s, 0.6 m left
    near0, near1 = _touching((1.57, 0.0, 0.0))[:, None], _touching((1.60, 0.0, 0.0))[:, None]  # 0.3 m/s, 4 cm left
    assert push_terms(far0, far1, u, u, ctx, PRM)["slow"] == 0
    assert push_terms(near0, near1, u, u, ctx, PRM)["slow"] > 0


def test_closed_loop_on_the_model():
    """The controller brings the box to the target in the model itself (fast check of the logic)."""
    starts = [((-0.3, 0.2, 0.3), (1.1, -0.3, 0.0)), ((0.0, -0.3, -0.4), (1.3, 0.2, np.deg2rad(35)))]
    ctl = PushController(len(starts), BOX_TARGET, PRM, seed=0)
    x = torch.tensor([[*r, *b] for r, b in starts], dtype=torch.float32)
    for _ in range(500):
        cmd = ctl.update(x[:, :3].numpy(), x[:, 3:].numpy())
        x = step(x, torch.as_tensor(cmd), PRM)
        if all(s.result for s in ctl.env):
            break
    assert [s.result for s in ctl.env] == ["success"] * len(starts)


def test_top_box_area():
    """The top box's push stays on the platform: poses over an edge do not fit, the edge cost is zero
    well inside and grows outside, and the plan from its start is one straight push back."""
    from go2_box_climb.skills.push.config import TOP_BOX_PARAMS as P
    from go2_box_climb.skills.push.cost import walk_terms

    start, target = C.TOP_BOX_START, C.TOP_BOX_TARGET
    legs = plan_legs(start, target, P)
    assert len(legs) == 1 and legs[0].final and abs(legs[0].heading) < 1e-6
    pose = push_pose(start, legs[0].heading, P)
    assert fits(pose, P) and not fits((pose[0], C.PLATFORM_SIZE[1] / 2, 0.0), P)
    m = walk_map(pose[:2], start, P, (2.6, 0.5))
    x = torch.tensor([[[2.6, 0.0, 0.0, *start], [2.6, 1.6, 0.0, *start]]], dtype=torch.float32)  # inside / off the side
    ctx = {"map": torch.as_tensor(m.values, dtype=torch.float32)[None], "map_origin": torch.tensor([m.origin]),
           "cell": m.cell, "pose": torch.tensor([pose], dtype=torch.float32)}
    edge = walk_terms(x, x, torch.zeros(1, 2, 3), torch.zeros(1, 2, 3), ctx, P)["edge"][0]
    assert edge[0] == 0 and edge[1] > 100


def test_top_box_closed_loop_on_the_model():
    """From where the climb lands (on the platform, centre line), the controller pushes the top box to its target."""
    from go2_box_climb.skills.push.config import TOP_BOX_PARAMS as P

    ctl = PushController(1, C.TOP_BOX_TARGET, P, seed=0)
    x = torch.tensor([[C.PLATFORM_FRONT_X + 0.5, 0.0, 0.0, *C.TOP_BOX_START]], dtype=torch.float32)
    for _ in range(400):
        cmd = ctl.update(x[:, :3].numpy(), x[:, 3:].numpy())
        x = step(x, torch.as_tensor(cmd), P)
        if ctl.env[0].result:
            break
    assert ctl.env[0].result == "success"
