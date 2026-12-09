"""Fast tests: fixed sequencer, reposition geometry and the from-scratch jump skill's interface (no simulator)."""

import numpy as np
import pytest

from go2_box_climb.common import constants as C
from go2_box_climb.common.state import TaskState
from go2_box_climb.sequencer import BOX_TARGET, PLANS, FixedSequencer
from go2_box_climb.skills.reposition.reposition_skill import (
    NOMINAL_START_DISTANCE,
    box_heading,
    command_to,
    down_start_waypoints,
    jump_start_waypoints,
)


def _run(seq, outcomes):
    """Feed (success, reason) per skill key; returns the keys the sequencer chose."""
    keys, k = [], seq.next_skill(None, False, "")
    while k is not None:
        keys.append(k)
        ok, reason = outcomes.get(k, [(True, "success")]).pop(0) if outcomes.get(k) else (True, "success")
        k = seq.next_skill(k, ok, reason)
    return keys


def test_box_target_matches_jump_training():
    assert BOX_TARGET[0] + C.BOX_SIZE[0] / 2 == pytest.approx(C.PLATFORM_FRONT_X - C.JUMP2_BOX_GAP)
    assert C.BOX_GAP_RANGE[0] <= C.JUMP2_BOX_GAP <= C.BOX_GAP_RANGE[1]  # inside the from-scratch range too


@pytest.mark.parametrize("jump", ["to", "rl"])
def test_fixed_plan_in_order(jump):
    seq = FixedSequencer(jump, log=lambda *_: None)
    assert _run(seq, {}) == list(PLANS[jump]) and seq.done()


def test_failed_push_is_retried_then_gives_up():
    msgs = []
    seq = FixedSequencer("rl", max_push_attempts=3, log=msgs.append)
    keys = _run(seq, {"push": [(False, "stuck"), (False, "timeout"), (False, "stuck")]})
    assert keys == ["push", "push", "push"] and not seq.done()
    assert len(msgs) == 2 and "trying again" in msgs[0]


def test_fall_ends_the_episode():
    seq = FixedSequencer("to", log=lambda *_: None)
    assert _run(seq, {"push": [(False, "fell")]}) == ["push"]
    seq = FixedSequencer("to", log=lambda *_: None)
    assert _run(seq, {"jump_ground_box": [(False, "fell")]}) == ["push", "reposition_jump", "jump_ground_box"]


def test_reposition_waypoints():
    s = TaskState(box_pos=np.array([*BOX_TARGET[:2], 0.125]), base_quat=np.array([0, 0, 0, 1.0]))
    (x, y, yaw), = jump_start_waypoints(s)
    assert x == pytest.approx(BOX_TARGET[0] - C.BOX_SIZE[0] / 2 - NOMINAL_START_DISTANCE) and y == pytest.approx(0) and yaw == 0
    assert C.JUMP1_START_DISTANCE[0] <= NOMINAL_START_DISTANCE <= C.JUMP1_START_DISTANCE[1]
    s.base_pos = np.array([1.3, 0.6, 0.3])  # beside the box: back first, then sideways
    (vx_, vy_, _), (ex, ey, _) = jump_start_waypoints(s)
    assert vx_ == pytest.approx(ex) and vy_ == pytest.approx(0.6) and ey == pytest.approx(0)
    via, end = down_start_waypoints(s)
    assert end[0] == pytest.approx(C.PLATFORM_FRONT_X + NOMINAL_START_DISTANCE) and end[2] == pytest.approx(np.pi)
    assert via[0] > end[0]  # turn around farther from the edge


def test_box_heading_folds_to_square():
    q = lambda deg: np.array([0, 0, np.sin(np.radians(deg) / 2), np.cos(np.radians(deg) / 2)])  # noqa: E731
    assert np.degrees(box_heading(q(80))) == pytest.approx(-10)
    assert np.degrees(box_heading(q(-30))) == pytest.approx(-30)


def test_reposition_turns_first_when_badly_turned():
    s = TaskState(base_pos=np.zeros(3), base_quat=np.array([0, 0, 0, 1.0]))
    vx, vy, wz, *_ = command_to((1.0, 0.0, np.pi), s)  # target behind the heading: turn in place
    assert vx == vy == 0 and abs(wz) > 0  # 180 deg: either way round
    vx, vy, wz, *_ = command_to((-0.5, 0.0, 0.0), s)  # same heading, target behind: walk backwards
    assert vx < 0 and wz == 0


def test_reposition_backs_off_first():
    from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT, WalkSkill
    from go2_box_climb.skills.reposition.reposition_skill import BACK_OFF_DISTANCE, RepositionSkill

    s = TaskState(base_pos=np.array([0.95, 0.0, 0.25]), base_quat=np.array([0, 0, 0, 1.0]), base_lin_vel=np.zeros(3),
                  base_ang_vel=np.zeros(3), joint_pos=C.DEFAULT_JOINT_POS.copy(), joint_vel=np.zeros(12),
                  box_pos=np.array([*BOX_TARGET[:2], 0.125]), box_quat=np.array([0, 0, 0, 1.0]))
    sk = RepositionSkill(WalkSkill(), jump_start_waypoints, back_off=BACK_OFF_DISTANCE)
    sk.reset(s)
    sk.act(s)
    assert sk.waypoints == [] and np.allclose(sk.walk.policy.command, [-0.2, 0, 0]) and sk.walk.policy.height == PUSH_BODY_HEIGHT
    s.base_pos = s.base_pos - [BACK_OFF_DISTANCE, 0, 0]
    s.box_pos = s.box_pos + [0.03, 0, 0]  # bumped: the start follows the box
    sk.act(s)
    assert sk.waypoints[0][0] == pytest.approx(s.box_pos[0] - C.BOX_SIZE[0] / 2 - NOMINAL_START_DISTANCE)
    sk.status(s)
    assert sk.box_moved[0] == pytest.approx(3.0)


def test_scratch_skill_needs_feet():
    from go2_box_climb.skills.jump.jump_from_scratch.jump_skill import JumpScratchSkill

    skill = JumpScratchSkill("downbox")
    s = TaskState(joint_pos=C.DEFAULT_JOINT_POS.copy(), base_pos=np.array([2.45, 0, 0.82]), box_pos=np.array([*BOX_TARGET[:2], 0.125]))
    assert skill.observation(s).shape == (1, 108) and skill.act(s).shape == (12,)
    with pytest.raises(ValueError, match="foot_pos"):
        skill.status(s)


@pytest.mark.parametrize("jump", ["to", "rl"])
def test_top_box_push_comes_after_the_climb(jump):
    seq = FixedSequencer(jump, log=lambda *_: None, top_box=True)
    keys = _run(seq, {"push_top": [(False, "timeout")]})
    i = keys.index("reposition_top")
    assert keys[i - 1] in ("jump_box_platform", "jump_double")
    assert keys[i:i + 4] == ["reposition_top", "push_top", "push_top", "reposition_down"]
    assert seq.done() and FixedSequencer(jump).plan == PLANS[jump]  # off by default
