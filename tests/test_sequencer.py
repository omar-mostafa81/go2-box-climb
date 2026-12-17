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


def test_value_features_in_box_frame():
    from go2_box_climb.sequencer.value_model import start_features

    gap, back = 0.06, 0.45
    box_x = C.PLATFORM_FRONT_X - gap - C.BOX_SIZE[0] / 2
    f = start_features(gap, 0.0, 0.0, box_x - C.BOX_SIZE[0] / 2 - back, 0.0, 0.0)
    assert f == pytest.approx([gap, 0.0, 0.0, back, 0.0, 0.0])
    # the same start turned with the box: the box-frame inputs do not change (only box_yaw does)
    yaw, off = 0.2, 0.05
    half = C.BOX_SIZE[0] / 2 * np.cos(yaw) + C.BOX_SIZE[1] / 2 * np.sin(yaw)
    cx, cy = C.PLATFORM_FRONT_X - gap - half, off
    d = C.BOX_SIZE[0] / 2 + back
    g = start_features(gap, off, yaw, cx - d * np.cos(yaw), cy - d * np.sin(yaw), yaw + 0.1)
    assert g == pytest.approx([gap, off, yaw, back, 0.0, 0.1])


def test_value_model_learns_and_round_trips(tmp_path):
    from go2_box_climb.sequencer.value_model import ValueModel, fit

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 6))
    y = (np.abs(X[:, 4]) < 0.5).astype(int)  # success only near the center line: needs the squared term
    vm = ValueModel({"jump": fit(X, y)}, {"jump": 2.0})
    vm.save(tmp_path / "vm.pkl")
    vm = ValueModel.load(tmp_path / "vm.pkl")
    centre, side = np.zeros(6), np.r_[0, 0, 0, 0, 0.9, 0]
    assert vm.p_success("jump", centre)[0] > 0.9 > 0.1 > vm.p_success("jump", side)[0]
    assert vm.durations["jump"] == 2.0


class _SideModel:
    """A fake success model: the jump works only with the robot within 10 cm of the box's center line."""

    off = 0.30

    def predict_proba(self, X):
        p = np.where(np.abs(np.atleast_2d(X)[:, 4]) < 0.10, 0.99, self.off)
        return np.stack([1 - p, p], axis=1)


def _value_seq(jump="rl", off=0.30):
    from go2_box_climb.sequencer import ValueModel, ValueSequencer

    m = _SideModel()
    m.off = off
    vm = ValueModel({"jump_double": m, "jump_ground_box": m, "jump_box_platform": m},
                    {"push": 22.0, "reposition_jump": 2.5}, {"push": 0.9})
    return ValueSequencer(jump, vm, log=lambda *_: None)


def _state(box_xy, box_yaw=0.0, robot=(0.0, 0.0, 0.0)):
    q = lambda yaw: np.array([0, 0, np.sin(yaw / 2), np.cos(yaw / 2)])  # noqa: E731
    return TaskState(box_pos=np.array([*box_xy, 0.125]), box_quat=q(box_yaw),
                     base_pos=np.array([robot[0], robot[1], 0.3]), base_quat=q(robot[2]))


def test_value_accepts_a_good_box_after_a_failed_push():
    seq = _value_seq()
    assert seq.next_skill(None, False, "") == "push"
    near = _state((BOX_TARGET[0] - 0.05, 0.03), robot=(0.5, 0.0, 0.0))  # overshot target, but a fine jump box
    assert seq.next_skill("push", False, "overshoot", state=near) == "reposition_jump"
    seq = _value_seq()
    seq.next_skill(None, False, "")
    far = _state((BOX_TARGET[0] - 0.6, 0.4), robot=(0.5, 0.0, 0.0))  # outside the data: pushed again
    assert seq.next_skill("push", False, "timeout", state=far) == "push"


def test_value_walks_again_from_a_bad_start_at_most_twice():
    seq = _value_seq()
    seq.next_skill(None, False, "")
    box = (BOX_TARGET[0], 0.0)
    good = _state(box, robot=(BOX_TARGET[0] - 0.3 - 0.49, 0.0, 0.0))
    bad = _state(box, robot=(BOX_TARGET[0] - 0.3 - 0.49, 0.2, 0.0))
    assert seq.next_skill("push", True, "success", state=bad) == "reposition_jump"
    assert seq.next_skill("reposition_jump", True, "success", state=bad) == "reposition_jump"  # walk again 1
    assert seq.next_skill("reposition_jump", True, "success", state=bad) == "reposition_jump"  # walk again 2
    assert seq.next_skill("reposition_jump", True, "success", state=bad) == "jump_double"  # no more walks
    seq.reset()
    seq.stage = 1
    assert seq.next_skill("reposition_jump", True, "success", state=good) == "jump_double"


def test_value_jumps_when_walking_again_gains_little():
    seq = _value_seq(off=0.97)  # off the line is only 2 % worse: below MIN_GAIN
    seq.next_skill(None, False, "")
    bad = _state((BOX_TARGET[0], 0.0), robot=(BOX_TARGET[0] - 0.3 - 0.49, 0.2, 0.0))
    seq.next_skill("push", True, "success", state=bad)
    assert seq.next_skill("reposition_jump", True, "success", state=bad) == "jump_double"


def test_value_sequencer_without_state_is_the_fixed_plan():
    assert _run(_value_seq("to"), {}) == list(PLANS["to"])
