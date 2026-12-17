"""The value-based sequencer (Isaac-free): the fixed plan, but two choices are made by comparing expected values.

Each choice is scored as  V = P(the climb succeeds) - TIME_COST * (expected extra time [s]),  with
P(climb) from the fitted success models (value_model.py): for --jump rl the from-scratch climb, for --jump to
P(jump 1) * P(jump 2) with the robot where jump 1 lands it on the box.

1. A push failed (not a fall): accept the box where it is, or push again?
       accept:     P(climb | box as it is, robot at the jump start)
       push again: P(push) * P(climb | box at the target) - TIME_COST * mean push time
   Only accepted inside the box placements the models were fitted on (BOX_DATA_RANGE): outside them the
   models extrapolate and the push is retried as in the fixed sequencer.
2. The walk to the jump start ended: jump now, or walk to the start again?
       jump now:   P(climb | robot where it is)
       walk again: P(climb | robot at the walk's target) - TIME_COST * mean walk time
   Only if walking again is better by at least MIN_GAIN, and at most MAX_REWALKS extra walks per episode. A robot already at its target gives equal values, so it jumps.
"""

import numpy as np

from go2_box_climb.common import constants as C
from go2_box_climb.common.state import TaskState
from go2_box_climb.skills.reposition.reposition_skill import box_heading, jump_start_waypoints, yaw_of

from .fixed import BOX_TARGET, FixedSequencer
from .value_model import BOX_DATA_RANGE, ValueModel, start_features

TIME_COST = 0.002  # [1/s]: 10 s cost as much as 2 % climb success
MAX_REWALKS = 2
MIN_GAIN = 0.05  # walk again only if it raises V by this much: smaller gains are within the model's error
JUMP2_ON_BOX = (-0.245, 0.0, 0.0)  # robot_back [m], robot_side [m], robot_heading [rad] at jump 2's start
FIRST_CLIMB = {"to": "jump_ground_box", "rl": "jump_double"}


def box_fields(state: TaskState) -> tuple[float, float, float]:
    """(box_gap, box_offset_y, box_yaw) as in the trial log: gap from the box's nearest point to the platform."""
    yaw = box_heading(state.box_quat)
    half_x = C.BOX_SIZE[0] / 2 * abs(np.cos(yaw)) + C.BOX_SIZE[1] / 2 * abs(np.sin(yaw))
    return C.PLATFORM_FRONT_X - (state.box_pos[0] + half_x), state.box_pos[1] - BOX_TARGET[1], yaw


class ValueSequencer(FixedSequencer):
    name = "value"

    def __init__(self, jump: str, model: ValueModel, time_cost: float = TIME_COST, max_rewalks: int = MAX_REWALKS,
                 min_gain: float = MIN_GAIN, log=print, top_box: bool = False, **kw):
        self.model, self.time_cost, self.max_rewalks, self.min_gain, self.jump = model, time_cost, max_rewalks, min_gain, jump
        super().__init__(jump, log=log, top_box=top_box, **kw)

    def reset(self) -> None:
        super().reset()
        self.rewalks = 0

    def p_climb(self, box: tuple[float, float, float], robot: tuple[float, float, float]) -> float:
        """P(the climb succeeds) for the box (gap, offset, yaw) and robot pose (x, y, yaw) at the jump start."""
        f = start_features(*box, *robot)
        if self.jump == "rl":
            return float(self.model.p_success("jump_double", f)[0])
        on_box = np.r_[box, JUMP2_ON_BOX]
        return float(self.model.p_success("jump_ground_box", f)[0] * self.model.p_success("jump_box_platform", on_box)[0])

    def accept_box(self, state: TaskState) -> tuple[bool, float, float]:
        box = box_fields(state)
        if not all(lo <= v <= hi for v, (lo, hi) in zip(box, BOX_DATA_RANGE.values())):
            return False, float("nan"), float("nan")
        target_state = TaskState(box_pos=np.array([*BOX_TARGET[:2], C.BOX_SIZE[2] / 2]), box_quat=np.array([0, 0, 0, 1.0]),
                                 base_pos=state.base_pos, base_quat=state.base_quat)
        v_accept = self.p_climb(box, jump_start_waypoints(state)[-1])
        v_push = (self.model.rates["push"] * self.p_climb(box_fields(target_state), jump_start_waypoints(target_state)[-1])
                  - self.time_cost * self.model.durations["push"])
        return v_accept >= v_push, v_accept, v_push

    def walk_again(self, state: TaskState) -> tuple[bool, float, float]:
        box = box_fields(state)
        v_now = self.p_climb(box, (state.base_pos[0], state.base_pos[1], yaw_of(state.base_quat)))
        v_again = self.p_climb(box, jump_start_waypoints(state)[-1]) - self.time_cost * self.model.durations["reposition_jump"]
        return v_again - v_now >= self.min_gain, v_now, v_again

    def next_skill(self, last, success, reason, prefix="", state: TaskState | None = None):
        if state is not None and last == "push" and not success and reason != "fell":
            ok, v_accept, v_push = self.accept_box(state)
            if ok:
                self.log(f"{prefix}[SEQ] push ended ({reason}); accepting the box (V {v_accept:.3f} >= push again {v_push:.3f})")
                success = True
        key = super().next_skill(last, success, reason, prefix)
        if state is not None and key == FIRST_CLIMB[self.jump] and self.rewalks < self.max_rewalks:
            again, v_now, v_again = self.walk_again(state)
            if again:
                self.log(f"{prefix}[SEQ] bad jump start (V {v_now:.3f}); walking to the start again (V {v_again:.3f})")
                self.rewalks += 1
                self.stage -= 1  # back to the walk: its success brings the sequencer to this jump again
                return "reposition_jump"
        return key
