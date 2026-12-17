"""The fixed-order sequencer (Isaac-free): the baseline the value-based sequencer is compared with.

It runs the skills of a plan in order and only reacts to failures:
    * a push (of either box) that ends without success (stuck, no contact, timeout) is tried
      again, up to MAX_PUSH_ATTEMPTS pushes of that box, with a printed message;
    * any other failure, or a fall, ends the episode.

Skill keys (the task script maps them to Skill objects):
    push             PushMPPISkill to BOX_TARGET
    reposition_jump  RepositionSkill to the jump start (behind the box)
    jump_ground_box, jump_box_platform   TO-guided jumps (--jump to)
    jump_double      from-scratch ground -> box -> platform (--jump rl)
    reposition_top   RepositionSkill away from the platform edge, facing the top box (top_box=True)
    push_top         PushSkill moving the top box on the platform to C.TOP_BOX_TARGET (top_box=True)
    reposition_down  RepositionSkill to the way-down start (on the platform, facing the box)
    jump_down        from-scratch platform -> box -> ground (both --jump choices)
"""

from go2_box_climb.common import constants as C

# The push goal: where the jump policies expect the box. 6 cm from the platform face (JUMP2_BOX_GAP, the gap the
# TO-guided jump 2 is trained on; inside the from-scratch policy's 0-15 cm range), centered, square.
BOX_TARGET = (C.PLATFORM_FRONT_X - C.JUMP2_BOX_GAP - C.BOX_SIZE[0] / 2, C.BOX_TARGET_POS[1], 0.0)  # (x, y, yaw)

PLANS = {
    "to": ("push", "reposition_jump", "jump_ground_box", "jump_box_platform", "reposition_down", "jump_down"),
    "rl": ("push", "reposition_jump", "jump_double", "reposition_down", "jump_down"),
}
MAX_PUSH_ATTEMPTS = 3
PUSHES = ("push", "push_top")


def with_top_box(plan: tuple[str, ...]) -> tuple[str, ...]:
    """The plan with the top box's push right after the climb (before the way down starts)."""
    i = plan.index("reposition_down")
    return plan[:i] + ("reposition_top", "push_top") + plan[i:]


class FixedSequencer:
    name = "fixed"

    def __init__(self, jump: str, max_push_attempts: int = MAX_PUSH_ATTEMPTS, log=print, top_box: bool = False):
        if jump not in PLANS:
            raise ValueError(f"unknown jump {jump!r} ({' | '.join(PLANS)})")
        self.plan = with_top_box(PLANS[jump]) if top_box else PLANS[jump]
        self.max_push_attempts, self.log = max_push_attempts, log
        self.reset()

    def reset(self) -> None:
        self.stage, self.push_attempts = 0, {k: 0 for k in PUSHES}

    def next_skill(self, last: str | None, success: bool, reason: str, prefix: str = "", state=None) -> str | None:
        """The next skill key after ``last`` ended (None at the episode start), or None: the episode is over.

        ``reason``: why ``last`` ended (the skill's end_reason). ``state`` (TaskState) is not used here (value.py uses it)."""
        if last is None:
            self.reset()
        elif success:
            self.stage += 1
        elif last in PUSHES and reason != "fell" and self.push_attempts[last] < self.max_push_attempts:
            self.log(f"{prefix}[SEQ] {last} failed ({reason}); the robot is trying again "
                     f"(push {self.push_attempts[last] + 1}/{self.max_push_attempts})")
        else:
            return None
        if self.stage == len(self.plan):
            return None
        key = self.plan[self.stage]
        if key in PUSHES:
            self.push_attempts[key] += 1
        return key

    def done(self) -> bool:
        """True once every skill of the plan succeeded."""
        return self.stage == len(self.plan)
