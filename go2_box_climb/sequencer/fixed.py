"""The fixed-order sequencer (Isaac-free): the baseline the value-based sequencer is compared with.

It runs the skills of a plan in order and only reacts to failures:
    * a push that ends without success (stuck, no contact, timeout) is tried again, up to
      MAX_PUSH_ATTEMPTS pushes, with a printed message;
    * any other failure, or a fall, ends the episode.

Skill keys (the task script maps them to Skill objects):
    push             PushMPPISkill to BOX_TARGET
    reposition_jump  RepositionSkill to the jump start (behind the box)
    jump_ground_box, jump_box_platform   TO-guided jumps (--jump to)
    jump_double      from-scratch ground -> box -> platform (--jump rl)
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


class FixedSequencer:
    name = "fixed"

    def __init__(self, jump: str, max_push_attempts: int = MAX_PUSH_ATTEMPTS, log=print):
        if jump not in PLANS:
            raise ValueError(f"unknown jump {jump!r} ({' | '.join(PLANS)})")
        self.plan, self.max_push_attempts, self.log = PLANS[jump], max_push_attempts, log
        self.reset()

    def reset(self) -> None:
        self.stage, self.push_attempts = 0, 0

    def next_skill(self, last: str | None, success: bool, reason: str, prefix: str = "") -> str | None:
        """The next skill key after ``last`` ended (None at the episode start), or None: the episode is over.

        ``reason``: why ``last`` ended (the skill's end_reason)."""
        if last is None:
            self.reset()
        elif success:
            self.stage += 1
        elif last == "push" and reason != "fell" and self.push_attempts < self.max_push_attempts:
            self.log(f"{prefix}[SEQ] Push failed ({reason}); the robot is trying again "
                     f"(push {self.push_attempts + 1}/{self.max_push_attempts})")
        else:
            return None
        if self.stage == len(self.plan):
            return None
        key = self.plan[self.stage]
        self.push_attempts += key == "push"
        return key

    def done(self) -> bool:
        """True once every skill of the plan succeeded."""
        return self.stage == len(self.plan)
