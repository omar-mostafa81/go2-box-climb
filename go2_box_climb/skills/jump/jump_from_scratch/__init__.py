"""Runs the trained from-scratch jump policy (Skill interface). Part: jump from scratch.

Loads the released policy from policies/, builds its observation from TaskState
exactly as during training (envs/jump_from_scratch), and reports SUCCESS / FAILURE.

    jump_skill.py  JumpScratchSkill("double" | "downbox"): the Skill the sequencer runs
"""
