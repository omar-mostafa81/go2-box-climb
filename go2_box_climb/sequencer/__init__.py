"""Sequencer: chooses the next skill when one ends. Isaac-free logic. Part: sequencer (team leader).

    fixed.py  FixedSequencer (the plan in order, re-pushing failed pushes), BOX_TARGET, PLANS
"""

from .fixed import BOX_TARGET, PLANS, FixedSequencer

__all__ = ["BOX_TARGET", "PLANS", "FixedSequencer"]
