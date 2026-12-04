"""MPPI pusher on a planar robot-box model -> velocity commands for the walking policy. Isaac-free. Part: MPPI.

    model.py       planar robot + box model, any box side can be pushed (vectorized numpy over K rollouts)
    cost.py        CostWeights, push point, running cost (with per-term breakdown), terminal cost
    mppi.py        MPPIConfig, MPPIPlanner (sample, roll out, weight, warm-start)
    push_skill.py  PushConfig, PushMPPISkill (the Skill interface: MPPI -> WalkSkill -> 12 actions)
    distance_field.py  walking-distance grid (Dijkstra) for the approach cost
    path_planner.py  Dubins path for the box + PathTracker (carrot for MPPI), path_mode="dubins" (experimental)
"""

from .cost import CostWeights
from .distance_field import DistanceField, FieldBuilder, build_field
from .model import DEFAULT_GOAL, PlanarParams
from .mppi import MPPIConfig, MPPIPlanner
from .path_planner import PathTracker, dubins_shortest, plan_box_path, sample_path
from .push_skill import (
    PRESETS,
    PushConfig,
    PushMonitor,
    PushMPPISkill,
    body_box,
    box_errors,
    box_errors_planar,
    make_field_builder,
    make_tracker,
    planar_state,
    preset_config,
    robot_vs_box,
)

__all__ = [
    "DEFAULT_GOAL",
    "CostWeights",
    "DistanceField",
    "FieldBuilder",
    "build_field",
    "make_field_builder",
    "MPPIConfig",
    "MPPIPlanner",
    "PathTracker",
    "PRESETS",
    "PlanarParams",
    "PushConfig",
    "PushMPPISkill",
    "PushMonitor",
    "body_box",
    "box_errors",
    "box_errors_planar",
    "dubins_shortest",
    "make_tracker",
    "plan_box_path",
    "planar_state",
    "preset_config",
    "robot_vs_box",
    "sample_path",
]
