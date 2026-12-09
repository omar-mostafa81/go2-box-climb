"""Shared scenes used by all environments. Part: scene (team leader).

Scenes are picked by name (scripts expose this as ``--scene <name>``):
    basic      box + platform on a plain grid floor; cloneable into many robots, so the
               jump policies are TRAINED here (same geometry and physics as the warehouse)
    warehouse  same geometry and physics, inside a full warehouse (final test / demos)

``SCENES`` and ``get_scene_cfg_class`` can be imported BEFORE Isaac Sim starts
(e.g. to build the ``--scene`` argument); the Isaac Lab scene classes are only
imported when a scene is actually requested.
"""

SCENES = ("basic", "warehouse")


def get_scene_cfg_class(name: str):
    """Return the scene config class for ``name`` (call only after launching the app)."""
    if name == "basic":
        from .box_climb_scene import BoxClimbSceneCfg

        return BoxClimbSceneCfg
    if name == "warehouse":
        from .warehouse_scene import WarehouseSceneCfg

        return WarehouseSceneCfg
    raise ValueError(f"Unknown scene {name!r}; expected one of {SCENES}")


def add_top_box(scene_cfg) -> None:
    """Add the top box (a copy of the scene's box: same physics and look) at C.TOP_BOX_START on the
    platform, and a flat yellow marking (visual only, no collider) under its target C.TOP_BOX_TARGET.
    Its entry is scene["top_box"]. Call before building the scene (after launching the app)."""
    import math

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    from go2_box_climb.common import constants as C

    top = C.PLATFORM_SIZE[2]
    quat = lambda yaw: (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))  # noqa: E731
    x, y, yaw = C.TOP_BOX_START
    scene_cfg.top_box = scene_cfg.box.replace(
        prim_path="{ENV_REGEX_NS}/TopBox",
        init_state=scene_cfg.box.init_state.replace(pos=(x, y, top + C.BOX_SIZE[2] / 2), rot=quat(yaw)),
    )
    x, y, yaw = C.TOP_BOX_TARGET
    scene_cfg.top_box_spot = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TopBoxSpot",
        spawn=sim_utils.CuboidCfg(size=(C.BOX_SIZE[0] + 0.1, C.BOX_SIZE[1] + 0.1, 0.004),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.8, 0.1))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, top + 0.002), rot=quat(yaw)),
    )


def set_robot_friction(robot, friction: float | None = None) -> None:
    """Set every body of every robot to ``friction`` (static and dynamic; default C.ROBOT_FRICTION). Call after
    sim.reset() in any script that builds the scene without the training events (which randomize it)."""
    import torch
    import warp as wp

    from go2_box_climb.common import constants as C

    mat = wp.to_torch(robot.root_view.get_material_properties()).clone()  # (envs, shapes, [static, dynamic, restitution])
    mat[..., :2] = C.ROBOT_FRICTION if friction is None else friction
    ids = torch.arange(mat.shape[0], dtype=torch.int32)
    robot.root_view.set_material_properties(wp.from_torch(mat, dtype=wp.float32), wp.from_torch(ids, dtype=wp.int32))


def __getattr__(attr):
    # Keeps `from go2_box_climb.envs.scene import BoxClimbSceneCfg` working (lazy import).
    if attr == "BoxClimbSceneCfg":
        return get_scene_cfg_class("basic")
    if attr == "WarehouseSceneCfg":
        return get_scene_cfg_class("warehouse")
    raise AttributeError(attr)
