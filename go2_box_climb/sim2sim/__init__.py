"""Sim-to-sim transfer: the full task in MuJoCo, with the unchanged skills, policies and sequencers.

    mujoco_env.py  MujocoTaskEnv: reset(robot, box), step(12 actions), state() -> TaskState;
                   default (soft) or rigid (PhysX-like) contacts
    video.py       Recorder: MP4 of a MujocoTaskEnv (off-screen)
"""
