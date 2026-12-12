"""Compare running MPPI in a thread or a process without changing the task's PushSkill."""

import multiprocessing as mp
import os
from threading import Thread
from time import perf_counter_ns as clock

import numpy as np

import torch
from go2_box_climb.skills.locomotion import PUSH_BODY_HEIGHT
from go2_box_climb.skills.push.controller import PushController
from go2_box_climb.skills.push.push_skill import PushSkill
from go2_box_climb.skills.reposition.reposition_skill import yaw_of


def serve(pipe, cpu, target, params, seed, process):
    with pipe:
        os.sched_setaffinity(0, {cpu})
        if process:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        controller = PushController(1, target, params, seed=seed)
        episode = None
        pipe.send("ready")
        while (request := pipe.recv()) is not None:
            epoch, submitted, robot, box = request
            if epoch != episode:
                controller.reset()
                episode = epoch
            start = clock()
            command = controller.update(robot, box)[0]
            pipe.send((epoch, submitted, clock() - start, command, controller.env[0].result))


class WorkerPush(PushSkill):
    """One outstanding request and at most one newer state. Never queue a backlog of old poses."""

    def __init__(self, mode, cpu, target, seed, **kwargs):
        super().__init__(target, seed=seed, **kwargs)
        self.epoch = 0
        self.busy = False
        self.ages, self.durations = [], []
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        process = mode == "process"
        factory = ctx.Process if process else Thread
        args = child, cpu, target, self.ctl.prm, seed, process
        self.worker = factory(target=serve, args=args, daemon=True)
        self.worker.start()
        if process:
            child.close()
        if not self.pipe.poll(60) or self.pipe.recv() != "ready":
            raise RuntimeError("MPPI worker failed to start")

    def reset(self, state):
        super().reset(state)
        self.epoch += 1
        self.pending = self.submitted = None

    def act(self, state):
        if self.busy and self.pipe.poll():
            epoch, submitted, duration, command, result = self.pipe.recv()
            self.busy = False
            if epoch == self.epoch:  # a previous episode's reply cannot steer this one
                self.cmd, self.ctl.env[0].result = command, result
                self.submitted = submitted
                self.durations.append(duration)
        if self.steps % self.every == 0:
            robot = np.array([[*state.base_pos[:2], yaw_of(state.base_quat)]])
            pos, quat = getattr(state, self.box + "_pos"), getattr(state, self.box + "_quat")
            self.pending = self.epoch, clock(), robot, np.array([[*pos[:2], yaw_of(quat)]])
        if not self.busy and self.pending is not None:
            self.pipe.send(self.pending)
            self.busy, self.pending = True, None
        command = np.zeros(3) if self.ctl.env[0].result else self.cmd
        self.walk.set_command(*command, PUSH_BODY_HEIGHT)
        action = self.walk.act(state)
        if self.submitted is not None:
            self.ages.append(clock() - self.submitted)
        self.steps += 1
        return action

    def close(self):
        try:
            if self.worker.is_alive():
                self.pipe.send(None)
            self.worker.join(5)
            if self.worker.is_alive():
                raise RuntimeError("MPPI worker did not stop")
        finally:
            self.pipe.close()
