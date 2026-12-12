"""CPU timing: python -m go2_box_climb.eval.compute_time [--smoke]"""

import argparse
import json
import os
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter_ns as clock
from time import sleep

import numpy as np

import torch
from go2_box_climb.common import constants as C
from go2_box_climb.common.skill import SkillStatus
from go2_box_climb.sequencer import BOX_TARGET, FixedSequencer
from go2_box_climb.skills.jump.jump_from_scratch.jump_skill import JumpScratchSkill
from go2_box_climb.skills.jump.jump_from_tracking.jump_skill import JumpTrackingSkill
from go2_box_climb.skills.locomotion import COMMAND_LIMITS, WalkingPolicy, WalkSkill
from go2_box_climb.skills.push.config import TOP_BOX_PARAMS, PushParams
from go2_box_climb.skills.push.push_skill import PushSkill
from go2_box_climb.skills.reposition.reposition_skill import (
    BACK_OFF_DISTANCE,
    RepositionSkill,
    down_start_waypoints,
    jump_start_waypoints,
    top_start_waypoints,
)
from go2_box_climb.utils.runs import REPO_ROOT

from .worker import WorkerPush
from .world import World, jump_arcs, quat

STEP = round(C.POLICY_DT * 1e9)
PERIOD = round(PushParams().dt * 1e9)
JUMPS = {
    "jump_ground_box": (JumpTrackingSkill, "ground_to_box"),
    "jump_box_platform": (JumpTrackingSkill, "box_to_platform"),
    "jump_double": (JumpScratchSkill, "double"),
    "jump_down": (JumpScratchSkill, "downbox"),
}


def decisions(samples, smoke):
    warm = 100 if smoke else 500
    rng = np.random.default_rng(1)
    walk = WalkingPolicy()
    walk.reset()
    limits = np.array([COMMAND_LIMITS[k] for k in ("vx", "vy", "wz", "h")])
    world = World(rng)
    for i in range(warm + (300 if smoke else 5000)):
        state = world.state()
        state.base_quat = quat(rng.uniform(-np.pi, np.pi), *rng.normal(0, 0.05, 2))
        state.base_lin_vel = rng.normal(0, 0.3, 3)
        walk.set_command(*rng.uniform(*limits.T))
        start = clock()
        _ = C.DEFAULT_JOINT_POS + C.ACTION_SCALE * walk.act(state)
        elapsed = clock() - start
        if i >= warm:
            samples["walk"].append(elapsed)

    arcs = jump_arcs(np.random.default_rng(2))
    for key, (factory, task) in JUMPS.items():
        skill = factory(task)
        for i in range(warm + (200 if smoke else 3000)):
            tick = i % len(arcs[key])
            state = arcs[key][tick]
            if not tick:
                skill.reset(state)
            start = clock()
            skill.act(state)
            elapsed = clock() - start
            skill.status(state)
            if i >= warm:
                samples[key].append(elapsed)

    for jump in ("to", "rl"):
        for top in (False, True):
            seq = FixedSequencer(jump, top_box=top)
            key = None
            for i in range(warm + (75 if smoke else 750)):
                start = clock()
                key = seq.next_skill(key, True, "success")
                elapsed = clock() - start
                if i >= warm:
                    samples["sequencer"].append(elapsed)


def ticks(mode, samples, limit):
    """Pace worker trials against absolute deadlines. Keep late starts separate from execution time."""
    deadline = clock()
    for i in range(round(limit / C.POLICY_DT) + 1):
        if mode in ("thread", "process"):
            while (left := deadline - clock()) > 0:
                if left > 1_500_000:
                    sleep((left - 1_000_000) / 1e9)
            samples[mode + ".late_start"].append(clock() - deadline)
            deadline += STEP
        yield i


def push_skill(stack, mode, cpu, seed, top):
    args = {"target": BOX_TARGET, "seed": seed}
    if top:
        args.update(target=C.TOP_BOX_TARGET, params=TOP_BOX_PARAMS, box="top_box", name="push_top")
    if mode in ("thread", "process"):
        skill = WorkerPush(mode, cpu, **args)
        stack.callback(skill.close)
        return skill
    return PushSkill(**args)


def worker_times(skill, mode, samples):
    if isinstance(skill, WorkerPush):
        samples[mode + ".age"].extend(skill.ages)
        samples[mode + ".replan"].extend(skill.durations)
        skill.ages.clear()
        skill.durations.clear()


def pushes(mode, cpu, top, count, samples, outcomes):
    """Time both boxes separately, then compare the same starts with and without the worker."""
    seed = 500 if top else 100
    box = "top_box" if top else "box"
    with ExitStack() as stack:
        skill = push_skill(stack, mode, cpu, seed, top)
        if mode == "inline":
            update = skill.ctl.update

            def timed_update(robot, pose):
                start = clock()
                command = update(robot, pose)
                trial[box + ".replan"].append(clock() - start)
                return command

            skill.ctl.update = timed_update
        for episode in range(count + 1):
            trial = samples if episode else defaultdict(list)  # discard the first episode
            world = World(np.random.default_rng(seed + episode), top)
            skill.reset(world.state())
            for i in ticks(mode, trial, skill.ctl.prm.timeout):
                state = world.state()
                if i and skill.status(state) != SkillStatus.RUNNING:
                    break
                replan = skill.steps % skill.every == 0
                start = clock()
                skill.act(state)
                elapsed = clock() - start
                if mode == "inline" and replan:
                    trial[box + ".step_with_replan"].append(elapsed)
                trial[mode + ".step"].append(elapsed)
                world.push(skill, delayed=mode == "delayed")
                world.t += C.POLICY_DT
            worker_times(skill, mode, trial)
            if episode:
                error, yaw = skill.ctl.errors(getattr(world, box))
                outcomes[mode + "." + box].append(
                    {"seed": seed + episode, "result": skill.end_reason, "error_m": error, "yaw_deg": yaw}
                )


def chain(jump, mode, cpu, count, samples, outcomes):
    """The status, switch, reset and action path of run_task.py, without physics or logging."""
    seq = FixedSequencer(jump, top_box=True, log=lambda msg: None)
    label = f"{mode}.loop.{jump}"
    with ExitStack() as stack:
        skills = {
            "push": push_skill(stack, mode, cpu, 1000, False),
            "push_top": push_skill(stack, mode, cpu, 1000, True),
            "reposition_jump": RepositionSkill(WalkSkill(), jump_start_waypoints, back_off=BACK_OFF_DISTANCE),
            "reposition_top": RepositionSkill(WalkSkill(), top_start_waypoints),
            "reposition_down": RepositionSkill(WalkSkill(), down_start_waypoints),
        }
        for name, (factory, task) in JUMPS.items():
            if name in seq.plan:
                skills[name] = factory(task)

        def advance(last, success, state):
            key = seq.next_skill(last, success, "success" if success else skills[last].end_reason)
            if key is not None:
                skills[key].reset(state)
                history.append(key)
            return key

        for episode in range(count + 1):
            trial = samples if episode else defaultdict(list)
            rng = np.random.default_rng(1000 + episode)
            arcs = jump_arcs(rng)
            world = World(rng)
            history, replayed = [], []
            key = advance(None, True, world.state())
            first, frame = True, 0
            for _ in ticks(mode, trial, 900):
                skill = skills[key]
                arc = arcs.get(key)
                if arc:
                    state = arc[min(frame, len(arc) - 1)]
                    state.time = frame * C.POLICY_DT
                else:
                    state = world.state()
                start = clock()
                status = SkillStatus.RUNNING if first else skill.status(state)
                first = status != SkillStatus.RUNNING
                if first:
                    if arc and status != SkillStatus.SUCCESS:
                        replayed.append(key)
                    key = advance(key, bool(arc) or status == SkillStatus.SUCCESS, state)
                    if key is None:
                        break
                skills[key].act(state)
                trial[label].append(clock() - start)

                # A switch already acted on the old observation. Advance the new world next tick.
                if arc:
                    frame += 1
                    if not first and frame > len(arc) + round(C.JUMP_SUCCESS_SETTLE_S / C.POLICY_DT):
                        # Synthetic feet may never satisfy the landing rule. Never override a push.
                        replayed.append(key)
                        key = advance(key, True, state)
                        if key is None:
                            break
                        first = True
                    if first:
                        x, y, world.z = arc[-1].base_pos
                        world.robot, frame = np.array([x, y, 0.0]), 0
                elif not first:
                    if isinstance(skill, PushSkill):
                        world.push(skill)
                    else:
                        world.walk(skill.walk.policy.command)
                world.t += C.POLICY_DT
            if not seq.done():
                raise RuntimeError(f"{label}: incomplete sequence {history}")
            for name in ("push", "push_top"):
                worker_times(skills[name], label, trial)
            if episode:
                outcomes[label].append({"seed": 1000 + episode, "history": history, "replayed": replayed})


def report(samples, outcomes, smoke):
    folder = REPO_ROOT / "outputs" / "compute_time" / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    stats = {}
    print(f"{'Time (ms)':30} {'n':>7} {'mean':>9} {'p99':>9} {'over budget':>13}")
    for name, data in samples.items():
        values = np.asarray(data) / 1e6
        limit = PERIOD if name.endswith(".replan") else STEP
        over = int(np.count_nonzero(np.asarray(data) > limit))
        mean, p99 = values.mean(), np.percentile(values, 99)
        row = {"n": len(values), "mean_ms": mean, "p99_ms": p99}
        if not name.endswith(".age"):
            row.update(budget_ms=limit / 1e6, over=over)
        stats[name] = row
        print(f"{name:30} {len(values):7} {mean:9.4f} {p99:9.4f} {row.get('over', '-'):>13}")
    for name, trials in outcomes.items():
        if ".loop." not in name:
            successes = sum(t["result"] == "success" for t in trials)
            error = np.mean([t["error_m"] for t in trials])
            print(f"{name}: {successes}/{len(trials)} succeeded, mean error {100 * error:.2f} cm")
    np.savez_compressed(folder / "samples_ns.npz", **samples)
    (folder / "summary.json").write_text(json.dumps({"times": stats, "trials": outcomes}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="one measured episode per condition")
    smoke = parser.parse_args().smoke
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < 2:
        parser.error("timing requires at least two available CPUs")
    samples, outcomes = defaultdict(list), defaultdict(list)
    decisions(samples, smoke)
    for mode in ("inline", "paired", "thread", "process", "delayed"):
        print(f"Timing {mode}...", flush=True)
        if mode == "paired":
            os.sched_setaffinity(0, {cores[0]})
        counts = (40, 20) if mode == "inline" else (12, 6)
        for top, n in enumerate(counts):
            pushes(mode, cores[1], top, 1 if smoke else n, samples, outcomes)
        if mode in ("inline", "thread", "process"):
            for jump in ("rl", "to"):
                count = 12 if mode == "inline" else 5
                chain(jump, mode, cores[1], 1 if smoke else count, samples, outcomes)
    report(samples, outcomes, smoke)


if __name__ == "__main__":
    main()
