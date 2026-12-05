"""Jump 1, then jump 2 straight after, in one scene: does the jump chain work end to end?

One attempt per robot, run the way the sequencer will run the two jump skills:
    1. The robot starts on the ground in front of the box, as in jump 1's evaluation, but the
       box stands where jump 2 needs it: JUMP2_BOX_GAP from the platform, square to it (its
       sideways offset is drawn as in training; start.sample_start, ``jump2_box``).
    2. The jump-1 policy drives until jump 1 succeeds: the shared success rule (checks.py), all
       four feet on the box top, upright and still for JUMP_SUCCESS_SETTLE_S.
    3. Right then the jump-2 policy takes over, from wherever the robot stands, exactly as
       JumpTrackingPolicy.reset does (jump_policy.py): its reference is anchored at the robot's
       current position and heading, its time starts at 0 and its last action is zero. No reset
       to a standard pose in between.
    4. The jump-2 policy drives until jump 2 succeeds on the platform (the same success rule).
Each jump has JUMP_TIME_LIMIT_S from its own start. A fall (trunk/head contact or tilt, the
evaluation's own terminations) ends the attempt in whichever jump it happens. Conditions as in
eval.py (no training aids, the policies' mean actions); --stress as in eval.py (e.g. the box
friction).

Printed, and saved to outputs/jump_from_tracking/chain/chain_<jump-1 run>_<date_time>[_<stress>]_trials.csv
(one row per attempt) and _summary.json (<jump-1 run>: the folder of --checkpoint1, so chains with different
jump-1 policies never share a file name; the video is named the same way):
    * how many attempts got through jump 1, and how many through both jumps;
    * the hand-over: where the robot stands when jump 2 starts, compared with where jump 2's
      reference starts. Jump 2 was trained from starts within JUMP2_START_SHIFT (+-1 cm) along x
      of that spot, heading within JUMP_START_YAW (+-10 deg) of the box's, in the reference's
      first joint angles, at rest. Jump 2's success is also given separately for hand-overs
      inside and outside the trained shift. Also how far jump 1 has moved the box (jump 2 was
      trained with the box exactly JUMP2_BOX_GAP from the platform);
    * jump 2's end pose when it succeeds (motion_check.end_pose, as in eval.py): where the base
      stands on the platform, the body pitch and the front legs' joint angles.
Jump 2's "real jump" rule (landing.py) is not checked here; its success is the shared rule only.

Examples (repository root):
    python scripts/jump_from_tracking/chain.py --stress box_friction=1.0 \
        --checkpoint1 <jump-1 run>/model_1499.pt --reference1 <jump-1 reference .npz> \
        --checkpoint2 <jump-2 run>/model_1499.pt --reference2 <jump-2 reference .npz>
    # watch it / record it (headless: needs a GPU that can render, e.g. an L40S)
    python scripts/jump_from_tracking/chain.py ... --num_envs 16 --mode headless --video
"""

import argparse

from go2_box_climb.envs.jump_from_tracking.stress import parse_stress, stress_tag
from go2_box_climb.skills.jump.jump_from_tracking.reference import reference_file
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Jump 1 then jump 2 in one scene (the jump chain).")
parser.add_argument("--checkpoint1", type=str, required=True, help="Jump-1 policy: model_<N>.pt or exported policy.pt.")
parser.add_argument("--reference1", type=str, default=None, help="Jump-1 reference .npz (default: references/).")
parser.add_argument("--checkpoint2", type=str, required=True, help="Jump-2 policy: model_<N>.pt or exported policy.pt.")
parser.add_argument("--reference2", type=str, default=None, help="Jump-2 reference .npz (default: references/).")
parser.add_argument("--num_envs", type=int, default=256, help="Robots; each makes one chain attempt.")
parser.add_argument(
    "--stress", action="append", metavar="FACTOR=LEVEL", help="A harder condition, as in eval.py (stress.py); repeatable."
)
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
reference1 = reference_file("ground_to_box", args.reference1)  # fail fast, before Isaac Sim starts
reference2 = reference_file("box_to_platform", args.reference2)
stress = parse_stress(args.stress)

simulation_app = launch(args)

# --- Everything below needs the simulator to be running ---
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.common.robot_geometry import go2_geometry  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.jump_env_cfg import JumpTrackEnvCfg  # noqa: E402
from go2_box_climb.envs.jump_from_tracking.mdp import FEET  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.checks import (  # noqa: E402
    FEET_ON_TARGET_DEFAULT,
    feet_on_target,
    settle_steps,
    success_now,
)
from go2_box_climb.skills.jump.jump_from_tracking.jump_math import yaw_of  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.motion_check import end_pose  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.observation import OBS_DIM, jump_observation  # noqa: E402
from go2_box_climb.skills.jump.jump_from_tracking.reference import (  # noqa: E402
    Anchor,
    load_reference,
    planned_box_pos,
    target_anchor,
)
from go2_box_climb.skills.locomotion.walking_policy import resolve_policy_file  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402
from go2_box_climb.utils.video import VideoRecorder  # noqa: E402

OUTCOMES = {0: "unfinished", 1: "success", 2: "fall_contact", 3: "fall_tilt", 4: "time_out"}
OUT_DIR = REPO_ROOT / "outputs" / "jump_from_tracking" / "chain"
RUN_TAG = f"chain_{Path(args.checkpoint1).resolve().parent.name}"  # the jump-1 run (output and video names)
# hand-over measures: name -> (unit, scale for printing)
HANDOVER = {
    "shift_x": ("cm", 100.0),  # jump 2's start shift along x, as JUMP2_START_SHIFT (+ = farther from the platform)
    "offset_y": ("cm", 100.0),  # sideways, relative to where the reference starts on the box
    "heading": ("deg", 180.0 / math.pi),  # robot heading relative to the box
    "joint_max": ("rad", 1.0),  # largest joint-angle difference to jump 2's first pose
    "height": ("cm", 100.0),  # base height minus the reference's first base height
    "speed": ("m/s", 1.0),  # base speed
    "jump1_time": ("s", 1.0),  # from jump 1's start to the hand-over (includes the settle time)
    "box_dx": ("cm", 100.0),  # how far the box has moved along x since the start (+ = toward the platform)
    "box_yaw": ("deg", 180.0 / math.pi),  # box rotation (it starts square to the platform)
}

#: Jump 2's end pose when it succeeds (motion_check.end_pose, the platform's frame): name -> (unit, scale)
END = {
    "end_x": ("cm", 100.0),  # base along the platform, from its front edge
    "end_pitch": ("deg", 1.0),  # body pitch (> 0: nose down)
    "front_thigh": ("rad", 1.0),  # front thigh joints, mean of left and right
    "front_calf": ("rad", 1.0),  # front calf joints, mean of left and right
}


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def load_net(path: str, device) -> torch.jit.ScriptModule:
    net = torch.jit.load(str(resolve_policy_file(path)), map_location=device).eval()
    in_dim = next(p.shape[1] for p in net.parameters() if p.dim() == 2)
    if in_dim != OBS_DIM:
        raise ValueError(f"{path} expects {in_dim} inputs; the jump observation has {OBS_DIM}.")
    return net


def span(v: np.ndarray, unit: str) -> str:
    return (
        f"{v.mean():.2f} {unit} (5-95%: {np.percentile(v, 5):.2f} to {np.percentile(v, 95):.2f}; "
        f"all: {v.min():.2f} to {v.max():.2f})"
    )


def main():
    env_cfg = JumpTrackEnvCfg().configure("ground_to_box", str(reference1))
    env_cfg.eval_mode()
    if stress:
        env_cfg.stress_mode(stress)
    env_cfg.commands.jump_reference.jump2_box = True  # the box where jump 2 needs it
    env_cfg.terminations.success = None  # jump 1's success hands over to jump 2 instead of ending the attempt
    env_cfg.terminations.time_out = None  # each jump's own time limit is checked below
    env_cfg.rewards.success = None  # it reads the success termination (rewards are not used here)
    env_cfg.episode_length_s = 2 * C.JUMP_TIME_LIMIT_S + 2.0  # both jumps and the 1 s video tail fit in one episode
    env_cfg = resolve_presets(env_cfg)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env = ManagerBasedRLEnv(cfg=env_cfg)
    dev, n = env.device, env.num_envs
    robot, box = env.scene["robot"], env.scene["box"]
    feet_ids, _ = robot.find_bodies(list(FEET), preserve_order=True)
    joint_ids, _ = robot.find_joints(list(C.JOINT_NAMES), preserve_order=True)  # end_pose wants JOINT_NAMES order
    foot_radius = go2_geometry().foot_radius
    print(f"[INFO] Jump 1: {args.checkpoint1}, reference {reference1}")
    print(f"[INFO] Jump 2: {args.checkpoint2}, reference {reference2}")
    print(f"[INFO] Box {C.JUMP2_BOX_GAP * 100:.0f} cm from the platform, square; {n} attempts" + (f"; {stress}" if stress else ""))

    net1, net2 = load_net(args.checkpoint1, dev), load_net(args.checkpoint2, dev)
    track2 = load_reference("box_to_platform", reference2, device=dev)
    ref2 = track2.at(torch.zeros(1, device=dev))  # jump 2's first state, as planned (box at planned_box_pos)
    start2_x = float(track2.start_pos[0])
    start2_dy = float(ref2.base_pos[0, 1]) - planned_box_pos("box_to_platform")[1]

    need, limit = settle_steps(), int(round(C.JUMP_TIME_LIMIT_S / env.step_dt))

    def zeros(*shape, dtype=torch.float32):
        return torch.zeros(*shape, dtype=dtype, device=dev)

    phase = torch.ones(n, dtype=torch.long, device=dev)  # 1 = jump 1, 2 = jump 2, 0 = attempt counted
    use2 = zeros(n, dtype=torch.bool)  # driven by the jump-2 policy (from the hand-over on)
    steps = zeros(n, dtype=torch.long)  # policy steps since the current jump started
    ok = zeros(n, dtype=torch.long)  # steps in a row the success conditions held
    out1, out2 = zeros(n, dtype=torch.long), zeros(n, dtype=torch.long)
    hand = {k: torch.full((n,), float("nan"), device=dev) for k in HANDOVER}
    end = {k: torch.full((n,), float("nan"), device=dev) for k in END}
    box_x0 = planned_box_pos("box_to_platform")[0]  # where the box starts along x (jump2_box)
    time2 = torch.full((n,), float("nan"), device=dev)
    anchor2 = Anchor(start_xy=zeros(n, 2), start_yaw=zeros(n), target_xy=zeros(n, 2), target_yaw=zeros(n))
    last2 = zeros(n, C.NUM_JOINTS)

    name = RUN_TAG + (f"_{stress_tag(stress)}" if stress else "")
    video = VideoRecorder(name, fps=1 / C.POLICY_DT, enabled=args.video)  # 1 frame per step
    tail = int(round(1.0 / env.step_dt))  # keep recording 1 s after the last attempt ends
    obs, _ = env.reset()
    with torch.no_grad():
        while simulation_app.is_running():
            o = env.scene.env_origins
            s = dict(
                base_pos=_t(robot.data.root_pos_w) - o,
                base_quat=_t(robot.data.root_quat_w),
                base_lin_vel=_t(robot.data.root_lin_vel_w),
                base_ang_vel=_t(robot.data.root_ang_vel_w),
                joint_pos=_t(robot.data.joint_pos),
                joint_vel=_t(robot.data.joint_vel),
                box_pos=_t(box.data.root_pos_w) - o,
                box_quat=_t(box.data.root_quat_w),
            )
            # jump 1: the environment's own observation (its command is jump 1's reference);
            # jump 2: the same observation built for jump 2's reference and anchor (as JumpTrackingPolicy)
            obs2 = jump_observation(track=track2, time=steps.float() * env.step_dt, anchor=anchor2, last_action=last2, **s)
            a2 = net2(obs2)
            actions = torch.where(use2.unsqueeze(-1), a2, net1(obs["policy"]))
            last2 = torch.where(use2.unsqueeze(-1), a2, last2)
            obs, _, terminated, _, _ = env.step(actions)
            video.capture()
            steps += 1

            # falls (the environment has already restarted those robots: they are not counted again)
            contact = env.termination_manager.get_term("fall_contact")
            fall = torch.where(contact, 2, 3) * terminated.long()
            fell = terminated & (phase > 0)
            out1 = torch.where(fell & (phase == 1), fall, out1)
            out2 = torch.where(fell & (phase == 2), fall, out2)
            phase = torch.where(fell, 0, phase)
            use2 &= ~terminated

            # success: the shared rule, on the box top (jump 1) or the platform top (jump 2)
            base_pos, base_quat = _t(robot.data.root_pos_w) - o, _t(robot.data.root_quat_w)
            feet = _t(robot.data.body_pos_w)[:, feet_ids, :] - o.unsqueeze(1)
            box_pos, box_quat = _t(box.data.root_pos_w) - o, _t(box.data.root_quat_w)
            on1 = feet_on_target("ground_to_box", feet, box_pos, box_quat, foot_radius)
            on2 = feet_on_target("box_to_platform", feet, box_pos, box_quat, foot_radius)
            on = torch.where((phase == 2).unsqueeze(-1), on2, on1)
            good = success_now(base_quat, _t(robot.data.root_lin_vel_w), on, FEET_ON_TARGET_DEFAULT)
            ok = (ok + 1) * good.long()
            done = (ok >= need) & (phase > 0)
            won = done & (phase == 2)
            out2 = torch.where(won, 1, out2)
            time2 = torch.where(won, steps.float() * env.step_dt, time2)
            if won.any():
                q = _t(robot.data.joint_pos)[:, joint_ids]
                e = end_pose("box_to_platform", base_pos, base_quat, q, box_pos, box_quat)
                now = {
                    "end_x": e["end_x_m"],
                    "end_pitch": e["end_pitch_deg"],
                    "front_thigh": (e["q_FL_thigh_joint"] + e["q_FR_thigh_joint"]) / 2,
                    "front_calf": (e["q_FL_calf_joint"] + e["q_FR_calf_joint"]) / 2,
                }
                for k, v in now.items():
                    end[k] = torch.where(won, v, end[k])
            phase = torch.where(won, 0, phase)

            # hand-over: jump 1 succeeded, jump 2 starts from here
            h = done & (phase == 1)
            if h.any():
                yaw, box_yaw = yaw_of(base_quat), yaw_of(box_quat)
                rel = torch.atan2(torch.sin(yaw - box_yaw), torch.cos(yaw - box_yaw))
                measures = {
                    "shift_x": start2_x - base_pos[:, 0],
                    "offset_y": (base_pos[:, 1] - box_pos[:, 1]) - start2_dy,
                    "heading": rel,
                    "joint_max": (_t(robot.data.joint_pos) - ref2.joint_pos).abs().max(dim=-1).values,
                    "height": base_pos[:, 2] - ref2.base_pos[0, 2],
                    "speed": torch.linalg.norm(_t(robot.data.root_lin_vel_w), dim=-1),
                    "jump1_time": steps.float() * env.step_dt,
                    "box_dx": box_pos[:, 0] - box_x0,
                    "box_yaw": box_yaw,
                }
                for k, v in measures.items():
                    hand[k] = torch.where(h, v, hand[k])
                target_xy, target_yaw = target_anchor("box_to_platform", box_pos, box_quat)
                anchor2.start_xy[h] = base_pos[h, :2]
                anchor2.start_yaw[h] = yaw[h]
                anchor2.target_xy[h] = target_xy[h]
                anchor2.target_yaw[h] = target_yaw[h]
                last2[h] = 0.0
                out1 = torch.where(h, 1, out1)
                phase = torch.where(h, 2, phase)
                use2 |= h
                steps = torch.where(h, 0, steps)
                ok = torch.where(h, 0, ok)

            # each jump's time limit, from its own start
            late = (phase > 0) & (steps >= limit)
            out1 = torch.where(late & (phase == 1), 4, out1)
            out2 = torch.where(late & (phase == 2), 4, out2)
            phase = torch.where(late, 0, phase)

            if not (phase > 0).any():
                if not args.video or tail <= 0:
                    break
                tail -= 1
    video.close()
    report(
        n,
        out1.cpu().numpy(),
        out2.cpu().numpy(),
        {k: v.cpu().numpy() for k, v in hand.items()},
        time2.cpu().numpy(),
        {k: v.cpu().numpy() for k, v in end.items()},
    )
    env.close()


def report(
    n: int,
    out1: np.ndarray,
    out2: np.ndarray,
    hand: dict[str, np.ndarray],
    time2: np.ndarray,
    end: dict[str, np.ndarray],
) -> None:
    def counts(out: np.ndarray, of: int) -> str:
        return ", ".join(f"{OUTCOMES[k]} {int((out == k).sum())}/{of}" for k in (1, 2, 3, 4) if (out == k).any() or k == 1)

    lines = [f"Jump 1: {counts(out1, n)}"]
    passed = out1 == 1
    m = int(passed.sum())
    both = int((out2 == 1).sum())
    if m:
        lines.append(f"Jump 2, after a jump-1 success: {counts(out2[passed], m)}")
    lines.append(f"Whole chain: success {both}/{n} ({100.0 * both / n:.1f}%)")
    if m:
        lo, hi = (100.0 * v for v in C.JUMP2_START_SHIFT)
        yaw_lim = math.degrees(C.JUMP_START_YAW[1])
        lines.append(f"Hand-over ({m} robots), mean (5-95%; all):")
        for k, (unit, scale) in HANDOVER.items():
            lines.append(f"  {k}: {span(hand[k][passed] * scale, unit)}")
        sx, hd = hand["shift_x"][passed] * 100.0, np.degrees(hand["heading"][passed])
        inside = (sx >= lo) & (sx <= hi)
        lines.append(
            f"  inside jump 2's trained start (shift {lo:.0f} to {hi:.0f} cm): {int(inside.sum())}/{m}; "
            f"heading within +-{yaw_lim:.0f} deg: {int((np.abs(hd) <= yaw_lim).sum())}/{m}"
        )
        won = out2[passed] == 1
        for label, sel in (("inside", inside), ("outside", ~inside)):
            if sel.any():
                lines.append(f"  jump 2 success with the hand-over {label} that shift: {int(won[sel].sum())}/{int(sel.sum())}")
        if won.any():
            lines.append(f"  jump 2 time to success: {span(time2[passed][won], 's')}")
            lines.append(f"Jump 2 end pose ({int(won.sum())} successes; eval.py measures the same), mean (5-95%; all):")
            for k, (unit, scale) in END.items():
                lines.append(f"  {k}: {span(end[k][passed][won] * scale, unit)}")
    for line in lines:
        print(f"[INFO] {line}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / (f"{RUN_TAG}_{datetime.now():%Y-%m-%d_%H-%M-%S}" + (f"_{stress_tag(stress)}" if stress else ""))
    rows = [
        {"attempt": i, "jump1": OUTCOMES[int(out1[i])], "jump2": OUTCOMES[int(out2[i])], "jump2_time_s": time2[i]}
        | {k: hand[k][i] for k in HANDOVER}
        | {k: end[k][i] for k in END}
        for i in range(n)
    ]
    trials = f"{stem}_trials.csv"
    with open(trials, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = {
        "checkpoint1": args.checkpoint1,
        "reference1": str(reference1),
        "checkpoint2": args.checkpoint2,
        "reference2": str(reference2),
        "stress": stress,
        "attempts": n,
        "jump1_success": int(passed.sum()),
        "chain_success": both,
        "lines": lines,
    }
    with open(f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Saved: {trials}")
    print(f"[INFO] Saved: {stem}_summary.json")


if __name__ == "__main__":
    main()
    close_app(simulation_app)
