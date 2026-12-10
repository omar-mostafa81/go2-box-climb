"""Training video of the TO-guided jumps, made like docs/jump_from_scratch.mp4 (branch jump-scratch).

Two steps, each its own run of this script:

    record  Evaluate the saved checkpoints of one jump's training runs, one round of --num_envs robots
            each, in the evaluation's conditions (eval.py: no training aids, the policy's mean action; with
            training's exploration noise even the released policies rarely hold still long enough to count
            as a success). An attempt's outcome is its first episode end (success, fall or time out, as
            eval.py), but the robot is not reset then: it goes on until the time limit, so the video shows
            what a failed robot does after it failed.
            Saves per checkpoint the success count and the motion of the first --keep robots (the hero
            and its ghosts), each one's planned pose (the anchored TO reference the policy tracks) and
            its start conditions, to logs/jump_from_tracking/video/<jump>/model_<N>.npz.
    render  Replays the saved motion in one overlay scene: the hero robot in color, the other robots as
            see-through ghosts, the plan as a green see-through robot. Adds the text (iteration, success
            count, the hero's start) and the progress bar, then the warehouse ending (--ending: a clip of a
            full-task video), and writes one MP4 to videos/jump_from_tracking/.

The story (STORY) runs: the plan of jump 1 (trajectory optimization), jump 1 training from iteration 0 to
the released policy, the plan of jump 2, jump 2 training, then both jumps in the warehouse.

Examples (repository root):
    python scripts/jump_from_tracking/record_video.py record --jump ground_to_box \
        --runs logs/rsl_rl/go2_jump_track_ground_to_box/2026-12-09_03-19-45_dr2_j1_landing
    python scripts/jump_from_tracking/record_video.py record --jump box_to_platform \
        --runs logs/rsl_rl/go2_jump_track_box_to_platform/2026-12-09_01-54-13_dr2_j2 \
               logs/rsl_rl/go2_jump_track_box_to_platform/2026-12-09_03-21-16_dr2_j2_ft
    python scripts/jump_from_tracking/record_video.py render --ending <full-task warehouse MP4> --ending_start 30.5
"""

import argparse

from go2_box_climb.skills.jump.jump_from_tracking.reference import JUMPS
from go2_box_climb.utils.launch import add_launch_args, close_app, launch

parser = argparse.ArgumentParser(description="Training video of the TO-guided jumps.")
parser.add_argument("step", choices=("record", "render"))
parser.add_argument("--jump", choices=JUMPS, help="record: the jump.")
parser.add_argument("--runs", nargs="+", default=[], help="record: training run folders (model_<N>.pt), in order.")
parser.add_argument("--every", type=int, default=100, help="record: every N-th iteration (and each run's last).")
parser.add_argument("--num_envs", type=int, default=512, help="record: robots per checkpoint (one attempt each).")
parser.add_argument("--keep", type=int, default=9, help="record: robots whose motion is saved (hero + ghosts).")
parser.add_argument("--seed", type=int, default=0, help="record: torch seed before each checkpoint's round.")
parser.add_argument("--ending", default=None, help="render: full-task warehouse MP4 to end with (real speed).")
parser.add_argument("--ending_start", type=float, default=0.0, help="render: where the jumps start in --ending [s].")
parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080), help="render: video width and height.")
add_launch_args(parser, default_mode="headless")
args = parser.parse_args()
if args.step == "record" and not (args.jump and args.runs):
    parser.error("record needs --jump and --runs")
if args.step == "render":  # headless: keep a viewport camera and render it off screen (launch.py)
    args.video = True
simulation_app = launch(args)

# --- Everything below needs the simulator to be running ---
import importlib.metadata  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

DATA_DIR = REPO_ROOT / "logs" / "jump_from_tracking" / "video"
OUTCOMES = ("success", "fall_contact", "fall_tilt", "time_out")  # eval.py's order: priority if several at once
FRAME_KEYS = ("robot_pos", "robot_quat", "joint_pos", "box_pos", "box_quat", "plan_pos", "plan_quat", "plan_joint")


def checkpoints(runs: list[str], every: int) -> list[Path]:
    """model_<N>.pt of the runs, N a multiple of every or a run's last, sorted by N (a later run wins a tie)."""
    found = {}
    for run in runs:
        files = {int(re.match(r"model_(\d+)\.pt", p.name)[1]): p for p in Path(run).glob("model_*.pt")}
        last = max(files)
        found.update({n: p for n, p in files.items() if n % every == 0 or n == last})
    return [found[n] for n in sorted(found)]


def record():
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.hydra import resolve_presets
    from rsl_rl.runners import OnPolicyRunner

    from go2_box_climb.envs.jump_from_tracking.agents import JumpTrackPPORunnerCfg
    from go2_box_climb.envs.jump_from_tracking.jump_env_cfg import COMMAND, JumpTrackEnvCfg
    from go2_box_climb.envs.jump_from_tracking.mdp import _t
    from go2_box_climb.skills.jump.jump_from_tracking.reference import reference_file

    env_cfg = resolve_presets(JumpTrackEnvCfg().configure(args.jump, str(reference_file(args.jump))).eval_mode())
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
    u = env.unwrapped
    cmd, tm, robot = u.command_manager.get_term(COMMAND), u.termination_manager, u.scene["robot"]
    joint_ids = robot.find_joints(list(C.JOINT_NAMES), preserve_order=True)[0]
    agent_cfg = JumpTrackPPORunnerCfg().for_jump(args.jump)
    agent_cfg.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    n, k = args.num_envs, args.keep
    out_dir = DATA_DIR / args.jump
    out_dir.mkdir(parents=True, exist_ok=True)

    def snap() -> dict[str, np.ndarray]:
        """This step's poses of the kept robots, env frame."""
        o = u.scene.env_origins[:k]
        plan = cmd.targets()
        v = {"robot_pos": _t(robot.data.root_pos_w)[:k] - o, "robot_quat": _t(robot.data.root_quat_w)[:k],
             "joint_pos": _t(robot.data.joint_pos)[:k][:, joint_ids], "box_pos": _t(cmd.box.data.root_pos_w)[:k] - o,
             "box_quat": _t(cmd.box.data.root_quat_w)[:k], "plan_pos": plan.base_pos[:k], "plan_quat": plan.base_quat[:k],
             "plan_joint": plan.joint_pos[:k]}  # fmt: skip
        return {key: x.detach().cpu().numpy().astype(np.float32) for key, x in v.items()}

    for path in checkpoints(args.runs, args.every):
        runner.load(str(path))
        policy = runner.get_inference_policy(device=u.device)
        torch.manual_seed(args.seed)
        u.reset()
        obs = env.get_observations()
        start = {"box_yaw": cmd.box_yaw, "box_gap": cmd.box_gap, "start_distance": cmd.start_distance}
        start = {key: v[:k].cpu().numpy() for key, v in start.items()}
        finished = torch.zeros(n, dtype=torch.bool, device=u.device)
        outcome = torch.full((n,), -1, dtype=torch.long, device=u.device)
        steps = torch.zeros(n, dtype=torch.long, device=u.device)
        frames = [snap()]
        u._reset_idx = lambda env_ids: None  # a robot whose attempt ended goes on (no reset) until the time limit
        for step in range(u.max_episode_length):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            new = dones.bool() & ~finished
            undecided = new.clone()
            for i, name in enumerate(OUTCOMES):
                hit = undecided & tm.get_term(name)
                outcome[hit] = i
                undecided &= ~hit
            steps[new] = step + 1
            finished |= new
            frames.append(snap())
        del u._reset_idx  # the env's own reset again, for the next checkpoint's round
        it = int(re.match(r"model_(\d+)\.pt", path.name)[1])
        success = int((outcome == 0).sum())
        np.savez(out_dir / f"model_{it}.npz", iteration=it, success=success, attempts=n,
                 outcome=outcome[:k].cpu().numpy(), steps=steps[:k].cpu().numpy(), checkpoint=str(path),
                 **start, **{key: np.stack([f[key] for f in frames]) for key in FRAME_KEYS})  # fmt: skip
        print(f"[REC] {args.jump} iteration {it}: {success} of {n} succeed ({path})")
    env.close()


# --- render ---------------------------------------------------------------------------------------

FPS = 25  # video frame rate; real speed = every second policy step
# The story: ("plan", jump) plays the hero's plan alone; ("train", jump, iteration) one checkpoint's round.
# speed > 1 skips policy steps (shown as "1.5x"); every train segment ends HOLD s after the hero's attempt
# ended, or at max_s.
STORY = [
    {"kind": "plan", "jump": "ground_to_box", "max_s": 2.0},
    {"kind": "train", "jump": "ground_to_box", "iteration": 100, "max_s": 1.6},
    {"kind": "train", "jump": "ground_to_box", "iteration": 300, "max_s": 2.0},
    {"kind": "train", "jump": "ground_to_box", "iteration": 1499, "max_s": 2.6},
    {"kind": "plan", "jump": "box_to_platform", "max_s": 2.0},
    {"kind": "train", "jump": "box_to_platform", "iteration": 100, "max_s": 1.6},
    {"kind": "train", "jump": "box_to_platform", "iteration": 200, "max_s": 2.0},
    {"kind": "train", "jump": "box_to_platform", "iteration": 1998, "max_s": 2.6},
]
ENDING_S = 4.4  # warehouse clip length [s]
ENDING_CROP = (0.18, 0.16, 0.72)  # zoom into the clip: left, top, size (fractions of the frame)
HOLD = 0.3  # [s]
STAGES = [("Plan", "ground_to_box", "plan"), ("Jump 1: ground → box", "ground_to_box", "train"),
          ("Plan", "box_to_platform", "plan"), ("Jump 2: box → platform", "box_to_platform", "train"),
          ("Warehouse", None, "ending")]  # fmt: skip
DID = {"ground_to_box": "land on the box and stand", "box_to_platform": "jump onto the platform and stand"}
HERO_BODY, HERO_LEGS = (0.50, 0.04, 0.03), (0.95, 0.30, 0.02)
GHOST_ROBOT, GHOST_BOX = ((0.55, 0.70, 1.0), 0.07), ((0.95, 0.85, 0.6), 0.12)  # (color, opacity)
PLAN_COLOR, PLAN_OPACITY = (0.1, 0.85, 0.45), {"plan": 0.75, "train": 0.12}
GROUND = (0.55, 0.78, 0.95)
CAMERA = {"ground_to_box": ((-0.3, -2.7, 1.55), (1.55, 0.15, 0.3)),
          "box_to_platform": ((0.1, -2.7, 1.85), (2.0, 0.15, 0.45))}  # fmt: skip
FONT_DIR = Path("/usr/share/fonts/opentype/inter")


def pick_hero(outcome: np.ndarray) -> int:
    """The first kept robot with the round's most common outcome among them (shows what most robots do)."""
    vals, counts = np.unique(outcome, return_counts=True)
    return int(np.argmax(outcome == vals[np.argmax(counts)]))


def segments() -> list[dict]:
    """STORY with each segment's data, hero, frames (policy-step indices) and the robot order (hero first)."""
    out = []
    final = {}
    for jump in JUMPS:
        files = sorted((DATA_DIR / jump).glob("model_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
        final[jump] = files[-1]
    for s in STORY:
        path = final[s["jump"]] if s["kind"] == "plan" else DATA_DIR / s["jump"] / f"model_{s['iteration']}.npz"
        d = dict(np.load(path))
        hero = pick_hero(d["outcome"])
        if s["kind"] == "plan":  # the plan moves until the reference ends, then stands
            moving = np.abs(np.diff(d["plan_joint"][:, hero], axis=0)).max(-1) > 1e-4
            end = int(np.nonzero(moving)[0][-1]) + 1 + round(HOLD / C.POLICY_DT)
        else:
            # a success ends HOLD after its attempt; a failure plays on (to max_s) to show what went wrong
            end = int(d["steps"][hero]) + round(HOLD / C.POLICY_DT) if d["outcome"][hero] == 0 else len(d["robot_pos"])
        end = min(end, len(d["robot_pos"]) - 1, round(s["max_s"] / C.POLICY_DT))
        stride = round(s.get("speed", 1.0) / (FPS * C.POLICY_DT))
        order = [hero] + [i for i in range(len(d["outcome"])) if i != hero]
        out.append({**s, "data": d, "hero": hero, "order": order, "frames": list(range(0, end + 1, stride))})
    return out


class Hud:
    """The text and progress bar drawn on each frame (Pillow), sized for the frame height."""

    def __init__(self, width: int, height: int, stage_frames: list[int]):
        from PIL import ImageFont

        self.w, self.h, k = width, height, height / 1080
        f = lambda name, size: ImageFont.truetype(str(FONT_DIR / f"Inter-{name}.otf"), round(size * k))  # noqa: E731
        self.title, self.bold, self.text, self.small = f("Bold", 54), f("Bold", 38), f("Regular", 38), f("Regular", 30)
        self.label, self.label_on = f("Regular", 30), f("SemiBold", 30)
        self.k = k
        total = sum(stage_frames)
        x0, x1 = 0.06 * width, 0.94 * width
        self.edges = x0 + (x1 - x0) * np.r_[0, np.cumsum(stage_frames)] / total  # stage borders on the bar [px]

    def draw(self, frame: np.ndarray, title: str, count: str, line: str, bullets: list[str], stage: int,
             progress: float, dark: bool = True, speed: float = 1.0) -> np.ndarray:
        from PIL import Image, ImageDraw, ImageFilter

        ink, glow = ((25, 25, 30), (255, 255, 255)) if dark else ((255, 255, 255), (0, 0, 0))
        layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        k, x, y = self.k, round(56 * self.k), round(40 * self.k)

        def text(xy, s, font, fill=ink):
            d.text(xy, s, font=font, fill=fill)
            return d.textlength(s, font=font)

        text((x, y), title, self.title)
        y += round(80 * k)
        if count or line:
            dx = text((x, y), count + " " if count else "", self.bold)
            text((x + dx, y), line, self.text)
            y += round(58 * k)
        for b in bullets:
            text((x, y), "• " + b, self.small)
            y += round(44 * k)
        if speed != 1.0:
            s = f"▶▶ {speed:g}×"
            text((self.w - x - d.textlength(s, font=self.small), round(48 * k)), s, self.small)
        # progress bar: stage labels above, the done part red with a dot at the current place
        yb = self.h - round(70 * k)
        e = self.edges
        d.line((e[0], yb, e[-1], yb), fill=(*ink[:3], 120), width=max(1, round(3 * k)))
        for i, (name, _, _) in enumerate(STAGES):
            d.line((e[i], yb - 8 * k, e[i], yb + 8 * k), fill=(*ink[:3], 120), width=max(1, round(2 * k)))
            font = self.label_on if i == stage else self.label
            w = d.textlength(name, font=font)
            text(((e[i] + e[i + 1] - w) / 2, yb - round(46 * k)), name, font, ink if i == stage else (*ink[:3], 150))
        xp = e[stage] + progress * (e[stage + 1] - e[stage])
        red = (210, 30, 30)
        d.line((e[0], yb, xp, yb), fill=red, width=round(5 * k))
        r = round(9 * k)
        d.ellipse((xp - r, yb - r, xp + r, yb + r), fill=red, outline=(255, 255, 255), width=max(1, round(2 * k)))
        # soft glow behind everything for contrast with the scene
        a = layer.split()[3].filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(4 * k))
        halo = Image.new("RGBA", layer.size, (*glow, 0))
        halo.putalpha(a.point(lambda v: min(255, int(v * 0.8))))
        img = Image.fromarray(frame[:, :, :3]).convert("RGBA")
        img = Image.alpha_composite(Image.alpha_composite(img, halo), layer)
        return np.asarray(img.convert("RGB"))


def render():
    import subprocess

    import carb
    import cv2
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene
    from pxr import Usd, UsdGeom, UsdShade

    from go2_box_climb.envs.scene import get_scene_cfg_class
    from go2_box_climb.utils.video import _kit_viewport_frame, set_frame_size

    segs = segments()
    k = len(segs[0]["order"])  # kept robots; env k is the plan robot
    n = k + 1
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=C.SIM_DT, device=args.device))
    scene_cfg = get_scene_cfg_class("basic")(num_envs=n, env_spacing=0.0)
    scene_cfg.terrain = scene_cfg.terrain.replace(visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=GROUND))
    scene = InteractiveScene(scene_cfg)
    carb.settings.get_settings().set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)  # partial opacity
    stage = sim_utils.get_current_stage()

    def look(name, color, opacity=1.0) -> str:
        path = f"/World/Looks/{name}"
        cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5, opacity=opacity)
        cfg.func(path, cfg)
        return path

    def own_meshes(path):  # the robot's meshes are instanced (shared, read-only): give this copy its own
        while inst := [p for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.IsInstanceable()]:
            for p in inst:
                p.SetInstanceable(False)

    body, legs = look("HeroBody", HERO_BODY), look("HeroLegs", HERO_LEGS)
    ghost, ghost_box, plan_look = look("Ghost", *GHOST_ROBOT), look("GhostBox", *GHOST_BOX), look("Plan", PLAN_COLOR, 0.5)
    own_meshes("/World/envs/env_0/Robot")
    for child in stage.GetPrimAtPath("/World/envs/env_0/Robot").GetChildren():
        leg = any(part in child.GetName() for part in ("hip", "thigh", "calf"))
        sim_utils.bind_visual_material(str(child.GetPath()), legs if leg else body)
    for i in range(1, n):
        own_meshes(f"/World/envs/env_{i}/Robot")
        sim_utils.bind_visual_material(f"/World/envs/env_{i}/Robot", plan_look if i == k else ghost)
        sim_utils.bind_visual_material(f"/World/envs/env_{i}/Box", ghost_box)
    plan_opacity = UsdShade.Shader(stage.GetPrimAtPath(f"{plan_look}/Shader")).GetInput("opacity")

    def visible(path, on: bool):
        img = UsdGeom.Imageable(stage.GetPrimAtPath(path))
        img.MakeVisible() if on else img.MakeInvisible()

    visible(f"/World/envs/env_{k}/Box", False)
    sim.reset()
    set_frame_size(*args.size)
    robot, box = scene["robot"], scene["box"]
    assert list(robot.joint_names) == list(C.JOINT_NAMES), f"Joint order mismatch: {robot.joint_names}"
    dev = sim.device
    tt = lambda a: torch.tensor(np.asarray(a), device=dev, dtype=torch.float32)  # noqa: E731
    zeros6 = torch.zeros(n, 6, device=dev)
    far_box = np.array([[-20.0, 20.0, C.BOX_SIZE[2] / 2, 0, 0, 0, 1]], dtype=np.float32)  # the plan robot's box, hidden

    w, h = args.size
    stage_frames = [sum(len(s["frames"]) for s in segs if (s["jump"], s["kind"]) == (j, kind)) for _, j, kind in STAGES[:-1]]
    stage_frames.append(round(ENDING_S * FPS))
    hud = Hud(w, h, stage_frames)
    out = REPO_ROOT / "videos" / "jump_from_tracking" / "jump_from_tracking.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)],
                          stdin=subprocess.PIPE)  # fmt: skip
    done = [0] * len(STAGES)

    def put(f, d, order, plan_only: bool):
        q = np.concatenate([d["joint_pos"][f][order], d["plan_joint"][f][order[:1]]])
        rp = np.concatenate([d["robot_pos"][f][order], d["plan_pos"][f][order[:1]]])
        rq = np.concatenate([d["robot_quat"][f][order], d["plan_quat"][f][order[:1]]])
        bp = np.concatenate([np.c_[d["box_pos"][f][order], d["box_quat"][f][order]], far_box])
        qt = tt(q)
        robot.write_root_pose_to_sim_index(root_pose=tt(np.c_[rp, rq]) + torch.cat((scene.env_origins, zeros6[:, :4]), 1))
        robot.write_root_velocity_to_sim_index(root_velocity=zeros6)
        robot.write_joint_state_to_sim_index(position=qt, velocity=torch.zeros_like(qt))
        robot.set_joint_position_target_index(target=qt)
        box.write_root_pose_to_sim_index(root_pose=tt(bp) + torch.cat((scene.env_origins, zeros6[:, :4]), 1))
        box.write_root_velocity_to_sim_index(root_velocity=zeros6)
        scene.write_data_to_sim()
        sim.step(render=True)  # one 5 ms physics step from rest: negligible drift before the frame is drawn
        scene.update(C.SIM_DT)

    for j, s in enumerate(segs):
        d, order, plan_only = s["data"], s["order"], s["kind"] == "plan"
        for i in range(k):
            visible(f"/World/envs/env_{i}/Robot", not plan_only)
            if i:  # the hero's box always shows
                visible(f"/World/envs/env_{i}/Box", not plan_only)
        plan_opacity.Set(PLAN_OPACITY[s["kind"]])
        eye, target = CAMERA[s["jump"]]
        sim.set_camera_view(eye=eye, target=target)
        st = next(i for i, (_, jj, kind) in enumerate(STAGES) if (jj, kind) == (s["jump"], s["kind"]))
        hero = order[0]
        if plan_only:
            title, count, line = "Trajectory optimization", "", f"plans the jump ({'ground → box' if s['jump'] == 'ground_to_box' else 'box → platform'})"
            bullets = ["Green: the planned motion, from physics and the robot's limits", "The policy is trained to follow it"]
        else:
            title = f"Iteration {s['iteration']:,}"
            count, line = f"{int(d['success'])} of {int(d['attempts'])}", DID[s["jump"]]
            bullets = [f"Box turned {abs(np.degrees(d['box_yaw'][hero])):.0f}°",
                       f"Box {100 * d['box_gap'][hero]:.0f} cm from the platform"]  # fmt: skip
            if s["jump"] == "ground_to_box":
                bullets.append(f"Starts {100 * d['start_distance'][hero]:.0f} cm away")
        if j == 0:  # the renderer gives black frames while it warms up
            for _ in range(30):
                put(0, d, order, plan_only)
        for f in s["frames"]:
            put(f, d, order, plan_only)
            frame = np.asarray(_kit_viewport_frame(), dtype=np.uint8)
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame[:, :, :3], (w, h), interpolation=cv2.INTER_CUBIC)
            done[st] += 1
            img = hud.draw(frame, title, count, line, bullets, st, done[st] / stage_frames[st], speed=s.get("speed", 1.0))
            ff.stdin.write(img.tobytes())
        print(f"[RENDER] {s['kind']} {s['jump']} {s.get('iteration', '')}: {len(s['frames'])} frames, hero {hero}")
    if args.ending:  # the warehouse clip (a full-task video at real speed), resized, with the same bar
        cap = cv2.VideoCapture(args.ending)
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * args.ending_start)
        st = len(STAGES) - 1
        for i in range(stage_frames[-1]):
            for _ in range(max(1, round(src_fps / FPS))):
                ok, bgr = cap.read()
            if not ok:
                break
            sh, sw = bgr.shape[:2]
            x0, y0, size = ENDING_CROP
            bgr = bgr[round(y0 * sh):round((y0 + size) * sh), round(x0 * sw):round((x0 + size) * sw)]
            frame = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_CUBIC)
            img = hud.draw(frame, "In the warehouse", "", "the released policies, jump 1 then jump 2", [], st,
                           (i + 1) / stage_frames[-1], dark=False)
            ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"[VIDEO] Saved: {out}")


if __name__ == "__main__":
    if args.step == "record":
        record()
    else:
        render()
    close_app(simulation_app)
