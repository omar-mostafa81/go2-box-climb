"""Stress test of a jump policy: conditions harder than the ones it was trained and judged on (Isaac-free).

The normal evaluation (eval.py) uses the shared start/box ranges, the training friction
and mass ranges, a robot standing still in the reference's first pose, centered on the
box, with perfect sensing and no disturbances. The stress test makes ONE of these harder
at a time, at growing levels, and measures the success rate at each level, so we see
which condition breaks the jump first and how much margin there is.

    factor             nominal  what the level means
    range_scale        1.0      start/box ranges x level around their nominal values (2 = twice as wide)
    robot_lateral      0.0      robot off the middle of the box face sideways, +-level [m] (jump 1 only)
    jump2_shift        0.01     jump 2's start moved along x off the plan's start (jump 1's planned
                                landing spot), +-level [m] (jump 2 only; normal: JUMP2_START_SHIFT)
    start_joint_noise  0.0      start joint angles off the reference's first pose, +-level [rad]
    start_speed        0.0      robot already moving at the start, +-level [m/s] in x and y
    push               0.0      ONE sudden kick of level [m/s], random horizontal direction, at a
                                random time between the start and the planned landing
    obs_noise          0.0      sensor noise: level x OBS_NOISE (uniform, on each step's observation)
    mass               1.1      base mass scaled by 1/level .. level (training: 1.1)
    friction_min       0.4      lowest friction of the robot's bodies (training: 0.4-1.25)
    box_friction       0.5      friction of the box material (shared BOX_FRICTION). The box combines
                                friction by multiplying, so feet on the box get robot friction x
                                level (normal: 0.2-0.63) and the box on the floor gets level x 1.0.
                                Not in the sweep: a check of more realistic, GRIPPIER feet on the
                                box, not a harder condition (``--stress box_friction=1.0``). A
                                sweep can run on top of it: every setting plus box_friction=1.0,
                                summarized with ``stress_report.py --base box_friction=1.0``.

The push hits only during the jump (crouch, take-off or flight): a kick during the 1 s of
standing still that success needs would only restart that second, which tests standing,
not jumping, and nobody pushes the robot in the task.

``eval.py --stress factor=level`` runs one setting (several ``--stress`` combine them);
``stress_report.py`` lists the sweep, turns its summaries into a table and a plot, and
breaks one run's trial log down by start condition (``breakdown``).
"""

import csv
import json
import math
from pathlib import Path

import torch

from go2_box_climb.common import constants as C
from go2_box_climb.skills.jump.jump_from_tracking.observation import OBS_SLICES

#: factor -> (nominal value = normal evaluation, levels tested by the sweep, unit, short description)
STRESS_FACTORS: dict[str, tuple[float, tuple[float, ...], str, str]] = {
    "range_scale": (1.0, (1.25, 1.5, 2.0), "x shared ranges", "start/box ranges widened"),
    "robot_lateral": (0.0, (0.05, 0.10, 0.15), "m", "robot off-center on the box face"),
    "jump2_shift": (C.JUMP2_START_SHIFT[1], (0.02, 0.04, 0.06), "m", "jump-2 start off the plan's start"),
    "start_joint_noise": (0.0, (0.05, 0.10, 0.20), "rad", "start joint angles off the reference"),
    "start_speed": (0.0, (0.1, 0.2, 0.4), "m/s", "robot moving at the start"),
    "push": (0.0, (0.25, 0.5, 1.0), "m/s", "one kick during the jump"),
    "obs_noise": (0.0, (0.5, 1.0, 2.0), "x OBS_NOISE", "sensor noise"),
    "mass": (1.1, (1.15, 1.25, 1.4), "max scale", "base mass range 1/level .. level"),
    "friction_min": (0.4, (0.3, 0.2), "", "lowest friction"),
    "box_friction": (C.BOX_FRICTION, (), "", "box friction"),  # no levels: not in the sweep (see above)
}

#: Factors that exist for one jump only (the other jump has no such start).
FACTOR_JUMP = {"robot_lateral": "ground_to_box", "jump2_shift": "box_to_platform"}

#: Uniform noise amplitude per observation part at obs_noise = 1: Isaac Lab's locomotion values
#: for the robot's own sensors, 2 cm for the box and platform positions (perception). The
#: reference, phase and previous action are computed, not measured: no noise.
OBS_NOISE = {
    "base_lin_vel": 0.1,  # [m/s]
    "base_ang_vel": 0.2,  # [rad/s]
    "gravity": 0.05,
    "joint_pos": 0.01,  # [rad]
    "joint_vel": 1.5,  # [rad/s]
    "box_pos": 0.02,  # [m]
    "platform_edge": 0.02,  # [m]
}

FRICTION_MAX = 1.25  # top of the friction range (as in training)


def parse_stress(items: list[str] | None) -> dict[str, float]:
    """``["push=0.5", "mass=1.25"]`` -> {"push": 0.5, "mass": 1.25}; unknown factors raise ValueError."""
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or name not in STRESS_FACTORS:
            raise ValueError(f"--stress {item!r}: use factor=level with a factor from {sorted(STRESS_FACTORS)}")
        out[name] = float(value)
    return out


def stress_tag(stress: dict[str, float]) -> str:
    """Short file-name tag, e.g. 'mass-1.25_push-0.5' (sorted, so the same setting gives the same tag)."""
    return "_".join(f"{k}-{v:g}" for k, v in sorted(stress.items()))


def is_nominal(stress: dict[str, float]) -> bool:
    """True when every factor is at its nominal value (= the normal evaluation)."""
    return all(abs(v - STRESS_FACTORS[k][0]) < 1e-9 for k, v in stress.items())


def sweep_plan(jump: str) -> list[str]:
    """The sweep of ``jump``: the baseline, then each of its factors alone at each level (``--stress`` arguments)."""
    plan = ["range_scale=1"]  # baseline: every factor nominal (the same as the normal evaluation)
    for name, (_, levels, _, _) in STRESS_FACTORS.items():
        if FACTOR_JUMP.get(name, jump) == jump:
            plan += [f"{name}={level:g}" for level in levels]
    return plan


def check_factors(jump: str, stress: dict[str, float]) -> None:
    """Raise ValueError for a factor that does not exist for ``jump`` (FACTOR_JUMP)."""
    for name in stress:
        if FACTOR_JUMP.get(name, jump) != jump:
            raise ValueError(f"--stress {name} is for {FACTOR_JUMP[name]} only")


def add_obs_noise(obs: torch.Tensor, noise: dict[str, float]) -> torch.Tensor:
    """``obs`` plus uniform noise of +-``noise[part]`` on each named part (OBS_SLICES); a new tensor."""
    out = obs.clone()
    for part, amplitude in noise.items():
        sl = OBS_SLICES[part]
        out[:, sl] += (2.0 * torch.rand_like(out[:, sl]) - 1.0) * amplitude
    return out


# =============================================================================
# Summary of a sweep (stress_report.py)
# =============================================================================


def _changed(stress: dict[str, float]) -> dict[str, float]:
    """The factors of a setting that are not at their nominal value."""
    return {k: v for k, v in stress.items() if abs(v - STRESS_FACTORS[k][0]) > 1e-9}


def collect(stress_dir, base: dict[str, float] | None = None) -> list[dict]:
    """One row per setting from the ``*_summary.json`` files of eval.py's stress runs (newest wins).

    ``base`` (e.g. {"box_friction": 1.0}): a sweep run on top of this setting; only runs with it
    count, and it is the baseline the one-factor rows are compared to.
    Row: factor ("baseline" for the run with every other factor nominal), level, success, fall,
    time_out, attempts.
    """
    base = base or {}
    latest: dict[str, dict] = {}
    # oldest first by the time stamp that ends every name (<prefix>_<YYYY-MM-DD_HH-MM-SS>_summary.json)
    paths = sorted(Path(stress_dir).glob("*_summary.json"), key=lambda p: p.name[: -len("_summary.json")][-19:])
    for path in paths:
        with open(path) as f:
            s = json.load(f)
        stress = s.get("stress") or {}
        if any(abs(stress.get(k, STRESS_FACTORS[k][0]) - v) > 1e-9 for k, v in base.items()):
            continue  # not run on top of the base setting
        latest[stress_tag(_changed(stress))] = s  # the same setting written differently counts once
    rows = []
    for s in latest.values():
        stress, out = s.get("stress") or {}, s["outcomes"]
        changed = {k: v for k, v in _changed(stress).items() if k not in base}
        if len(changed) > 1:
            continue  # combinations are not part of the one-factor table
        factor, level = next(iter(changed.items())) if changed else ("baseline", 0.0)
        rows.append(
            {
                "factor": factor,
                "level": level,
                "success": out.get("success", 0.0),
                "fall": out.get("fall_contact", 0.0) + out.get("fall_tilt", 0.0),
                "time_out": out.get("time_out", 0.0),
                "attempts": s["attempts"],
            }
        )
    order = ["baseline", *STRESS_FACTORS]
    return sorted(rows, key=lambda r: (order.index(r["factor"]), r["level"]))


def start_conditions(row: dict) -> dict[str, float]:
    """The start conditions of one trial-log row, in readable form (sizes, degrees; jump 1 adds the start distance)."""
    gap, offset, box_yaw = float(row["box_gap"]), float(row["box_offset_y"]), float(row["box_yaw"])
    robot_yaw = float(row["robot_yaw"])
    out = {
        "box gap to platform [m]": gap,
        "box sideways offset, abs [m]": abs(offset),
        "box rotation, abs [deg]": abs(math.degrees(box_yaw)),
        "robot heading, abs [deg]": abs(math.degrees(robot_yaw)),
        "robot heading vs box, abs [deg]": abs(math.degrees(robot_yaw - box_yaw)),
    }
    if row["skill"] == "jump_ground_box":  # base behind the middle of the box's front face (start.py)
        half = C.BOX_SIZE[0] / 2 * abs(math.cos(box_yaw)) + C.BOX_SIZE[1] / 2 * abs(math.sin(box_yaw))
        face_x = C.PLATFORM_FRONT_X - gap - half - C.BOX_SIZE[0] / 2 * math.cos(box_yaw)
        out["start distance to box face [m]"] = face_x - float(row["robot_x"])
    else:  # jump 2: base behind the platform face (the plan's start, moved by the start shift)
        out["start distance to platform face [m]"] = C.PLATFORM_FRONT_X - float(row["robot_x"])
    return out


def breakdown(trials_csv, bins: int = 4) -> dict[str, list[tuple[float, float, int, float]]]:
    """Success rate per start condition, in ``bins`` equal-width bins: {condition: [(lo, hi, attempts, success)]}.

    Shows which condition the failures come from (e.g. in the widest-range stress run).
    """
    with open(trials_csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    conds = [start_conditions(r) for r in rows]
    ok = [r["success"] == "1" for r in rows]
    out = {}
    for name in conds[0]:
        values = [c[name] for c in conds]
        lo, hi = min(values), max(values)
        width = (hi - lo) / bins if hi - lo > 1e-9 else 1.0  # one value only (up to rounding): all in the first bin
        n, wins = [0] * bins, [0] * bins
        for v, good in zip(values, ok):
            b = min(int((v - lo) / width), bins - 1)
            n[b] += 1
            wins[b] += good
        out[name] = [
            (lo + b * width, lo + (b + 1) * width, n[b], wins[b] / n[b] if n[b] else float("nan")) for b in range(bins)
        ]
    return out


def plot_stress(rows: list[dict], out_path, note: str = "") -> Path:
    """Success rate vs. level, one panel per factor (the baseline drawn at each factor's nominal value).

    ``note``: added to the title (e.g. the base setting the sweep ran on).
    """
    from matplotlib.figure import Figure

    base = next((r for r in rows if r["factor"] == "baseline"), None)
    # every condition that was run, also checks without sweep levels (a box_friction sweep run by hand)
    factors = [f for f in STRESS_FACTORS if any(r["factor"] == f for r in rows)]
    fig = Figure(figsize=(3.2 * max(len(factors), 2), 3.2))  # at least two panels wide, so the title fits
    fig.suptitle("Stress test: success rate when one condition gets harder" + (f" ({note})" if note else ""))
    for i, name in enumerate(factors):
        nominal, _, unit, what = STRESS_FACTORS[name]
        pts = [(r["level"], r["success"]) for r in rows if r["factor"] == name]
        if base is not None:
            pts.append((nominal, base["success"]))
        pts.sort()
        ax = fig.add_subplot(1, len(factors), i + 1)
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], "o-", lw=1.5)
        ax.set_title(what, fontsize=9)
        ax.set_xlabel(f"{name} [{unit}]" if unit else name, fontsize=8)
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("success [%]")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    return out
