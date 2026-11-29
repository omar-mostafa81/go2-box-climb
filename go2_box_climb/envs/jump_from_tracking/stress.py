"""Stress test of a jump policy: conditions harder than the ones it was trained and judged on (Isaac-free).

The normal evaluation (eval.py) uses the shared start/box ranges, the training friction
and mass ranges, a robot standing still in the reference's first pose, centered on the
box, with perfect sensing and no disturbances. The stress test makes ONE of these harder
at a time, at growing levels, and measures the success rate at each level, so we see
which condition breaks the jump first and how much margin there is.

    factor             nominal  what the level means
    range_scale        1.0      start/box ranges x level around their nominal values (2 = twice as wide)
    robot_lateral      0.0      robot off the middle of the box face sideways, +-level [m] (jump 1 only)
    start_joint_noise  0.0      start joint angles off the reference's first pose, +-level [rad]
    start_speed        0.0      robot already moving at the start, +-level [m/s] in x and y
    push               0.0      sudden velocity kicks of +-level [m/s] in x and y, every PUSH_INTERVAL_S
    obs_noise          0.0      sensor noise: level x OBS_NOISE (uniform, on each step's observation)
    mass               1.1      base mass scaled by 1/level .. level (training: 1.1)
    friction_min       0.4      lowest friction of the robot's bodies (training: 0.4-1.25)

``eval.py --stress factor=level`` runs one setting (several ``--stress`` combine them);
``stress_report.py`` lists the sweep and turns its summaries into a table and a plot.
"""

import json
from pathlib import Path

import torch

from go2_box_climb.skills.jump.jump_from_tracking.observation import OBS_SLICES

#: factor -> (nominal value = normal evaluation, levels tested by the sweep, unit, short description)
STRESS_FACTORS: dict[str, tuple[float, tuple[float, ...], str, str]] = {
    "range_scale": (1.0, (1.25, 1.5, 2.0), "x shared ranges", "start/box ranges widened"),
    "robot_lateral": (0.0, (0.05, 0.10, 0.15), "m", "robot off-center on the box face"),
    "start_joint_noise": (0.0, (0.05, 0.10, 0.20), "rad", "start joint angles off the reference"),
    "start_speed": (0.0, (0.1, 0.2, 0.4), "m/s", "robot moving at the start"),
    "push": (0.0, (0.25, 0.5, 1.0), "m/s", "velocity kicks during the attempt"),
    "obs_noise": (0.0, (0.5, 1.0, 2.0), "x OBS_NOISE", "sensor noise"),
    "mass": (1.1, (1.15, 1.25, 1.4), "max scale", "base mass range 1/level .. level"),
    "friction_min": (0.4, (0.3, 0.2), "", "lowest friction"),
}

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

PUSH_INTERVAL_S = (0.3, 2.0)  # time between two kicks (redrawn after each one and at every reset) [s]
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


def sweep_plan() -> list[str]:
    """The sweep: the baseline, then each factor alone at each of its levels (``--stress`` arguments)."""
    plan = ["range_scale=1"]  # baseline: every factor nominal (the same as the normal evaluation)
    for name, (_, levels, _, _) in STRESS_FACTORS.items():
        plan += [f"{name}={level:g}" for level in levels]
    return plan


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


def collect(stress_dir) -> list[dict]:
    """One row per setting from the ``*_summary.json`` files of eval.py's stress runs (newest wins).

    Row: factor ("baseline" for the all-nominal run), level, success, fall, time_out, attempts.
    """
    latest: dict[str, dict] = {}
    for path in sorted(Path(stress_dir).glob("*_summary.json")):  # names end with a time stamp: sorted = oldest first
        with open(path) as f:
            s = json.load(f)
        stress = s.get("stress") or {}
        latest[stress_tag(stress)] = s
    rows = []
    for s in latest.values():
        stress, out = s.get("stress") or {}, s["outcomes"]
        changed = {k: v for k, v in stress.items() if abs(v - STRESS_FACTORS[k][0]) > 1e-9}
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


def plot_stress(rows: list[dict], out_path) -> Path:
    """Success rate vs. level, one panel per factor (the baseline drawn at each factor's nominal value)."""
    from matplotlib.figure import Figure

    base = next((r for r in rows if r["factor"] == "baseline"), None)
    factors = [f for f in STRESS_FACTORS if any(r["factor"] == f for r in rows)]
    fig = Figure(figsize=(3.2 * max(len(factors), 1), 3.2))
    fig.suptitle("Stress test: success rate when one condition gets harder")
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
