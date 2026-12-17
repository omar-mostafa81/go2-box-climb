"""One jump, step by step: Isaac Lab vs MuJoCo with the same start state and the same motor commands.

Reads a recording of record_isaac_jump.py. MuJoCo starts from Isaac's exact state at the moment the jump begins
(joint angles and speeds, base pose and velocity, box pose) and receives the joint targets Isaac's policy sent, in
the same order (open loop: the policy does not react). Any difference therefore comes from the physics. MuJoCo
runs twice: with its default (soft) contacts and with rigid_contact (like PhysX).

The main measure is the whole-body momentum (forward, upward, and the pitching angular momentum about the centre
of mass). Only contact forces and gravity change it, so a gap that opens during a stance phase shows that the
ground pushed differently. Isaac's momentum is computed from its recorded state with the same MuJoCo robot model.
It prints the momentum at each Isaac take-off (all four feet leave the ground after >= 20 ms of contact) and saves
outputs/sim2sim/jump_compare/<skill>_<attempt>.json and docs/figures/sim2sim_jump_<skill>.png.

    python scripts/sim2sim/compare_jump.py outputs/sim2sim/jump_compare/isaac_double_0.npz
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from go2_box_climb.common import constants as C  # noqa: E402
from go2_box_climb.sim2sim.mujoco_env import MujocoTaskEnv, _rotmat  # noqa: E402
from go2_box_climb.utils.runs import REPO_ROOT  # noqa: E402

RUNS = {"isaac": ("Isaac Lab (PhysX)", "#1f5fa8"), "soft": ("MuJoCo, default contacts", "#b8322a"),
        "rigid": ("MuJoCo, rigid contacts", "#e8a33d")}


def wxyz(q_xyzw):
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])


def pitch_deg(q_xyzw) -> float:
    """Nose-down positive [deg]."""
    R = _rotmat(wxyz(q_xyzw))
    return float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))


def set_state(env, s: dict) -> None:
    """Put a recorded Isaac state (world-frame velocities, xyzw quaternions) into a MujocoTaskEnv."""
    m, d = env.model, env.data
    mujoco.mj_resetData(m, d)
    d.qpos[env.rq:env.rq + 3] = s["base_pos"]
    d.qpos[env.rq + 3:env.rq + 7] = wxyz(s["base_quat"])
    d.qvel[env.rv:env.rv + 3] = s["base_lin_vel"]
    d.qvel[env.rv + 3:env.rv + 6] = _rotmat(wxyz(s["base_quat"])).T @ s["base_ang_vel"]  # MuJoCo: spin in the body frame
    d.qpos[env.qadr], d.qvel[env.vadr] = s["q"], s["qd"]
    d.qpos[env.bq:env.bq + 3] = s["box_pos"]
    d.qpos[env.bq + 3:env.bq + 7] = wxyz(s["box_quat"])
    mujoco.mj_forward(m, d)


def measure(env) -> dict:
    """Whole-body momentum [N s], pitching angular momentum about the COM [N m s], pitch, rear-foot depth in any
    surface [mm]."""
    m, d = env.model, env.data
    mujoco.mj_subtreeVel(m, d)
    root = m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")]  # the robot (joint 0 is the box)
    q = d.qpos[env.rq + 3:env.rq + 7]
    rear = {g for g in range(m.ngeom) if m.geom_bodyid[g] in env.foot_body[2:]}
    sink = [-c.dist for c in d.contact[:d.ncon] if c.geom1 in rear or c.geom2 in rear]  # penetration of the rear feet
    return {"p": m.body_subtreemass[root] * d.subtree_linvel[root].copy(), "L_pitch": float(d.subtree_angmom[root][1]),
            "pitch": pitch_deg([q[1], q[2], q[3], q[0]]), "fz": env.foot_force_vectors()[:, 2],
            "sink_rear": 1000 * max([0.0, *sink])}


def run(rec, mode: str, self_collision: bool) -> list[dict]:
    env = MujocoTaskEnv(self_collision=self_collision, rigid_contact=mode == "rigid")
    jump = np.where(rec["phase"] >= 1)[0]
    rows = []
    if mode == "isaac":
        for k in jump:
            set_state(env, {n: rec[n][k] for n in ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "q", "qd",
                                                   "box_pos", "box_quat")})
            r = measure(env)
            r["fz"] = rec["foot_force"][k][:, 2]  # Isaac's own contact sensor
            r["sink_rear"] = 0.0  # PhysX keeps the feet on the surface
            rows.append(r)
        return rows
    set_state(env, {"q": rec["start_joint_pos"], "qd": rec["start_joint_vel"],
                    **{n: rec["start_" + n] for n in ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "box_pos", "box_quat")}})
    for k in jump:
        env.physics_step(rec["target"][k])
        rows.append(measure(env))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    a = ap.parse_args()
    path = Path(a.recording)
    rec = dict(np.load(path, allow_pickle=True))
    skill = path.stem.split("_", 1)[1].rsplit("_", 1)[0]
    sc = skill != "ground_to_box"  # the from-scratch jumps run with the legs colliding (run_task.py)
    res = {mode: run(rec, mode, sc) for mode in RUNS}
    t = (np.arange(len(res["isaac"])) + 1) * C.SIM_DT
    get = lambda mode, key: np.array([r[key] for r in res[mode]])  # noqa: E731

    # Isaac take-offs: all four feet off (< 1 N) after at least 20 ms with some foot on the ground
    on = (get("isaac", "fz") > 1.0).any(axis=1)
    takeoffs, run_len = [], 0
    for k in range(len(on)):
        if on[k]:
            run_len += 1
        else:
            if run_len >= 4:
                takeoffs.append(k)
            run_len = 0
    out = {"skill": skill, "isaac_status": str(rec["status"]), "takeoffs": []}
    for k in takeoffs:
        row = {"t_s": round(float(t[k]), 3)}
        for mode in RUNS:
            p, L = get(mode, "p")[k], get(mode, "L_pitch")[k]
            row[mode] = {"forward_Ns": round(float(p[0]), 2), "upward_Ns": round(float(p[2]), 2),
                         "pitch_Nms": round(float(L), 2), "pitch_deg": round(float(get(mode, "pitch")[k]), 1)}
        out["takeoffs"].append(row)
    out["max_rear_foot_sink_mm"] = {m: round(float(get(m, "sink_rear").max()), 1) for m in ("soft", "rigid")}
    (path.parent / f"{path.stem.replace('isaac_', '')}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    end = min(len(t), int(round((takeoffs[min(1, len(takeoffs) - 1)] * C.SIM_DT + 0.25) / C.SIM_DT)) if takeoffs else len(t))
    panels = [("forward momentum [N s]", lambda m: get(m, "p")[:, 0]),
              ("upward momentum [N s]", lambda m: get(m, "p")[:, 2]),
              ("pitching angular momentum, nose down + [N m s]", lambda m: get(m, "L_pitch")),
              ("pitch, nose down + [deg]", lambda m: get(m, "pitch")),
              ("rear feet vertical force [N]", lambda m: get(m, "fz")[:, 2:].sum(axis=1)),
              ("rear foot depth in the floor [mm]", lambda m: get(m, "sink_rear"))]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for axis, (title, f) in zip(ax.ravel(), panels):
        for mode, (label, color) in RUNS.items():
            axis.plot(t[:end], f(mode)[:end], color=color, label=label, lw=1.4)
        for k in takeoffs:
            if k < end:
                axis.axvline(t[k], color="0.6", ls="--", lw=0.8)
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.3)
    for axis in ax[1]:
        axis.set_xlabel("time since the jump started [s]")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"{skill}: same start state and motor commands in both simulators (dashed: Isaac take-offs)")
    fig.tight_layout()
    fig_path = REPO_ROOT / "docs" / "figures" / f"sim2sim_jump_{skill}.png"
    fig.savefig(fig_path, dpi=120)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
