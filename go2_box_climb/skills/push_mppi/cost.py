"""MPPI cost for the push: running cost (per step, with a per-term breakdown) and terminal cost.

All terms are in SI units (m, rad, m/s, rad/s) and are >= 0. Each weight lives in
``CostWeights`` so the cost can be tuned without touching code. Shapes: K rollouts.
The goal box pose (x, y, yaw) is ``PlanarParams.goal``. The goal terms (box_pos, aim, yaw,
line, the push direction and the terminal cost) are measured from the **target** pose:
``PlanarParams.target`` if set (path_mode="dubins": the carrot on the planned box path), else
the goal. Only box_speed ("arrive gently") always uses the final goal.
The box is square, so box yaw errors are taken mod 90 deg (wrap90).

Goal frame and blend (no on/off switches):
    e = R(-goal yaw) (box xy - goal xy) = (e1, e2)       box offset in the goal's own axes
    e_long = max(|e1|, |e2|), e_lat = min(|e1|, |e2|)
    s = exp(-e_long / blend_length)                       0 far from the goal, 1 at the goal
Far away (s ~ 0) the box should point along the push direction (aim); close (s ~ 1) it
should have the goal yaw (yaw) and sit on one of the goal's two axes (line, e_lat = 0),
so the last part of the push is a straight push along that axis (the "lane").
gap (platform on): the box's front-most x must stay gap_clearance off the platform (or at the
final goal box's front face if that is closer), so the box is squared up before it can touch
the platform (a push cannot pull it back).

Push direction d (never undefined):
    u = unit(goal - box)                    toward the goal (u = a when the box is at the goal)
    a = goal axis with the larger |e_k|, pointing toward the goal (the lane)
    d = normalize((1 - s) u + s a)
Push point ("shopping cart" rule): stand on the side of the box opposite to d and push
along d. It is where the line from the box center along -d leaves the box outline;
approach and heading pull the robot to it, always (also at the goal).

Box path (box_path_mode; default "direct" = everything above). "field" (EXPERIMENTAL): the box
distance and the far-from-goal push direction come from a distance field for the box center
(distance_field.build_box_field) to the pre-goal point p_pre = goal - pre_goal_dist * lane,
around the platform:
    D = field(box) + pre_goal_dist                (cost-to-go to the goal via p_pre)
    e_box = (1 - s) D + s |box - goal|            (box_pos = w e_box^2 + w_lin e_box, as before)
    d = normalize((1 - s) field_dir + s a)        (field_dir = the field's downhill direction at the box)

Approach: walking distance from the head to the push point around the box (and the platform),
read from the distance field (distance_field.py) that the planner builds each replan.
approach_mode "straight" (preset mppi_only): the approach distance is the straight line
|head - p*| everywhere, and the route direction r (heading_mode "route") is the unit vector from
the head to p_pre; nothing else changes. No field is built: PlanarParams.field then holds a
distance_field.StraightGuide (p_pre only). Default "field": the walking distance and the field's
route direction.
Heading: "always" (default) uses the full heading term everywhere; "near" (for experiments)
weights it by the closeness exp(-walk / heading_length), so the robot may turn freely while
walking and must face d only near the push point.

Route experiment (switches; the defaults keep the cost above unchanged):
    readiness   g = clip((gate_far - walk) / (gate_far - gate_near), 0, 1): 0 while walking
                to the push point, 1 once the head is within gate_near of it (ready to push).
    push_mode   "blended" (default): the goal terms as above. "gated": while not ready, a
                rollout gets no reward for moving the box closer than at the rollout start:
                running  += (1 - g_t) max(0, C_box(0) - C_box(t))      (term "gate")
                terminal += terminal_scale (1 - g_T) max(0, C_box(0) - C_box(T))
                with C_box = box_pos + aim + yaw + line + gap, and C_box(0) at the start state x0.
    heading_mode "route": the heading target is normalize((1 - g) r + g d), r = the walking
                direction of the field at the head (distance_field route()); full weight.
    walk_terminal_mult  terminal += mult x (approach term at the last state); 0 = off.
    walk_clearance  the body term uses the box grown by walk_clearance (1 - g_t); 0 = off.
    route_heading   heading weight in heading_mode "route" (None = heading).
    near_goal_relax n_t = clip((relax_far - e_box) / (relax_far - relax_near), 0, 1), e_box = box
                distance to the target: the gate terms are x (1 - n_t) and the route heading blend
                uses max(g_t, n_t). False = off.
    relax_weights   (with near_goal_relax) the route weights also fade back to the plain cost as
                n -> 1, with m = n: approach weight (1 - m) approach + m approach_base,
                walk_terminal_mult (1 - m) mult, route heading weight (1 - m) route_heading +
                m heading, walk clearance x (1 - m). At n = 1 the cost equals the plain
                cost (blended, heading always, default weights). False = off.
"""

from dataclasses import dataclass

import numpy as np

from .model import PlanarParams, body_at_wall, body_overlap, box_front_extent, face_gap, facing_wall, head_point, wrap_angle, wrap_yaw90


@dataclass
class CostWeights:
    box_pos: float = 50.0  # |box xy - goal xy|^2                         [1/m^2]
    box_lin: float = 20.0  # |box xy - goal xy|: stays strong when only a few cm off [1/m]
    yaw: float = 40.0  # s * wrap90(box yaw - goal yaw)^2                 [1/rad^2]
    aim: float = 20.0  # (1 - s) * wrap90(box yaw - angle(d))^2           [1/rad^2]
    line: float = 50.0  # s * e_lat^2: get onto one of the goal's axes before arriving [1/m^2]
    # Keep the gap: the box's front-most point (a corner when turned) must stay gap_clearance off the
    # platform (or at the goal's front face if the goal is closer). A push cannot pull the box back, and a
    # turned box reaches the platform with its corner first, then pivots flush against it. Platform on only.
    gap: float = 2000.0  # max(0, box front x - limit)^2 [1/m^2]
    gap_clearance: float = 0.02  # limit = max(goal front x, wall_x - this) [m]
    blend_length: float = 1.0  # L in s = exp(-e_long / L) [m]; 1.0 (was 0.5): the box is squared up and on the lane earlier, in open space
    approach: float = 5.0  # distance from the head to the push point    [1/m]
    heading: float = 5.0  # wrap(robot yaw - angle(d))^2                [1/rad^2]
    # heading_mode "always" (default): the full term everywhere; "near": heading term x
    # exp(-walk / heading_length), walk = the approach distance (head -> push point).
    # PushConfig.heading_mode / heading_length are copied here by the skill.
    heading_mode: str = "always"  # always | near | route
    heading_length: float = 0.5  # L_h [m]
    approach_mode: str = "field"  # field | straight (copied from PushConfig by the skill)
    # Route experiment (copied from PushConfig by the skill; see the module docstring)
    push_mode: str = "blended"  # blended | gated
    gate_near: float = 0.20  # readiness g = 1 with the head within this walk of the push point [m]
    gate_far: float = 0.40  # g = 0 beyond this walk [m]
    walk_terminal_mult: float = 0.0  # terminal += this x approach term at the last state (0 = off) [-]
    walk_clearance: float = 0.0  # body term: box grown by this x (1 - g) [m]
    route_heading: float | None = None  # heading weight in heading_mode "route" (None = heading) [1/rad^2]
    near_goal_relax: bool = False
    relax_near: float = 0.15  # n = 1 with the box within this of the target [m]
    relax_far: float = 0.40  # n = 0 beyond this [m]
    relax_weights: bool = False  # with near_goal_relax: fade the route weights back to the plain cost
    approach_base: float = approach  # the plain-cost approach weight they fade to (the default above) [1/m]
    box_speed: float = 5.0  # box speed^2, only near the goal           [s^2/m^2]
    box_speed_near: float = 0.03  # "near the goal": box center within this of the goal [m]
    # Slow approach (0 = off): box_slow x box speed^2 x ramp, ramp = 1 - dist / slow_zone (0 beyond
    # slow_zone, 1 at the goal), so the box creeps into place instead of being shoved past it.
    box_slow: float = 0.0  # [s^2/m^2]
    slow_zone: float = 0.3  # [m]
    # Steady push (0 = off): while the head touches the box (gap < steady_contact) and the box is within
    # steady_zone of the goal: push_steady x (vy^2 + wz^2), so the robot pushes straight and the box keeps
    # to the lane instead of drifting sideways.
    push_steady: float = 0.0  # [s^2/m^2, s^2/rad^2]
    steady_zone: float = 0.5  # [m]
    steady_contact: float = 0.03  # [m]
    effort_vx: float = 0.5  # vx^2 (same price as sideways)                [s^2/m^2]
    effort_vy: float = 0.5  # vy^2                                       [s^2/m^2]
    effort_wz: float = 0.3  # wz^2                                       [s^2/rad^2]
    smooth: float = 2.0  # ||u_t - u_{t-1}||^2                           [mixed]
    platform: float = 1000.0  # head or body rectangle at or past the platform face (indicator) [-]
    body: float = 1000.0  # (overlap depth of the robot body rectangle with the box)^2 [1/m^2]
    terminal_scale: float = 50.0  # terminal cost = this x (box_pos + aim + yaw + line + gap) at the last state
    box_path_mode: str = "direct"  # direct | field (copied from PushConfig by the skill)


def target_pose(p: PlanarParams) -> tuple[float, float, float]:
    """Pose the goal terms aim at: the target if set, else the goal."""
    return p.goal if p.target is None else p.target


def goal_dist(x: np.ndarray, p: PlanarParams, pose=None) -> np.ndarray:
    """Distance from the box center to pose (default: the goal) (K,) [m]."""
    pose = p.goal if pose is None else pose
    return np.linalg.norm(x[:, 3:5] - np.asarray(pose[:2]), axis=1)


def box_field_mode(w: CostWeights) -> bool:
    """True for box_path_mode="field", False for "direct"."""
    if w.box_path_mode not in ("direct", "field"):
        raise ValueError(f"unknown box_path_mode {w.box_path_mode!r} (direct | field)")
    return w.box_path_mode == "field"


def box_distance(x: np.ndarray, p: PlanarParams, w: CostWeights, gf: dict | None = None) -> np.ndarray:
    """e_box (K,) [m]: |box - target| ("direct"), or (1 - s) D + s |box - target| ("field")."""
    dist = goal_dist(x, p, target_pose(p))
    if not box_field_mode(w):
        return dist
    if p.box_field is None:
        raise ValueError('box_path_mode="field" needs PlanarParams.box_field (mppi.with_box_field)')
    s = (gf or goal_frame(x, p, w))["s"]
    D = p.box_field.lookup(x[:, 3:5]) + p.box_field.standoff
    return (1 - s) * D + s * dist


def box_pos_cost(x: np.ndarray, p: PlanarParams, w: CostWeights, gf: dict | None = None) -> np.ndarray:
    """Box position cost (K,): w e^2 + w_lin e, e = box_distance (Euclidean in "direct" mode)."""
    dist = box_distance(x, p, w, gf)
    return w.box_pos * dist**2 + w.box_lin * dist


def goal_frame(x: np.ndarray, p: PlanarParams, w: CostWeights) -> dict[str, np.ndarray]:
    """Box offset in the goal frame and the blend, for K states (K, 6).

    e (K, 2): R(-goal yaw) (box xy - goal xy); e_long, e_lat (K,) [m]; s (K,) in (0, 1];
    lane (K, 2): world unit vector along the goal axis with the larger |e_k|, pointing toward
    the goal (ties -> goal x axis; box exactly on the goal -> +goal x axis).
    """
    gx, gy, gyaw = target_pose(p)
    c, sn = np.cos(gyaw), np.sin(gyaw)
    dx, dy = x[:, 3] - gx, x[:, 4] - gy
    e = np.stack([c * dx + sn * dy, -sn * dx + c * dy], axis=1)
    ae = np.abs(e)
    e_long, e_lat = ae.max(axis=1), ae.min(axis=1)
    k = (ae[:, 1] > ae[:, 0]).astype(int)  # axis with the larger |e_k| (ties -> 0)
    sign = -np.sign(e[np.arange(len(e)), k])  # toward the goal
    sign = np.where(sign == 0, 1.0, sign)
    axes = np.array([[c, sn], [-sn, c]])  # goal x and y axes in the world
    lane = sign[:, None] * axes[k]
    return {"e": e, "e_long": e_long, "e_lat": e_lat, "s": np.exp(-e_long / w.blend_length), "lane": lane}


def push_direction(x: np.ndarray, p: PlanarParams, w: CostWeights, gf: dict | None = None) -> np.ndarray:
    """d (K, 2) = normalize((1 - s) u + s a): u toward the goal, a the lane (see the module docstring)."""
    gf = gf or goal_frame(x, p, w)
    err = np.asarray(target_pose(p)[:2]) - x[:, 3:5]
    dist = np.linalg.norm(err, axis=1)
    u = np.where((dist < 1e-3)[:, None], gf["lane"], err / np.maximum(dist, 1e-9)[:, None])
    if box_field_mode(w):  # far from the goal: follow the box field (around the platform)
        u = p.box_field.route(x[:, 3:5])
    s = gf["s"][:, None]
    d = (1 - s) * u + s * gf["lane"]
    n = np.linalg.norm(d, axis=1)
    return np.where((n < 1e-9)[:, None], gf["lane"], d / np.maximum(n, 1e-9)[:, None])


def push_point(x: np.ndarray, p: PlanarParams, w: CostWeights, d: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(push point (K, 2), d (K, 2)) for K states (K, 6).

    push point = box center - r d, with r the center-to-outline distance along d
    (0.30 m through a side center, up to 0.42 m through a corner of the 0.6 m box).
    """
    d = push_direction(x, p, w) if d is None else d
    c, s = np.cos(x[:, 5]), np.sin(x[:, 5])
    dbx, dby = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]  # d in the box frame
    r = (p.box_length / 2) / np.maximum(np.abs(dbx), np.abs(dby))  # square box
    return x[:, 3:5] - r[:, None] * d, d


def approach_distance(head: np.ndarray, pp: np.ndarray, field, mode: str = "field") -> np.ndarray:
    """Distance from the head to the push point (K,) [m], used by the approach term.

    mode "field": field(head) + s (the field measures the walk to p_pre = p* - s d), except when
    the head is within field.switch of the push point (pushing): then the straight line |head - p*|.
    mode "straight": the straight line |head - p*| everywhere.
    """
    straight = np.linalg.norm(head - pp, axis=1)
    if mode == "straight":
        return straight
    if mode != "field":
        raise ValueError(f"unknown approach_mode {mode!r} (field | straight)")
    return np.where(straight <= field.switch, straight, field.lookup(head) + field.standoff)


def route_direction(head: np.ndarray, field, w: CostWeights) -> np.ndarray:
    """r (K, 2): field.route(head) (approach_mode "field"), or the unit vector head -> field.p_pre
    ("straight"; 0 at p_pre, where heading_direction falls back to d)."""
    if w.approach_mode != "straight":
        return field.route(head)
    v = field.p_pre - head
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(n < 1e-9, 0.0, v / np.maximum(n, 1e-12))


def heading_closeness(walk_dist: np.ndarray, w: CostWeights) -> np.ndarray:
    """Weight of the heading term (K,): exp(-walk_dist / L_h) for heading_mode="near", else 1."""
    if w.heading_mode in ("always", "route"):
        return np.ones_like(walk_dist)
    if w.heading_mode != "near":
        raise ValueError(f"unknown heading_mode {w.heading_mode!r} (always | near | route)")
    return np.exp(-walk_dist / w.heading_length)


def readiness(walk_dist: np.ndarray, w: CostWeights) -> np.ndarray:
    """g (K,) = clip((gate_far - walk) / (gate_far - gate_near), 0, 1): 1 = ready to push."""
    return np.clip((w.gate_far - walk_dist) / (w.gate_far - w.gate_near), 0.0, 1.0)


def goal_relax(x: np.ndarray, p: PlanarParams, w: CostWeights) -> np.ndarray:
    """n (K,) = clip((relax_far - e_box) / (relax_far - relax_near), 0, 1) with near_goal_relax, else 0."""
    if not w.near_goal_relax:
        return np.zeros(len(x))
    e_box = goal_dist(x, p, target_pose(p))
    return np.clip((w.relax_far - e_box) / (w.relax_far - w.relax_near), 0.0, 1.0)


def weight_relax(n: np.ndarray, w: CostWeights) -> np.ndarray:
    """m (K,): how far the route weights are faded back to the plain cost (n with relax_weights, else 0)."""
    return n if w.relax_weights else np.zeros_like(n)


def approach_weight(m: np.ndarray, w: CostWeights) -> np.ndarray:
    """Approach weight (K,) = (1 - m) approach + m approach_base."""
    return (1 - m) * w.approach + m * w.approach_base


def heading_direction(head: np.ndarray, d: np.ndarray, walk_dist: np.ndarray, field, w: CostWeights,
                      n: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Unit vector (K, 2) the robot should face: d, or for heading_mode="route"
    normalize((1 - b) r + b d), b = max(g, n), r = route_direction(head) (d where the two cancel)."""
    if w.heading_mode != "route":
        return d
    g = readiness(walk_dist, w) if n is None else np.maximum(readiness(walk_dist, w), n)
    g = g[:, None]
    v = (1 - g) * route_direction(head, field, w) + g * d
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(n < 1e-9, d, v / np.maximum(n, 1e-12))


def box_cost(x: np.ndarray, p: PlanarParams, w: CostWeights) -> np.ndarray:
    """C_box (K,) = box_pos + aim + yaw + line + gap (unscaled), as in the running cost."""
    return sum(goal_costs(x, p, w).values())


def walk_distance(x: np.ndarray, p: PlanarParams, w: CostWeights) -> np.ndarray:
    """The approach term's head -> push point walking distance (K,) [m] for states x (K, 6)."""
    pp, _ = push_point(x, p, w)
    return approach_distance(head_point(x, p.head_x), pp, p.field, w.approach_mode)


def goal_costs(x: np.ndarray, p: PlanarParams, w: CostWeights, gf: dict | None = None,
               d: np.ndarray | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """The goal terms (K,) each: box_pos, aim, yaw, line, gap."""
    gf = gf or goal_frame(x, p, w)
    d = push_direction(x, p, w, gf) if d is None else d
    s = gf["s"]
    limit = max(p.goal[0] + box_front_extent(p.goal[2], p), p.wall_x - w.gap_clearance)  # final goal, not the carrot
    return {
        "box_pos": box_pos_cost(x, p, w, gf),
        "aim": w.aim * (1 - s) * wrap_yaw90(x[:, 5] - np.arctan2(d[:, 1], d[:, 0])) ** 2,
        "yaw": w.yaw * s * wrap_yaw90(x[:, 5] - target_pose(p)[2]) ** 2,
        "line": w.line * s * gf["e_lat"] ** 2,
        "gap": w.gap * np.maximum(0.0, x[:, 3] + box_front_extent(x[:, 5], p) - limit) ** 2 * p.platform,
    }


def running_cost(
    x: np.ndarray, x_prev: np.ndarray, u: np.ndarray, u_prev: np.ndarray, p: PlanarParams, w: CostWeights,
    c0: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Cost of one step for K rollouts. Needs the distance field in p.field (built by the planner).
    c0: C_box at the rollout start state (needed with push_mode="gated")."""
    if p.field is None:
        raise ValueError("PlanarParams.field is None: build the distance field first (mppi.with_field)")
    gf = goal_frame(x, p, w)
    d = push_direction(x, p, w, gf)
    pp, _ = push_point(x, p, w, d)
    box_speed = np.linalg.norm(x[:, 3:5] - x_prev[:, 3:5], axis=1) / p.dt
    dist = goal_dist(x, p)  # full xy distance to the final goal
    near_goal = dist < w.box_speed_near

    head = head_point(x, p.head_x)
    walk = approach_distance(head, pp, p.field, w.approach_mode)  # head -> push point [m]
    g = readiness(walk, w)
    n = goal_relax(x, p, w)
    m = weight_relax(n, w)
    h = heading_direction(head, d, walk, p.field, w, n)
    w_head = w.route_heading if (w.heading_mode == "route" and w.route_heading is not None) else w.heading
    w_head = (1 - m) * w_head + m * w.heading
    heading = w_head * wrap_angle(x[:, 2] - np.arctan2(h[:, 1], h[:, 0])) ** 2 * heading_closeness(walk, w)

    goal = goal_costs(x, p, w, gf, d)
    terms = {
        **goal,
        "approach": approach_weight(m, w) * walk,
        "heading": heading,
        "box_speed": w.box_speed * box_speed**2 * near_goal,
        "box_slow": w.box_slow * box_speed**2 * np.clip(1.0 - dist / w.slow_zone, 0.0, 1.0) if w.box_slow else 0.0 * dist,
        "push_steady": (w.push_steady * (u[:, 1] ** 2 + u[:, 2] ** 2) * (face_gap(x, p)[0] < w.steady_contact)
                        * (dist < w.steady_zone)) if w.push_steady else 0.0 * dist,
        "effort": w.effort_vx * u[:, 0] ** 2 + w.effort_vy * u[:, 1] ** 2 + w.effort_wz * u[:, 2] ** 2,
        "smooth": w.smooth * np.sum((u - u_prev) ** 2, axis=1),
        # head or body at the platform face (the body too: else rollouts swing the robot through the platform)
        "platform": w.platform * (((head_point(x, p.head_x)[:, 0] >= p.wall_x) & facing_wall(head_point(x, p.head_x)[:, 1], p))
                                  | body_at_wall(x, p)) * p.platform,  # 0 with platform off
        # robot body (not the head) inside the box (grown by walk_clearance while not ready)
        "body": w.body * body_overlap(x, p, w.walk_clearance * (1 - g) * (1 - m) if w.walk_clearance else 0.0) ** 2,
    }
    if _gated(w, c0):  # no reward for moving the box closer while not ready
        terms["gate"] = (1 - g) * (1 - n) * np.maximum(0.0, c0 - sum(goal.values()))
    return sum(terms.values()), terms


def _gated(w: CostWeights, c0) -> bool:
    if w.push_mode == "blended":
        return False
    if w.push_mode != "gated":
        raise ValueError(f"unknown push_mode {w.push_mode!r} (blended | gated)")
    if c0 is None:
        raise ValueError('push_mode="gated" needs c0 = C_box at the rollout start state')
    return True


def terminal_cost(x: np.ndarray, p: PlanarParams, w: CostWeights, c0: float | None = None) -> np.ndarray:
    """Cost of the final state (K,): terminal_scale x (box_pos + aim + yaw + line + gap), plus
    (push_mode="gated") terminal_scale (1 - g_T) max(0, c0 - C_box(T)) and
    walk_terminal_mult x the approach term at the last state."""
    c_box = box_cost(x, p, w)
    total = w.terminal_scale * c_box
    gated = _gated(w, c0)
    if gated or w.walk_terminal_mult:
        walk = walk_distance(x, p, w)
        n = goal_relax(x, p, w)
        m = weight_relax(n, w)
        if gated:
            total = total + w.terminal_scale * (1 - readiness(walk, w)) * (1 - n) * np.maximum(0.0, c0 - c_box)
        if w.walk_terminal_mult:
            total = total + (1 - m) * w.walk_terminal_mult * approach_weight(m, w) * walk
    return total
