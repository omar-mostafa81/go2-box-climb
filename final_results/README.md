# Final results

The team's final deliverables: result summaries, one section per part. Run output (logs,
checkpoints, drafts) goes to ignored folders (`logs/`, `outputs/`, `videos/`).

Videos are not stored in git (`*.mp4` is ignored). The final videos named below are kept in this
folder locally and shared separately; each section says how to record them again.

## Jump planning (ground → box → platform)

Full details: `docs/PROJECT_REPORT.md`, section 4.3.

### Videos

Both videos show the same single MuJoCo run. The robot jumps from the ground onto the box, stands for 0.2 s, then jumps onto the platform. The box stands 6 cm in front of the platform.

- `jumps_ground_to_platform_normal_speed.mp4`: normal speed, 3.5 s.
- `jumps_ground_to_platform_6x_slower_measured.mp4`: 6x slower, 17.6 s. It shows:
  - each foot's state (in the air, planted or slipping), the friction it uses and how far it has slipped;
  - any touch other than a foot standing on a top;
  - the closest distance to the box edge (jump 1) or the platform edge (jump 2).
- Result of this run: both jumps land, nothing but the feet touches, and there is no bounce on the platform.

### Task

- A Unitree Go2 climbs a 0.5 m platform using a 0.25 m box.
- Jump 1: ground → box. Jump 2: box → platform.
- My part: plan both jumps with trajectory optimization, and test the plans in MuJoCo physics.

### Planner

- The robot's numbers (masses, link lengths, collision shapes, joint limits) come from the Go2 file Isaac Sim uses.
- Side-view model: the trunk is one rigid body, and the front legs and rear legs each move as a pair.
- Phases: push → rear push → flight → landing. The optimizer chooses how long each lasts.
- Limits:
  - Newton's laws for the trunk;
  - feet in contact don't slide (friction cone);
  - motor torque stays under Isaac Lab's motor torque–speed curve;
  - joint limits;
  - no part of the robot hits the ground, box or platform;
  - extra clearance at the edges.
- Cost: low forces, smooth motion, a natural final stance.
- Solver: CasADi + IPOPT, about 30 s on a laptop.

### Testing

- An independent physics check of the plan.
- MuJoCo, with the same robot, motors (Kp 25, Kd 0.5), friction rules and success rules as Isaac Lab.
- A controller follows the plan: planned forces plus feedback on the trunk.
- Disturbances: trunk mass ±3% and ±5%, foot friction 0.8 and 1.2, start position ±2 cm, box position ±1.25 cm.
- What I measure: does it land, does it bounce, and does anything other than a foot touch.

### Jump 1 results

- Take-off 1.40 m/s forward and 1.87 m/s up; the whole jump takes 1.11 s.
- Rear calves stay at least 5 cm from the box edge in the plan.
- In MuJoCo it lands on the box in every case, with no bounce. In the normal case nothing but the feet touches.

![Jump 1: planned foot paths](../docs/figures/jump_ground_to_box_edge_clearance_foot_paths.png)

MuJoCo, box 6 cm in front of the platform. The plan has the feet touch down at 0.81 s.

| Case | Lands on the box | Front feet touch down | Bounce | Touches (anything but a foot on a top) |
| --- | --- | --- | --- | --- |
| nominal | yes | 0.74 s | no | none |
| trunk mass −3% | yes | 0.75 s | no | front calves on the box top, 20 ms |
| trunk mass +3% | yes | 0.76 s | no | none |
| trunk mass −5% | yes | 0.75 s | no | rear calves on the box top 60 ms, front calves 15 ms |
| trunk mass +5% | yes | 0.77 s | no | none |
| foot friction 0.8 | yes | 0.77 s | no | front calves 20 ms, then rear calves 25 ms, on the box top |
| foot friction 1.2 | yes | 0.74 s | no | none |
| start 2 cm closer | yes | 0.76 s | no | front calves on the box top, 25 ms |
| start 2 cm farther | yes | 0.75 s | no | front calves on the box top, 15 ms |

- The touches are short brushes of a calf on the box top just after landing, as the legs fold to absorb the landing. None of them is on the box edge.
- The simulated robot lands 0.04–0.07 s earlier than planned: the soft motors let it fly a little lower.

### Jump 2: where the box should stand

- The gap between the box and the platform decides how hard the robot must push.
- I tested gaps from 0 to 15 cm, re-planning the jump and running MuJoCo for each.
- A far box (7 cm or more): the rear motors can't spin fast enough. The robot lands early and short, then bounces.
- A close box (under about 4 cm): the head has no room beside the platform.
- 6 cm is the only gap where every case lands without a bounce.

### Jump 2 results (6 cm)

- Take-off 1.58 m/s forward and 1.92 m/s up; the whole jump takes 1.45 s.
- In MuJoCo all 11 cases land on time, with no bounce.
- In the normal case nothing but the feet touches. The rear calves pass 7.9 cm from the edge.
- With a lighter trunk or low friction, the rear calves graze the platform. The robot leaves the box tilted too far nose-up, so its knees cross the edge too low.

![Jump 2: planned foot paths](../docs/figures/jump_box_to_platform_foot_paths.png)

MuJoCo, box 6 cm in front of the platform. The plan has the feet touch down at 0.85 s.

| Case | Lands on the platform | Front feet touch down | Bounce | Touches (anything but a foot on a top) |
| --- | --- | --- | --- | --- |
| nominal | yes | 0.84 s | no | none |
| trunk mass −3% | yes | 0.86 s | no | rear calves on the platform top, 90 ms |
| trunk mass +3% | yes | 0.86 s | no | none |
| trunk mass −5% | yes | 0.84 s | no | rear calves on the platform edge 25 ms, then on its top 90 ms |
| trunk mass +5% | yes | 0.85 s | no | rear calves on the box top while crouching, 110 ms |
| foot friction 0.8 | yes | 0.84 s | no | rear calves on the platform top, about 140 ms |
| foot friction 1.2 | yes | 0.85 s | no | none |
| start 2 cm closer | yes | 0.85 s | no | none |
| start 2 cm farther | yes | 0.84 s | no | none |
| box 1.25 cm closer | yes | 0.85 s | no | none |
| box 1.25 cm farther | yes | 0.84 s | no | none |

### Tests

- 36 automated tests pass.

### Limits

- These results are from MuJoCo, not Isaac Sim, and a simple controller stands in for the RL policy.
- The second jump and the 6 cm box position still need Omar's approval.

## Jump from scratch

- `jump_from_scratch.mp4`: training from iteration 0, then
  `double.pt` (ground → box → platform) and `downbox.pt` (back down) in the warehouse.
  Details: `docs/PROJECT_REPORT.md`, section 4.4.

## Sim-to-sim transfer (Isaac Lab → MuJoCo)

The unchanged system (same skills, policies, push controller and sequencer) run in MuJoCo. Details:
`docs/PROJECT_REPORT.md`, section 4.9.

- `sim2sim/mujoco_full_task_to_jumps.mp4`: episode 0 with the TO-tracking
  jumps, real speed, side view (46.8 s). Push, walk, jump onto the box and onto the platform all succeed;
  the from-scratch way-down jump tips over.
- `sim2sim/mujoco_full_task_rl_jumps.mp4`: the same episode with the
  from-scratch climb (35.4 s): push and walk succeed, the climb tips over at the first take-off.
  Record again: `python scripts/sim2sim/run_task_mujoco.py --jump to --episodes 1 --workers 1 --video 1`
  (and `--jump rl`); one video per skill: `python scripts/sim2sim/eval_skills.py --episodes 3 --video 3`.
- Results, 32 full-task episodes per run (completed / reached):

| | MuJoCo, TO jumps | MuJoCo, RL jumps | Isaac Lab, TO jumps | Isaac Lab, RL jumps |
| --- | --- | --- | --- | --- |
| Push | 30/32 | 30/32 | 31/32 | 31/32 |
| Climb | 10/30 | 0/30 | 31/31 | 28/31 |
| Way down | 0/10 | – | 31/31 | 28/28 |
| Full task | 0/32 | 0/32 | 31/32 | 28/32 |

- Walking and pushing transfer almost unchanged, the TO-tracking jumps partly transfer, and the jumps learned
  from scratch do not transfer.
- Why: MuJoCo's default contacts are soft. In a jump push-off the feet sink 2–3 cm into the floor and keep
  pushing ~30 ms longer than in Isaac (PhysX, rigid contacts), which adds nose-down spin. With rigid contacts in
  MuJoCo, the TO climb succeeds 63/64; the from-scratch jumps only 15/64 (climb) and 11/64 (way down), because
  they also depend on smaller PhysX details (contact timing, friction). Section 4.9 shows the same jump step by
  step in both simulators.
