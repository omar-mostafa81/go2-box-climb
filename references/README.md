# Jump reference trajectories

Output of trajectory optimization + IK (`go2_box_climb/skills/jump/to/`), used as
training input by the TO-guided jump policy (`go2_box_climb/envs/jump_from_tracking/`).

- One file per jump, computed **once, offline** (centered, square box):
  - `jump_ground_to_box.npz`: ground → box, box flush against the platform
  - `jump_ground_to_box_edge_clearance.npz`: the same jump with more room at the box edge
    (place it relative to the box, so it works at any box gap)
  - `jump_box_to_platform.npz`: box → platform, box 6 cm before the platform face (its
    back face at x = 1.94 m, center at x = 1.64 m); it starts in the final pose of the
    edge-clearance jump 1. The 6 cm box position still needs the team leader's approval
    (`BOX_TARGET_POS`).
- How each one was made and checked: `docs/PROJECT_REPORT.md`, section 4.3.
- Format: `JumpReference` (`go2_box_climb/common/formats.py`): time stamps, base
  position and orientation, 12 joint angles and foot contacts on a time grid.
  Load with `JumpReference.load(REFERENCE_FILES["ground_to_box"])`.
- Only the final references are committed here (like `policies/`). Drafts and
  intermediate TO runs go to an ignored folder such as `outputs/`.
- Owner: the TO member. Changing a reference changes what the tracking policy is
  trained on, so tell the jump-from-tracking member.
