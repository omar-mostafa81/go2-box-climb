"""PPO settings (rsl_rl): the TO-guided policy's, so the two differ only in the reference, plus mirrored copies of every sample."""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_rl.rsl_rl.symmetry_cfg import RslRlSymmetryCfg

from go2_box_climb.skills.jump.jump_from_scratch.observation import augment_with_mirror

STEPS_PER_ITERATION = 24  # policy steps per robot and PPO update; an attempt is at most 400


@configclass
class JumpScratchPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = STEPS_PER_ITERATION
    max_iterations = 3000
    save_interval = 50
    experiment_name = "go2_jump_scratch"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=augment_with_mirror),
    )


def reads_history(checkpoint: str) -> bool:
    """Whether a policy reads the 48 history inputs: 108 (double.pt, downbox.pt) or 102 inputs against 60 or 54 (jump1.pt)."""
    import torch

    return torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]["mlp.0.weight"].shape[1] > 60
