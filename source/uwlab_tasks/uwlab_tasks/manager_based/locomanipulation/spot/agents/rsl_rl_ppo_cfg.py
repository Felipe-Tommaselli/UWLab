# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class SpotReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 500
    save_interval = 50
    experiment_name = "spot_reach"
    wandb_project = "spot_reach"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SpotSGSPPORunnerCfg(SpotReachPPORunnerCfg):
    """The algorithm settings of the NIST tasks, with a distribution that is as bounded as the actions."""

    max_iterations = 1500
    save_interval = 100
    experiment_name = "spot_sgs"
    wandb_project = "spot_sgs"

    def __post_init__(self):
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        self.actor.hidden_dims = self.critic.hidden_dims = [512, 256, 128, 64]
        # the entropy bonus grows the noise up to its limit, and larger noise knocks over what the policy handles
        self.actor.distribution_cfg = RslRlMLPModelCfg.SquashedGaussianDistributionCfg(
            init_std=0.25, std_range=(0.02, 0.25)
        )
        self.algorithm.normalize_advantage_per_mini_batch = True
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.entropy_coef = 6e-3
        self.algorithm.gamma = 0.99


@configclass
class SpotPushPPORunnerCfg(SpotSGSPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        # a success loses 18% of its value per second, so that short solutions pay
        self.algorithm.gamma = 0.98


@configclass
class SpotNISTPPORunnerCfg(SpotSGSPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "uwlab_rl.rsl_rl.warmup_ppo:WarmupPPO"
        # Without success from a hovering start the noise only grows, and above 0.35 Spot shakes the rod out of the jaw
        # before it could be inserted.
        self.actor.distribution_cfg = RslRlMLPModelCfg.SquashedGaussianDistributionCfg(
            init_std=0.3, std_range=(0.02, 0.35)
        )
