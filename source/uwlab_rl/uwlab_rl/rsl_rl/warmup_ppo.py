# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO for environments that ignore the policy during the first steps of an episode."""

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage


class WarmupPPO(PPO):
    """Leaves the steps in which the environment ignored the action out of every mini-batch.

    The environment marks them with a one in the observation group ``warmup``.
    """

    def __init__(self, actor: MLPModel, critic: MLPModel, storage: RolloutStorage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        batches = storage.mini_batch_generator
        storage.mini_batch_generator = lambda *args: map(self._drop_ignored, batches(*args))

    @staticmethod
    def _drop_ignored(batch: RolloutStorage.Batch) -> RolloutStorage.Batch:
        keep = batch.observations["warmup"][:, 0] == 0.0
        for name in ("observations", "actions", "values", "advantages", "returns", "old_actions_log_prob"):
            setattr(batch, name, getattr(batch, name)[keep])
        batch.old_distribution_params = tuple(params[keep] for params in batch.old_distribution_params)
        return batch
