# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="UW-Reach-Arm-Spot-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:SpotReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotReachPPORunnerCfg",
    },
)

gym.register(
    id="UW-Reach-Arm-Spot-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:SpotReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotReachPPORunnerCfg",
    },
)

for _task, _module, _config, _agent in (
    ("Push-Box", "push_env_cfg", "SpotPushEnvCfg", "SpotPushPPORunnerCfg"),
    ("Tire", "tire_env_cfg", "SpotTireEnvCfg", "SpotSGSPPORunnerCfg"),
    ("NIST-Rod", "nist_env_cfg", "SpotNISTRodEnvCfg", "SpotNISTPPORunnerCfg"),
):
    for _suffix, _variant in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"UW-{_task}-Arm-Spot{_suffix}-v0",
            entry_point="uwlab_tasks.manager_based.manipulation.newton_env:AssemblyNewtonEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.{_module}:{_config}{_variant}",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
            },
        )
