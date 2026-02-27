# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

# Register Gym environments.

# Walk task IDs.
gym.register(
    id="Gs2-Path-Walk-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:UnitreeGo2PathWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathWalkPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-Walk-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:UnitreeGo2PathWalkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathWalkPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-Walk-Unitree-Go2-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:UnitreeGo2PathWalkEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathWalkPPORunnerCfg",
    },
)

# Walk symmetry task IDs are intentionally kept in Phase A.
gym.register(
    id="Gs2-Path-Walk-Unitree-Go2-Symmetry-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:UnitreeGo2PathWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathWalkPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-Walk-Unitree-Go2-Symmetry-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:UnitreeGo2PathWalkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathWalkPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-Walk-Unitree-Go2-Symmetry-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:UnitreeGo2PathWalkEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathWalkPPORunnerWithSymmetryCfg",
    },
)

# Jump task IDs.
gym.register(
    id="Gs2-Path-Jump-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2PathJumpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathJumpPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-Jump-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2PathJumpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathJumpPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-Jump-Unitree-Go2-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2PathJumpEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathJumpPPORunnerCfg",
    },
)

# Jump symmetry task IDs.
gym.register(
    id="Gs2-Path-Jump-Unitree-Go2-Symmetry-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2PathJumpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathJumpPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-Jump-Unitree-Go2-Symmetry-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2PathJumpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathJumpPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-Jump-Unitree-Go2-Symmetry-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2PathJumpEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathJumpPPORunnerWithSymmetryCfg",
    },
)

# GapJump task IDs.
gym.register(
    id="Gs2-Path-GapJump-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gap_jump_env_cfg:UnitreeGo2PathGapJumpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathGapJumpPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-GapJump-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gap_jump_env_cfg:UnitreeGo2PathGapJumpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathGapJumpPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-GapJump-Unitree-Go2-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gap_jump_env_cfg:UnitreeGo2PathGapJumpEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathGapJumpPPORunnerCfg",
    },
)

# GapJump symmetry task IDs.
gym.register(
    id="Gs2-Path-GapJump-Unitree-Go2-Symmetry-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gap_jump_env_cfg:UnitreeGo2PathGapJumpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathGapJumpPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-GapJump-Unitree-Go2-Symmetry-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gap_jump_env_cfg:UnitreeGo2PathGapJumpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathGapJumpPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-GapJump-Unitree-Go2-Symmetry-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gap_jump_env_cfg:UnitreeGo2PathGapJumpEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathGapJumpPPORunnerWithSymmetryCfg",
    },
)

# TerrainAdaptive task IDs.
gym.register(
    id="Gs2-Path-TerrainAdaptive-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_adaptive_env_cfg:UnitreeGo2PathTerrainAdaptiveEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathTerrainAdaptivePPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_adaptive_env_cfg:UnitreeGo2PathTerrainAdaptiveEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathTerrainAdaptivePPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_adaptive_env_cfg:UnitreeGo2PathTerrainAdaptiveEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathTerrainAdaptivePPORunnerCfg",
    },
)

# TerrainAdaptive symmetry task IDs.
gym.register(
    id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Symmetry-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_adaptive_env_cfg:UnitreeGo2PathTerrainAdaptiveEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathTerrainAdaptivePPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Symmetry-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_adaptive_env_cfg:UnitreeGo2PathTerrainAdaptiveEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathTerrainAdaptivePPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Symmetry-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_adaptive_env_cfg:UnitreeGo2PathTerrainAdaptiveEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathTerrainAdaptivePPORunnerWithSymmetryCfg",
    },
)

# Leap task IDs.
gym.register(
    id="Gs2-Path-Leap-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_env_cfg:UnitreeGo2PathLeapEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathLeapPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-Leap-Unitree-Go2-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_env_cfg:UnitreeGo2PathLeapEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathLeapPPORunnerCfg",
    },
)

gym.register(
    id="Gs2-Path-Leap-Unitree-Go2-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_env_cfg:UnitreeGo2PathLeapEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathLeapPPORunnerCfg",
    },
)

# Leap symmetry task IDs.
gym.register(
    id="Gs2-Path-Leap-Unitree-Go2-Symmetry-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_env_cfg:UnitreeGo2PathLeapEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathLeapPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-Leap-Unitree-Go2-Symmetry-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_env_cfg:UnitreeGo2PathLeapEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathLeapPPORunnerWithSymmetryCfg",
    },
)

gym.register(
    id="Gs2-Path-Leap-Unitree-Go2-Symmetry-Debug-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.leap_env_cfg:UnitreeGo2PathLeapEnvCfg_DEBUG",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2PathLeapPPORunnerWithSymmetryCfg",
    },
)
