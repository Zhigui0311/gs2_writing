# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp

from .walk_env_cfg import UnitreeGo2PathWalkEnvCfg, UnitreeGo2PathWalkRewardsCfg


@configclass
class UnitreeGo2PathJumpRewardsCfg(UnitreeGo2PathWalkRewardsCfg):
    """Go2-specific rewards for jump path-command environments."""

    jump_bump_air_time = RewTerm(
        func=mdp.path_bump_air_time_bonus,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
            "threshold": MISSING,
        },
    )


@configclass
class UnitreeGo2PathJumpEnvCfg(UnitreeGo2PathWalkEnvCfg):
    """Go2 path-command jumping environment with single-bump commands."""

    rewards: UnitreeGo2PathJumpRewardsCfg = UnitreeGo2PathJumpRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.commands.base_path.num_bumps = 1
        self.commands.base_path.num_dips = 0
        self.commands.base_path.event_u_min = 0.25
        self.commands.base_path.event_u_max = 0.75

        # Keep positive path tracking rewards and emphasize height tracking for bump traversal.
        self.rewards.path_progress.weight = 1.0
        self.rewards.track_path_xy_exp.weight = 1.2
        self.rewards.track_path_z_exp.weight = 1.5

        # Enable bump-conditioned air-time bonus for jump variants.
        self.rewards.jump_bump_air_time.weight = 0.12
        self.rewards.jump_bump_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.jump_bump_air_time.params["threshold"] = 0.35


class UnitreeGo2PathJumpEnvCfg_PLAY(UnitreeGo2PathJumpEnvCfg):
    """Smaller jumping play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True


class UnitreeGo2PathJumpEnvCfg_DEBUG(UnitreeGo2PathJumpEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
