# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .walk_env_cfg import UnitreeGo2PathWalkEnvCfg


@configclass
class UnitreeGo2PathJumpEnvCfg(UnitreeGo2PathWalkEnvCfg):
    """Go2 path-command jumping environment with single-bump commands."""

    def __post_init__(self):
        super().__post_init__()

        self.commands.base_path.num_bumps = 1
        self.commands.base_path.num_dips = 0
        self.commands.base_path.event_u_min = 0.25
        self.commands.base_path.event_u_max = 0.75

        self.rewards.track_path_progress.weight = 1.0
        self.rewards.track_cross_track_xy.weight = 1.2
        self.rewards.track_base_height_to_path_z.weight = 1.5
        self.rewards.jump_bump_air_time.weight = 0.12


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
