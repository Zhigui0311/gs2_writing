# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Jump configuration placeholder.

TODO(phase-next): Rebuild jump-specific command/reward/curriculum on top of the
new waypoint-window playback mechanism.
"""

from isaaclab.utils import configclass

from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import CurriculumCfg, LocomotionPathEnvCfg, RewardsCfg

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


@configclass
class UnitreeGo2PathJumpRewardsCfg(RewardsCfg):
    """Phase-A placeholder for jump rewards."""

    pass


@configclass
class UnitreeGo2PathJumpCurriculumCfg(CurriculumCfg):
    """Phase-A placeholder for jump curriculum."""

    pass


@configclass
class UnitreeGo2PathJumpEnvCfg(LocomotionPathEnvCfg):
    """Phase-A placeholder jump environment config."""

    rewards: UnitreeGo2PathJumpRewardsCfg = UnitreeGo2PathJumpRewardsCfg()
    curriculum: UnitreeGo2PathJumpCurriculumCfg = UnitreeGo2PathJumpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 8.0

        # Keep placeholder settings aligned with the new command naming.
        self.commands.waypoint_window.debug_vis = False
        self.commands.waypoint_window.num_waypoints = 12
        self.commands.waypoint_window.path_dt = 0.10
        self.commands.waypoint_window.waypoint_dt = 0.20
        self.commands.waypoint_window.speed_scale_range = (1.0, 1.0)
        self.commands.waypoint_window.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.waypoint_window.path_duration_s_range = (8.0, 8.0)

        self.commands.waypoint_window.xy_speed_range_m_s = (0.2, 1.2)
        self.commands.waypoint_window.xy_accel_max_m_s2 = 0.8
        self.commands.waypoint_window.yaw_rate_max_rad_s = 1.2

        self.commands.waypoint_window.path_base_height_range = (0.28, 0.34)
        self.commands.waypoint_window.num_jumps = 1
        self.commands.waypoint_window.num_dips = 0
        self.commands.waypoint_window.jump_amplitude_range_m = (0.10, 0.18)
        self.commands.waypoint_window.dip_amplitude_range_m = (0.05, 0.12)
        self.commands.waypoint_window.event_sigma_s_range = (0.15, 0.35)
        self.commands.waypoint_window.event_time_range_s = (1.0, 7.0)
        self.commands.waypoint_window.degenerate_eps = 1.0e-4
        self.commands.waypoint_window.debug_path_points = 32
        self.commands.waypoint_window.debug_vis_env_limit = 32


class UnitreeGo2PathJumpEnvCfg_PLAY(UnitreeGo2PathJumpEnvCfg):
    """Placeholder play config."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 12.0
        self.commands.waypoint_window.debug_vis = True


class UnitreeGo2PathJumpEnvCfg_DEBUG(UnitreeGo2PathJumpEnvCfg):
    """Placeholder debug config."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0
        self.commands.waypoint_window.debug_vis = True
