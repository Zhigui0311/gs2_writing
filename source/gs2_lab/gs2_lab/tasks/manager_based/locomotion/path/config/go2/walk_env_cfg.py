# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import LocomotionPathEnvCfg, RewardsCfg

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


@configclass
class UnitreeGo2PathWalkRewardsCfg(RewardsCfg):
    """Task rewards for walking path-command environments."""

    track_path_progress = RewTerm(
        func=mdp.track_path_progress,
        weight=1.0,
        params={"command_name": "base_path", "clamp_max": 0.2, "clamp_min": 0.0},
    )
    track_cross_track_xy = RewTerm(
        func=mdp.track_cross_track_xy_exp,
        weight=1.5,
        params={"command_name": "base_path", "std": math.sqrt(0.25)},
    )
    track_base_height_to_path_z = RewTerm(
        func=mdp.track_base_height_to_path_z_exp,
        weight=1.0,
        params={"command_name": "base_path", "std": math.sqrt(0.04)},
    )
    jump_bump_air_time = RewTerm(
        func=mdp.path_bump_air_time_bonus,
        weight=0.0,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 0.35,
        },
    )


@configclass
class UnitreeGo2PathWalkEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command walking environment."""

    rewards: UnitreeGo2PathWalkRewardsCfg = UnitreeGo2PathWalkRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.actions.joint_pos.scale = 0.25

        self.commands.base_path.num_bumps = 0
        self.commands.base_path.num_dips = 0
        self.commands.base_path.event_u_min = 0.25
        self.commands.base_path.event_u_max = 0.75

        self.rewards.joint_torques_l2.weight = -2.0e-4

        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"


class UnitreeGo2PathWalkEnvCfg_PLAY(UnitreeGo2PathWalkEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True


class UnitreeGo2PathWalkEnvCfg_DEBUG(UnitreeGo2PathWalkEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
