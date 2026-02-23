# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import CurriculumCfg, LocomotionPathEnvCfg, RewardsCfg

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


@configclass
class UnitreeGo2PathWalkRewardsCfg(RewardsCfg):
    """Phase-A walk rewards.

    Keep a compact set of terms while command/reward semantics are being rebuilt.
    """

    path_progress = RewTerm(
        func=mdp.path_progress_tanh,
        weight=MISSING,
        params={"command_name": "waypoint_window", "delta_s_scale": MISSING},
    )
    track_path_xy_exp = RewTerm(
        func=mdp.track_path_xy_exp,
        weight=MISSING,
        params={"command_name": "waypoint_window", "std": MISSING},
    )
    track_path_z_exp = RewTerm(
        func=mdp.track_path_z_abs_exp,
        weight=MISSING,
        params={"command_name": "waypoint_window", "std": MISSING},
    )
    path_limit_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "path_limit"},
    )

    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=MISSING)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=MISSING)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=MISSING)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=MISSING)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=MISSING)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=MISSING)
    feet_air_time = RewTerm(
        func=mdp.path_feet_air_time,
        weight=MISSING,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "waypoint_window",
            "threshold": 0.5,
            "ref_speed_min": 0.1,
        },
    )
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=MISSING)


@configclass
class UnitreeGo2PathWalkCurriculumCfg(CurriculumCfg):
    """Phase-A curriculum placeholder."""

    pass


@configclass
class UnitreeGo2PathWalkEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command walking environment (Phase A)."""

    rewards: UnitreeGo2PathWalkRewardsCfg = UnitreeGo2PathWalkRewardsCfg()
    curriculum: UnitreeGo2PathWalkCurriculumCfg = UnitreeGo2PathWalkCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 14.0

        # Commands (Phase A skeleton): use spec-aligned naming and minimal fields.
        self.commands.waypoint_window.debug_vis = False
        self.commands.waypoint_window.num_waypoints = 12
        self.commands.waypoint_window.path_dt = 0.10
        self.commands.waypoint_window.waypoint_dt = 0.20
        self.commands.waypoint_window.speed_scale_range = (1.0, 1.0)
        self.commands.waypoint_window.resampling_time_range = (1e6, 1e6)
        self.commands.waypoint_window.path_duration_s_range = (8.0, 8.0)

        self.commands.waypoint_window.xy_speed_range_m_s = (0.2, 1.2)
        self.commands.waypoint_window.xy_accel_max_m_s2 = 0.8
        self.commands.waypoint_window.yaw_rate_max_rad_s = 1.2

        self.commands.waypoint_window.path_base_height_range = (0.28, 0.34)
        self.commands.waypoint_window.num_jumps = 0
        self.commands.waypoint_window.num_dips = 0
        self.commands.waypoint_window.jump_amplitude_range_m = (0.10, 0.18)
        self.commands.waypoint_window.dip_amplitude_range_m = (0.05, 0.12)
        self.commands.waypoint_window.event_sigma_s_range = (0.15, 0.35)
        self.commands.waypoint_window.event_time_range_s = (1.0, 7.0)
        self.commands.waypoint_window.degenerate_eps = 1.0e-4
        self.commands.waypoint_window.debug_path_points = 32
        self.commands.waypoint_window.debug_vis_env_limit = 64

        # Rewards.
        self.rewards.path_progress.weight = 1.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.1

        self.rewards.track_path_xy_exp.weight = 1.0
        self.rewards.track_path_xy_exp.params["std"] = 0.20

        self.rewards.track_path_z_exp.weight = 1.0
        self.rewards.track_path_z_exp.params["std"] = 0.10

        self.rewards.path_limit_termination.weight = -50.0

        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.joint_torques_l2.weight = -2.0e-4
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.joint_pos_limits.weight = 0.0

        # Terminations.
        self.terminations.illegal_contact.params["sensor_cfg"].body_names = (
            "base|.*_hip|.*_thigh|.*_calf|Head_upper|Head_lower"
        )
        self.terminations.illegal_contact.params["threshold"] = 1.0
        self.terminations.path_limit.params["max_xy_error"] = 2.0
        self.terminations.path_limit.params["max_z_error"] = 0.5


class UnitreeGo2PathWalkEnvCfg_PLAY(UnitreeGo2PathWalkEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 32
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True


class UnitreeGo2PathWalkEnvCfg_DEBUG(UnitreeGo2PathWalkEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True
