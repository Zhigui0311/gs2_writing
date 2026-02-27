# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 TerrainAdaptive path task configuration under waypoint-window path command."""

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import (
    CommandsCfg as BaseCommandsCfg,
    CurriculumCfg,
    LocomotionPathEnvCfg,
    RewardsCfg,
)

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


TERRAIN_ADAPTIVE_MIXED_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(12.0, 12.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.4),
        "ring_gap": terrain_gen.MeshGapTerrainCfg(
            proportion=0.0,
            gap_width_range=(0.0, 0.35),
            platform_width=3.0,
        ),
        "box": terrain_gen.MeshBoxTerrainCfg(
            proportion=0.0,
            box_height_range=(0.05, 0.2),
            platform_width=3.0,
            double_box=False,
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.15),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "inverted_pyramid_stairs": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.15),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.2,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
        ),
        "pit": terrain_gen.MeshPitTerrainCfg(
            proportion=0.0,
            pit_depth_range=(0.4, 0.4),
            platform_width=3.0,
        )
    },
)


@configclass
class UnitreeGo2PathTerrainAdaptiveRewardsCfg(RewardsCfg):
    """TerrainAdaptive rewards aligned with path tracking."""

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
    track_path_heading_exp = RewTerm(
        func=mdp.track_path_heading_exp,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "std": MISSING,
            "degenerate_neutral": MISSING,
        },
    )
    path_limit_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "path_limit"},
    )
    illegal_contact_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "illegal_contact"},
    )

    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=MISSING)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=MISSING)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=MISSING)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=MISSING)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=MISSING)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=MISSING)
    joint_deviation_l1_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=MISSING,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_hip_.*"],
            ),
        },
    )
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
    feet_edge_penalty = RewTerm(
        func=mdp.feet_edge_penalty,
        weight=MISSING,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "terrain_prim_path": "/World/ground",
            "edge_width_thresh": 0.05,
            "contact_force_threshold": 1.0,
            "ray_start_offset": 0.5,
        },
    )
    jump_flight_full_air = RewTerm(
        func=mdp.jump_flight_full_air,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "contact_force_threshold": MISSING,
            "amp_min": MISSING,
            "phase_beta": MISSING,
        },
    )
    path_stand_still_joint_deviation_l1 = RewTerm(
        func=mdp.path_stand_still_joint_deviation_l1,
        weight=MISSING,
        params={"command_name": "waypoint_window", "ref_speed_max": MISSING},
    )
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=MISSING)


@configclass
class UnitreeGo2PathTerrainAdaptiveCurriculumCfg(CurriculumCfg):
    """TerrainAdaptive curriculum placeholder."""

    terrain_adaptive_levels = CurrTerm(
        func=mdp.terrain_levels_path_progress,
        params={
            "command_name": "waypoint_window",
            "progress_up_thresh": 0.8,
            "progress_down_thresh": 0.5,
        },
    )


@configclass
class UnitreeGo2PathTerrainAdaptiveCommandsCfg(BaseCommandsCfg):
    """TerrainAdaptive command configuration."""

    waypoint_window = mdp.WaypointWindowTerrainAdaptiveCommandCfg(
        class_type=mdp.WaypointWindowTerrainAdaptiveCommand,
        asset_name="robot",
        debug_vis=False,
        num_waypoints=12,
        path_dt=0.10,
        waypoint_dt=0.20,
        speed_scale_range=(1.0, 1.0),
        resampling_time_range=(1e6, 1e6),
        path_duration_s_range=(8.0, 8.0),
        xy_speed_range_m_s=(0.2, 1.0),
        xy_accel_max_m_s2=0.8,
        yaw_rate_max_rad_s=1.2,
        degenerate_eps=1.0e-4,
        debug_path_points=32,
        debug_vis_env_limit=32,
        terrain_height_query_enabled=True,
        terrain_nominal_clearance_range_m=(0.30, 0.36),
        gap_min_width_m=0.0,
        gap_event_time_margin_s=0.25,
        gap_jump_amp_scale=1.0,
        gap_jump_amp_bias_m=0.05,
        gap_jump_amp_clamp_m=(0.08, 0.30),
        gap_jump_sigma_scale=1.0,
        gap_jump_sigma_clamp_s=(0.12, 0.5),
        terrain_follow_smoothing_enabled=True,
        terrain_follow_smoothing_passes=2,
        terrain_follow_kernel=(0.15, 0.7, 0.15),
        terrain_follow_max_dz_per_step_m=0.10,
    )


@configclass
class UnitreeGo2PathTerrainAdaptiveEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command TerrainAdaptive environment."""

    commands: UnitreeGo2PathTerrainAdaptiveCommandsCfg = UnitreeGo2PathTerrainAdaptiveCommandsCfg()
    rewards: UnitreeGo2PathTerrainAdaptiveRewardsCfg = UnitreeGo2PathTerrainAdaptiveRewardsCfg()
    curriculum: UnitreeGo2PathTerrainAdaptiveCurriculumCfg = UnitreeGo2PathTerrainAdaptiveCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 12.0

        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=TERRAIN_ADAPTIVE_MIXED_TERRAIN_CFG,
            max_init_terrain_level=0,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=False,
        )
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        self.sim.physics_material = self.scene.terrain.physics_material

        self.rewards.path_progress.weight = 1.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.1

        self.rewards.track_path_xy_exp.weight = 1.0
        self.rewards.track_path_xy_exp.params["std"] = 0.20

        self.rewards.track_path_z_exp.weight = 1.0
        self.rewards.track_path_z_exp.params["std"] = 0.16

        self.rewards.track_path_heading_exp.weight = 0.20
        self.rewards.track_path_heading_exp.params["std"] = 0.45
        self.rewards.track_path_heading_exp.params["degenerate_neutral"] = True

        self.rewards.path_limit_termination.weight = -100.0
        self.rewards.illegal_contact_termination.weight = -50.0
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.lin_vel_z_l2.weight = -0.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.joint_acc_l2.weight = -2.0e-7
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.joint_torques_l2.weight = -2.0e-4
        self.rewards.joint_deviation_l1_hip.weight = -0.1
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.feet_edge_penalty.weight = -0.0
        self.rewards.jump_flight_full_air.weight = 0.0
        self.rewards.jump_flight_full_air.params["contact_force_threshold"] = 1.0
        self.rewards.jump_flight_full_air.params["amp_min"] = 0.03
        self.rewards.jump_flight_full_air.params["phase_beta"] = 1.5
        self.rewards.path_stand_still_joint_deviation_l1.weight = -0.1
        self.rewards.path_stand_still_joint_deviation_l1.params["ref_speed_max"] = 0.06
        self.rewards.joint_pos_limits.weight = 0.0

        self.terminations.illegal_contact.params["sensor_cfg"].body_names = (
            "base|Head_upper|Head_lower"
        )
        self.terminations.illegal_contact.params["threshold"] = 1.0
        self.terminations.path_limit.params["max_xy_error"] = 1.2
        self.terminations.path_limit.params["max_z_error"] = 0.45


class UnitreeGo2PathTerrainAdaptiveEnvCfg_PLAY(UnitreeGo2PathTerrainAdaptiveEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 128
        self.scene.env_spacing = 12.0
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
            
            self.scene.terrain.terrain_generator.sub_terrains = {
                "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                    proportion=0.5,
                    step_height_range=(0.05, 0.15),
                    step_width=0.3,
                    platform_width=3.0,
                    border_width=1.0,
                    holes=False,
                ),
                "inverted_pyramid_stairs": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                    proportion=0.0,
                    step_height_range=(0.05, 0.15),
                    step_width=0.3,
                    platform_width=3.0,
                    border_width=1.0,
                    holes=False,
                ),
                "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                    proportion=0.0,
                    slope_range=(0.0, 0.4),
                    platform_width=2.0,
                    border_width=0.25,
                ),
            }

        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = False


class UnitreeGo2PathTerrainAdaptiveEnvCfg_DEBUG(UnitreeGo2PathTerrainAdaptiveEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True

        self.terminations.path_limit.params["max_xy_error"] = 10.0
        self.terminations.path_limit.params["max_z_error"] = 1.2
