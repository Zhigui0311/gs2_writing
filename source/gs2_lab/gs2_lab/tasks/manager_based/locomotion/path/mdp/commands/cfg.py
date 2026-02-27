# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command cfg hierarchy for path waypoint-window commands."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg
from isaaclab.utils import configclass


@configclass
class WaypointWindowBaseCommandCfg(CommandTermCfg):
    """Shared cfg fields for waypoint-window commands."""

    class_type: type = MISSING

    asset_name: str = MISSING

    num_waypoints: int = MISSING
    path_dt: float = MISSING
    waypoint_dt: float = MISSING

    speed_scale_range: tuple[float, float] = MISSING
    path_duration_s_range: tuple[float, float] = MISSING

    xy_speed_range_m_s: tuple[float, float] = MISSING
    xy_accel_max_m_s2: float = MISSING
    yaw_rate_max_rad_s: float = MISSING

    degenerate_eps: float = 1.0e-4
    debug_path_points: int = 32
    debug_vis_env_limit: int = 16
    debug_path_line_width: float = 2.0
    debug_path_line_color_start: tuple[float, float, float, float] = (1.0, 0.2, 0.2, 1.0)
    debug_path_line_color_end: tuple[float, float, float, float] = (1.0, 1.0, 0.1, 1.0)

    terrain_height_query_enabled: bool = True
    terrain_mesh_prim_path: str = "/World/ground"
    terrain_raycast_start_height_m: float = 30.0
    terrain_raycast_max_dist_m: float = 100.0
    terrain_height_fallback: str = "env_origin"

    path_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/path_window",
        markers={
            "window": sim_utils.SphereCfg(
                radius=0.03,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.9, 0.1)),
            ),
        },
    )


@configclass
class WaypointWindowRandomJumpCommandCfg(WaypointWindowBaseCommandCfg):
    """Random jump/dip waypoint command cfg."""

    class_type: type = MISSING

    path_base_height_range: tuple[float, float] = MISSING
    num_jumps: int = MISSING
    num_dips: int = MISSING
    jump_amplitude_range_m: tuple[float, float] = MISSING
    dip_amplitude_range_m: tuple[float, float] = MISSING
    event_sigma_s_range: tuple[float, float] = MISSING
    event_time_range_s: tuple[float, float] = MISSING
    event_jitter_ratio: float = 0.4


@configclass
class WaypointWindowGapAdaptiveCommandCfg(WaypointWindowBaseCommandCfg):
    """Gap-adaptive waypoint command cfg."""

    class_type: type = MISSING

    terrain_nominal_clearance_range_m: tuple[float, float] = (0.30, 0.34)
    gap_min_width_m: float = 0.10
    gap_event_time_margin_s: float = 0.25
    gap_jump_amp_scale: float = 0.70
    gap_jump_amp_bias_m: float = 0.02
    gap_jump_amp_clamp_m: tuple[float, float] = (0.08, 0.30)
    gap_jump_sigma_scale: float = 0.45
    gap_jump_sigma_clamp_s: tuple[float, float] = (0.12, 0.35)


@configclass
class WaypointWindowTerrainAdaptiveCommandCfg(WaypointWindowBaseCommandCfg):
    """Terrain-adaptive waypoint command cfg for mixed terrains."""

    class_type: type = MISSING

    terrain_nominal_clearance_range_m: tuple[float, float] = (0.30, 0.36)
    gap_min_width_m: float = 0.0
    gap_event_time_margin_s: float = 0.25
    gap_jump_amp_scale: float = 1.0
    gap_jump_amp_bias_m: float = 0.05
    gap_jump_amp_clamp_m: tuple[float, float] = (0.08, 0.30)
    gap_jump_sigma_scale: float = 1.0
    gap_jump_sigma_clamp_s: tuple[float, float] = (0.12, 0.5)
    ring_event_enabled: bool = True
    ring_detect_height_min_m: float = 0.03
    ring_detect_width_range_m: tuple[float, float] = (0.05, 0.60)
    ring_return_tol_m: float = 0.02
    ring_jump_amp_scale: float = 1.0
    ring_jump_amp_bias_m: float = 0.02
    ring_jump_amp_clamp_m: tuple[float, float] = (0.06, 0.25)
    ring_jump_sigma_scale: float = 1.0
    ring_jump_sigma_clamp_s: tuple[float, float] = (0.10, 0.40)

    terrain_follow_smoothing_enabled: bool = True
    terrain_follow_smoothing_passes: int = 2
    terrain_follow_kernel: tuple[float, float, float] = (0.2, 0.6, 0.2)
    terrain_follow_max_dz_per_step_m: float = 0.06

    def __post_init__(self):
        super().__post_init__()
        if len(self.terrain_follow_kernel) != 3:
            raise ValueError("terrain_follow_kernel must have length 3")
        if any(value < 0.0 for value in self.terrain_follow_kernel):
            raise ValueError("terrain_follow_kernel must be non-negative")
        if sum(self.terrain_follow_kernel) <= 0.0:
            raise ValueError("terrain_follow_kernel sum must be > 0")
        if self.terrain_follow_smoothing_passes < 0:
            raise ValueError("terrain_follow_smoothing_passes must be >= 0")
        if self.terrain_follow_max_dz_per_step_m <= 0.0:
            raise ValueError("terrain_follow_max_dz_per_step_m must be > 0")
        if self.ring_detect_height_min_m < 0.0:
            raise ValueError("ring_detect_height_min_m must be >= 0")
        ring_width_min, ring_width_max = self.ring_detect_width_range_m
        if ring_width_min < 0.0 or ring_width_min > ring_width_max:
            raise ValueError("ring_detect_width_range_m must satisfy 0 <= min <= max")
        if self.ring_return_tol_m < 0.0:
            raise ValueError("ring_return_tol_m must be >= 0")
        if self.ring_jump_amp_scale < 0.0:
            raise ValueError("ring_jump_amp_scale must be >= 0")
        if self.ring_jump_amp_bias_m < 0.0:
            raise ValueError("ring_jump_amp_bias_m must be >= 0")
        ring_amp_min, ring_amp_max = self.ring_jump_amp_clamp_m
        if ring_amp_min < 0.0 or ring_amp_min > ring_amp_max:
            raise ValueError("ring_jump_amp_clamp_m must satisfy 0 <= min <= max")
        if self.ring_jump_sigma_scale <= 0.0:
            raise ValueError("ring_jump_sigma_scale must be > 0")
        ring_sigma_min, ring_sigma_max = self.ring_jump_sigma_clamp_s
        if ring_sigma_min <= 0.0 or ring_sigma_min > ring_sigma_max:
            raise ValueError("ring_jump_sigma_clamp_s must satisfy 0 < min <= max")
