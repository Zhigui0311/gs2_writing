# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command terms for path-conditioned locomotion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TerrainPathRuleProvider:
    """Base interface for terrain/path co-rule sampling."""

    def __init__(self, cfg: WindowedPathCommandCfg):
        self.cfg = cfg

    def sample(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Sample vertical profile rules for selected environments."""
        raise NotImplementedError


class FlatTerrainPathRuleProvider(TerrainPathRuleProvider):
    """Rule provider for flat terrain path profiles."""

    def sample(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        # Keep the interface consistent with terrain-aware providers; this flat provider does not use `env` yet.
        del env

        num_envs = env_ids.numel()
        device = env_ids.device
        max_events = max(self.cfg.num_jumps + self.cfg.num_dips, 1)

        signed_amplitudes = torch.zeros(num_envs, max_events, device=device)
        event_centers = torch.zeros(num_envs, max_events, device=device)
        event_lengths = torch.ones(num_envs, max_events, device=device)
        num_events = torch.zeros(num_envs, dtype=torch.long, device=device)
        num_jumps = torch.zeros(num_envs, dtype=torch.long, device=device)
        num_dips = torch.zeros(num_envs, dtype=torch.long, device=device)
        shape_mode = torch.zeros(num_envs, dtype=torch.long, device=device)

        req_jumps = int(self.cfg.num_jumps)
        req_dips = int(self.cfg.num_dips)
        if req_jumps < 0 or req_dips < 0:
            raise ValueError(f"num_jumps/num_dips must be non-negative, got ({req_jumps}, {req_dips}).")

        if req_jumps > 0 and req_dips > 0:
            shape_mode_value = 3
        elif req_jumps > 0:
            shape_mode_value = 1
        elif req_dips > 0:
            shape_mode_value = 2
        else:
            shape_mode_value = 0

        req_events = req_jumps + req_dips
        if req_events > 0:
            if req_events > max_events:
                raise ValueError(
                    f"Requested event count exceeds configured max events: requested={req_events}, max={max_events}."
                )

            centers = self._sample_event_centers(num_envs, req_events, device)
            lengths = torch.empty(num_envs, req_events, device=device).uniform_(*self.cfg.event_length_u_range)

            jump_amps = torch.empty(num_envs, req_jumps, device=device).uniform_(*self.cfg.jump_amplitude_range)
            dip_amps = -torch.empty(num_envs, req_dips, device=device).uniform_(*self.cfg.dip_amplitude_range)
            amps = torch.cat([jump_amps, dip_amps], dim=1)

            if req_jumps > 0 and req_dips > 0:
                perms = torch.argsort(torch.rand(num_envs, req_events, device=device), dim=1)
                amps = torch.gather(amps, dim=1, index=perms)

            signed_amplitudes[:, :req_events] = amps
            event_centers[:, :req_events] = centers
            event_lengths[:, :req_events] = lengths
            num_events.fill_(req_events)
            num_jumps.fill_(req_jumps)
            num_dips.fill_(req_dips)

        shape_mode.fill_(shape_mode_value)
        return {
            "signed_amplitudes": signed_amplitudes,
            "event_centers": event_centers,
            "event_lengths": event_lengths,
            "num_events": num_events,
            "num_jumps": num_jumps,
            "num_dips": num_dips,
            "shape_mode": shape_mode,
        }

    def _sample_event_centers(self, num_envs: int, num_events: int, device: torch.device) -> torch.Tensor:
        u_min = self.cfg.event_u_min
        u_max = self.cfg.event_u_max
        if num_events <= 0:
            return torch.zeros(num_envs, 0, device=device)

        if num_events == 1:
            return torch.empty(num_envs, 1, device=device).uniform_(u_min, u_max)

        accepted = torch.zeros(num_envs, dtype=torch.bool, device=device)
        accepted_centers = torch.empty(num_envs, num_events, device=device)
        for _ in range(self.cfg.path_resample_retry_limit):
            centers = torch.empty(num_envs, num_events, device=device).uniform_(u_min, u_max)
            centers, _ = torch.sort(centers, dim=1)
            valid = torch.all((centers[:, 1:] - centers[:, :-1]) >= self.cfg.event_min_separation_u, dim=1)
            update_mask = torch.logical_and(valid, ~accepted)
            if torch.any(update_mask):
                accepted_centers[update_mask] = centers[update_mask]
                accepted[update_mask] = True
            if torch.all(accepted):
                return accepted_centers

        fallback = torch.linspace(u_min, u_max, num_events + 2, device=device)[1:-1].unsqueeze(0).repeat(num_envs, 1)
        return torch.where(accepted.unsqueeze(1), accepted_centers, fallback)


class WindowedPathCommand(CommandTerm):
    """Generate one Bezier path at each resample and expose future waypoint windows."""

    cfg: WindowedPathCommandCfg

    def __init__(self, cfg: WindowedPathCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

        if self.cfg.num_waypoints < 2:
            raise ValueError(f"Expected num_waypoints >= 2, got {self.cfg.num_waypoints}.")
        if self.cfg.arc_lut_size < 4:
            raise ValueError(f"Expected arc_lut_size >= 4, got {self.cfg.arc_lut_size}.")
        if self.cfg.projection_anchor_count < 2:
            raise ValueError(f"Expected projection_anchor_count >= 2, got {self.cfg.projection_anchor_count}.")
        if self.cfg.projection_newton_iters < 0:
            raise ValueError(f"Expected projection_newton_iters >= 0, got {self.cfg.projection_newton_iters}.")
        if self.cfg.projection_eps <= 0.0:
            raise ValueError(f"Expected projection_eps > 0, got {self.cfg.projection_eps}.")
        if self.cfg.projection_z_weight <= 0.0:
            raise ValueError(f"Expected projection_z_weight > 0, got {self.cfg.projection_z_weight}.")
        if self.cfg.debug_path_points < 2:
            raise ValueError(f"Expected debug_path_points >= 2, got {self.cfg.debug_path_points}.")
        if self.cfg.debug_vis_env_limit == 0 or self.cfg.debug_vis_env_limit < -1:
            raise ValueError(
                "Expected debug_vis_env_limit to be -1 (all envs) or a positive integer, got "
                f"{self.cfg.debug_vis_env_limit}."
            )
        if self.cfg.path_resample_retry_limit < 1:
            raise ValueError(f"Expected path_resample_retry_limit >= 1, got {self.cfg.path_resample_retry_limit}.")
        endpoint_dist_min, endpoint_dist_max = self.cfg.endpoint_distance_range_m
        if endpoint_dist_min < 0.0 or endpoint_dist_min > endpoint_dist_max:
            raise ValueError(
                "Expected endpoint_distance_range_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.endpoint_distance_range_m}."
            )
        endpoint_theta_min, endpoint_theta_max = self.cfg.endpoint_delta_theta_deg_range
        if endpoint_theta_min > endpoint_theta_max:
            raise ValueError(
                "Expected endpoint_delta_theta_deg_range to satisfy min <= max, got "
                f"{self.cfg.endpoint_delta_theta_deg_range}."
            )
        control_theta_min, control_theta_max = self.cfg.control_delta_theta_deg_range
        if control_theta_min > control_theta_max:
            raise ValueError(
                "Expected control_delta_theta_deg_range to satisfy min <= max, got "
                f"{self.cfg.control_delta_theta_deg_range}."
            )
        control_ratio_min, control_ratio_max = self.cfg.control_radius_ratio_range
        if control_ratio_min <= 0.0 or control_ratio_min > control_ratio_max:
            raise ValueError(
                "Expected control_radius_ratio_range to satisfy 0 < min <= max, got "
                f"{self.cfg.control_radius_ratio_range}."
            )
        if not (0.0 <= self.cfg.event_u_min <= self.cfg.event_u_max <= 1.0):
            raise ValueError(
                f"Expected event_u_min < event_u_max in [0, 1], got ({self.cfg.event_u_min}, {self.cfg.event_u_max})."
            )
        if self.cfg.num_jumps < 0 or self.cfg.num_dips < 0:
            raise ValueError("Expected num_jumps and num_dips to be non-negative.")
        height_min, height_max = self.cfg.path_base_height_range
        if not (math.isfinite(height_min) and math.isfinite(height_max)):
            raise ValueError(
                f"Expected finite values in path_base_height_range, got {self.cfg.path_base_height_range}."
            )
        if height_min > height_max:
            raise ValueError(
                f"Expected path_base_height_range to satisfy min <= max, got {self.cfg.path_base_height_range}."
            )
        if height_min <= 0.0:
            raise ValueError(
                "Expected path_base_height_range min > 0.0 to avoid ground-penetrating defaults, got "
                f"{self.cfg.path_base_height_range}."
            )

        spacing_min, spacing_max = self.cfg.waypoint_spacing_range_m
        if spacing_min <= 0.0 or spacing_min > spacing_max:
            raise ValueError(
                "Expected waypoint_spacing_range_m to satisfy 0 < min <= max, got "
                f"{self.cfg.waypoint_spacing_range_m}."
            )

        self._waypoint_index = torch.arange(self.cfg.num_waypoints, device=self.device, dtype=torch.float)
        self._arc_u_1d = torch.linspace(0.0, 1.0, self.cfg.arc_lut_size, device=self.device)
        self._anchor_u_1d = torch.linspace(0.0, 1.0, self.cfg.projection_anchor_count, device=self.device)
        self._debug_u_1d = torch.linspace(0.0, 1.0, self.cfg.debug_path_points, device=self.device)

        self._sampling_half_extent_xy = self._compute_sampling_half_extent_xy()
        self._sampling_min_xy = -self._sampling_half_extent_xy
        self._sampling_max_xy = self._sampling_half_extent_xy

        self.command_buffer = torch.zeros(self.num_envs, self.cfg.num_waypoints * 3, device=self.device)

        self.window_points_e = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)
        self.window_points_w = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)
        self.path_points_w = torch.zeros(self.num_envs, self.cfg.debug_path_points, 3, device=self.device)

        self._bezier_p0_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._bezier_p1_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._bezier_p2_xy = torch.zeros(self.num_envs, 2, device=self.device)

        self._arc_s_lut = torch.zeros(self.num_envs, self.cfg.arc_lut_size, device=self.device)
        self.path_len = torch.zeros(self.num_envs, device=self.device)

        self.u_curr = torch.zeros(self.num_envs, device=self.device)
        self.s_curr = torch.zeros(self.num_envs, device=self.device)
        self.progress_delta = torch.zeros(self.num_envs, device=self.device)
        self.window_arc_len = torch.zeros(self.num_envs, device=self.device)
        self.cross_track_error_xy = torch.zeros(self.num_envs, device=self.device)
        self.height_error = torch.zeros(self.num_envs, device=self.device)
        self.waypoint_spacing_env = torch.full((self.num_envs,), spacing_min, device=self.device)

        self._path_z0 = torch.zeros(self.num_envs, device=self.device)

        max_events = max(self.cfg.num_jumps + self.cfg.num_dips, 1)
        self._z_signed_amplitudes = torch.zeros(self.num_envs, max_events, device=self.device)
        self._z_event_centers = torch.zeros(self.num_envs, max_events, device=self.device)
        self._z_event_lengths = torch.ones(self.num_envs, max_events, device=self.device)
        self._z_num_events = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.start_pose_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.end_pose_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.z_profile_params = torch.zeros(self.num_envs, 3, device=self.device)
        self.shape_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.jump_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.metrics["cross_track_error_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["progress"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["resample_retries"] = torch.zeros(self.num_envs, device=self.device)

        self.rule_provider: TerrainPathRuleProvider = FlatTerrainPathRuleProvider(cfg)

    def __str__(self) -> str:
        msg = "WindowedPathCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tWaypoints: {self.cfg.num_waypoints}, spacing_range: {self.cfg.waypoint_spacing_range_m} m\n"
        msg += f"\tEndpoint distance range: {self.cfg.endpoint_distance_range_m} m\n"
        msg += f"\tSampling half extents xy: {tuple(self._sampling_half_extent_xy.tolist())}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    @property
    def bezier_control_points_xy(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quadratic Bezier control points (P0, P1, P2) in env-frame XY."""
        return self._bezier_p0_xy, self._bezier_p1_xy, self._bezier_p2_xy

    def _update_metrics(self):
        self.metrics["cross_track_error_xy"] += self.cross_track_error_xy
        self.metrics["height_error"] += self.height_error.abs()
        self.metrics["progress"] += self.progress_delta

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids_tensor = self._resolve_env_ids(env_ids)
        if env_ids_tensor.numel() == 0:
            return

        spacing_min, spacing_max = self.cfg.waypoint_spacing_range_m
        self.waypoint_spacing_env[env_ids_tensor] = torch.empty(env_ids_tensor.numel(), device=self.device).uniform_(
            spacing_min, spacing_max
        )

        env_origins = self._env.scene.env_origins[env_ids_tensor]
        start_pos_w = self.robot.data.root_pos_w[env_ids_tensor, :3].clone()
        start_pos_e = start_pos_w - env_origins
        start_xy = start_pos_e[:, :2]
        start_quat_w = self.robot.data.root_quat_w[env_ids_tensor]
        _, _, start_yaw = euler_xyz_from_quat(start_quat_w)

        rules = self.rule_provider.sample(self._env, env_ids_tensor)
        signed_amp = rules["signed_amplitudes"]
        centers = rules["event_centers"]
        lengths = rules["event_lengths"]
        num_events = rules["num_events"]

        num_envs = env_ids_tensor.numel()
        control_xy, end_xy = self._sample_path_control_and_end_points_batch(start_xy, start_yaw)
        s_lut, path_len = self._build_arc_length_lut_batch(
            start_xy, control_xy, end_xy, signed_amp, centers, lengths, num_events
        )
        valid = self._is_valid_sample(control_xy, end_xy, path_len)

        local_retries = torch.zeros(num_envs, device=self.device)
        # Iterate to retry path sampling for invalid paths
        for _ in range(self.cfg.path_resample_retry_limit):
            bad_mask = ~valid
            # Exit if all paths are valid
            if not torch.any(bad_mask):
                break

            # Resample control and end points for invalid paths
            control_new, end_new = self._sample_path_control_and_end_points_batch(start_xy[bad_mask], start_yaw[bad_mask])
            control_xy[bad_mask] = control_new
            end_xy[bad_mask] = end_new

            # Re-build arc length LUT and path length for newly sampled paths
            s_lut_new, path_len_new = self._build_arc_length_lut_batch(
                start_xy[bad_mask],
                control_new,
                end_new,
                signed_amp[bad_mask],
                centers[bad_mask],
                lengths[bad_mask],
                num_events[bad_mask],
            )
            s_lut[bad_mask] = s_lut_new
            path_len[bad_mask] = path_len_new
            # Re-evaluate validity of these paths
            valid[bad_mask] = self._is_valid_sample(control_new, end_new, path_len_new)
            # Increment retry count for environments that were resampled
            local_retries[bad_mask] += 1.0

        # Raise error if any path remains invalid after all retries
        if not torch.all(valid):
            failed = int((~valid).sum().item())
            raise RuntimeError(
                "Failed to sample control/end points within region after retries. "
                f"failed_envs={failed}, "
                f"retry_limit={self.cfg.path_resample_retry_limit}."
            )

        self._bezier_p0_xy[env_ids_tensor] = start_xy
        self._bezier_p1_xy[env_ids_tensor] = control_xy
        self._bezier_p2_xy[env_ids_tensor] = end_xy

        self._arc_s_lut[env_ids_tensor] = s_lut
        self.path_len[env_ids_tensor] = path_len

        self._path_z0[env_ids_tensor] = torch.empty(env_ids_tensor.numel(), device=self.device).uniform_(
            *self.cfg.path_base_height_range
        )
        self._z_signed_amplitudes[env_ids_tensor] = signed_amp
        self._z_event_centers[env_ids_tensor] = centers
        self._z_event_lengths[env_ids_tensor] = lengths
        self._z_num_events[env_ids_tensor] = num_events

        start_z = self._path_z0[env_ids_tensor]
        start_pos_e_path = torch.cat([start_xy, start_z.unsqueeze(1)], dim=1)
        self.start_pose_w[env_ids_tensor] = start_pos_e_path + env_origins
        end_z_rel = self._compute_z_rel_profile_batch(
            signed_amp, centers, lengths, num_events, torch.ones(num_envs, 1, device=self.device)
        ).squeeze(1)
        end_pos_e = torch.cat([end_xy, (start_z + end_z_rel).unsqueeze(1)], dim=1)
        self.end_pose_w[env_ids_tensor] = end_pos_e + env_origins

        has_event = num_events > 0
        self.z_profile_params[env_ids_tensor] = 0.0
        if torch.any(has_event):
            local_idx = torch.where(has_event)[0]
            target_env_ids = env_ids_tensor[local_idx]
            self.z_profile_params[target_env_ids, 0] = signed_amp[local_idx, 0]
            self.z_profile_params[target_env_ids, 1] = centers[local_idx, 0]
            self.z_profile_params[target_env_ids, 2] = lengths[local_idx, 0]

        self.shape_mode[env_ids_tensor] = rules["shape_mode"]
        self.jump_active[env_ids_tensor] = rules["num_jumps"] > 0

        self.metrics["resample_retries"][env_ids_tensor] += local_retries

        self.u_curr[env_ids_tensor] = 0.0
        self.s_curr[env_ids_tensor] = 0.0
        self.progress_delta[env_ids_tensor] = 0.0
        self.window_arc_len[env_ids_tensor] = 0.0
        self.cross_track_error_xy[env_ids_tensor] = 0.0
        self.height_error[env_ids_tensor] = 0.0

        self._update_path_debug_points(env_ids_tensor, env_origins)

        # Ensure reset observations read fresh path commands immediately.
        self._update_command()

    def _update_command(self):
        """Updates the command buffer with current path commands for the agent.

        This function performs several key steps:
        1. Retrieves the robot's current pose in the world and converts it to the environment frame.
        2. Projects the robot's current 3D position onto the 3D path to find the closest point
           and its corresponding parametric 'u' value and arc length 's'. It enforces non-decreasing
           progress along the path.
        3. Calculates cross-track (XY) and height (Z) errors, as well as progress along the path.
        4. Determines future waypoints along the path based on current progress and predefined offsets.
        5. Transforms these future waypoints from the environment frame to the robot's body frame
           (relative to its yaw orientation).
        6. Stores the transformed waypoints in the command buffer, which serves as the observation
           for the reinforcement learning agent.
        """
        # Get robot's current position and orientation
        env_origins = self._env.scene.env_origins  # Shape: (num_envs, 3)
        root_pos_w = self.robot.data.root_pos_w[:, :3]  # Shape: (num_envs, 3) (world frame)
        root_pos_e = root_pos_w - env_origins  # Shape: (num_envs, 3) (environment frame)
        root_quat_w = self.robot.data.root_quat_w  # Shape: (num_envs, 4) (world frame)

        # Project robot's current 3D position onto the path
        root_xy = root_pos_e[:, :2]  # Shape: (num_envs, 2)
        u_proj = self._project_to_curve(root_pos_e[:, :3])  # Shape: (num_envs,)

        # Ensure non-decreasing progress along the path (robot can't go backwards)
        # Clamps u_proj between 0 and 1, and ensures it's >= self.u_curr
        u_proj = torch.maximum(torch.clamp(u_proj, 0.0, 1.0), self.u_curr)  # Shape: (num_envs,)

        # Update current arc length and parametric value
        s_proj = self._u_to_s(u_proj)  # Shape: (num_envs,)
        self.progress_delta[:] = s_proj - self.s_curr  # Shape: (num_envs,)
        self.s_curr[:] = s_proj  # Shape: (num_envs,)
        self.u_curr[:] = u_proj  # Shape: (num_envs,)

        # Calculate projected 3D point on the path
        proj_xy = self._evaluate_bezier_xy(
            self._bezier_p0_xy, self._bezier_p1_xy, self._bezier_p2_xy, u_proj.unsqueeze(1)
        ).squeeze(1)  # Shape: (num_envs, 2)
        proj_z_rel = self._compute_z_rel_profile_batch(
            self._z_signed_amplitudes,
            self._z_event_centers,
            self._z_event_lengths,
            self._z_num_events,
            u_proj.unsqueeze(1),
        ).squeeze(1)  # Shape: (num_envs,)
        proj_z = self._path_z0 + proj_z_rel  # Shape: (num_envs,)

        # Calculate tracking errors
        self.cross_track_error_xy[:] = torch.linalg.norm(proj_xy - root_xy, dim=1)  # Shape: (num_envs,)
        self.height_error[:] = proj_z - root_pos_e[:, 2]  # Shape: (num_envs,)

        # Determine future waypoints in terms of arc length
        # Clamps future arc lengths to not exceed the total path length
        window_offsets_s = self.waypoint_spacing_env.unsqueeze(1) * self._waypoint_index.unsqueeze(0)
        future_s = torch.minimum(
            self.s_curr.unsqueeze(1) + window_offsets_s,  # Shape: (num_envs, num_waypoints)
            self.path_len.unsqueeze(1),  # Shape: (num_envs, 1)
        )  # Result Shape: (num_envs, num_waypoints)
        self.window_arc_len[:] = future_s[:, -1] - future_s[:, 0]
        # Convert future arc lengths back to parametric 'u' values
        future_u = self._s_to_u(future_s)  # Shape: (num_envs, num_waypoints)

        # Evaluate the Bezier curve and Z-profile at these future 'u' values
        future_xy = self._evaluate_bezier_xy(
            self._bezier_p0_xy, self._bezier_p1_xy, self._bezier_p2_xy, future_u
        )  # Shape: (num_envs, num_waypoints, 2)
        future_z_rel = self._compute_z_rel_profile_batch(
            self._z_signed_amplitudes,
            self._z_event_centers,
            self._z_event_lengths,
            self._z_num_events,
            future_u,
        )  # Shape: (num_envs, num_waypoints)
        future_z = self._path_z0.unsqueeze(1) + future_z_rel  # Shape: (num_envs, num_waypoints)

        # Store future waypoints in environment frame
        self.window_points_e[:, :, :2] = future_xy  # Shape: (num_envs, num_waypoints, 2)
        self.window_points_e[:, :, 2] = (
            future_z  # Shape: (num_envs, num_waypoints) -> (num_envs, num_waypoints, 1) broadcasted
        )
        self.window_points_w[:] = self.window_points_e + env_origins.unsqueeze(1)  # Shape: (num_envs, num_waypoints, 3)

        # Transform target vectors to robot's body frame
        # Vector from robot's current position to each future waypoint (environment frame)
        target_vec_e = self.window_points_e - root_pos_e.unsqueeze(1)  # Shape: (num_envs, num_waypoints, 3)

        # Apply inverse rotation (using only yaw from root_quat_w) to get vectors in robot's body frame
        # yaw_quat(root_quat_w) shape: (num_envs, 4)
        # yaw_quat(...).unsqueeze(1).expand(...) shape: (num_envs, num_waypoints, 4)
        #                                       .reshape(-1, 4) shape: (num_envs * num_waypoints, 4)
        # target_vec_e.reshape(-1, 3) shape: (num_envs * num_waypoints, 3)
        target_vec_b = quat_apply_inverse(
            yaw_quat(root_quat_w).unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1).reshape(-1, 4),
            target_vec_e.reshape(-1, 3),
        ).reshape(self.num_envs, self.cfg.num_waypoints, 3)  # Result shape: (num_envs, num_waypoints, 3)

        # Flatten the command for agent observation.
        target_vec_b_flat = target_vec_b.reshape(self.num_envs, -1)  # Shape: (num_envs, num_waypoints * 3)
        finite_mask = torch.isfinite(target_vec_b_flat)
        if not torch.all(finite_mask):
            invalid_env_mask = ~torch.all(finite_mask, dim=1)
            invalid_env_ids = torch.nonzero(invalid_env_mask, as_tuple=False).squeeze(-1)
            invalid_count = int(invalid_env_ids.numel())
            raise RuntimeError(
                "Non-finite values detected in command_buffer candidate. "
                f"invalid_env_count={invalid_count}, "
                f"invalid_env_ids={invalid_env_ids.tolist()[:32]}"
            )
        self.command_buffer[:] = target_vec_b_flat

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "path_visualizer"):
                self.path_visualizer = VisualizationMarkers(self.cfg.path_visualizer_cfg)
            self.path_visualizer.set_visibility(True)
        else:
            if hasattr(self, "path_visualizer"):
                self.path_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        del event

        if not self.robot.is_initialized:
            return

        if self.cfg.debug_vis_env_limit < 0:
            num_vis_envs = self.num_envs
        else:
            num_vis_envs = min(self.num_envs, self.cfg.debug_vis_env_limit)
        if num_vis_envs == 0:
            return

        path_pts = self.path_points_w[:num_vis_envs]
        window_pts = self.window_points_w[:num_vis_envs]

        points = torch.cat([path_pts.reshape(-1, 3), window_pts.reshape(-1, 3)], dim=0)
        marker_indices = torch.cat(
            [
                torch.zeros(path_pts.shape[0] * path_pts.shape[1], dtype=torch.long, device=self.device),
                torch.ones(window_pts.shape[0] * window_pts.shape[1], dtype=torch.long, device=self.device),
            ],
            dim=0,
        )
        self.path_visualizer.visualize(translations=points, marker_indices=marker_indices)

    def _resolve_env_ids(self, env_ids: Sequence[int]) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _compute_sampling_half_extent_xy(self) -> torch.Tensor:
        terrain = self._env.scene.terrain
        if terrain is None:
            raise ValueError("Expected scene with terrain for sampling-region size inference, got None.")

        terrain_type = terrain.cfg.terrain_type
        size_xy_cfg: tuple[float, float] | None = None
        if terrain_type == "generator":
            if terrain.cfg.terrain_generator is not None:
                size_xy_cfg = terrain.cfg.terrain_generator.size
        elif terrain_type in ("usd", "plane"):
            size_xy_cfg = (terrain.cfg.env_spacing, terrain.cfg.env_spacing)
        else:
            raise ValueError(f"Terrain type '{terrain_type}' not supported for sampling-region size inference.")

        size_xy = torch.tensor(size_xy_cfg, device=self.device, dtype=torch.float)
        if torch.any(size_xy <= 0.0):
            raise ValueError(f"Expected positive terrain region size, got {tuple(size_xy.tolist())}.")
        return 0.5 * size_xy

    def _sample_path_control_and_end_points_batch(
        self, start_xy: torch.Tensor, start_yaw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_envs = start_xy.shape[0]
        if num_envs == 0:
            return torch.zeros(0, 2, device=self.device), torch.zeros(0, 2, device=self.device)

        endpoint_dist_min, endpoint_dist_max = self.cfg.endpoint_distance_range_m
        endpoint_dist = torch.empty(num_envs, device=self.device).uniform_(endpoint_dist_min, endpoint_dist_max)

        endpoint_theta_min, endpoint_theta_max = self.cfg.endpoint_delta_theta_deg_range
        endpoint_delta_theta = torch.empty(num_envs, device=self.device).uniform_(
            math.radians(endpoint_theta_min), math.radians(endpoint_theta_max)
        )
        endpoint_theta = start_yaw + endpoint_delta_theta
        endpoint_offset = torch.stack([torch.cos(endpoint_theta), torch.sin(endpoint_theta)], dim=1) * endpoint_dist.unsqueeze(
            1
        )
        end_xy = start_xy + endpoint_offset

        line_theta = torch.atan2(endpoint_offset[:, 1], endpoint_offset[:, 0])
        control_theta_min, control_theta_max = self.cfg.control_delta_theta_deg_range
        control_delta_theta = torch.empty(num_envs, device=self.device).uniform_(
            math.radians(control_theta_min), math.radians(control_theta_max)
        )
        control_theta = line_theta + control_delta_theta

        control_ratio_min, control_ratio_max = self.cfg.control_radius_ratio_range
        control_ratio = torch.empty(num_envs, device=self.device).uniform_(control_ratio_min, control_ratio_max)
        control_radius = control_ratio * torch.linalg.norm(endpoint_offset, dim=1)
        control_offset = torch.stack([torch.cos(control_theta), torch.sin(control_theta)], dim=1) * control_radius.unsqueeze(
            1
        )
        control_xy = start_xy + control_offset

        return control_xy, end_xy

    def _points_in_sampling_region(self, points_xy: torch.Tensor) -> torch.Tensor:
        lower = points_xy >= self._sampling_min_xy.unsqueeze(0)
        upper = points_xy <= self._sampling_max_xy.unsqueeze(0)
        return torch.all(torch.logical_and(lower, upper), dim=1)

    def _is_valid_sample(self, control_xy: torch.Tensor, end_xy: torch.Tensor, path_len: torch.Tensor) -> torch.Tensor:
        control_in_bounds = self._points_in_sampling_region(control_xy)
        end_in_bounds = self._points_in_sampling_region(end_xy)
        points_finite = torch.logical_and(torch.isfinite(control_xy).all(dim=1), torch.isfinite(end_xy).all(dim=1))
        return torch.logical_and(torch.logical_and(control_in_bounds, end_in_bounds), torch.logical_and(points_finite, torch.isfinite(path_len)))

    def _build_arc_length_lut_batch(
        self,
        p0_xy: torch.Tensor,
        p1_xy: torch.Tensor,
        p2_xy: torch.Tensor,
        signed_amplitudes: torch.Tensor,
        event_centers: torch.Tensor,
        event_lengths: torch.Tensor,
        num_events: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a 3D arc-length look-up table (LUT) for a batch of paths.

        The path is defined by XY quadratic Bezier geometry and a parametric Z profile.
        This function numerically integrates the 3D speed profile to map parametric
        variable 'u' to physical arc length 's'.

        Args:
            p0_xy: Tensor of shape (num_envs, 2) containing the 2D start points (P0) of the Bezier curves.
            p1_xy: Tensor of shape (num_envs, 2) containing the 2D control points (P1) of the Bezier curves.
            p2_xy: Tensor of shape (num_envs, 2) containing the 2D end points (P2) of the Bezier curves.
            signed_amplitudes: Signed event amplitudes of shape (num_envs, max_events).
            event_centers: Event centers in 'u' of shape (num_envs, max_events).
            event_lengths: Event lengths in 'u' of shape (num_envs, max_events).
            num_events: Active event counts of shape (num_envs,).

        Returns:
            A tuple containing:
            - s_lut: A Tensor of shape (num_envs, arc_lut_size) representing the
                     cumulative arc length at each sampled 'u' value for each curve.
            - path_len: A Tensor of shape (num_envs,) containing the total 3D arc length
                        of each path.
        """
        # 1. XY tangent vectors along the quadratic Bezier path.
        d1_xy = self._evaluate_bezier_d1_xy(
            p0_xy, p1_xy, p2_xy, self._arc_u_1d.unsqueeze(0).expand(p0_xy.shape[0], -1)
        )

        # 2. Z derivative over the same u-grid.
        _, dz_du, _ = self._compute_z_profile_with_derivatives_batch(
            signed_amplitudes,
            event_centers,
            event_lengths,
            num_events,
            self._arc_u_1d,
        )

        # 3. 3D speed profile ds/du = sqrt(||dxy/du||^2 + (dz/du)^2).
        speed_xy = torch.linalg.norm(d1_xy, dim=-1)
        speed = torch.sqrt(torch.square(speed_xy) + torch.square(dz_du))

        # 4. Numerical integration using the trapezoidal rule.
        du = self._arc_u_1d[1:] - self._arc_u_1d[:-1]
        seg_len = 0.5 * (speed[:, 1:] + speed[:, :-1]) * du.unsqueeze(0)

        # 5. Build cumulative arc-length LUT.
        #    s_lut[i] stores the total distance traveled from the start to point i.
        s_lut = torch.cat(
            [torch.zeros(p0_xy.shape[0], 1, device=self.device), torch.cumsum(seg_len, dim=1)],
            dim=1,
        )

        # Returns the full LUT and the total path length (last element).
        return s_lut, s_lut[:, -1]

    def _project_to_curve(self, query_xyz: torch.Tensor) -> torch.Tensor:
        """Project 3D query points onto the 3D path and return parametric coordinates.

        The objective is a weighted squared distance in 3D:
            J(u) = ||xy(u)-xy_q||^2 + w_z * (z(u)-z_q)^2
        where w_z = cfg.projection_z_weight.
        """
        if query_xyz.dim() != 2 or query_xyz.shape[1] != 3:
            raise ValueError(f"Expected query_xyz shape (num_envs, 3), got {tuple(query_xyz.shape)}.")

        # --- Stage 1: Initial Approximation using Anchor Points ---
        anchor_xy = self._evaluate_bezier_xy(
            self._bezier_p0_xy,
            self._bezier_p1_xy,
            self._bezier_p2_xy,
            self._anchor_u_1d,
        )
        anchor_z_rel = self._compute_z_rel_profile_batch(
            self._z_signed_amplitudes,
            self._z_event_centers,
            self._z_event_lengths,
            self._z_num_events,
            self._anchor_u_1d,
        )
        anchor_z = self._path_z0.unsqueeze(1) + anchor_z_rel

        residual_xy_anchor = anchor_xy - query_xyz[:, None, :2]
        residual_z_anchor = anchor_z - query_xyz[:, None, 2]
        anchor_sq_dist = torch.sum(torch.square(residual_xy_anchor), dim=-1) + self.cfg.projection_z_weight * torch.square(
            residual_z_anchor
        )
        anchor_idx = torch.argmin(anchor_sq_dist, dim=1)
        u0 = self._anchor_u_1d[anchor_idx]

        # --- Stage 2: Refinement using Newton / Gauss-Newton fallback ---
        u = u0  # Current 'u' value for iteration.
        d2_xy = self._evaluate_bezier_d2_xy(self._bezier_p0_xy, self._bezier_p1_xy, self._bezier_p2_xy)
        eps = self.cfg.projection_eps
        z_weight = self.cfg.projection_z_weight

        for _ in range(self.cfg.projection_newton_iters):
            pos_xy = self._evaluate_bezier_xy(
                self._bezier_p0_xy,
                self._bezier_p1_xy,
                self._bezier_p2_xy,
                u.unsqueeze(1),
            ).squeeze(1)
            d1_xy = self._evaluate_bezier_d1_xy(
                self._bezier_p0_xy, self._bezier_p1_xy, self._bezier_p2_xy, u.unsqueeze(1)
            ).squeeze(1)
            z_rel, dz_du, d2z_du2 = self._compute_z_profile_with_derivatives_batch(
                self._z_signed_amplitudes,
                self._z_event_centers,
                self._z_event_lengths,
                self._z_num_events,
                u.unsqueeze(1),
            )
            pos_z = self._path_z0 + z_rel.squeeze(1)
            dz_du = dz_du.squeeze(1)
            d2z_du2 = d2z_du2.squeeze(1)

            residual_xy = pos_xy - query_xyz[:, :2]
            residual_z = pos_z - query_xyz[:, 2]

            g = torch.sum(residual_xy * d1_xy, dim=1) + z_weight * residual_z * dz_du

            h_newton = (
                torch.sum(d1_xy * d1_xy, dim=1)
                + torch.sum(residual_xy * d2_xy, dim=1)
                + z_weight * (torch.square(dz_du) + residual_z * d2z_du2)
            )
            h_gn = torch.sum(d1_xy * d1_xy, dim=1) + z_weight * torch.square(dz_du)

            use_newton = torch.logical_and(torch.isfinite(h_newton), torch.abs(h_newton) >= eps)
            h = torch.where(use_newton, h_newton, h_gn)
            denom = torch.where(
                torch.abs(h) >= eps,
                h,
                torch.where(h >= 0.0, torch.full_like(h, eps), torch.full_like(h, -eps)),
            )
            u_new = torch.clamp(u - g / denom, 0.0, 1.0)
            u = torch.where(torch.isfinite(u_new), u_new, u0)

        return u

    def _u_to_s(self, u_query: torch.Tensor) -> torch.Tensor:
        """Converts parametric 'u' values to arc length 's' values using linear interpolation on the pre-computed LUT.

        Args:
            u_query: Parametric 'u' values (0 to 1) to convert.

        Returns:
            Corresponding arc length 's' values.
        """
        is_vector = u_query.dim() == 1
        if is_vector:
            u_query = u_query.unsqueeze(1)

        # Scale u_query to float indices for the LUT, clamping to [0, 1]
        idx_float = u_query.clamp(0.0, 1.0) * (self.cfg.arc_lut_size - 1)

        # Determine the lower and upper integer indices for interpolation
        idx_lo = torch.floor(idx_float).to(torch.long)
        idx_lo = torch.clamp(idx_lo, 0, self.cfg.arc_lut_size - 1)
        idx_hi = torch.clamp(idx_lo + 1, 0, self.cfg.arc_lut_size - 1)

        # Gather corresponding arc lengths from the LUT
        s_lo = torch.gather(self._arc_s_lut, 1, idx_lo)
        s_hi = torch.gather(self._arc_s_lut, 1, idx_hi)

        # Perform linear interpolation
        alpha = idx_float - idx_lo.to(torch.float)
        s = s_lo + alpha * (s_hi - s_lo)

        return s.squeeze(1) if is_vector else s

    def _s_to_u(self, s_query: torch.Tensor) -> torch.Tensor:
        """Converts arc length 's' values to parametric 'u' values using linear interpolation on the pre-computed LUT.

        Args:
            s_query: Arc length 's' values to convert.

        Returns:
            Corresponding parametric 'u' values (0 to 1).
        """
        is_vector = s_query.dim() == 1
        if is_vector:
            s_query = s_query.unsqueeze(1)

        # Clamp s_query to be non-negative
        s_query = torch.clamp(s_query, min=0.0)

        # Use searchsorted to find the index where s_query would fit into _arc_s_lut
        idx_hi = torch.searchsorted(self._arc_s_lut, s_query, right=False)
        idx_hi = torch.clamp(idx_hi, 1, self.cfg.arc_lut_size - 1)

        # Determine the lower integer index for interpolation
        idx_lo = idx_hi - 1

        # Gather corresponding arc lengths from the LUT
        s_lo = torch.gather(self._arc_s_lut, 1, idx_lo)
        s_hi = torch.gather(self._arc_s_lut, 1, idx_hi)

        # Calculate corresponding 'u' values from indices (uniform sampling)
        u_lo = idx_lo.to(torch.float) / (self.cfg.arc_lut_size - 1)
        u_hi = idx_hi.to(torch.float) / (self.cfg.arc_lut_size - 1)

        # Perform linear interpolation, clamping denominator for stability
        denom = (s_hi - s_lo).clamp_min(1.0e-6)
        alpha = (s_query - s_lo) / denom
        u = u_lo + alpha * (u_hi - u_lo)

        # Clamp final 'u' to ensure it's within [0, 1] range
        u = torch.clamp(u, 0.0, 1.0)

        return u.squeeze(1) if is_vector else u

    def _evaluate_bezier_xy(
        self,
        p0_xy: torch.Tensor,
        p1_xy: torch.Tensor,
        p2_xy: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        if u.dim() == 1:
            one_minus_u = (1.0 - u).view(1, -1, 1)
            u_view = u.view(1, -1, 1)
        elif u.dim() == 2:
            one_minus_u = (1.0 - u).unsqueeze(-1)
            u_view = u.unsqueeze(-1)
        else:
            raise ValueError(f"Expected u to be 1D or 2D, got shape {tuple(u.shape)}.")

        coeff0 = one_minus_u * one_minus_u
        coeff1 = 2.0 * one_minus_u * u_view
        coeff2 = u_view * u_view
        return coeff0 * p0_xy.unsqueeze(1) + coeff1 * p1_xy.unsqueeze(1) + coeff2 * p2_xy.unsqueeze(1)

    def _evaluate_bezier_d1_xy(
        self,
        p0_xy: torch.Tensor,
        p1_xy: torch.Tensor,
        p2_xy: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        if u.dim() == 1:
            u = u.unsqueeze(0).expand(p0_xy.shape[0], -1)
        elif u.dim() != 2:
            raise ValueError(f"Expected u to be 1D or 2D, got shape {tuple(u.shape)}.")

        u_view = u.unsqueeze(-1)
        one_minus_u = (1.0 - u).unsqueeze(-1)
        return 2.0 * (one_minus_u * (p1_xy - p0_xy).unsqueeze(1) + u_view * (p2_xy - p1_xy).unsqueeze(1))

    def _evaluate_bezier_d2_xy(
        self,
        p0_xy: torch.Tensor,
        p1_xy: torch.Tensor,
        p2_xy: torch.Tensor,
    ) -> torch.Tensor:
        return 2.0 * (p2_xy - 2.0 * p1_xy + p0_xy)

    def _compute_z_rel_profile_batch(
        self,
        signed_amplitudes: torch.Tensor,  # Shape: (num_envs, max_events)
        event_centers: torch.Tensor,  # Shape: (num_envs, max_events)
        event_lengths: torch.Tensor,  # Shape: (num_envs, max_events)
        num_events: torch.Tensor,  # Shape: (num_envs,)
        u: torch.Tensor,  # Shape: (num_envs, num_u_points) or (num_u_points,)
    ) -> torch.Tensor:
        z_rel, _, _ = self._compute_z_profile_with_derivatives_batch(
            signed_amplitudes,
            event_centers,
            event_lengths,
            num_events,
            u,
        )
        return z_rel

    def _compute_z_profile_with_derivatives_batch(
        self,
        signed_amplitudes: torch.Tensor,
        event_centers: torch.Tensor,
        event_lengths: torch.Tensor,
        num_events: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes the relative Z-height profile for a batch of paths.

        This function calculates the combined Z-height deviation from a flat plane
        for given parametric 'u' values, based on a set of defined events (jumps/dips).
        Each event contributes a half-cosine shaped profile. The function also returns
        first and second derivatives with respect to 'u'.

        Args:
            signed_amplitudes: Tensor of shape (num_envs, max_events) containing the
                               amplitude of each event (positive for jump, negative for dip).
            event_centers: Tensor of shape (num_envs, max_events) containing the
                           parametric 'u' center of each event.
            event_lengths: Tensor of shape (num_envs, max_events) containing the
                           parametric 'u' length of each event.
            num_events: Tensor of shape (num_envs,) indicating the actual number of
                        active events for each environment.
            u: Tensor of shape (num_envs, num_u_points) or (num_u_points,).
               The parametric 'u' values (from 0 to 1) at which to evaluate the Z-profile.

        Returns:
            A tuple `(z_rel, dz_du, d2z_du2)`, each with shape (num_envs, num_u_points).
        """
        num_envs = signed_amplitudes.shape[0]
        max_events = signed_amplitudes.shape[1]

        # Early exit if no events are configured (flat profile)
        if max_events == 0:
            if u.dim() == 1:
                zeros = torch.zeros(num_envs, u.shape[0], device=self.device)
                return zeros, zeros, zeros
            zeros = torch.zeros(num_envs, u.shape[1], device=self.device)
            return zeros, zeros, zeros

        # Expand event properties for broadcasting with 'u'
        # Shape: (num_envs, max_events, 1)
        center = event_centers.unsqueeze(-1)
        # Clamp min to prevent division by zero or very small lengths
        length = event_lengths.unsqueeze(-1).clamp_min(1.0e-4)
        signed_amp = signed_amplitudes.unsqueeze(-1)

        # Prepare 'u' for broadcasting against event properties
        # If u is (num_u_points,), transform to (1, 1, num_u_points) for broadcasting
        # If u is (num_envs, num_u_points), transform to (num_envs, 1, num_u_points)
        if u.dim() == 1:
            u_eval = u.view(1, 1, -1)  # Shape: (1, 1, num_u_points)
        elif u.dim() == 2:
            u_eval = u.unsqueeze(1)  # Shape: (num_envs, 1, num_u_points)
        else:
            raise ValueError(f"Expected u to be 1D or 2D, got shape {tuple(u.shape)}.")

        # Calculate normalized local parameter 't' for each u value relative to each event.
        # t ranges from -1 to 1 within the event's length.
        # Shape: (num_envs, max_events, num_u_points)
        t = (u_eval - center) / (0.5 * length)

        # Create a mask for 'u' values that fall within the event's parametric range.
        # Shape: (num_envs, max_events, num_u_points)
        inside = (t.abs() <= 1.0).to(u_eval.dtype)
        t_clamped = torch.clamp(t, -1.0, 1.0)

        # Compute the half-cosine shape for the jump/dip.
        # This yields 1.0 at event center (t=0) and 0.0 at event boundaries (t=-1 or t=1).
        # Shape: (num_envs, max_events, num_u_points)
        cosine_jump = 0.5 * (1.0 + torch.cos(math.pi * t_clamped))

        # Derivatives for inside-event points.
        # phi'(u) = -(pi/length) * sin(pi * t), where t = 2(u-center)/length.
        # phi''(u) = -(2*pi^2/length^2) * cos(pi * t).
        dphi_du = -(math.pi / length) * torch.sin(math.pi * t_clamped)
        d2phi_du2 = -(2.0 * (math.pi**2) / torch.square(length)) * torch.cos(math.pi * t_clamped)

        # Create a mask to consider only active events for each environment.
        # If num_events[env_idx] is 3, then event_mask[env_idx, 0:3] will be 1, rest 0.
        # Shape: (1, max_events) -> (num_envs, max_events) after broadcasting num_events.unsqueeze(1)
        # Then unsqueezed again to (num_envs, max_events, 1) for final multiplication.
        event_mask = (torch.arange(max_events, device=self.device).unsqueeze(0) < num_events.unsqueeze(1)).to(
            u_eval.dtype
        )

        # Combine all factors: amplitude, inside-event mask, cosine shape, and active event mask.
        # Sums contributions from all active events for each (env, u_point) pair.
        # Shape: (num_envs, max_events, num_u_points) -> (num_envs, num_u_points) after sum
        active_mask = inside * event_mask.unsqueeze(-1)
        z_rel = torch.sum(signed_amp * cosine_jump * active_mask, dim=1)
        dz_du = torch.sum(signed_amp * dphi_du * active_mask, dim=1)
        d2z_du2 = torch.sum(signed_amp * d2phi_du2 * active_mask, dim=1)
        return z_rel, dz_du, d2z_du2

    def _update_path_debug_points(self, env_ids: torch.Tensor, env_origins: torch.Tensor):
        if env_ids.numel() == 0:
            return

        p0 = self._bezier_p0_xy[env_ids]
        p1 = self._bezier_p1_xy[env_ids]
        p2 = self._bezier_p2_xy[env_ids]

        debug_xy = self._evaluate_bezier_xy(p0, p1, p2, self._debug_u_1d)
        debug_z_rel = self._compute_z_rel_profile_batch(
            self._z_signed_amplitudes[env_ids],
            self._z_event_centers[env_ids],
            self._z_event_lengths[env_ids],
            self._z_num_events[env_ids],
            self._debug_u_1d,
        )
        debug_z = self._path_z0[env_ids].unsqueeze(1) + debug_z_rel

        debug_points_e = torch.cat([debug_xy, debug_z.unsqueeze(-1)], dim=2)
        self.path_points_w[env_ids] = debug_points_e + env_origins.unsqueeze(1)


@configclass
class WindowedPathCommandCfg(CommandTermCfg):
    """Configuration for windowed path command.

    This command generates a single Bezier path at reset and exposes a window of
    future waypoints to the agent. It also supports adding vertical terrain
    features (jumps and dips) along the path.
    """

    class_type: type = WindowedPathCommand

    asset_name: str = MISSING
    """Name of the asset to command."""

    num_waypoints: int = 12
    """Number of future waypoints provided to the agent."""
    waypoint_spacing_range_m: tuple[float, float] = (0.10, 0.10)
    """Range [min, max] in meters for per-environment waypoint spacing sampled on each resample."""

    arc_lut_size: int = 33
    """Size of the arc-length look-up table. Larger values increase precision but also memory."""
    projection_anchor_count: int = 17
    """Number of anchor points used for the initial guess in curve projection."""
    projection_newton_iters: int = 2
    """Number of Newton's method iterations for refining curve projection."""
    projection_eps: float = 1.0e-6
    """Epsilon value for numerical stability in curve projection."""
    projection_z_weight: float = 1.0
    """Weight for the Z component in the 3D projection objective."""
    debug_path_points: int = 121
    """Number of points to sample for debugging and visualizing the full path."""
    debug_vis_env_limit: int = 16
    """Number of environments to visualize in debug mode.
    Set to -1 to visualize all environments."""

    endpoint_distance_range_m: tuple[float, float] = (0.0, 1.0)
    """Range [min, max] in meters for endpoint distance relative to start position."""
    endpoint_delta_theta_deg_range: tuple[float, float] = (-20.0, 20.0)
    """Range [min, max] in degrees for endpoint heading offset relative to robot yaw at reset."""
    control_delta_theta_deg_range: tuple[float, float] = (-10.0, 10.0)
    """Range [min, max] in degrees for control heading offset relative to the start->end direction."""
    control_radius_ratio_range: tuple[float, float] = (0.85, 1.05)
    """Range [min, max] for control-point distance ratio: |start->control| = ratio * |start->end|."""
    path_resample_retry_limit: int = 16
    """Maximum number of attempts to re-sample a valid path if initial sampling fails."""

    num_jumps: int = 0
    """Number of positive jump events to add along the path. Set to 0 for no jumps."""
    num_dips: int = 0
    """Number of negative dip events to add along the path. Set to 0 for no dips."""
    path_base_height_range: tuple[float, float] = (0.28, 0.34)
    """Range [min, max] in meters for path base height in env-frame absolute Z.
    Sampled independently per environment on each command resample."""

    jump_amplitude_range: tuple[float, float] = (0.20, 0.30)
    """Range [min, max] for the amplitude of jump events in meters."""
    dip_amplitude_range: tuple[float, float] = (0.05, 0.14)
    """Range [min, max] for the amplitude of dip events in meters."""
    event_length_u_range: tuple[float, float] = (0.10, 0.20)
    """Range [min, max] for the parametric 'u' length of vertical events."""

    event_u_min: float = 0.2
    """Minimum parametric 'u' value where a vertical event can be centered."""
    event_u_max: float = 0.8
    """Maximum parametric 'u' value where a vertical event can be centered."""
    event_min_separation_u: float = 0.15
    """Minimum parametric 'u' separation between centers of two vertical events."""

    path_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/path_window",
        markers={
            "path": sim_utils.SphereCfg(
                radius=0.02,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.2)),
            ),
            "window": sim_utils.SphereCfg(
                radius=0.03,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.9, 0.1)),
            ),
        },
    )
    """Configuration for visualizing the generated path and command window."""
