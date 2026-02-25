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


class WaypointWindowCommand(CommandTerm):
    """Time-playback waypoint-window command implementation (Phase B)."""

    cfg: WaypointWindowCommandCfg

    def __init__(self, cfg: WaypointWindowCommandCfg, env: ManagerBasedRLEnv):
        self._line_draw = None
        if cfg.debug_vis:
            import isaacsim.util.debug_draw._debug_draw as omni_debug_draw

            self._line_draw = omni_debug_draw.acquire_debug_draw_interface()
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self._validate_cfg()

        self._k_max = int(math.ceil(self.cfg.path_duration_s_range[1] / self.cfg.path_dt) + 1)
        self._k_max = max(self._k_max, 2)

        self._vertex_indices = torch.arange(self._k_max, device=self.device, dtype=torch.long)
        self._step_indices = torch.arange(self._k_max - 1, device=self.device, dtype=torch.long)
        self._vertex_times = self._vertex_indices.to(torch.float) * self.cfg.path_dt

        self._waypoint_indices = torch.arange(1, self.cfg.num_waypoints + 1, device=self.device, dtype=torch.float)
        self._waypoint_offsets = self._waypoint_indices * self.cfg.waypoint_dt

        self._debug_alpha = torch.linspace(0.0, 1.0, self.cfg.debug_path_points, device=self.device)
        self._num_debug_path_segments = self.cfg.debug_path_points - 1
        self._path_line_colors_single_env = self._build_debug_line_colors(
            self.cfg.debug_path_line_color_start, self.cfg.debug_path_line_color_end, self._num_debug_path_segments
        )
        self._path_line_widths_single_env = [self.cfg.debug_path_line_width] * self._num_debug_path_segments

        max_events = max(self.cfg.num_jumps + self.cfg.num_dips, 1)

        self.command_buffer = torch.zeros(self.num_envs, self.cfg.num_waypoints * 3, device=self.device)
        self.waypoint_window = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)
        self.window_times = torch.zeros(self.num_envs, self.cfg.num_waypoints, device=self.device)
        self.window_points_w = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)

        self.path_xy_w = torch.zeros(self.num_envs, self._k_max, 2, device=self.device)
        self.path_z_w = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.path_points_w = torch.zeros(self.num_envs, self._k_max, 3, device=self.device)
        self.path_arc_s = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.path_valid_mask = torch.zeros(self.num_envs, self._k_max, dtype=torch.bool, device=self.device)

        self.path_time_ref = torch.zeros(self.num_envs, device=self.device)
        self.path_duration = torch.zeros(self.num_envs, device=self.device)
        self.path_end_time = torch.zeros(self.num_envs, device=self.device)
        self.path_total_s = torch.zeros(self.num_envs, device=self.device)
        self.path_vertex_count = torch.full((self.num_envs,), 2, dtype=torch.long, device=self.device)
        self.just_resampled_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.speed_scale = torch.zeros(self.num_envs, device=self.device)
        self.path_base_height = torch.zeros(self.num_envs, device=self.device)

        self.event_amp = torch.zeros(self.num_envs, max_events, device=self.device)
        self.event_mu_t = torch.zeros(self.num_envs, max_events, device=self.device)
        self.event_sigma_t = torch.ones(self.num_envs, max_events, device=self.device)
        self.event_active_mask = torch.zeros(self.num_envs, max_events, dtype=torch.bool, device=self.device)

        self.progress_delta = torch.zeros(self.num_envs, device=self.device)
        self.e_xy = torch.zeros(self.num_envs, device=self.device)
        self.e_z = torch.zeros(self.num_envs, device=self.device)

        self.tangent_dir_c = torch.zeros(self.num_envs, 2, device=self.device)
        self.degenerate_path = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        self.path_debug_points_w = torch.zeros(self.num_envs, self.cfg.debug_path_points, 3, device=self.device)

        self.metrics["e_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["e_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_time_ref"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["progress_delta"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "WaypointWindowCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tNum waypoints: {self.cfg.num_waypoints}, waypoint_dt: {self.cfg.waypoint_dt}\n"
        msg += f"\tPath dt: {self.cfg.path_dt}, K_max: {self._k_max}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    def _update_metrics(self):
        self.metrics["e_xy"] += self.e_xy
        self.metrics["e_z"] += self.e_z.abs()
        self.metrics["progress_delta"] += self.progress_delta

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids_tensor = self._resolve_env_ids(env_ids)
        if env_ids_tensor.numel() == 0:
            return

        num_envs = env_ids_tensor.numel()

        # Sample command dynamics.
        speed_min, speed_max = self.cfg.speed_scale_range
        speed_scale = torch.empty(num_envs, device=self.device).uniform_(speed_min, speed_max)

        duration_min, duration_max = self.cfg.path_duration_s_range
        sampled_duration = torch.empty(num_envs, device=self.device).uniform_(duration_min, duration_max)

        vertex_count = torch.ceil(sampled_duration / self.cfg.path_dt).to(torch.long) + 1
        vertex_count = torch.clamp(vertex_count, min=2, max=self._k_max)
        end_index = vertex_count - 1
        end_time = end_index.to(torch.float) * self.cfg.path_dt

        base_h_min, base_h_max = self.cfg.path_base_height_range
        path_base_height = torch.empty(num_envs, device=self.device).uniform_(base_h_min, base_h_max)

        # Sample z profile events.
        event_amp, event_mu_t, event_sigma_t, event_active_mask = self._sample_z_events(num_envs, end_time)

        # Build XY path in world frame.
        root_pos_w = self.robot.data.root_pos_w[env_ids_tensor, :3]
        root_quat_w = self.robot.data.root_quat_w[env_ids_tensor]
        _, _, yaw0 = euler_xyz_from_quat(root_quat_w)

        v_min, v_max = self.cfg.xy_speed_range_m_s
        v_curr = torch.empty(num_envs, device=self.device).uniform_(v_min, v_max)
        theta_curr = yaw0

        delta_theta = torch.empty(num_envs, self._k_max - 1, device=self.device).uniform_(
            -self.cfg.yaw_rate_max_rad_s * self.cfg.path_dt,
            self.cfg.yaw_rate_max_rad_s * self.cfg.path_dt,
        )
        accel = torch.empty(num_envs, self._k_max - 1, device=self.device).uniform_(
            -self.cfg.xy_accel_max_m_s2,
            self.cfg.xy_accel_max_m_s2,
        )

        valid_steps = self._step_indices.unsqueeze(0) < (vertex_count - 1).unsqueeze(1)

        path_xy = torch.zeros(num_envs, self._k_max, 2, device=self.device)
        path_xy[:, 0] = root_pos_w[:, :2]

        for k in range(self._k_max - 1):
            path_xy[:, k + 1] = path_xy[:, k]
            active = valid_steps[:, k]
            if torch.any(active):
                step_len = v_curr * self.cfg.path_dt
                step_delta = torch.stack([step_len * torch.cos(theta_curr), step_len * torch.sin(theta_curr)], dim=1)
                next_xy = path_xy[:, k] + step_delta
                path_xy[active, k + 1] = next_xy[active] # boolean indexing to avoid inplace update on inactive envs

                theta_next = theta_curr + delta_theta[:, k]
                v_next = torch.clamp(v_curr + accel[:, k] * self.cfg.path_dt, min=v_min, max=v_max)
                theta_curr = torch.where(active, theta_next, theta_curr)
                v_curr = torch.where(active, v_next, v_curr)

        # Build Z profile over vertex times and clamp tail to last valid vertex.
        vertex_times = self._vertex_times.unsqueeze(0).expand(num_envs, -1)
        z_rel_vertices = self._evaluate_z_profile(event_amp, event_mu_t, event_sigma_t, event_active_mask, vertex_times)
        path_z = path_base_height.unsqueeze(1) + z_rel_vertices

        valid_vertices = self._vertex_indices.unsqueeze(0) <= end_index.unsqueeze(1)
        end_z = torch.gather(path_z, 1, end_index.unsqueeze(1))
        path_z = torch.where(valid_vertices, path_z, end_z)

        path_points = torch.cat([path_xy, path_z.unsqueeze(2)], dim=2)

        # Arc-length lookup.
        dxyz = path_points[:, 1:, :] - path_points[:, :-1, :]
        seg_len = torch.linalg.norm(dxyz, dim=2)
        seg_len = torch.where(valid_steps, seg_len, torch.zeros_like(seg_len))

        path_arc_s = torch.zeros(num_envs, self._k_max, device=self.device)
        path_arc_s[:, 1:] = torch.cumsum(seg_len, dim=1)
        path_total_s = torch.gather(path_arc_s, 1, end_index.unsqueeze(1)).squeeze(1)

        # Commit caches.
        self.speed_scale[env_ids_tensor] = speed_scale
        self.path_duration[env_ids_tensor] = end_time
        self.path_vertex_count[env_ids_tensor] = vertex_count
        self.path_end_time[env_ids_tensor] = end_time

        self.path_base_height[env_ids_tensor] = path_base_height
        self.event_amp[env_ids_tensor] = event_amp
        self.event_mu_t[env_ids_tensor] = event_mu_t
        self.event_sigma_t[env_ids_tensor] = event_sigma_t
        self.event_active_mask[env_ids_tensor] = event_active_mask

        self.path_xy_w[env_ids_tensor] = path_xy
        self.path_z_w[env_ids_tensor] = path_z
        self.path_points_w[env_ids_tensor] = path_points
        self.path_arc_s[env_ids_tensor] = path_arc_s
        self.path_valid_mask[env_ids_tensor] = valid_vertices
        self.path_total_s[env_ids_tensor] = path_total_s

        self.path_time_ref[env_ids_tensor] = 0.0
        self.progress_delta[env_ids_tensor] = 0.0
        self.e_xy[env_ids_tensor] = 0.0
        self.e_z[env_ids_tensor] = 0.0
        self.tangent_dir_c[env_ids_tensor] = 0.0
        self.degenerate_path[env_ids_tensor] = True

        self.window_times[env_ids_tensor] = 0.0
        self.window_points_w[env_ids_tensor] = 0.0
        self.waypoint_window[env_ids_tensor] = 0.0
        self.command_buffer[env_ids_tensor] = 0.0

        self._update_debug_path_points(env_ids_tensor)

        # Ensure reset observations get fresh commands immediately without advancing reference time.
        self._refresh_command_buffers(env_ids_tensor)
        self.just_resampled_mask[env_ids_tensor] = True

    def _update_command(self):
        dt = float(self._env.step_dt)

        tau_prev = self.path_time_ref.clone()
        tau_candidate = torch.minimum(tau_prev + self.speed_scale * dt, self.path_end_time)
        tau_new = torch.where(self.just_resampled_mask, tau_prev, tau_candidate)

        s_prev = self._interpolate_scalar(self.path_arc_s, tau_prev.unsqueeze(1), self.path_vertex_count).squeeze(1)
        s_new = self._interpolate_scalar(self.path_arc_s, tau_new.unsqueeze(1), self.path_vertex_count).squeeze(1)

        self.progress_delta[:] = torch.clamp_min(s_new - s_prev, 0.0)
        self.progress_delta[self.just_resampled_mask] = 0.0
        self.path_time_ref[:] = tau_new

        self._refresh_command_buffers(torch.arange(self.num_envs, device=self.device, dtype=torch.long))
        self.just_resampled_mask[:] = False

        finite_env_mask = torch.isfinite(self.command_buffer).all(dim=1)
        finite_env_mask &= torch.isfinite(self.path_time_ref)
        finite_env_mask &= torch.isfinite(self.progress_delta)
        finite_env_mask &= torch.isfinite(self.e_xy)
        finite_env_mask &= torch.isfinite(self.e_z)

        if not torch.all(finite_env_mask):
            invalid_env_ids = torch.nonzero(~finite_env_mask, as_tuple=False).squeeze(-1)
            raise RuntimeError(
                "Non-finite values detected in waypoint command update. "
                f"invalid_env_count={int(invalid_env_ids.numel())}, "
                f"invalid_env_ids={invalid_env_ids.tolist()[:32]}"
            )

    def _refresh_command_buffers(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        path_time_ref = self.path_time_ref[env_ids]
        path_end_time = self.path_end_time[env_ids]
        path_vertex_count = self.path_vertex_count[env_ids]

        window_times = torch.minimum(
            path_time_ref.unsqueeze(1) + self._waypoint_offsets.unsqueeze(0),
            path_end_time.unsqueeze(1),
        )

        window_xy = self._interpolate_vector(self.path_xy_w[env_ids], window_times, path_vertex_count)
        window_z_rel = self._evaluate_z_profile(
            self.event_amp[env_ids],
            self.event_mu_t[env_ids],
            self.event_sigma_t[env_ids],
            self.event_active_mask[env_ids],
            window_times,
        )
        window_z = self.path_base_height[env_ids].unsqueeze(1) + window_z_rel

        window_points_w = torch.cat([window_xy, window_z.unsqueeze(2)], dim=2)

        root_pos_w = self.robot.data.root_pos_w[env_ids, :3]
        root_quat_w = self.robot.data.root_quat_w[env_ids]

        delta_w = window_points_w - root_pos_w.unsqueeze(1)
        quat_rep = yaw_quat(root_quat_w).unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1).reshape(-1, 4)
        waypoint_window = quat_apply_inverse(quat_rep, delta_w.reshape(-1, 3)).reshape(
            env_ids.numel(), self.cfg.num_waypoints, 3
        )

        self.window_times[env_ids] = window_times
        self.window_points_w[env_ids] = window_points_w
        self.waypoint_window[env_ids] = waypoint_window
        self.command_buffer[env_ids] = waypoint_window.reshape(env_ids.numel(), -1)

        self.e_xy[env_ids] = torch.linalg.norm(waypoint_window[:, 0, :2], dim=1)
        self.e_z[env_ids] = waypoint_window[:, 0, 2]

        if self.cfg.num_waypoints >= 2:
            tangent = waypoint_window[:, 1, :2] - waypoint_window[:, 0, :2]
            tangent_norm = torch.linalg.norm(tangent, dim=1)
            degenerate = tangent_norm < self.cfg.degenerate_eps
            tangent_dir = tangent / torch.clamp_min(tangent_norm.unsqueeze(1), 1.0e-6)
            tangent_dir = torch.where(degenerate.unsqueeze(1), torch.zeros_like(tangent_dir), tangent_dir)
            self.degenerate_path[env_ids] = degenerate
            self.tangent_dir_c[env_ids] = tangent_dir
        else:
            self.degenerate_path[env_ids] = True
            self.tangent_dir_c[env_ids] = 0.0

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if self._line_draw is None:
                raise RuntimeError(
                    "Debug visualization is enabled but debug draw interface is not initialized. "
                    "Set command cfg debug_vis=True before environment creation."
                )
            if not hasattr(self, "path_visualizer"):
                self.path_visualizer = VisualizationMarkers(self.cfg.path_visualizer_cfg)
            self.path_visualizer.set_visibility(True)
        else:
            if hasattr(self, "path_visualizer"):
                self.path_visualizer.set_visibility(False)
            if self._line_draw is not None:
                self._line_draw.clear_lines()

    def _debug_vis_callback(self, event):
        del event

        if not self.robot.is_initialized:
            return

        if self.cfg.debug_vis_env_limit < 0:
            num_vis_envs = self.num_envs
        else:
            num_vis_envs = min(self.num_envs, self.cfg.debug_vis_env_limit)

        if num_vis_envs == 0:
            if self._line_draw is not None:
                self._line_draw.clear_lines()
            return

        path_pts = self.path_debug_points_w[:num_vis_envs]
        window_pts = self.window_points_w[:num_vis_envs]
        line_starts = path_pts[:, :-1, :].reshape(-1, 3)
        line_ends = path_pts[:, 1:, :].reshape(-1, 3)

        if self._line_draw is not None:
            self._line_draw.clear_lines()
        if self._line_draw is not None and line_starts.numel() > 0:
            line_colors = self._path_line_colors_single_env * num_vis_envs
            line_widths = self._path_line_widths_single_env * num_vis_envs
            self._line_draw.draw_lines(line_starts.tolist(), line_ends.tolist(), line_colors, line_widths)

        window_points = window_pts.reshape(-1, 3)
        window_marker_indices = torch.zeros(
            window_points.shape[0], dtype=torch.long, device=self.device
        )
        self.path_visualizer.visualize(translations=window_points, marker_indices=window_marker_indices)

    def _resolve_env_ids(self, env_ids: Sequence[int]) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _validate_cfg(self):
        if self.cfg.num_waypoints < 1:
            raise ValueError(f"Expected num_waypoints >= 1, got {self.cfg.num_waypoints}.")
        if self.cfg.path_dt <= 0.0:
            raise ValueError(f"Expected path_dt > 0.0, got {self.cfg.path_dt}.")
        if self.cfg.waypoint_dt <= 0.0:
            raise ValueError(f"Expected waypoint_dt > 0.0, got {self.cfg.waypoint_dt}.")

        speed_min, speed_max = self.cfg.speed_scale_range
        if speed_min <= 0.0 or speed_min > speed_max:
            raise ValueError(
                "Expected speed_scale_range to satisfy 0 < min <= max, got "
                f"{self.cfg.speed_scale_range}."
            )

        duration_min, duration_max = self.cfg.path_duration_s_range
        if duration_min <= 0.0 or duration_min > duration_max:
            raise ValueError(
                "Expected path_duration_s_range to satisfy 0 < min <= max, got "
                f"{self.cfg.path_duration_s_range}."
            )
        if duration_min < self.cfg.path_dt:
            raise ValueError(
                "Expected path_duration_s_range.min >= path_dt to form at least 2 vertices, got "
                f"path_duration_s_range={self.cfg.path_duration_s_range}, path_dt={self.cfg.path_dt}."
            )

        resample_min, resample_max = self.cfg.resampling_time_range
        if resample_min <= 0.0 or resample_min > resample_max:
            raise ValueError(
                "Expected resampling_time_range to satisfy 0 < min <= max, got "
                f"{self.cfg.resampling_time_range}."
            )

        v_min, v_max = self.cfg.xy_speed_range_m_s
        if v_min < 0.0 or v_min > v_max:
            raise ValueError(
                "Expected xy_speed_range_m_s to satisfy 0 <= min <= max, got "
                f"{self.cfg.xy_speed_range_m_s}."
            )
        if self.cfg.xy_accel_max_m_s2 < 0.0:
            raise ValueError(f"Expected xy_accel_max_m_s2 >= 0.0, got {self.cfg.xy_accel_max_m_s2}.")
        if self.cfg.yaw_rate_max_rad_s < 0.0:
            raise ValueError(f"Expected yaw_rate_max_rad_s >= 0.0, got {self.cfg.yaw_rate_max_rad_s}.")

        if self.cfg.num_jumps < 0 or self.cfg.num_dips < 0:
            raise ValueError("Expected num_jumps and num_dips to be non-negative.")

        h_min, h_max = self.cfg.path_base_height_range
        if h_min > h_max:
            raise ValueError(
                "Expected path_base_height_range to satisfy min <= max, got "
                f"{self.cfg.path_base_height_range}."
            )

        jump_min, jump_max = self.cfg.jump_amplitude_range_m
        if jump_min < 0.0 or jump_min > jump_max:
            raise ValueError(
                "Expected jump_amplitude_range_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.jump_amplitude_range_m}."
            )

        dip_min, dip_max = self.cfg.dip_amplitude_range_m
        if dip_min < 0.0 or dip_min > dip_max:
            raise ValueError(
                "Expected dip_amplitude_range_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.dip_amplitude_range_m}."
            )

        sigma_min, sigma_max = self.cfg.event_sigma_s_range
        if sigma_min <= 0.0 or sigma_min > sigma_max:
            raise ValueError(
                "Expected event_sigma_s_range to satisfy 0 < min <= max, got "
                f"{self.cfg.event_sigma_s_range}."
            )

        t_min, t_max = self.cfg.event_time_range_s
        if t_min < 0.0 or t_min > t_max:
            raise ValueError(
                "Expected event_time_range_s to satisfy 0 <= min <= max, got "
                f"{self.cfg.event_time_range_s}."
            )

        if self.cfg.debug_path_points < 2:
            raise ValueError(f"Expected debug_path_points >= 2, got {self.cfg.debug_path_points}.")
        if self.cfg.debug_vis_env_limit == 0 or self.cfg.debug_vis_env_limit < -1:
            raise ValueError(
                "Expected debug_vis_env_limit to be -1 (all envs) or a positive integer, got "
                f"{self.cfg.debug_vis_env_limit}."
            )
        if self.cfg.degenerate_eps <= 0.0:
            raise ValueError(f"Expected degenerate_eps > 0.0, got {self.cfg.degenerate_eps}.")
        if self.cfg.debug_path_line_width <= 0.0:
            raise ValueError(f"Expected debug_path_line_width > 0.0, got {self.cfg.debug_path_line_width}.")

    def _sample_z_events(
        self, num_envs: int, path_end_time: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample Z-profile event parameters (amplitude, timing, width) for jumps and dips.

        Each event is modeled as a Gaussian bump: A * exp(-(t - mu)^2 / (2 * sigma^2)).
        Jump events have positive amplitude, while dip events have negative amplitude.
        When both jumps and dips are enabled, their order along the path is randomized.

        Event center times are sampled using an evenly-spaced baseline with random jitter:
        the path duration is divided into n_total slots, and each event is placed at the
        slot center plus a random offset. This ensures events are well-separated while
        maintaining randomness.

        Args:
            num_envs: Number of environments to sample commands for.
            path_end_time: End time of the path for each environment (used to clamp event timing).

        Returns:
            A tuple of four tensors:
                amp: Event amplitudes (num_envs, max_events). Positive for jumps, negative for dips.
                mu_t: Event center times (num_envs, max_events).
                sigma_t: Event time standard deviations (num_envs, max_events).
                active: Boolean mask indicating which events are active (num_envs, max_events).
        """
        max_events = self.event_amp.shape[1]

        # Initialize output buffers (will be filled for active events only)
        amp = torch.zeros(num_envs, max_events, device=self.device)
        mu_t = torch.zeros(num_envs, max_events, device=self.device)
        sigma_t = torch.ones(num_envs, max_events, device=self.device)
        active = torch.zeros(num_envs, max_events, dtype=torch.bool, device=self.device)

        # Count number of each event type
        n_jump = int(self.cfg.num_jumps)
        n_dip = int(self.cfg.num_dips)
        n_total = n_jump + n_dip
        if n_total == 0:
            return amp, mu_t, sigma_t, active

        if n_total > max_events:
            raise RuntimeError(f"Configured events exceed buffer capacity: n_total={n_total}, max_events={max_events}.")

        # Sample amplitudes: positive for jumps, negative for dips
        jump_amp = torch.empty(num_envs, n_jump, device=self.device).uniform_(*self.cfg.jump_amplitude_range_m)
        dip_amp = -torch.empty(num_envs, n_dip, device=self.device).uniform_(*self.cfg.dip_amplitude_range_m)
        amp_raw = torch.cat([jump_amp, dip_amp], dim=1)

        # Randomize event order when both types are present
        if n_jump > 0 and n_dip > 0:
            perm = torch.argsort(torch.rand(num_envs, n_total, device=self.device), dim=1)
            amp_raw = torch.gather(amp_raw, 1, perm)

        # Sample event center times: evenly-spaced baseline with random jitter.
        # This ensures events are distributed along the path with controlled randomness.
        t_min_cfg, t_max_cfg = self.cfg.event_time_range_s
        upper = torch.minimum(torch.full((num_envs,), t_max_cfg, device=self.device), path_end_time)
        lower = torch.minimum(torch.full((num_envs,), t_min_cfg, device=self.device), upper)
        path_duration = upper - lower

        # Create evenly-spaced time slots for events
        # Slot centers at (i + 0.5) / n_total for i in [0, n_total-1]
        slot_duration = path_duration / n_total
        slot_centers = (torch.arange(n_total, device=self.device, dtype=torch.float) + 0.5) / n_total
        base_times = lower.unsqueeze(1) + path_duration.unsqueeze(1) * slot_centers.unsqueeze(0)

        # Add random jitter within each slot (controlled by event_jitter_ratio)
        # Jitter range: +/- jitter_ratio * slot_duration, clamped to stay within [lower, upper]
        jitter_range = self.cfg.event_jitter_ratio * slot_duration
        jitter = (torch.rand(num_envs, n_total, device=self.device) * 2 - 1) * jitter_range.unsqueeze(1)
        mu_raw = torch.clamp(base_times + jitter, lower.unsqueeze(1), upper.unsqueeze(1))

        # Sample event widths (Gaussian standard deviations)
        sigma_raw = torch.empty(num_envs, n_total, device=self.device).uniform_(*self.cfg.event_sigma_s_range)
        sigma_raw = torch.clamp_min(sigma_raw, 1.0e-3)

        # Fill output buffers and mark active events
        amp[:, :n_total] = amp_raw
        mu_t[:, :n_total] = mu_raw
        sigma_t[:, :n_total] = sigma_raw
        active[:, :n_total] = True

        return amp, mu_t, sigma_t, active

    def _evaluate_z_profile(
        self,
        event_amp: torch.Tensor,
        event_mu_t: torch.Tensor,
        event_sigma_t: torch.Tensor,
        event_active_mask: torch.Tensor,
        t_query: torch.Tensor,
    ) -> torch.Tensor:
        # event tensors: (E, M), t_query: (E, Q)
        sigma = torch.clamp_min(event_sigma_t, 1.0e-3)
        diff = (t_query.unsqueeze(1) - event_mu_t.unsqueeze(2)) / sigma.unsqueeze(2)
        gauss = torch.exp(-0.5 * torch.square(diff))

        amp = event_amp * event_active_mask.to(event_amp.dtype)
        z_rel = torch.sum(amp.unsqueeze(2) * gauss, dim=1)
        return z_rel

    def _interpolate_vector(
        self, values: torch.Tensor, t_query: torch.Tensor, vertex_count: torch.Tensor
    ) -> torch.Tensor:
        # values: (E, K, D), t_query: (E, Q), vertex_count: (E,)
        sigma = t_query / self.cfg.path_dt
        idx_lo = torch.floor(sigma).to(torch.long)
        end_idx = (vertex_count - 1).unsqueeze(1)

        idx_lo = torch.clamp(idx_lo, min=0, max=self._k_max - 1)
        idx_lo = torch.minimum(idx_lo, end_idx)
        idx_hi = torch.minimum(idx_lo + 1, end_idx)

        alpha = sigma - idx_lo.to(torch.float)

        gather_lo = torch.gather(values, 1, idx_lo.unsqueeze(-1).expand(-1, -1, values.shape[-1]))
        gather_hi = torch.gather(values, 1, idx_hi.unsqueeze(-1).expand(-1, -1, values.shape[-1]))
        return gather_lo + alpha.unsqueeze(-1) * (gather_hi - gather_lo)

    def _interpolate_scalar(
        self, values: torch.Tensor, t_query: torch.Tensor, vertex_count: torch.Tensor
    ) -> torch.Tensor:
        # values: (E, K), t_query: (E, Q), vertex_count: (E,)
        sigma = t_query / self.cfg.path_dt
        idx_lo = torch.floor(sigma).to(torch.long)
        end_idx = (vertex_count - 1).unsqueeze(1)

        idx_lo = torch.clamp(idx_lo, min=0, max=self._k_max - 1)
        idx_lo = torch.minimum(idx_lo, end_idx)
        idx_hi = torch.minimum(idx_lo + 1, end_idx)

        alpha = sigma - idx_lo.to(torch.float)

        gather_lo = torch.gather(values, 1, idx_lo)
        gather_hi = torch.gather(values, 1, idx_hi)
        return gather_lo + alpha * (gather_hi - gather_lo)

    def _update_debug_path_points(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        vertex_count = self.path_vertex_count[env_ids]
        end_time = self.path_end_time[env_ids]

        debug_t = end_time.unsqueeze(1) * self._debug_alpha.unsqueeze(0)
        debug_xy = self._interpolate_vector(self.path_xy_w[env_ids], debug_t, vertex_count)
        debug_z_rel = self._evaluate_z_profile(
            self.event_amp[env_ids],
            self.event_mu_t[env_ids],
            self.event_sigma_t[env_ids],
            self.event_active_mask[env_ids],
            debug_t,
        )
        debug_z = self.path_base_height[env_ids].unsqueeze(1) + debug_z_rel

        self.path_debug_points_w[env_ids, :, :2] = debug_xy
        self.path_debug_points_w[env_ids, :, 2] = debug_z

    @staticmethod
    def _build_debug_line_colors(
        color_start: tuple[float, float, float, float],
        color_end: tuple[float, float, float, float],
        num_segments: int,
    ) -> list[list[float]]:
        if num_segments <= 1:
            return [list(color_start)]
        return [
            [
                (1.0 - alpha) * color_start[channel] + alpha * color_end[channel]
                for channel in range(4)
            ]
            for alpha in [idx / (num_segments - 1) for idx in range(num_segments)]
        ]


@configclass
class WaypointWindowCommandCfg(CommandTermCfg):
    """Configuration for waypoint-window time-playback command."""

    class_type: type = WaypointWindowCommand

    asset_name: str = MISSING

    num_waypoints: int = MISSING
    path_dt: float = MISSING
    waypoint_dt: float = MISSING

    speed_scale_range: tuple[float, float] = MISSING
    path_duration_s_range: tuple[float, float] = MISSING

    xy_speed_range_m_s: tuple[float, float] = MISSING
    xy_accel_max_m_s2: float = MISSING
    yaw_rate_max_rad_s: float = MISSING

    num_jumps: int = MISSING
    num_dips: int = MISSING
    path_base_height_range: tuple[float, float] = MISSING
    jump_amplitude_range_m: tuple[float, float] = MISSING
    dip_amplitude_range_m: tuple[float, float] = MISSING
    event_sigma_s_range: tuple[float, float] = MISSING
    event_time_range_s: tuple[float, float] = MISSING
    event_jitter_ratio: float = 0.4
    """Ratio of slot duration used for random jitter in event timing (default: 0.4).

    Events are placed at evenly-spaced time slots along the path, with random jitter
    applied to each slot. The jitter range is +/- event_jitter_ratio * slot_duration.
    A value of 0.0 means perfectly evenly-spaced events; a value of 0.5 means events
    can move anywhere within their assigned slot but not overlap into adjacent slots.
    """

    degenerate_eps: float = 1.0e-4
    debug_path_points: int = 32
    debug_vis_env_limit: int = 16
    debug_path_line_width: float = 2.0
    debug_path_line_color_start: tuple[float, float, float, float] = (1.0, 0.2, 0.2, 1.0)
    debug_path_line_color_end: tuple[float, float, float, float] = (1.0, 1.0, 0.1, 1.0)

    path_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/path_window",
        markers={
            "window": sim_utils.SphereCfg(
                radius=0.03,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.9, 0.1)),
            ),
        },
    )
