# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command terms for path-conditioned locomotion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from .cfg import WaypointWindowBaseCommandCfg


class WaypointWindowBaseCommand(CommandTerm):
    """Time-playback waypoint-window command implementation (Phase B)."""

    cfg: WaypointWindowBaseCommandCfg
    _PROGRESS_BACKWARD_WINDOW_M: float = 0.25
    _PROGRESS_FORWARD_WINDOW_M: float = 1.20
    _MAX_STEP_PROGRESS_M: float = 0.15

    def __init__(self, cfg: WaypointWindowBaseCommandCfg, env: ManagerBasedRLEnv):
        self._line_draw = None
        if cfg.debug_vis:
            import isaacsim.util.debug_draw._debug_draw as omni_debug_draw

            self._line_draw = omni_debug_draw.acquire_debug_draw_interface()
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self._validate_cfg()
        self._init_strategy_runtime()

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

        max_events = max(self._get_max_events(), 1)

        self.command_buffer = torch.zeros(self.num_envs, self.cfg.num_waypoints * 3, device=self.device)
        self.waypoint_window = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)
        self.window_times = torch.zeros(self.num_envs, self.cfg.num_waypoints, device=self.device)
        self.window_points_w = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)

        self.path_xy_w = torch.zeros(self.num_envs, self._k_max, 2, device=self.device)
        self.path_z_w = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.path_base_z_w = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.terrain_z_w = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.terrain_hit_mask = torch.zeros(self.num_envs, self._k_max, dtype=torch.bool, device=self.device)
        self.path_points_w = torch.zeros(self.num_envs, self._k_max, 3, device=self.device)
        self.path_arc_s = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.path_arc_s_xy = torch.zeros(self.num_envs, self._k_max, device=self.device)
        self.path_valid_mask = torch.zeros(self.num_envs, self._k_max, dtype=torch.bool, device=self.device)

        self.path_time_ref = torch.zeros(self.num_envs, device=self.device)
        self.path_duration = torch.zeros(self.num_envs, device=self.device)
        self.path_end_time = torch.zeros(self.num_envs, device=self.device)
        self.path_total_s = torch.zeros(self.num_envs, device=self.device)
        self.path_total_s_xy = torch.zeros(self.num_envs, device=self.device)
        self.path_vertex_count = torch.full((self.num_envs,), 2, dtype=torch.long, device=self.device)
        self.just_resampled_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.speed_scale = torch.zeros(self.num_envs, device=self.device)

        self.event_amp = torch.zeros(self.num_envs, max_events, device=self.device)
        self.event_mu_t = torch.zeros(self.num_envs, max_events, device=self.device)
        self.event_sigma_t = torch.ones(self.num_envs, max_events, device=self.device)
        self.event_active_mask = torch.zeros(self.num_envs, max_events, dtype=torch.bool, device=self.device)

        self.progress_delta = torch.zeros(self.num_envs, device=self.device)
        self.progress_s_xy_prev = torch.zeros(self.num_envs, device=self.device)
        self.e_xy = torch.zeros(self.num_envs, device=self.device)
        self.e_z = torch.zeros(self.num_envs, device=self.device)
        self.terrain_raycast_miss_ratio = torch.zeros(self.num_envs, device=self.device)

        self.tangent_dir_c = torch.zeros(self.num_envs, 2, device=self.device)
        self.degenerate_path = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        self.path_debug_points_w = torch.zeros(self.num_envs, self.cfg.debug_path_points, 3, device=self.device)

        self.metrics["e_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["e_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_time_ref"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["progress_delta"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["terrain_raycast_miss_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self._init_strategy_state()

    def __str__(self) -> str:
        msg = f"{self.__class__.__name__}:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tNum waypoints: {self.cfg.num_waypoints}, waypoint_dt: {self.cfg.waypoint_dt}\n"
        msg += f"\tPath dt: {self.cfg.path_dt}, K_max: {self._k_max}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    def _get_max_events(self) -> int:
        """Return number of event slots needed by subclass strategy."""
        raise NotImplementedError

    def _compute_z_profile_for_resample(
        self,
        num_envs: int,
        env_ids_tensor: torch.Tensor,
        end_time: torch.Tensor,
        path_xy: torch.Tensor,
        terrain_z: torch.Tensor,
        terrain_hit_mask: torch.Tensor,
        valid_vertices: torch.Tensor,
        end_index: torch.Tensor,
        path_arc_s_xy: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """Compute strategy-specific z profile and event parameters during resample."""
        raise NotImplementedError

    def _validate_cfg_strategy(self):
        """Validate strategy-specific cfg fields in subclass."""
        raise NotImplementedError

    def _init_strategy_runtime(self):
        """Initialize subclass runtime dependencies."""

    def _init_strategy_state(self):
        """Initialize subclass-specific buffers and metrics."""

    def _commit_strategy_state(self, env_ids_tensor: torch.Tensor, strategy_state: dict[str, torch.Tensor]):
        """Commit subclass-specific buffers during resample."""
        del env_ids_tensor, strategy_state

    def _update_strategy_metrics(self):
        """Update subclass-specific metrics."""

    def _append_strategy_finite_mask(self, finite_env_mask: torch.Tensor) -> torch.Tensor:
        """Append subclass-specific finite checks."""
        return finite_env_mask

    def _before_update_command(self):
        """Hook called at the beginning of update command."""

    def _after_update_command(self):
        """Hook called at the end of update command."""

    def _query_terrain_profile_for_resample(
        self,
        path_xy: torch.Tensor,
        valid_vertices: torch.Tensor,
        end_index: torch.Tensor,
        env_ids_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return terrain profile for current path vertices.

        Base behavior uses a flat fallback (env-origin z) without raycast.
        """
        del path_xy
        env_origin_z = self._env.scene.env_origins[env_ids_tensor, 2]
        terrain_z = env_origin_z.unsqueeze(1).expand(-1, self._k_max).clone()
        hit_mask = valid_vertices.clone()
        miss_ratio = torch.zeros(env_ids_tensor.numel(), device=self.device)

        end_z = torch.gather(terrain_z, 1, end_index.unsqueeze(1))
        terrain_z = torch.where(valid_vertices, terrain_z, end_z)
        end_hit = torch.gather(hit_mask, 1, end_index.unsqueeze(1))
        hit_mask = torch.where(valid_vertices, hit_mask, end_hit)
        return terrain_z, hit_mask, miss_ratio

    def get_reference_base_z_now(self, tau: torch.Tensor) -> torch.Tensor:
        """Get strategy reference base z for given path time."""
        return self._interpolate_scalar(self.path_base_z_w, tau.unsqueeze(1), self.path_vertex_count).squeeze(1)

    def _update_metrics(self):
        self.metrics["e_xy"] += self.e_xy
        self.metrics["e_z"] += self.e_z.abs()
        self.metrics["progress_delta"] += self.progress_delta
        self.metrics["terrain_raycast_miss_ratio"] += self.terrain_raycast_miss_ratio
        self.terrain_raycast_miss_ratio.zero_()
        self._update_strategy_metrics()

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
        valid_vertices = self._vertex_indices.unsqueeze(0) <= end_index.unsqueeze(1)

        terrain_z, terrain_hit_mask, terrain_miss_ratio = self._query_terrain_profile_for_resample(
            path_xy, valid_vertices, end_index, env_ids_tensor
        )

        dxy = path_xy[:, 1:, :] - path_xy[:, :-1, :]
        seg_len_xy = torch.linalg.norm(dxy, dim=2)
        seg_len_xy = torch.where(valid_steps, seg_len_xy, torch.zeros_like(seg_len_xy))
        path_arc_s_xy = torch.zeros(num_envs, self._k_max, device=self.device)
        path_arc_s_xy[:, 1:] = torch.cumsum(seg_len_xy, dim=1)

        (
            path_base_z,
            event_amp,
            event_mu_t,
            event_sigma_t,
            event_active_mask,
            strategy_state,
        ) = self._compute_z_profile_for_resample(
            num_envs=num_envs,
            env_ids_tensor=env_ids_tensor,
            end_time=end_time,
            path_xy=path_xy,
            terrain_z=terrain_z,
            terrain_hit_mask=terrain_hit_mask,
            valid_vertices=valid_vertices,
            end_index=end_index,
            path_arc_s_xy=path_arc_s_xy,
        )

        vertex_times = self._vertex_times.unsqueeze(0).expand(num_envs, -1)
        z_rel_vertices = self._evaluate_z_profile(event_amp, event_mu_t, event_sigma_t, event_active_mask, vertex_times)
        path_z = path_base_z + z_rel_vertices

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
        path_total_s_xy = torch.gather(path_arc_s_xy, 1, end_index.unsqueeze(1)).squeeze(1)

        # Commit caches.
        self.speed_scale[env_ids_tensor] = speed_scale
        self.path_duration[env_ids_tensor] = end_time
        self.path_vertex_count[env_ids_tensor] = vertex_count
        self.path_end_time[env_ids_tensor] = end_time

        self.event_amp[env_ids_tensor] = event_amp
        self.event_mu_t[env_ids_tensor] = event_mu_t
        self.event_sigma_t[env_ids_tensor] = event_sigma_t
        self.event_active_mask[env_ids_tensor] = event_active_mask
        self.terrain_raycast_miss_ratio[env_ids_tensor] = terrain_miss_ratio
        self._commit_strategy_state(env_ids_tensor, strategy_state)

        self.path_xy_w[env_ids_tensor] = path_xy
        self.path_z_w[env_ids_tensor] = path_z
        self.path_base_z_w[env_ids_tensor] = path_base_z
        self.terrain_z_w[env_ids_tensor] = terrain_z
        self.terrain_hit_mask[env_ids_tensor] = terrain_hit_mask
        self.path_points_w[env_ids_tensor] = path_points
        self.path_arc_s[env_ids_tensor] = path_arc_s
        self.path_arc_s_xy[env_ids_tensor] = path_arc_s_xy
        self.path_valid_mask[env_ids_tensor] = valid_vertices
        self.path_total_s[env_ids_tensor] = path_total_s
        self.path_total_s_xy[env_ids_tensor] = path_total_s_xy

        self.path_time_ref[env_ids_tensor] = 0.0
        self.progress_delta[env_ids_tensor] = 0.0
        self.progress_s_xy_prev[env_ids_tensor] = 0.0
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
        self._before_update_command()
        dt = float(self._env.step_dt)

        tau_prev = self.path_time_ref.clone()
        tau_candidate = torch.minimum(tau_prev + self.speed_scale * dt, self.path_end_time)
        tau_new = torch.where(self.just_resampled_mask, tau_prev, tau_candidate)

        root_xy = self.robot.data.root_pos_w[:, :2]
        s_proj_xy_now = self._project_root_xy_to_path_arc_s(
            root_xy=root_xy,
            path_xy=self.path_xy_w,
            path_arc_s_xy=self.path_arc_s_xy,
            vertex_count=self.path_vertex_count,
            prev_s_xy=self.progress_s_xy_prev,
        )
        raw_delta = s_proj_xy_now - self.progress_s_xy_prev
        self.progress_delta[:] = torch.clamp(torch.clamp_min(raw_delta, 0.0), max=self._MAX_STEP_PROGRESS_M)
        self.progress_delta[self.just_resampled_mask] = 0.0
        self.progress_s_xy_prev[:] = s_proj_xy_now
        self.path_time_ref[:] = tau_new

        self._refresh_command_buffers(torch.arange(self.num_envs, device=self.device, dtype=torch.long))
        self.just_resampled_mask[:] = False

        finite_env_mask = torch.isfinite(self.command_buffer).all(dim=1)
        finite_env_mask &= torch.isfinite(self.path_time_ref)
        finite_env_mask &= torch.isfinite(self.progress_delta)
        finite_env_mask &= torch.isfinite(self.e_xy)
        finite_env_mask &= torch.isfinite(self.e_z)
        finite_env_mask &= torch.isfinite(self.path_base_z_w).all(dim=1)
        finite_env_mask &= torch.isfinite(self.terrain_z_w).all(dim=1)
        finite_env_mask &= torch.isfinite(self.terrain_raycast_miss_ratio)
        finite_env_mask &= torch.isfinite(self.path_arc_s_xy).all(dim=1)
        finite_env_mask &= torch.isfinite(self.path_total_s_xy)
        finite_env_mask &= torch.isfinite(self.progress_s_xy_prev)
        finite_env_mask = self._append_strategy_finite_mask(finite_env_mask)

        if not torch.all(finite_env_mask):
            invalid_env_ids = torch.nonzero(~finite_env_mask, as_tuple=False).squeeze(-1)
            raise RuntimeError(
                "Non-finite values detected in waypoint command update. "
                f"invalid_env_count={int(invalid_env_ids.numel())}, "
                f"invalid_env_ids={invalid_env_ids.tolist()[:32]}"
            )
        self._after_update_command()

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
        window_z = self._interpolate_scalar(self.path_z_w[env_ids], window_times, path_vertex_count)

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

        self._validate_cfg_strategy()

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

    def _project_root_xy_to_path_arc_s(
        self,
        root_xy: torch.Tensor,
        path_xy: torch.Tensor,
        path_arc_s_xy: torch.Tensor,
        vertex_count: torch.Tensor,
        prev_s_xy: torch.Tensor,
    ) -> torch.Tensor:
        # Segment endpoints: (E, K-1, 2)
        p0 = path_xy[:, :-1, :]
        p1 = path_xy[:, 1:, :]
        seg = p1 - p0

        # Nearest-point projection factor on each segment.
        rel = root_xy.unsqueeze(1) - p0
        seg_len_sq = torch.clamp_min(torch.sum(seg * seg, dim=2), 1.0e-6)
        proj_u = torch.clamp(torch.sum(rel * seg, dim=2) / seg_len_sq, min=0.0, max=1.0)
        proj_points = p0 + proj_u.unsqueeze(2) * seg
        dist_sq = torch.sum((root_xy.unsqueeze(1) - proj_points) ** 2, dim=2)

        # Keep only valid segments and those inside local arc-length window.
        seg_idx = torch.arange(self._k_max - 1, device=self.device, dtype=torch.long).unsqueeze(0)
        valid_seg = seg_idx < (vertex_count - 1).unsqueeze(1)

        seg_s_start = path_arc_s_xy[:, :-1]
        seg_len = torch.sqrt(seg_len_sq)
        seg_s_end = seg_s_start + seg_len

        lower = torch.clamp_min(prev_s_xy - self._PROGRESS_BACKWARD_WINDOW_M, 0.0)
        upper = torch.minimum(prev_s_xy + self._PROGRESS_FORWARD_WINDOW_M, self.path_total_s_xy)
        in_window = (seg_s_end >= lower.unsqueeze(1)) & (seg_s_start <= upper.unsqueeze(1))

        masked_dist_sq = torch.where(valid_seg & in_window, dist_sq, torch.full_like(dist_sq, float("inf")))
        has_window_candidate = torch.isfinite(masked_dist_sq).any(dim=1)

        # Fallback to nearest valid segment when window has no candidate.
        fallback_dist_sq = torch.where(valid_seg, dist_sq, torch.full_like(dist_sq, float("inf")))
        final_dist_sq = torch.where(has_window_candidate.unsqueeze(1), masked_dist_sq, fallback_dist_sq)

        closest_idx = torch.argmin(final_dist_sq, dim=1)
        closest_u = proj_u.gather(1, closest_idx.unsqueeze(1)).squeeze(1)
        closest_s_start = seg_s_start.gather(1, closest_idx.unsqueeze(1)).squeeze(1)
        closest_seg_len = seg_len.gather(1, closest_idx.unsqueeze(1)).squeeze(1)
        s_proj = closest_s_start + closest_u * closest_seg_len
        return torch.minimum(torch.clamp_min(s_proj, 0.0), self.path_total_s_xy)

    def _update_debug_path_points(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        vertex_count = self.path_vertex_count[env_ids]
        end_time = self.path_end_time[env_ids]

        debug_t = end_time.unsqueeze(1) * self._debug_alpha.unsqueeze(0)
        debug_xy = self._interpolate_vector(self.path_xy_w[env_ids], debug_t, vertex_count)
        debug_z = self._interpolate_scalar(self.path_z_w[env_ids], debug_t, vertex_count)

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
