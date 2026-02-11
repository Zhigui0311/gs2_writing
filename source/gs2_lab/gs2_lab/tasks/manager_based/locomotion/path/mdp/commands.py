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
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TerrainPathRuleProvider:
    """Base interface for terrain/path co-rule sampling."""

    def __init__(self, cfg: "WindowedPathCommandCfg"):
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
        max_events = max(self.cfg.num_bumps + self.cfg.num_dips, 1)

        # Pre-allocate outputs with the "flat" default:
        # - zero signed amplitude => no vertical deviation
        # - zero event count => no active events
        # Any non-flat mode only needs to fill the first `req_events` slots per env.
        signed_amplitudes = torch.zeros(num_envs, max_events, device=device)
        event_centers = torch.zeros(num_envs, max_events, device=device)
        event_lengths = torch.ones(num_envs, max_events, device=device)
        num_events = torch.zeros(num_envs, dtype=torch.long, device=device)
        num_bumps = torch.zeros(num_envs, dtype=torch.long, device=device)
        num_dips = torch.zeros(num_envs, dtype=torch.long, device=device)
        shape_mode = torch.zeros(num_envs, dtype=torch.long, device=device)

        # Resolve vertical profile directly from configured event counts.
        # shape_mode convention:
        # 0: flat, 1: bump-only, 2: dip-only, 3: mixed (bump + dip).
        req_bumps = int(self.cfg.num_bumps)
        req_dips = int(self.cfg.num_dips)
        if req_bumps < 0 or req_dips < 0:
            raise ValueError(f"num_bumps/num_dips must be non-negative, got ({req_bumps}, {req_dips}).")

        if req_bumps > 0 and req_dips > 0:
            shape_mode_value = 3
        elif req_bumps > 0:
            shape_mode_value = 1
        elif req_dips > 0:
            shape_mode_value = 2
        else:
            shape_mode_value = 0

        req_events = req_bumps + req_dips
        if req_events > 0:
            if req_events > max_events:
                raise ValueError(
                    "Requested event count exceeds configured max events: "
                    f"requested={req_events}, max={max_events}."
                )

            # Fully parallel sampling across envs:
            # - centers: rejection sampling in batch (no per-env loop)
            # - lengths/amps: direct batched uniform draws
            centers = self._sample_event_centers(num_envs, req_events, device)
            lengths = torch.empty(num_envs, req_events, device=device).uniform_(*self.cfg.event_length_u_range)

            bump_amps = torch.empty(num_envs, req_bumps, device=device).uniform_(*self.cfg.bump_amplitude_range)
            dip_amps = -torch.empty(num_envs, req_dips, device=device).uniform_(*self.cfg.dip_amplitude_range)
            amps = torch.cat([bump_amps, dip_amps], dim=1)

            # Mixed case: randomize bump/dip slot assignment independently for each env.
            if req_bumps > 0 and req_dips > 0:
                perms = torch.argsort(torch.rand(num_envs, req_events, device=device), dim=1)
                amps = torch.gather(amps, dim=1, index=perms)

            signed_amplitudes[:, :req_events] = amps
            event_centers[:, :req_events] = centers
            event_lengths[:, :req_events] = lengths
            num_events.fill_(req_events)
            num_bumps.fill_(req_bumps)
            num_dips.fill_(req_dips)

        shape_mode.fill_(shape_mode_value)
        return {
            "signed_amplitudes": signed_amplitudes,
            "event_centers": event_centers,
            "event_lengths": event_lengths,
            "num_events": num_events,
            "num_bumps": num_bumps,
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

        # Rejection sampling with a finite retry budget:
        # 1) sample event centers uniformly in [u_min, u_max]
        # 2) sort per-env so adjacent differences are meaningful
        # 3) accept only envs whose every adjacent pair satisfies the minimum separation
        accepted = torch.zeros(num_envs, dtype=torch.bool, device=device)
        accepted_centers = torch.empty(num_envs, num_events, device=device)
        for _ in range(self.cfg.max_sampling_attempts):
            centers = torch.empty(num_envs, num_events, device=device).uniform_(u_min, u_max)
            centers, _ = torch.sort(centers, dim=1)
            valid = torch.all((centers[:, 1:] - centers[:, :-1]) >= self.cfg.event_min_separation_u, dim=1)
            update_mask = torch.logical_and(valid, ~accepted)
            if torch.any(update_mask):
                accepted_centers[update_mask] = centers[update_mask]
                accepted[update_mask] = True
            if torch.all(accepted):
                return accepted_centers

        # Deterministic fallback if random sampling with separation fails.
        fallback = torch.linspace(u_min, u_max, num_events + 2, device=device)[1:-1].unsqueeze(0).repeat(num_envs, 1)
        return torch.where(accepted.unsqueeze(1), accepted_centers, fallback)


class WindowedPathCommand(CommandTerm):
    """Generate a fixed-length path at reset and expose a future waypoint window."""

    cfg: "WindowedPathCommandCfg"

    def __init__(self, cfg: "WindowedPathCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

        if self.cfg.num_waypoints < 2:
            raise ValueError(f"Expected num_waypoints >= 2, got {self.cfg.num_waypoints}.")
        if self.cfg.num_path_samples < 4:
            raise ValueError(f"Expected num_path_samples >= 4, got {self.cfg.num_path_samples}.")
        if self.cfg.path_length_m <= 0.0:
            raise ValueError(f"Expected path_length_m > 0, got {self.cfg.path_length_m}.")
        if self.cfg.max_sampling_attempts < 1:
            raise ValueError(f"Expected max_sampling_attempts >= 1, got {self.cfg.max_sampling_attempts}.")
        if not (0.0 <= self.cfg.event_u_min < self.cfg.event_u_max <= 1.0):
            raise ValueError(
                f"Expected event_u_min < event_u_max in [0, 1], got ({self.cfg.event_u_min}, {self.cfg.event_u_max})."
            )
        if self.cfg.num_bumps < 0 or self.cfg.num_dips < 0:
            raise ValueError("Expected num_bumps and num_dips to be non-negative.")

        self._window_offsets_s = (
            torch.arange(self.cfg.num_waypoints, device=self.device, dtype=torch.float) * self.cfg.waypoint_spacing
        )
        self._path_sample_s_1d = torch.linspace(0.0, self.cfg.path_length_m, self.cfg.num_path_samples, device=self.device)
        self._path_u_1d = torch.linspace(0.0, 1.0, self.cfg.num_path_samples, device=self.device)
        self._dense_u_1d = torch.linspace(0.0, 1.0, self.cfg.num_dense_samples, device=self.device)

        self._sampling_half_extent_xy = self._compute_sampling_half_extent_xy()
        self._sampling_min_xy = -self._sampling_half_extent_xy
        self._sampling_max_xy = self._sampling_half_extent_xy

        max_diag = float(torch.linalg.norm(2.0 * self._sampling_half_extent_xy).item())
        if self.cfg.path_length_m > max_diag:
            raise ValueError(
                "Path length exceeds maximum diagonal span of the sampling region. "
                f"path_length_m={self.cfg.path_length_m}, max_diagonal={max_diag:.3f}."
            )

        self.command_buffer = torch.zeros(self.num_envs, self.cfg.num_waypoints * 3, device=self.device)

        # Env-local representation is the primary path storage.
        self.path_points_e = torch.zeros(self.num_envs, self.cfg.num_path_samples, 3, device=self.device)
        self.window_points_e = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)

        # World representation is maintained for debug visualization and logging convenience.
        self.path_points_w = torch.zeros(self.num_envs, self.cfg.num_path_samples, 3, device=self.device)
        self.window_points_w = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)

        self.path_s = self._path_sample_s_1d.unsqueeze(0).repeat(self.num_envs, 1)
        self.path_len = torch.full((self.num_envs,), self.cfg.path_length_m, device=self.device)

        self.s_curr = torch.zeros(self.num_envs, device=self.device)
        self.progress_delta = torch.zeros(self.num_envs, device=self.device)
        self.cross_track_error_xy = torch.zeros(self.num_envs, device=self.device)
        self.height_error = torch.zeros(self.num_envs, device=self.device)

        self.start_pose_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.end_pose_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.z_profile_params = torch.zeros(self.num_envs, 3, device=self.device)
        self.shape_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.bump_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.metrics["cross_track_error_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["progress"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["resample_fallbacks"] = torch.zeros(self.num_envs, device=self.device)

        # This provider is intentionally a class-level interface for future terrain/path co-rule integration.
        self.rule_provider: TerrainPathRuleProvider = FlatTerrainPathRuleProvider(cfg)

    def __str__(self) -> str:
        msg = "WindowedPathCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tWaypoints: {self.cfg.num_waypoints}, spacing: {self.cfg.waypoint_spacing} m\n"
        msg += f"\tPath length: {self.cfg.path_length_m} m\n"
        msg += f"\tSampling half extents xy: {tuple(self._sampling_half_extent_xy.tolist())}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    def _update_metrics(self):
        self.metrics["cross_track_error_xy"] += self.cross_track_error_xy
        self.metrics["height_error"] += self.height_error.abs()
        self.metrics["progress"] += self.progress_delta

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids_tensor = self._resolve_env_ids(env_ids)
        if env_ids_tensor.numel() == 0:
            return

        env_origins = self._env.scene.env_origins[env_ids_tensor]
        start_pos_w = self.robot.data.root_pos_w[env_ids_tensor, :3].clone()
        start_pos_e = start_pos_w - env_origins

        rules = self.rule_provider.sample(self._env, env_ids_tensor)
        signed_amp = rules["signed_amplitudes"]
        centers = rules["event_centers"]
        lengths = rules["event_lengths"]
        num_events = rules["num_events"]

        num_envs = env_ids_tensor.numel()
        span_xy = self._sampling_max_xy - self._sampling_min_xy
        control_xy = self._sampling_min_xy + torch.rand(num_envs, 2, device=self.device) * span_xy
        end_xy = self._sampling_min_xy + torch.rand(num_envs, 2, device=self.device) * span_xy

        dense_points_e = self._build_dense_bezier_points_batch(
            start_pos_e,
            control_xy,
            end_xy,
            signed_amp,
            centers,
            lengths,
            num_events,
        )
        path_points_e, path_len, valid_mask = self._resample_curve_to_path_samples_batch(dense_points_e)

        # We only require control/end samples to be within the env region.
        # Dense interpolated points are allowed to go out of region by design.
        fallback_mask = ~valid_mask
        if torch.any(fallback_mask):
            if not self.cfg.fail_safe_use_straight_path:
                failed_envs = env_ids_tensor[fallback_mask].tolist()
                raise RuntimeError(
                    "Path sampling failed due to degenerate curve length for env_ids="
                    f"{failed_envs[:8]}{'...' if len(failed_envs) > 8 else ''}."
                )
            fallback_points, fallback_len = self._build_straight_fallback_path_batch(
                start_pos_e[fallback_mask],
                signed_amp[fallback_mask],
                centers[fallback_mask],
                lengths[fallback_mask],
                num_events[fallback_mask],
            )
            path_points_e[fallback_mask] = fallback_points
            path_len[fallback_mask] = fallback_len

        self.path_points_e[env_ids_tensor] = path_points_e
        self.path_len[env_ids_tensor] = path_len
        self.path_s[env_ids_tensor] = self._path_u_1d.unsqueeze(0) * path_len.unsqueeze(1)
        self.end_pose_w[env_ids_tensor] = path_points_e[:, -1, :] + env_origins
        self.start_pose_w[env_ids_tensor] = start_pos_w

        has_event = num_events > 0
        self.z_profile_params[env_ids_tensor] = 0.0
        if torch.any(has_event):
            local_idx = torch.where(has_event)[0]
            target_env_ids = env_ids_tensor[local_idx]
            self.z_profile_params[target_env_ids, 0] = signed_amp[local_idx, 0]
            self.z_profile_params[target_env_ids, 1] = centers[local_idx, 0]
            self.z_profile_params[target_env_ids, 2] = lengths[local_idx, 0]

        self.shape_mode[env_ids_tensor] = rules["shape_mode"]
        self.bump_active[env_ids_tensor] = rules["num_bumps"] > 0

        if torch.any(fallback_mask):
            self.metrics["resample_fallbacks"][env_ids_tensor[fallback_mask]] += 1.0

        self.path_points_w[env_ids_tensor] = self.path_points_e[env_ids_tensor] + env_origins.unsqueeze(1)

        self.s_curr[env_ids_tensor] = 0.0
        self.progress_delta[env_ids_tensor] = 0.0
        self.cross_track_error_xy[env_ids_tensor] = 0.0
        self.height_error[env_ids_tensor] = 0.0

        # Ensure reset observations read fresh path commands immediately.
        self._update_command()

    def _update_command(self):
        env_origins = self._env.scene.env_origins
        root_pos_w = self.robot.data.root_pos_w[:, :3]
        root_pos_e = root_pos_w - env_origins
        root_quat_w = self.robot.data.root_quat_w

        self.path_points_w[:] = self.path_points_e + env_origins.unsqueeze(1)

        path_xy_e = self.path_points_e[:, :, :2]
        diff_xy_e = path_xy_e - root_pos_e[:, None, :2]
        sq_dist_xy = torch.sum(diff_xy_e**2, dim=-1)

        nearest_idx = torch.argmin(sq_dist_xy, dim=1)
        nearest_s = self.path_s.gather(1, nearest_idx.unsqueeze(1)).squeeze(1)
        nearest_s = torch.maximum(nearest_s, self.s_curr)

        self.progress_delta[:] = nearest_s - self.s_curr
        self.s_curr[:] = nearest_s

        nearest_pts_e = self.path_points_e[torch.arange(self.num_envs, device=self.device), nearest_idx]
        self.cross_track_error_xy[:] = torch.sqrt(
            sq_dist_xy.gather(1, nearest_idx.unsqueeze(1)).squeeze(1).clamp_min(1.0e-8)
        )
        self.height_error[:] = nearest_pts_e[:, 2] - root_pos_e[:, 2]

        future_s = self.s_curr.unsqueeze(1) + self._window_offsets_s.unsqueeze(0)
        future_s = torch.minimum(future_s, self.path_len.unsqueeze(1))

        self.window_points_e[:] = self._sample_path_points(future_s)
        self.window_points_w[:] = self.window_points_e + env_origins.unsqueeze(1)

        target_vec_e = self.window_points_e - root_pos_e.unsqueeze(1)
        target_vec_b = quat_apply_inverse(
            yaw_quat(root_quat_w).unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1).reshape(-1, 4),
            target_vec_e.reshape(-1, 3),
        ).reshape(self.num_envs, self.cfg.num_waypoints, 3)

        self.command_buffer[:] = target_vec_b.reshape(self.num_envs, -1)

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

        env_id = 0
        path_pts = self.path_points_w[env_id]
        window_pts = self.window_points_w[env_id]

        points = torch.cat([path_pts, window_pts], dim=0)
        marker_indices = torch.cat(
            [
                torch.zeros(path_pts.shape[0], dtype=torch.long, device=self.device),
                torch.ones(window_pts.shape[0], dtype=torch.long, device=self.device),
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


    def _build_dense_bezier_points_batch(
        self,
        start_pos_e: torch.Tensor,
        control_xy: torch.Tensor,
        end_xy: torch.Tensor,
        signed_amplitudes: torch.Tensor,
        event_centers: torch.Tensor,
        event_lengths: torch.Tensor,
        num_events: torch.Tensor,
    ) -> torch.Tensor:
        dense_u = self._dense_u_1d
        one_minus_u = 1.0 - dense_u
        coeff0 = (one_minus_u**2).view(1, -1, 1)
        coeff1 = (2.0 * one_minus_u * dense_u).view(1, -1, 1)
        coeff2 = (dense_u**2).view(1, -1, 1)

        start_xy = start_pos_e[:, :2]
        dense_xy = coeff0 * start_xy.unsqueeze(1) + coeff1 * control_xy.unsqueeze(1) + coeff2 * end_xy.unsqueeze(1)

        dense_z_rel = self._compute_z_rel_profile_batch(
            signed_amplitudes, event_centers, event_lengths, num_events, dense_u
        )
        dense_z = start_pos_e[:, 2:3] + dense_z_rel
        return torch.cat([dense_xy, dense_z.unsqueeze(-1)], dim=2)

    def _compute_z_rel_profile_batch(
        self,
        signed_amplitudes: torch.Tensor,
        event_centers: torch.Tensor,
        event_lengths: torch.Tensor,
        num_events: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        num_envs = signed_amplitudes.shape[0]
        max_events = signed_amplitudes.shape[1]
        if max_events == 0:
            return torch.zeros(num_envs, u.shape[0], device=self.device)

        center = event_centers.unsqueeze(-1)
        length = event_lengths.unsqueeze(-1).clamp_min(1.0e-4)
        signed_amp = signed_amplitudes.unsqueeze(-1)

        t = (u.view(1, 1, -1) - center) / (0.5 * length)
        inside = (t.abs() <= 1.0).to(u.dtype)
        cosine_bump = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp(t, -1.0, 1.0)))

        event_mask = (torch.arange(max_events, device=self.device).unsqueeze(0) < num_events.unsqueeze(1)).to(u.dtype)
        weighted = signed_amp * inside * cosine_bump * event_mask.unsqueeze(-1)
        return torch.sum(weighted, dim=1)

    def _resample_curve_to_path_samples_batch(self, dense_points_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dense_xy = dense_points_e[:, :, :2]
        seg_len = torch.linalg.norm(dense_xy[:, 1:] - dense_xy[:, :-1], dim=-1)
        cum_len = torch.cat([torch.zeros(seg_len.shape[0], 1, device=self.device), torch.cumsum(seg_len, dim=1)], dim=1)

        total_len = cum_len[:, -1]
        valid = torch.isfinite(total_len) & (total_len >= 1.0e-4)
        safe_len = torch.where(valid, total_len, torch.ones_like(total_len))
        s_query = self._path_u_1d.unsqueeze(0) * safe_len.unsqueeze(1)

        idx_hi = torch.searchsorted(cum_len, s_query, right=False)
        idx_hi = torch.clamp(idx_hi, 1, dense_points_e.shape[1] - 1)
        idx_lo = idx_hi - 1

        s_lo = torch.gather(cum_len, 1, idx_lo)
        s_hi = torch.gather(cum_len, 1, idx_hi)
        alpha = (s_query - s_lo) / (s_hi - s_lo).clamp_min(1.0e-6)

        gather_lo = idx_lo.unsqueeze(-1).expand(-1, -1, 3)
        gather_hi = idx_hi.unsqueeze(-1).expand(-1, -1, 3)
        pts_lo = torch.gather(dense_points_e, 1, gather_lo)
        pts_hi = torch.gather(dense_points_e, 1, gather_hi)
        fixed_path = pts_lo + alpha.unsqueeze(-1) * (pts_hi - pts_lo)
        return fixed_path, total_len, valid

    def _build_straight_fallback_path_batch(
        self,
        start_pos_e: torch.Tensor,
        signed_amplitudes: torch.Tensor,
        event_centers: torch.Tensor,
        event_lengths: torch.Tensor,
        num_events: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = 1.0e-3
        x_min = self._sampling_min_xy[0] + eps
        x_max = self._sampling_max_xy[0] - eps
        y_min = self._sampling_min_xy[1] + eps
        y_max = self._sampling_max_xy[1] - eps

        start_xy = torch.clamp(start_pos_e[:, :2], self._sampling_min_xy + eps, self._sampling_max_xy - eps)

        dirs = torch.tensor(
            [
                [1.0, 0.0],
                [-1.0, 0.0],
                [0.0, 1.0],
                [0.0, -1.0],
                [1.0, 1.0],
                [1.0, -1.0],
                [-1.0, 1.0],
                [-1.0, -1.0],
            ],
            device=self.device,
        )
        dirs = dirs / torch.linalg.norm(dirs, dim=1, keepdim=True)

        p = start_xy.unsqueeze(1)
        d = dirs.unsqueeze(0).expand(start_xy.shape[0], -1, -1)
        inf = torch.full((start_xy.shape[0], dirs.shape[0]), float("inf"), device=self.device)

        px = p[:, :, 0]
        py = p[:, :, 1]
        dx = d[:, :, 0]
        dy = d[:, :, 1]

        x_parallel = dx.abs() < 1.0e-9
        y_parallel = dy.abs() < 1.0e-9
        x_inside = torch.logical_and(px >= x_min, px <= x_max)
        y_inside = torch.logical_and(py >= y_min, py <= y_max)

        tx1 = torch.where(x_parallel, -inf, (x_min - px) / dx)
        tx2 = torch.where(x_parallel, inf, (x_max - px) / dx)
        ty1 = torch.where(y_parallel, -inf, (y_min - py) / dy)
        ty2 = torch.where(y_parallel, inf, (y_max - py) / dy)

        tx_low = torch.minimum(tx1, tx2)
        tx_high = torch.maximum(tx1, tx2)
        ty_low = torch.minimum(ty1, ty2)
        ty_high = torch.maximum(ty1, ty2)

        t_enter = torch.maximum(tx_low, ty_low)
        t_exit = torch.minimum(tx_high, ty_high)

        valid_axis = torch.logical_and(torch.logical_or(~x_parallel, x_inside), torch.logical_or(~y_parallel, y_inside))
        valid_interval = torch.logical_and(valid_axis, t_enter <= t_exit)
        corridor_len = torch.where(valid_interval, t_exit - t_enter, torch.full_like(t_exit, -float("inf")))

        best_idx = torch.argmax(corridor_len, dim=1)
        batch_ids = torch.arange(start_xy.shape[0], device=self.device)
        best_len = corridor_len[batch_ids, best_idx]
        if torch.any(best_len < self.cfg.path_length_m):
            min_len = float(torch.min(best_len).item())
            raise RuntimeError(
                "Fallback path construction failed because the sampling region cannot host the configured path length. "
                f"required={self.cfg.path_length_m}, min_available={min_len:.3f}"
            )

        best_dir = dirs[best_idx]
        best_enter = t_enter[batch_ids, best_idx]
        best_exit = t_exit[batch_ids, best_idx]

        p0_xy = start_xy + best_enter.unsqueeze(1) * best_dir
        p1_xy = start_xy + best_exit.unsqueeze(1) * best_dir

        dense_u = self._dense_u_1d
        dense_xy = p0_xy.unsqueeze(1) + dense_u.view(1, -1, 1) * (p1_xy - p0_xy).unsqueeze(1)

        dense_z_rel = self._compute_z_rel_profile_batch(
            signed_amplitudes, event_centers, event_lengths, num_events, dense_u
        )
        dense_z = start_pos_e[:, 2:3] + dense_z_rel
        dense_points_e = torch.cat([dense_xy, dense_z.unsqueeze(-1)], dim=2)

        fixed_path, total_len, valid = self._resample_curve_to_path_samples_batch(dense_points_e)
        if not torch.all(valid):
            raise RuntimeError("Fallback path resampling unexpectedly failed.")
        return fixed_path, total_len

    def _sample_path_points(self, s_query: torch.Tensor) -> torch.Tensor:
        safe_len = self.path_len.clamp_min(1.0e-6).unsqueeze(1)
        idx_float = (s_query / safe_len) * (self.cfg.num_path_samples - 1)
        idx_lo = torch.floor(idx_float).to(torch.long)
        idx_lo = torch.clamp(idx_lo, 0, self.cfg.num_path_samples - 1)
        idx_hi = torch.clamp(idx_lo + 1, 0, self.cfg.num_path_samples - 1)
        alpha = (idx_float - idx_lo.to(torch.float)).unsqueeze(-1)

        env_ids = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
        points_lo = self.path_points_e[env_ids, idx_lo]
        points_hi = self.path_points_e[env_ids, idx_hi]
        return points_lo + alpha * (points_hi - points_lo)


@configclass
class WindowedPathCommandCfg(CommandTermCfg):
    """Configuration for windowed path command."""

    class_type: type = WindowedPathCommand

    asset_name: str = MISSING

    num_waypoints: int = 12
    waypoint_spacing: float = 0.10

    path_length_m: float = 6.0
    num_path_samples: int = 301
    num_dense_samples: int = 241

    max_sampling_attempts: int = 64
    fail_safe_use_straight_path: bool = True

    num_bumps: int = 0
    num_dips: int = 0

    bump_amplitude_range: tuple[float, float] = (0.08, 0.20)
    dip_amplitude_range: tuple[float, float] = (0.05, 0.14)
    event_length_u_range: tuple[float, float] = (0.15, 0.35)

    event_u_min: float = 0.2
    event_u_max: float = 0.8
    event_min_separation_u: float = 0.15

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
