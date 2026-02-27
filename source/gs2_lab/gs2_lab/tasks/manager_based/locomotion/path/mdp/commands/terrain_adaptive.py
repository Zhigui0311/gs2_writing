# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain-adaptive waypoint command."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from .base import WaypointWindowBaseCommand
from .cfg import WaypointWindowTerrainAdaptiveCommandCfg


def _smooth_and_limit(z_raw: torch.Tensor, kernel: tuple[float, float, float], passes: int, max_dz: float) -> torch.Tensor:
    """Apply temporal smoothing and per-step dz clipping on path z."""
    z_out = z_raw
    if passes > 0:
        weight = torch.tensor(kernel, device=z_raw.device, dtype=z_raw.dtype)
        weight = weight / torch.clamp_min(weight.sum(), 1.0e-8)
        weight = weight.view(1, 1, 3)
        for _ in range(passes):
            z_padded = F.pad(z_out.unsqueeze(1), (1, 1), mode="replicate")
            z_out = F.conv1d(z_padded, weight).squeeze(1)

    z_limited = z_out.clone()
    for k in range(z_limited.shape[1] - 1):
        delta = z_limited[:, k + 1] - z_limited[:, k]
        delta = torch.clamp(delta, min=-max_dz, max=max_dz)
        z_limited[:, k + 1] = z_limited[:, k] + delta
    return z_limited


def _apply_single_gap_event(
    terrain_hit_mask: torch.Tensor,
    valid_vertices: torch.Tensor,
    end_index: torch.Tensor,
    path_arc_s: torch.Tensor,
    path_end_time: torch.Tensor,
    cfg: WaypointWindowTerrainAdaptiveCommandCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detect first valid gap segment and generate one positive Gaussian jump event."""
    num_envs = terrain_hit_mask.shape[0]
    amp = torch.zeros(num_envs, 1, device=terrain_hit_mask.device)
    mu_t = torch.zeros(num_envs, 1, device=terrain_hit_mask.device)
    sigma_t = torch.ones(num_envs, 1, device=terrain_hit_mask.device)
    active = torch.zeros(num_envs, 1, dtype=torch.bool, device=terrain_hit_mask.device)

    gap_mask = (~terrain_hit_mask) & valid_vertices
    has_gap = torch.any(gap_mask, dim=1)

    k_max = terrain_hit_mask.shape[1]
    vertex_ids = torch.arange(k_max, device=terrain_hit_mask.device).unsqueeze(0).expand(num_envs, -1)

    start_idx = torch.argmax(gap_mask.to(torch.long), dim=1)
    start_idx = torch.where(has_gap, start_idx, end_index)

    end_candidate_mask = (~gap_mask) & valid_vertices & (vertex_ids > start_idx.unsqueeze(1))
    has_end = torch.any(end_candidate_mask, dim=1)
    end_idx = torch.argmax(end_candidate_mask.to(torch.long), dim=1)
    end_idx = torch.where(has_end, end_idx, end_index)

    gap_s_start = torch.gather(path_arc_s, 1, start_idx.unsqueeze(1)).squeeze(1)
    gap_s_end = torch.gather(path_arc_s, 1, end_idx.unsqueeze(1)).squeeze(1)
    gap_width = torch.clamp_min(gap_s_end - gap_s_start, 0.0)
    valid_gap = has_gap & (gap_width >= cfg.gap_min_width_m)

    mu = 0.5 * (start_idx.to(torch.float) + end_idx.to(torch.float)) * cfg.path_dt
    margin = torch.full_like(mu, cfg.gap_event_time_margin_s)
    mu_lower = torch.minimum(margin, path_end_time)
    mu_upper = torch.maximum(path_end_time - cfg.gap_event_time_margin_s, mu_lower)
    mu = torch.minimum(torch.maximum(mu, mu_lower), mu_upper)
    mu_default = torch.clamp(path_end_time * 0.5, min=0.0)
    mu = torch.where(valid_gap, mu, mu_default)

    amp_raw = cfg.gap_jump_amp_scale * gap_width + cfg.gap_jump_amp_bias_m
    amp_slot = torch.clamp(amp_raw, min=cfg.gap_jump_amp_clamp_m[0], max=cfg.gap_jump_amp_clamp_m[1])
    amp_slot = torch.where(valid_gap, amp_slot, torch.zeros_like(amp_slot))

    gap_dt = torch.clamp_min(end_idx.to(torch.float) - start_idx.to(torch.float), 0.0) * cfg.path_dt
    sigma_raw = cfg.gap_jump_sigma_scale * gap_dt
    sigma_slot = torch.clamp(sigma_raw, min=cfg.gap_jump_sigma_clamp_s[0], max=cfg.gap_jump_sigma_clamp_s[1])
    sigma_default = torch.full_like(sigma_slot, cfg.gap_jump_sigma_clamp_s[0])
    sigma_slot = torch.where(valid_gap, sigma_slot, sigma_default)

    amp[:, 0] = amp_slot
    mu_t[:, 0] = mu
    sigma_t[:, 0] = sigma_slot
    active[:, 0] = valid_gap
    return amp, mu_t, sigma_t, active, has_gap, valid_gap, gap_width


def _detect_single_ring_event_from_height(
    terrain_z: torch.Tensor,
    terrain_z_trend: torch.Tensor,
    terrain_hit_mask: torch.Tensor,
    valid_vertices: torch.Tensor,
    end_index: torch.Tensor,
    path_arc_s: torch.Tensor,
    path_end_time: torch.Tensor,
    cfg: WaypointWindowTerrainAdaptiveCommandCfg,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Detect first ring-like bump segment from terrain height residual and build one jump event."""
    num_envs = terrain_z.shape[0]
    amp = torch.zeros(num_envs, 1, device=terrain_z.device)
    mu_t = torch.zeros(num_envs, 1, device=terrain_z.device)
    sigma_t = torch.ones(num_envs, 1, device=terrain_z.device)
    active = torch.zeros(num_envs, 1, dtype=torch.bool, device=terrain_z.device)
    ring_segment_mask = torch.zeros_like(valid_vertices, dtype=torch.bool)

    if not cfg.ring_event_enabled:
        ring_detected = torch.zeros(num_envs, dtype=torch.bool, device=terrain_z.device)
        ring_valid = torch.zeros(num_envs, dtype=torch.bool, device=terrain_z.device)
        ring_width = torch.zeros(num_envs, device=terrain_z.device)
        ring_start_idx = end_index.clone()
        ring_end_idx = end_index.clone()
        return (
            amp,
            mu_t,
            sigma_t,
            active,
            ring_detected,
            ring_valid,
            ring_width,
            ring_segment_mask,
            ring_start_idx,
            ring_end_idx,
        )

    k_max = terrain_z.shape[1]
    vertex_ids = torch.arange(k_max, device=terrain_z.device).unsqueeze(0).expand(num_envs, -1)
    hit_valid_mask = terrain_hit_mask & valid_vertices
    z_residual = torch.where(hit_valid_mask, terrain_z - terrain_z_trend, torch.zeros_like(terrain_z))
    ring_candidate_mask = hit_valid_mask & (z_residual >= cfg.ring_detect_height_min_m)
    ring_detected = torch.any(ring_candidate_mask, dim=1)

    start_idx = torch.argmax(ring_candidate_mask.to(torch.long), dim=1)
    start_idx = torch.where(ring_detected, start_idx, end_index)

    end_candidate_mask = (~ring_candidate_mask) & hit_valid_mask & (vertex_ids > start_idx.unsqueeze(1))
    has_end = torch.any(end_candidate_mask, dim=1)
    end_idx = torch.argmax(end_candidate_mask.to(torch.long), dim=1)
    end_idx = torch.where(has_end, end_idx, end_index)

    ring_s_start = torch.gather(path_arc_s, 1, start_idx.unsqueeze(1)).squeeze(1)
    ring_s_end = torch.gather(path_arc_s, 1, end_idx.unsqueeze(1)).squeeze(1)
    ring_width = torch.clamp_min(ring_s_end - ring_s_start, 0.0)
    width_ok = (ring_width >= cfg.ring_detect_width_range_m[0]) & (ring_width <= cfg.ring_detect_width_range_m[1])

    residual_end = torch.gather(torch.abs(z_residual), 1, end_idx.unsqueeze(1)).squeeze(1)
    return_ok = has_end & (residual_end <= cfg.ring_return_tol_m)
    ring_valid = ring_detected & width_ok & return_ok

    segment_mask = hit_valid_mask & (vertex_ids >= start_idx.unsqueeze(1)) & (vertex_ids < end_idx.unsqueeze(1))
    ring_segment_mask = segment_mask & ring_valid.unsqueeze(1)

    mu = 0.5 * (start_idx.to(torch.float) + end_idx.to(torch.float)) * cfg.path_dt
    margin = torch.full_like(mu, cfg.gap_event_time_margin_s)
    mu_lower = torch.minimum(margin, path_end_time)
    mu_upper = torch.maximum(path_end_time - cfg.gap_event_time_margin_s, mu_lower)
    mu = torch.minimum(torch.maximum(mu, mu_lower), mu_upper)
    mu_default = torch.clamp(path_end_time * 0.5, min=0.0)
    mu = torch.where(ring_valid, mu, mu_default)

    amp_raw = cfg.ring_jump_amp_scale * ring_width + cfg.ring_jump_amp_bias_m
    amp_slot = torch.clamp(amp_raw, min=cfg.ring_jump_amp_clamp_m[0], max=cfg.ring_jump_amp_clamp_m[1])
    amp_slot = torch.where(ring_valid, amp_slot, torch.zeros_like(amp_slot))

    ring_dt = torch.clamp_min(end_idx.to(torch.float) - start_idx.to(torch.float), 0.0) * cfg.path_dt
    sigma_raw = cfg.ring_jump_sigma_scale * ring_dt
    sigma_slot = torch.clamp(sigma_raw, min=cfg.ring_jump_sigma_clamp_s[0], max=cfg.ring_jump_sigma_clamp_s[1])
    sigma_default = torch.full_like(sigma_slot, cfg.ring_jump_sigma_clamp_s[0])
    sigma_slot = torch.where(ring_valid, sigma_slot, sigma_default)

    amp[:, 0] = amp_slot
    mu_t[:, 0] = mu
    sigma_t[:, 0] = sigma_slot
    active[:, 0] = ring_valid
    return amp, mu_t, sigma_t, active, ring_detected, ring_valid, ring_width, ring_segment_mask, start_idx, end_idx


def _build_ring_linear_base(
    terrain_z: torch.Tensor,
    ring_start_idx: torch.Tensor,
    ring_end_idx: torch.Tensor,
    use_ring_event: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ring-segment linear baseline from segment boundaries."""
    num_envs, k_max = terrain_z.shape
    vertex_ids = torch.arange(k_max, device=terrain_z.device).unsqueeze(0).expand(num_envs, -1)
    vertex_ids_f = vertex_ids.to(terrain_z.dtype)

    ring_start_idx = torch.clamp(ring_start_idx, min=0, max=k_max - 1)
    ring_end_idx = torch.clamp(ring_end_idx, min=0, max=k_max - 1)

    z_left = torch.gather(terrain_z, 1, ring_start_idx.unsqueeze(1)).squeeze(1)
    z_right = torch.gather(terrain_z, 1, ring_end_idx.unsqueeze(1)).squeeze(1)

    segment_len = torch.clamp_min((ring_end_idx - ring_start_idx).to(terrain_z.dtype), 1.0)
    alpha = (vertex_ids_f - ring_start_idx.unsqueeze(1).to(terrain_z.dtype)) / segment_len.unsqueeze(1)
    alpha = torch.clamp(alpha, min=0.0, max=1.0)
    z_interp = z_left.unsqueeze(1) + (z_right - z_left).unsqueeze(1) * alpha

    ring_segment_mask = (
        use_ring_event.unsqueeze(1)
        & (vertex_ids >= ring_start_idx.unsqueeze(1))
        & (vertex_ids < ring_end_idx.unsqueeze(1))
    )
    return z_interp, ring_segment_mask


class WaypointWindowTerrainAdaptiveCommand(WaypointWindowBaseCommand):
    """Waypoint command for mixed terrain-follow and gap jump events."""

    _TERRAIN_WARP_MESH_CACHE: ClassVar[dict[str, Any]] = {}

    cfg: WaypointWindowTerrainAdaptiveCommandCfg

    def _get_max_events(self) -> int:
        return 1

    def _init_strategy_runtime(self):
        self._terrain_wp_mesh = self._get_or_create_terrain_warp_mesh(
            self.cfg.terrain_mesh_prim_path, device=self.device
        )

    def _compute_z_profile_for_resample(
        self,
        num_envs: int,
        end_time: torch.Tensor,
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
        clear_min, clear_max = self.cfg.terrain_nominal_clearance_range_m
        terrain_nominal_clearance = torch.empty(num_envs, device=self.device).uniform_(clear_min, clear_max)
        z_raw = terrain_z + terrain_nominal_clearance.unsqueeze(1)

        if self.cfg.terrain_follow_smoothing_enabled:
            z_base_follow = _smooth_and_limit(
                z_raw,
                kernel=self.cfg.terrain_follow_kernel,
                passes=self.cfg.terrain_follow_smoothing_passes,
                max_dz=self.cfg.terrain_follow_max_dz_per_step_m,
            )
        else:
            z_base_follow = z_raw.clone()

        (
            gap_event_amp,
            gap_event_mu_t,
            gap_event_sigma_t,
            gap_event_active_mask,
            gap_detected,
            gap_jump_active,
            gap_width,
        ) = _apply_single_gap_event(
            terrain_hit_mask=terrain_hit_mask,
            valid_vertices=valid_vertices,
            end_index=end_index,
            path_arc_s=path_arc_s_xy,
            path_end_time=end_time,
            cfg=self.cfg,
        )

        ring_trend_passes = max(1, self.cfg.terrain_follow_smoothing_passes + 1)
        ring_terrain_trend = _smooth_and_limit(
            terrain_z,
            kernel=self.cfg.terrain_follow_kernel,
            passes=ring_trend_passes,
            max_dz=self.cfg.terrain_follow_max_dz_per_step_m,
        )
        (
            ring_event_amp,
            ring_event_mu_t,
            ring_event_sigma_t,
            ring_event_active_mask,
            ring_detected,
            ring_jump_active,
            ring_width,
            ring_segment_mask,
            ring_start_idx,
            ring_end_idx,
        ) = _detect_single_ring_event_from_height(
            terrain_z=terrain_z,
            terrain_z_trend=ring_terrain_trend,
            terrain_hit_mask=terrain_hit_mask,
            valid_vertices=valid_vertices,
            end_index=end_index,
            path_arc_s=path_arc_s_xy,
            path_end_time=end_time,
            cfg=self.cfg,
        )

        use_gap_event = gap_jump_active
        use_ring_event = (~use_gap_event) & ring_jump_active

        event_amp = torch.where(use_gap_event.unsqueeze(1), gap_event_amp, ring_event_amp)
        event_mu_t = torch.where(use_gap_event.unsqueeze(1), gap_event_mu_t, ring_event_mu_t)
        event_sigma_t = torch.where(use_gap_event.unsqueeze(1), gap_event_sigma_t, ring_event_sigma_t)
        event_active_mask = torch.where(use_gap_event.unsqueeze(1), gap_event_active_mask, ring_event_active_mask)

        z_ring_interp, ring_linear_mask = _build_ring_linear_base(
            terrain_z=terrain_z,
            ring_start_idx=ring_start_idx,
            ring_end_idx=ring_end_idx,
            use_ring_event=use_ring_event,
        )
        z_ring_base = z_ring_interp + terrain_nominal_clearance.unsqueeze(1)
        ring_apply_mask = ring_segment_mask & ring_linear_mask
        z_base = torch.where(ring_apply_mask, z_ring_base, z_base_follow)

        end_z = torch.gather(z_base, 1, end_index.unsqueeze(1))
        z_base = torch.where(valid_vertices, z_base, end_z)

        abs_delta = torch.abs(z_raw - z_base)
        valid_count = torch.clamp_min(valid_vertices.sum(dim=1).to(torch.float), 1.0)
        smooth_delta_mean = (abs_delta * valid_vertices.to(abs_delta.dtype)).sum(dim=1) / valid_count

        return (
            z_base,
            event_amp,
            event_mu_t,
            event_sigma_t,
            event_active_mask,
            {
                "terrain_nominal_clearance_m": terrain_nominal_clearance,
                "gap_detected_ratio": gap_detected.to(torch.float),
                "gap_jump_active_ratio": gap_jump_active.to(torch.float),
                "gap_width_mean_m": torch.where(gap_jump_active, gap_width, torch.zeros_like(gap_width)),
                "ring_detected_ratio": ring_detected.to(torch.float),
                "ring_jump_active_ratio": use_ring_event.to(torch.float),
                "ring_width_mean_m": torch.where(use_ring_event, ring_width, torch.zeros_like(ring_width)),
                "terrain_follow_smooth_delta_mean_m": smooth_delta_mean,
            },
        )

    def _init_strategy_state(self):
        self.terrain_nominal_clearance_m = torch.zeros(self.num_envs, device=self.device)
        self.gap_detected_ratio = torch.zeros(self.num_envs, device=self.device)
        self.gap_jump_active_ratio = torch.zeros(self.num_envs, device=self.device)
        self.gap_width_mean_m = torch.zeros(self.num_envs, device=self.device)
        self.ring_detected_ratio = torch.zeros(self.num_envs, device=self.device)
        self.ring_jump_active_ratio = torch.zeros(self.num_envs, device=self.device)
        self.ring_width_mean_m = torch.zeros(self.num_envs, device=self.device)
        self.terrain_follow_smooth_delta_mean_m = torch.zeros(self.num_envs, device=self.device)

        self.metrics["gap_detected_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gap_jump_active_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gap_width_mean_m"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ring_detected_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ring_jump_active_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ring_width_mean_m"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["terrain_follow_smooth_delta_mean_m"] = torch.zeros(self.num_envs, device=self.device)

    def _commit_strategy_state(self, env_ids_tensor: torch.Tensor, strategy_state: dict[str, torch.Tensor]):
        self.terrain_nominal_clearance_m[env_ids_tensor] = strategy_state["terrain_nominal_clearance_m"]
        self.gap_detected_ratio[env_ids_tensor] = strategy_state["gap_detected_ratio"]
        self.gap_jump_active_ratio[env_ids_tensor] = strategy_state["gap_jump_active_ratio"]
        self.gap_width_mean_m[env_ids_tensor] = strategy_state["gap_width_mean_m"]
        self.ring_detected_ratio[env_ids_tensor] = strategy_state["ring_detected_ratio"]
        self.ring_jump_active_ratio[env_ids_tensor] = strategy_state["ring_jump_active_ratio"]
        self.ring_width_mean_m[env_ids_tensor] = strategy_state["ring_width_mean_m"]
        self.terrain_follow_smooth_delta_mean_m[env_ids_tensor] = strategy_state["terrain_follow_smooth_delta_mean_m"]

    def _update_strategy_metrics(self):
        self.metrics["gap_detected_ratio"] += self.gap_detected_ratio
        self.metrics["gap_jump_active_ratio"] += self.gap_jump_active_ratio
        self.metrics["gap_width_mean_m"] += self.gap_width_mean_m
        self.metrics["ring_detected_ratio"] += self.ring_detected_ratio
        self.metrics["ring_jump_active_ratio"] += self.ring_jump_active_ratio
        self.metrics["ring_width_mean_m"] += self.ring_width_mean_m
        self.metrics["terrain_follow_smooth_delta_mean_m"] += self.terrain_follow_smooth_delta_mean_m
        self.gap_detected_ratio.zero_()
        self.gap_jump_active_ratio.zero_()
        self.gap_width_mean_m.zero_()
        self.ring_detected_ratio.zero_()
        self.ring_jump_active_ratio.zero_()
        self.ring_width_mean_m.zero_()
        self.terrain_follow_smooth_delta_mean_m.zero_()

    def _append_strategy_finite_mask(self, finite_env_mask: torch.Tensor) -> torch.Tensor:
        finite_env_mask &= torch.isfinite(self.terrain_nominal_clearance_m)
        finite_env_mask &= torch.isfinite(self.gap_detected_ratio)
        finite_env_mask &= torch.isfinite(self.gap_jump_active_ratio)
        finite_env_mask &= torch.isfinite(self.gap_width_mean_m)
        finite_env_mask &= torch.isfinite(self.ring_detected_ratio)
        finite_env_mask &= torch.isfinite(self.ring_jump_active_ratio)
        finite_env_mask &= torch.isfinite(self.ring_width_mean_m)
        finite_env_mask &= torch.isfinite(self.terrain_follow_smooth_delta_mean_m)
        return finite_env_mask

    def _query_terrain_profile_for_resample(
        self,
        path_xy: torch.Tensor,
        valid_vertices: torch.Tensor,
        end_index: torch.Tensor,
        env_ids_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_envs = path_xy.shape[0]
        env_origin_z = self._env.scene.env_origins[env_ids_tensor, 2]

        terrain_z = env_origin_z.unsqueeze(1).expand(-1, self._k_max).clone()
        hit_mask = torch.zeros(num_envs, self._k_max, dtype=torch.bool, device=self.device)
        miss_ratio = torch.zeros(num_envs, device=self.device)

        flat_valid = valid_vertices.reshape(-1)
        valid_point_ids = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
        if valid_point_ids.numel() == 0:
            return terrain_z, hit_mask, miss_ratio

        flat_xy = path_xy.reshape(-1, 2)
        xy_valid = flat_xy[valid_point_ids]
        env_local_ids = torch.div(valid_point_ids, self._k_max, rounding_mode="floor")

        ray_start_z = env_origin_z[env_local_ids] + self.cfg.terrain_raycast_start_height_m
        ray_starts = torch.stack([xy_valid[:, 0], xy_valid[:, 1], ray_start_z], dim=1)
        ray_directions = torch.zeros_like(ray_starts)
        ray_directions[:, 2] = -1.0

        ray_hits = raycast_mesh(
            ray_starts=ray_starts,
            ray_directions=ray_directions,
            mesh=self._terrain_wp_mesh,
            max_dist=self.cfg.terrain_raycast_max_dist_m,
        )[0]

        hit_valid = torch.isfinite(ray_hits[:, 2])
        if self.cfg.terrain_height_fallback != "env_origin":
            raise RuntimeError(
                f"Unsupported terrain_height_fallback='{self.cfg.terrain_height_fallback}'. "
                "Only 'env_origin' is supported."
            )
        fallback_z = env_origin_z[env_local_ids]
        queried_z = torch.where(hit_valid, ray_hits[:, 2], fallback_z)

        flat_terrain_z = terrain_z.reshape(-1)
        flat_hit_mask = hit_mask.reshape(-1)
        flat_terrain_z[valid_point_ids] = queried_z
        flat_hit_mask[valid_point_ids] = hit_valid

        end_z = torch.gather(terrain_z, 1, end_index.unsqueeze(1))
        terrain_z = torch.where(valid_vertices, terrain_z, end_z)
        end_hit = torch.gather(hit_mask, 1, end_index.unsqueeze(1))
        hit_mask = torch.where(valid_vertices, hit_mask, end_hit)

        valid_count = valid_vertices.sum(dim=1)
        hit_count = (hit_mask & valid_vertices).sum(dim=1)
        miss_count = valid_count - hit_count
        miss_ratio = torch.where(
            valid_count > 0,
            miss_count.to(torch.float) / torch.clamp_min(valid_count.to(torch.float), 1.0),
            torch.zeros_like(valid_count, dtype=torch.float),
        )
        return terrain_z, hit_mask, miss_ratio

    def _validate_cfg_strategy(self):
        clear_min, clear_max = self.cfg.terrain_nominal_clearance_range_m
        if clear_min < 0.0 or clear_min > clear_max:
            raise ValueError(
                "Expected terrain_nominal_clearance_range_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.terrain_nominal_clearance_range_m}."
            )
        if self.cfg.gap_min_width_m < 0.0:
            raise ValueError(f"Expected gap_min_width_m >= 0.0, got {self.cfg.gap_min_width_m}.")
        if self.cfg.gap_event_time_margin_s < 0.0:
            raise ValueError(f"Expected gap_event_time_margin_s >= 0.0, got {self.cfg.gap_event_time_margin_s}.")
        if self.cfg.gap_jump_amp_scale < 0.0:
            raise ValueError(f"Expected gap_jump_amp_scale >= 0.0, got {self.cfg.gap_jump_amp_scale}.")
        if self.cfg.gap_jump_amp_bias_m < 0.0:
            raise ValueError(f"Expected gap_jump_amp_bias_m >= 0.0, got {self.cfg.gap_jump_amp_bias_m}.")
        amp_min, amp_max = self.cfg.gap_jump_amp_clamp_m
        if amp_min < 0.0 or amp_min > amp_max:
            raise ValueError(
                "Expected gap_jump_amp_clamp_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.gap_jump_amp_clamp_m}."
            )
        if self.cfg.gap_jump_sigma_scale <= 0.0:
            raise ValueError(f"Expected gap_jump_sigma_scale > 0.0, got {self.cfg.gap_jump_sigma_scale}.")
        sigma_min, sigma_max = self.cfg.gap_jump_sigma_clamp_s
        if sigma_min <= 0.0 or sigma_min > sigma_max:
            raise ValueError(
                "Expected gap_jump_sigma_clamp_s to satisfy 0 < min <= max, got "
                f"{self.cfg.gap_jump_sigma_clamp_s}."
            )
        if self.cfg.ring_detect_height_min_m < 0.0:
            raise ValueError(f"Expected ring_detect_height_min_m >= 0.0, got {self.cfg.ring_detect_height_min_m}.")
        ring_width_min, ring_width_max = self.cfg.ring_detect_width_range_m
        if ring_width_min < 0.0 or ring_width_min > ring_width_max:
            raise ValueError(
                "Expected ring_detect_width_range_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.ring_detect_width_range_m}."
            )
        if self.cfg.ring_return_tol_m < 0.0:
            raise ValueError(f"Expected ring_return_tol_m >= 0.0, got {self.cfg.ring_return_tol_m}.")
        if self.cfg.ring_jump_amp_scale < 0.0:
            raise ValueError(f"Expected ring_jump_amp_scale >= 0.0, got {self.cfg.ring_jump_amp_scale}.")
        if self.cfg.ring_jump_amp_bias_m < 0.0:
            raise ValueError(f"Expected ring_jump_amp_bias_m >= 0.0, got {self.cfg.ring_jump_amp_bias_m}.")
        ring_amp_min, ring_amp_max = self.cfg.ring_jump_amp_clamp_m
        if ring_amp_min < 0.0 or ring_amp_min > ring_amp_max:
            raise ValueError(
                "Expected ring_jump_amp_clamp_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.ring_jump_amp_clamp_m}."
            )
        if self.cfg.ring_jump_sigma_scale <= 0.0:
            raise ValueError(f"Expected ring_jump_sigma_scale > 0.0, got {self.cfg.ring_jump_sigma_scale}.")
        ring_sigma_min, ring_sigma_max = self.cfg.ring_jump_sigma_clamp_s
        if ring_sigma_min <= 0.0 or ring_sigma_min > ring_sigma_max:
            raise ValueError(
                "Expected ring_jump_sigma_clamp_s to satisfy 0 < min <= max, got "
                f"{self.cfg.ring_jump_sigma_clamp_s}."
            )

        if not self.cfg.terrain_height_query_enabled:
            raise ValueError("WaypointWindowTerrainAdaptiveCommand requires terrain_height_query_enabled=True.")
        if self.cfg.terrain_raycast_start_height_m <= 0.0:
            raise ValueError(
                "Expected terrain_raycast_start_height_m > 0.0, got "
                f"{self.cfg.terrain_raycast_start_height_m}."
            )
        if self.cfg.terrain_raycast_max_dist_m <= 0.0:
            raise ValueError(
                "Expected terrain_raycast_max_dist_m > 0.0, got "
                f"{self.cfg.terrain_raycast_max_dist_m}."
            )
        if not self.cfg.terrain_mesh_prim_path.startswith("/"):
            raise ValueError(
                "Expected terrain_mesh_prim_path to be absolute USD path, got "
                f"'{self.cfg.terrain_mesh_prim_path}'."
            )
        if self.cfg.terrain_height_fallback != "env_origin":
            raise ValueError(
                "Only terrain_height_fallback='env_origin' is supported, got "
                f"'{self.cfg.terrain_height_fallback}'."
            )

    @classmethod
    def _get_or_create_terrain_warp_mesh(cls, terrain_prim_path: str, device: str):
        if terrain_prim_path in cls._TERRAIN_WARP_MESH_CACHE:
            return cls._TERRAIN_WARP_MESH_CACHE[terrain_prim_path]

        mesh_prim = sim_utils.get_first_matching_child_prim(
            terrain_prim_path, lambda prim: prim.GetTypeName() == "Plane"
        )
        if mesh_prim is None:
            mesh_prim = sim_utils.get_first_matching_child_prim(
                terrain_prim_path, lambda prim: prim.GetTypeName() == "Mesh"
            )
            if mesh_prim is None or not mesh_prim.IsValid():
                raise RuntimeError(
                    "Failed to find a valid Plane/Mesh prim for terrain raycast under "
                    f"'{terrain_prim_path}'."
                )

            import numpy as np
            import omni
            from pxr import UsdGeom

            mesh_prim_geom = UsdGeom.Mesh(mesh_prim)
            points = np.asarray(mesh_prim_geom.GetPointsAttr().Get())
            transform_matrix = np.array(omni.usd.get_world_transform_matrix(mesh_prim_geom)).T
            points = np.matmul(points, transform_matrix[:3, :3].T)
            points += transform_matrix[:3, 3]
            indices = np.asarray(mesh_prim_geom.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            warp_mesh = convert_to_warp_mesh(points, indices, device=device)
        else:
            from isaaclab.terrains.trimesh.utils import make_plane

            mesh = make_plane(size=(2.0e6, 2.0e6), height=0.0, center_zero=True)
            warp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=device)

        cls._TERRAIN_WARP_MESH_CACHE[terrain_prim_path] = warp_mesh
        return warp_mesh
