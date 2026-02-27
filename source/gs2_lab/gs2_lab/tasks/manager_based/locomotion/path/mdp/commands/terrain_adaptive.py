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
import isaaclab.terrains as terrain_gen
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


def _map_levels_to_difficulty_row_center(
    levels: torch.Tensor, num_rows: int, difficulty_range: tuple[float, float]
) -> torch.Tensor:
    """Map terrain levels to row-center difficulty values."""
    d_min, d_max = difficulty_range
    d_norm = (levels.to(torch.float) + 0.5) / float(num_rows)
    return d_min + (d_max - d_min) * d_norm


def _build_curriculum_col_to_subterrain_index(
    num_cols: int, proportions: torch.Tensor
) -> torch.Tensor:
    """Rebuild curriculum column->sub-terrain index mapping used by TerrainGenerator."""
    cdf = torch.cumsum(proportions, dim=0)
    col_pos = (torch.arange(num_cols, device=proportions.device, dtype=torch.float) / float(num_cols)) + 0.001
    mask = col_pos.unsqueeze(1) < cdf.unsqueeze(0)
    has_match = torch.any(mask, dim=1)
    first_match = torch.argmax(mask.to(torch.long), dim=1)
    fallback = torch.full_like(first_match, proportions.numel() - 1)
    return torch.where(has_match, first_match, fallback)


def _resolve_special_terrain_parameters(
    terrain_types: torch.Tensor,
    sub_terrains: dict[str, object],
    num_cols: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve per-env special terrain masks and geometry parameters from cfg types."""
    device = terrain_types.device
    sub_cfgs = list(sub_terrains.values())
    num_sub = len(sub_cfgs)

    if num_sub == 0:
        raise RuntimeError("terrain_generator.sub_terrains must be non-empty for rule-based terrain adaptation.")

    proportions = torch.tensor([float(cfg.proportion) for cfg in sub_cfgs], device=device)
    proportion_sum = torch.clamp_min(torch.sum(proportions), 1.0e-8)
    proportions = proportions / proportion_sum
    col_to_sub = _build_curriculum_col_to_subterrain_index(num_cols=num_cols, proportions=proportions)

    if torch.any(terrain_types < 0) or torch.any(terrain_types >= num_cols):
        raise RuntimeError(
            "terrain.terrain_types index out of range for terrain_generator.num_cols: "
            f"num_cols={num_cols}, min={int(torch.min(terrain_types))}, max={int(torch.max(terrain_types))}."
        )

    sub_index = col_to_sub[terrain_types]

    sub_is_gap = torch.zeros(num_sub, dtype=torch.bool, device=device)
    sub_is_ring = torch.zeros(num_sub, dtype=torch.bool, device=device)
    sub_platform_width = torch.zeros(num_sub, device=device)
    sub_gap_w_min = torch.zeros(num_sub, device=device)
    sub_gap_w_max = torch.zeros(num_sub, device=device)
    sub_ring_w_min = torch.zeros(num_sub, device=device)
    sub_ring_w_max = torch.zeros(num_sub, device=device)

    for i, cfg in enumerate(sub_cfgs):
        sub_platform_width[i] = float(getattr(cfg, "platform_width", 0.0))
        if isinstance(cfg, terrain_gen.MeshGapTerrainCfg):
            sub_is_gap[i] = True
            sub_gap_w_min[i] = float(cfg.gap_width_range[0])
            sub_gap_w_max[i] = float(cfg.gap_width_range[1])
        elif isinstance(cfg, terrain_gen.MeshFloatingRingTerrainCfg):
            sub_is_ring[i] = True
            sub_ring_w_min[i] = float(cfg.ring_width_range[0])
            sub_ring_w_max[i] = float(cfg.ring_width_range[1])

    is_gap = sub_is_gap[sub_index]
    is_ring = sub_is_ring[sub_index]
    platform_width = sub_platform_width[sub_index]
    gap_w_min = sub_gap_w_min[sub_index]
    gap_w_max = sub_gap_w_max[sub_index]
    ring_w_min = sub_ring_w_min[sub_index]
    ring_w_max = sub_ring_w_max[sub_index]

    return is_gap, is_ring, platform_width, gap_w_min, gap_w_max, ring_w_min, ring_w_max


def _build_special_band_mask(
    path_xy: torch.Tensor,
    env_origin_xy: torch.Tensor,
    valid_vertices: torch.Tensor,
    r_in: torch.Tensor,
    r_out: torch.Tensor,
    tol: float,
    enabled: torch.Tensor,
) -> torch.Tensor:
    """Build square-radius band mask with fixed boundary tolerance."""
    delta = torch.abs(path_xy - env_origin_xy.unsqueeze(1))
    square_radius = torch.maximum(delta[..., 0], delta[..., 1])
    band_mask = square_radius >= (r_in.unsqueeze(1) - tol)
    band_mask &= square_radius <= (r_out.unsqueeze(1) + tol)
    band_mask &= valid_vertices
    band_mask &= enabled.unsqueeze(1)
    return band_mask


def _extract_first_segment_indices(mask: torch.Tensor, end_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract the first contiguous true-segment [start, end) for each env."""
    num_envs, k_max = mask.shape
    vertex_ids = torch.arange(k_max, device=mask.device).unsqueeze(0).expand(num_envs, -1)

    has_start = torch.any(mask, dim=1)
    start_idx = torch.argmax(mask.to(torch.long), dim=1)
    start_idx = torch.where(has_start, start_idx, end_index)

    end_candidate = (~mask) & (vertex_ids > start_idx.unsqueeze(1))
    has_end = torch.any(end_candidate, dim=1)
    end_idx = torch.argmax(end_candidate.to(torch.long), dim=1)
    end_idx = torch.where(has_end, end_idx, end_index)

    valid_segment = has_start & (end_idx > start_idx)
    return start_idx, end_idx, valid_segment


def _synthesize_single_event_from_segment(
    start_idx: torch.Tensor,
    end_idx: torch.Tensor,
    valid_segment: torch.Tensor,
    path_arc_s: torch.Tensor,
    path_end_time: torch.Tensor,
    path_dt: float,
    min_width_m: float,
    time_margin_s: float,
    jump_amp_scale: float,
    jump_amp_bias_m: float,
    jump_amp_clamp_m: tuple[float, float],
    jump_sigma_scale: float,
    jump_sigma_clamp_s: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one Gaussian jump event from segment geometry."""
    num_envs = start_idx.shape[0]
    amp = torch.zeros(num_envs, 1, device=start_idx.device)
    mu_t = torch.zeros(num_envs, 1, device=start_idx.device)
    sigma_t = torch.ones(num_envs, 1, device=start_idx.device)
    active = torch.zeros(num_envs, 1, dtype=torch.bool, device=start_idx.device)

    seg_s_start = torch.gather(path_arc_s, 1, start_idx.unsqueeze(1)).squeeze(1)
    seg_s_end = torch.gather(path_arc_s, 1, end_idx.unsqueeze(1)).squeeze(1)
    seg_width = torch.clamp_min(seg_s_end - seg_s_start, 0.0)
    segment_ok = valid_segment & (seg_width >= min_width_m)

    mu = 0.5 * (start_idx.to(torch.float) + end_idx.to(torch.float)) * path_dt
    margin = torch.full_like(mu, time_margin_s)
    mu_lower = torch.minimum(margin, path_end_time)
    mu_upper = torch.maximum(path_end_time - time_margin_s, mu_lower)
    mu = torch.minimum(torch.maximum(mu, mu_lower), mu_upper)
    mu_default = torch.clamp(path_end_time * 0.5, min=0.0)
    mu = torch.where(segment_ok, mu, mu_default)

    amp_raw = jump_amp_scale * seg_width + jump_amp_bias_m
    amp_slot = torch.clamp(amp_raw, min=jump_amp_clamp_m[0], max=jump_amp_clamp_m[1])
    amp_slot = torch.where(segment_ok, amp_slot, torch.zeros_like(amp_slot))

    seg_dt = torch.clamp_min(end_idx.to(torch.float) - start_idx.to(torch.float), 0.0) * path_dt
    sigma_raw = jump_sigma_scale * seg_dt
    sigma_slot = torch.clamp(sigma_raw, min=jump_sigma_clamp_s[0], max=jump_sigma_clamp_s[1])
    sigma_default = torch.full_like(sigma_slot, jump_sigma_clamp_s[0])
    sigma_slot = torch.where(segment_ok, sigma_slot, sigma_default)

    amp[:, 0] = amp_slot
    mu_t[:, 0] = mu
    sigma_t[:, 0] = sigma_slot
    active[:, 0] = segment_ok
    return amp, mu_t, sigma_t, active, seg_width, segment_ok


def _apply_segment_linear_flatten(
    z_base: torch.Tensor,
    start_idx: torch.Tensor,
    end_idx: torch.Tensor,
    enabled: torch.Tensor,
) -> torch.Tensor:
    """Replace [start, end) with boundary linear interpolation."""
    num_envs, k_max = z_base.shape
    vertex_ids = torch.arange(k_max, device=z_base.device).unsqueeze(0).expand(num_envs, -1)
    vertex_ids_f = vertex_ids.to(z_base.dtype)

    start_idx = torch.clamp(start_idx, min=0, max=k_max - 1)
    end_idx = torch.clamp(end_idx, min=0, max=k_max - 1)

    z_left = torch.gather(z_base, 1, start_idx.unsqueeze(1)).squeeze(1)
    z_right = torch.gather(z_base, 1, end_idx.unsqueeze(1)).squeeze(1)

    segment_len = torch.clamp_min((end_idx - start_idx).to(z_base.dtype), 1.0)
    alpha = (vertex_ids_f - start_idx.unsqueeze(1).to(z_base.dtype)) / segment_len.unsqueeze(1)
    alpha = torch.clamp(alpha, min=0.0, max=1.0)
    z_interp = z_left.unsqueeze(1) + (z_right - z_left).unsqueeze(1) * alpha

    segment_mask = enabled.unsqueeze(1) & (vertex_ids >= start_idx.unsqueeze(1)) & (vertex_ids < end_idx.unsqueeze(1))
    return torch.where(segment_mask, z_interp, z_base)


class WaypointWindowTerrainAdaptiveCommand(WaypointWindowBaseCommand):
    """Waypoint command for mixed terrain-follow and rule-based special-terrain jump events."""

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
        del terrain_hit_mask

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

        terrain = self._env.scene.terrain
        terrain_generator = getattr(terrain.cfg, "terrain_generator", None)
        if terrain_generator is None:
            raise RuntimeError("Terrain-adaptive rule mode requires scene.terrain.cfg.terrain_generator.")
        if not hasattr(terrain, "terrain_types") or not hasattr(terrain, "terrain_levels"):
            raise RuntimeError("Terrain-adaptive rule mode requires terrain.terrain_types and terrain.terrain_levels.")

        terrain_types = terrain.terrain_types[env_ids_tensor]
        terrain_levels = terrain.terrain_levels[env_ids_tensor]

        if not terrain_generator.curriculum:
            is_gap = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
            is_ring = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
            platform_width = torch.zeros(num_envs, device=self.device)
            gap_w_min = torch.zeros(num_envs, device=self.device)
            gap_w_max = torch.zeros(num_envs, device=self.device)
            ring_w_min = torch.zeros(num_envs, device=self.device)
            ring_w_max = torch.zeros(num_envs, device=self.device)
        else:
            (
                is_gap,
                is_ring,
                platform_width,
                gap_w_min,
                gap_w_max,
                ring_w_min,
                ring_w_max,
            ) = _resolve_special_terrain_parameters(
                terrain_types=terrain_types,
                sub_terrains=terrain_generator.sub_terrains,
                num_cols=int(terrain_generator.num_cols),
            )

        difficulty = _map_levels_to_difficulty_row_center(
            levels=terrain_levels,
            num_rows=int(terrain_generator.num_rows),
            difficulty_range=tuple(terrain_generator.difficulty_range),
        )

        gap_width = gap_w_min + difficulty * (gap_w_max - gap_w_min)
        ring_width = ring_w_min + difficulty * (ring_w_max - ring_w_min)

        r_in = 0.5 * platform_width
        env_origin_xy = self._env.scene.env_origins[env_ids_tensor, :2]
        tol = float(self.cfg.special_band_tolerance_m)

        gap_band_mask = _build_special_band_mask(
            path_xy=path_xy,
            env_origin_xy=env_origin_xy,
            valid_vertices=valid_vertices,
            r_in=r_in,
            r_out=r_in + gap_width,
            tol=tol,
            enabled=is_gap,
        )

        ring_band_mask = _build_special_band_mask(
            path_xy=path_xy,
            env_origin_xy=env_origin_xy,
            valid_vertices=valid_vertices,
            r_in=r_in,
            r_out=r_in + ring_width,
            tol=tol,
            enabled=is_ring,
        )

        gap_start_idx, gap_end_idx, gap_segment_valid = _extract_first_segment_indices(
            mask=gap_band_mask,
            end_index=end_index,
        )
        ring_start_idx, ring_end_idx, ring_segment_valid = _extract_first_segment_indices(
            mask=ring_band_mask,
            end_index=end_index,
        )

        (
            gap_event_amp,
            gap_event_mu_t,
            gap_event_sigma_t,
            gap_event_active_mask,
            _,
            gap_jump_active,
        ) = _synthesize_single_event_from_segment(
            start_idx=gap_start_idx,
            end_idx=gap_end_idx,
            valid_segment=gap_segment_valid,
            path_arc_s=path_arc_s_xy,
            path_end_time=end_time,
            path_dt=self.cfg.path_dt,
            min_width_m=self.cfg.gap_min_width_m,
            time_margin_s=self.cfg.gap_event_time_margin_s,
            jump_amp_scale=self.cfg.gap_jump_amp_scale,
            jump_amp_bias_m=self.cfg.gap_jump_amp_bias_m,
            jump_amp_clamp_m=self.cfg.gap_jump_amp_clamp_m,
            jump_sigma_scale=self.cfg.gap_jump_sigma_scale,
            jump_sigma_clamp_s=self.cfg.gap_jump_sigma_clamp_s,
        )

        (
            ring_event_amp,
            ring_event_mu_t,
            ring_event_sigma_t,
            ring_event_active_mask,
            _,
            ring_jump_active,
        ) = _synthesize_single_event_from_segment(
            start_idx=ring_start_idx,
            end_idx=ring_end_idx,
            valid_segment=ring_segment_valid,
            path_arc_s=path_arc_s_xy,
            path_end_time=end_time,
            path_dt=self.cfg.path_dt,
            min_width_m=0.0,
            time_margin_s=self.cfg.gap_event_time_margin_s,
            jump_amp_scale=self.cfg.ring_jump_amp_scale,
            jump_amp_bias_m=self.cfg.ring_jump_amp_bias_m,
            jump_amp_clamp_m=self.cfg.ring_jump_amp_clamp_m,
            jump_sigma_scale=self.cfg.ring_jump_sigma_scale,
            jump_sigma_clamp_s=self.cfg.ring_jump_sigma_clamp_s,
        )

        use_gap_event = is_gap & gap_jump_active
        use_ring_event = is_ring & ring_jump_active

        event_amp = torch.where(use_gap_event.unsqueeze(1), gap_event_amp, ring_event_amp)
        event_mu_t = torch.where(use_gap_event.unsqueeze(1), gap_event_mu_t, ring_event_mu_t)
        event_sigma_t = torch.where(use_gap_event.unsqueeze(1), gap_event_sigma_t, ring_event_sigma_t)
        event_active_mask = torch.where(use_gap_event.unsqueeze(1), gap_event_active_mask, ring_event_active_mask)
        event_active_mask &= (use_gap_event | use_ring_event).unsqueeze(1)

        z_base = _apply_segment_linear_flatten(
            z_base=z_base_follow,
            start_idx=ring_start_idx,
            end_idx=ring_end_idx,
            enabled=use_ring_event,
        )

        end_z = torch.gather(z_base, 1, end_index.unsqueeze(1))
        z_base = torch.where(valid_vertices, z_base, end_z)

        return z_base, event_amp, event_mu_t, event_sigma_t, event_active_mask, {}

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
        if self.cfg.special_band_tolerance_m < 0.0:
            raise ValueError(f"Expected special_band_tolerance_m >= 0.0, got {self.cfg.special_band_tolerance_m}.")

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
