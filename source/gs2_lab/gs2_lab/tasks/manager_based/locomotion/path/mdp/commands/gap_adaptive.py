# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gap-adaptive waypoint command."""

from __future__ import annotations

from typing import Any, ClassVar

import torch

import isaaclab.sim as sim_utils
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from .base import WaypointWindowBaseCommand
from .cfg import WaypointWindowGapAdaptiveCommandCfg


class WaypointWindowGapAdaptiveCommand(WaypointWindowBaseCommand):
    """Waypoint command with gap-aware jump event generation."""

    _TERRAIN_WARP_MESH_CACHE: ClassVar[dict[str, Any]] = {}

    cfg: WaypointWindowGapAdaptiveCommandCfg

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
        del env_ids_tensor, path_xy
        clear_min, clear_max = self.cfg.terrain_nominal_clearance_range_m
        terrain_nominal_clearance = torch.empty(num_envs, device=self.device).uniform_(clear_min, clear_max)
        path_base_z = terrain_z + terrain_nominal_clearance.unsqueeze(1)
        (
            event_amp,
            event_mu_t,
            event_sigma_t,
            event_active_mask,
            gap_detected,
            gap_jump_active,
            gap_width,
        ) = self._sample_gap_adaptive_z_events(
            terrain_hit_mask=terrain_hit_mask,
            valid_vertices=valid_vertices,
            end_index=end_index,
            path_arc_s=path_arc_s_xy,
            path_end_time=end_time,
        )
        return (
            path_base_z,
            event_amp,
            event_mu_t,
            event_sigma_t,
            event_active_mask,
            {
                "terrain_nominal_clearance_m": terrain_nominal_clearance,
                "gap_detected_ratio": gap_detected.to(torch.float),
                "gap_jump_active_ratio": gap_jump_active.to(torch.float),
                "gap_width_mean_m": torch.where(gap_jump_active, gap_width, torch.zeros_like(gap_width)),
            },
        )

    def _init_strategy_state(self):
        self.terrain_nominal_clearance_m = torch.zeros(self.num_envs, device=self.device)
        self.gap_detected_ratio = torch.zeros(self.num_envs, device=self.device)
        self.gap_jump_active_ratio = torch.zeros(self.num_envs, device=self.device)
        self.gap_width_mean_m = torch.zeros(self.num_envs, device=self.device)

        self.metrics["gap_detected_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gap_jump_active_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gap_width_mean_m"] = torch.zeros(self.num_envs, device=self.device)

    def _commit_strategy_state(self, env_ids_tensor: torch.Tensor, strategy_state: dict[str, torch.Tensor]):
        self.terrain_nominal_clearance_m[env_ids_tensor] = strategy_state["terrain_nominal_clearance_m"]
        self.gap_detected_ratio[env_ids_tensor] = strategy_state["gap_detected_ratio"]
        self.gap_jump_active_ratio[env_ids_tensor] = strategy_state["gap_jump_active_ratio"]
        self.gap_width_mean_m[env_ids_tensor] = strategy_state["gap_width_mean_m"]

    def _update_strategy_metrics(self):
        self.metrics["gap_detected_ratio"] += self.gap_detected_ratio
        self.metrics["gap_jump_active_ratio"] += self.gap_jump_active_ratio
        self.metrics["gap_width_mean_m"] += self.gap_width_mean_m
        self.gap_detected_ratio.zero_()
        self.gap_jump_active_ratio.zero_()
        self.gap_width_mean_m.zero_()

    def _append_strategy_finite_mask(self, finite_env_mask: torch.Tensor) -> torch.Tensor:
        finite_env_mask &= torch.isfinite(self.terrain_nominal_clearance_m)
        finite_env_mask &= torch.isfinite(self.gap_detected_ratio)
        finite_env_mask &= torch.isfinite(self.gap_jump_active_ratio)
        finite_env_mask &= torch.isfinite(self.gap_width_mean_m)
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
            raise ValueError(
                f"Expected gap_event_time_margin_s >= 0.0, got {self.cfg.gap_event_time_margin_s}."
            )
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
        if not self.cfg.terrain_height_query_enabled:
            raise ValueError("WaypointWindowGapAdaptiveCommand requires terrain_height_query_enabled=True.")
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

    def get_reference_base_z_now(self, tau: torch.Tensor) -> torch.Tensor:
        terrain_z_now = self._interpolate_scalar(self.terrain_z_w, tau.unsqueeze(1), self.path_vertex_count).squeeze(1)
        return terrain_z_now + self.terrain_nominal_clearance_m

    def _sample_gap_adaptive_z_events(
        self,
        terrain_hit_mask: torch.Tensor,
        valid_vertices: torch.Tensor,
        end_index: torch.Tensor,
        path_arc_s: torch.Tensor,
        path_end_time: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_envs = terrain_hit_mask.shape[0]
        max_events = self.event_amp.shape[1]

        amp = torch.zeros(num_envs, max_events, device=self.device)
        mu_t = torch.zeros(num_envs, max_events, device=self.device)
        sigma_t = torch.ones(num_envs, max_events, device=self.device)
        active = torch.zeros(num_envs, max_events, dtype=torch.bool, device=self.device)

        gap_mask = (~terrain_hit_mask) & valid_vertices
        has_gap = torch.any(gap_mask, dim=1)

        vertex_ids = self._vertex_indices.unsqueeze(0).expand(num_envs, -1)
        start_idx = torch.argmax(gap_mask.to(torch.long), dim=1)
        start_idx = torch.where(has_gap, start_idx, end_index)

        end_candidate_mask = (~gap_mask) & valid_vertices & (vertex_ids > start_idx.unsqueeze(1))
        has_end = torch.any(end_candidate_mask, dim=1)
        end_idx = torch.argmax(end_candidate_mask.to(torch.long), dim=1)
        end_idx = torch.where(has_end, end_idx, end_index)

        gap_s_start = torch.gather(path_arc_s, 1, start_idx.unsqueeze(1)).squeeze(1)
        gap_s_end = torch.gather(path_arc_s, 1, end_idx.unsqueeze(1)).squeeze(1)
        gap_width = torch.clamp_min(gap_s_end - gap_s_start, 0.0)
        valid_gap = has_gap & (gap_width >= self.cfg.gap_min_width_m)

        mu = 0.5 * (start_idx.to(torch.float) + end_idx.to(torch.float)) * self.cfg.path_dt
        margin = torch.full_like(mu, self.cfg.gap_event_time_margin_s)
        mu_lower = torch.minimum(margin, path_end_time)
        mu_upper = torch.maximum(path_end_time - self.cfg.gap_event_time_margin_s, mu_lower)
        mu = torch.minimum(torch.maximum(mu, mu_lower), mu_upper)
        mu_default = torch.clamp(path_end_time * 0.5, min=0.0)
        mu = torch.where(valid_gap, mu, mu_default)

        amp_raw = self.cfg.gap_jump_amp_scale * gap_width + self.cfg.gap_jump_amp_bias_m
        amp_slot = torch.clamp(amp_raw, min=self.cfg.gap_jump_amp_clamp_m[0], max=self.cfg.gap_jump_amp_clamp_m[1])
        amp_slot = torch.where(valid_gap, amp_slot, torch.zeros_like(amp_slot))

        gap_dt = torch.clamp_min(end_idx.to(torch.float) - start_idx.to(torch.float), 0.0) * self.cfg.path_dt
        sigma_raw = self.cfg.gap_jump_sigma_scale * gap_dt
        sigma_slot = torch.clamp(
            sigma_raw, min=self.cfg.gap_jump_sigma_clamp_s[0], max=self.cfg.gap_jump_sigma_clamp_s[1]
        )
        sigma_default = torch.full_like(sigma_slot, self.cfg.gap_jump_sigma_clamp_s[0])
        sigma_slot = torch.where(valid_gap, sigma_slot, sigma_default)

        amp[:, 0] = amp_slot
        mu_t[:, 0] = mu
        sigma_t[:, 0] = sigma_slot
        active[:, 0] = valid_gap
        return amp, mu_t, sigma_t, active, has_gap, valid_gap, gap_width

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
