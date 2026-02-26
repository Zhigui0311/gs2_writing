# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain-adaptive waypoint command."""

from __future__ import annotations

import torch

from .base import WaypointWindowBaseCommand
from .cfg import WaypointWindowTerrainAdaptiveCommandCfg


class WaypointWindowTerrainAdaptiveCommand(WaypointWindowBaseCommand):
    """Waypoint command for mixed terrains (skeleton)."""

    cfg: WaypointWindowTerrainAdaptiveCommandCfg

    def _get_max_events(self) -> int:
        return 1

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
        del terrain_hit_mask, valid_vertices, end_index, path_arc_s_xy
        clear_min, clear_max = self.cfg.terrain_nominal_clearance_range_m
        terrain_nominal_clearance = torch.empty(num_envs, device=self.device).uniform_(clear_min, clear_max)
        path_base_z = terrain_z + terrain_nominal_clearance.unsqueeze(1)
        max_events = self._get_max_events()
        event_amp = torch.zeros(num_envs, max_events, device=self.device)
        event_mu_t = torch.zeros(num_envs, max_events, device=self.device)
        event_sigma_t = torch.ones(num_envs, max_events, device=self.device)
        event_active_mask = torch.zeros(num_envs, max_events, dtype=torch.bool, device=self.device)
        return (
            path_base_z,
            event_amp,
            event_mu_t,
            event_sigma_t,
            event_active_mask,
            {
                "terrain_nominal_clearance_m": terrain_nominal_clearance,
                "gap_detected_ratio": torch.zeros(num_envs, device=self.device),
                "gap_jump_active_ratio": torch.zeros(num_envs, device=self.device),
                "gap_width_mean_m": torch.zeros(num_envs, device=self.device),
                "terrain_follow_smooth_delta_mean_m": torch.zeros(num_envs, device=self.device),
            },
        )

    def _init_strategy_state(self):
        self.terrain_nominal_clearance_m = torch.zeros(self.num_envs, device=self.device)
        self.gap_detected_ratio = torch.zeros(self.num_envs, device=self.device)
        self.gap_jump_active_ratio = torch.zeros(self.num_envs, device=self.device)
        self.gap_width_mean_m = torch.zeros(self.num_envs, device=self.device)
        self.terrain_follow_smooth_delta_mean_m = torch.zeros(self.num_envs, device=self.device)

        self.metrics["gap_detected_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gap_jump_active_ratio"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gap_width_mean_m"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["terrain_follow_smooth_delta_mean_m"] = torch.zeros(self.num_envs, device=self.device)

    def _commit_strategy_state(self, env_ids_tensor: torch.Tensor, strategy_state: dict[str, torch.Tensor]):
        self.terrain_nominal_clearance_m[env_ids_tensor] = strategy_state["terrain_nominal_clearance_m"]
        self.gap_detected_ratio[env_ids_tensor] = strategy_state["gap_detected_ratio"]
        self.gap_jump_active_ratio[env_ids_tensor] = strategy_state["gap_jump_active_ratio"]
        self.gap_width_mean_m[env_ids_tensor] = strategy_state["gap_width_mean_m"]
        self.terrain_follow_smooth_delta_mean_m[env_ids_tensor] = strategy_state["terrain_follow_smooth_delta_mean_m"]

    def _update_strategy_metrics(self):
        self.metrics["gap_detected_ratio"] += self.gap_detected_ratio
        self.metrics["gap_jump_active_ratio"] += self.gap_jump_active_ratio
        self.metrics["gap_width_mean_m"] += self.gap_width_mean_m
        self.metrics["terrain_follow_smooth_delta_mean_m"] += self.terrain_follow_smooth_delta_mean_m
        self.gap_detected_ratio.zero_()
        self.gap_jump_active_ratio.zero_()
        self.gap_width_mean_m.zero_()
        self.terrain_follow_smooth_delta_mean_m.zero_()

    def _append_strategy_finite_mask(self, finite_env_mask: torch.Tensor) -> torch.Tensor:
        finite_env_mask &= torch.isfinite(self.terrain_nominal_clearance_m)
        finite_env_mask &= torch.isfinite(self.gap_detected_ratio)
        finite_env_mask &= torch.isfinite(self.gap_jump_active_ratio)
        finite_env_mask &= torch.isfinite(self.gap_width_mean_m)
        finite_env_mask &= torch.isfinite(self.terrain_follow_smooth_delta_mean_m)
        return finite_env_mask

    def _validate_cfg_strategy(self):
        clear_min, clear_max = self.cfg.terrain_nominal_clearance_range_m
        if clear_min < 0.0 or clear_min > clear_max:
            raise ValueError(
                "Expected terrain_nominal_clearance_range_m to satisfy 0 <= min <= max, got "
                f"{self.cfg.terrain_nominal_clearance_range_m}."
            )
