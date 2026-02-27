# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-height waypoint command without jump events."""

from __future__ import annotations

import torch

from .base import WaypointWindowBaseCommand
from .cfg import WaypointWindowCommandCfg


class WaypointWindowCommand(WaypointWindowBaseCommand):
    """Base waypoint command with flat-height z profile and no jump event."""

    cfg: WaypointWindowCommandCfg

    def _get_max_events(self) -> int:
        return 1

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
        del env_ids_tensor, end_time, path_xy, terrain_z, terrain_hit_mask, valid_vertices, end_index, path_arc_s_xy

        base_h_min, base_h_max = self.cfg.path_base_height_range
        path_base_height = torch.empty(num_envs, device=self.device).uniform_(base_h_min, base_h_max)
        path_base_z = path_base_height.unsqueeze(1).expand(-1, self._k_max)

        event_amp = torch.zeros(num_envs, 1, device=self.device)
        event_mu_t = torch.zeros(num_envs, 1, device=self.device)
        event_sigma_t = torch.ones(num_envs, 1, device=self.device)
        event_active_mask = torch.zeros(num_envs, 1, dtype=torch.bool, device=self.device)

        return (
            path_base_z,
            event_amp,
            event_mu_t,
            event_sigma_t,
            event_active_mask,
            {"path_base_height": path_base_height},
        )

    def _init_strategy_state(self):
        self.path_base_height = torch.zeros(self.num_envs, device=self.device)

    def _commit_strategy_state(self, env_ids_tensor: torch.Tensor, strategy_state: dict[str, torch.Tensor]):
        self.path_base_height[env_ids_tensor] = strategy_state["path_base_height"]

    def _append_strategy_finite_mask(self, finite_env_mask: torch.Tensor) -> torch.Tensor:
        return finite_env_mask & torch.isfinite(self.path_base_height)

    def _validate_cfg_strategy(self):
        h_min, h_max = self.cfg.path_base_height_range
        if h_min > h_max:
            raise ValueError(
                "Expected path_base_height_range to satisfy min <= max, got "
                f"{self.cfg.path_base_height_range}."
            )

    def get_reference_base_z_now(self, tau: torch.Tensor) -> torch.Tensor:
        del tau
        return self.path_base_height
