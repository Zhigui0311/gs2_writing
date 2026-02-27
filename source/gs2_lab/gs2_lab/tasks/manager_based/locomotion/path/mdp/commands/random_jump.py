# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Random jump/dip waypoint command."""

from __future__ import annotations

import torch

from .base import WaypointWindowBaseCommand
from .cfg import WaypointWindowRandomJumpCommandCfg


class WaypointWindowRandomJumpCommand(WaypointWindowBaseCommand):
    """Waypoint command with random jump/dip events."""

    cfg: WaypointWindowRandomJumpCommandCfg

    def _get_max_events(self) -> int:
        return int(self.cfg.num_jumps) + int(self.cfg.num_dips)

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
        del env_ids_tensor, path_xy, terrain_z, terrain_hit_mask, valid_vertices, end_index, path_arc_s_xy
        base_h_min, base_h_max = self.cfg.path_base_height_range
        path_base_height = torch.empty(num_envs, device=self.device).uniform_(base_h_min, base_h_max)
        path_base_z = path_base_height.unsqueeze(1).expand(-1, self._k_max)
        event_amp, event_mu_t, event_sigma_t, event_active_mask = self._sample_z_events(num_envs, end_time)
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

    def get_reference_base_z_now(self, tau: torch.Tensor) -> torch.Tensor:
        del tau
        return self.path_base_height

    def _sample_z_events(
        self, num_envs: int, path_end_time: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        max_events = self.event_amp.shape[1]

        amp = torch.zeros(num_envs, max_events, device=self.device)
        mu_t = torch.zeros(num_envs, max_events, device=self.device)
        sigma_t = torch.ones(num_envs, max_events, device=self.device)
        active = torch.zeros(num_envs, max_events, dtype=torch.bool, device=self.device)

        n_jump = int(self.cfg.num_jumps)
        n_dip = int(self.cfg.num_dips)
        n_total = n_jump + n_dip
        if n_total == 0:
            return amp, mu_t, sigma_t, active

        if n_total > max_events:
            raise RuntimeError(f"Configured events exceed buffer capacity: n_total={n_total}, max_events={max_events}.")

        jump_amp = torch.empty(num_envs, n_jump, device=self.device).uniform_(*self.cfg.jump_amplitude_range_m)
        dip_amp = -torch.empty(num_envs, n_dip, device=self.device).uniform_(*self.cfg.dip_amplitude_range_m)
        amp_raw = torch.cat([jump_amp, dip_amp], dim=1)

        if n_jump > 0 and n_dip > 0:
            perm = torch.argsort(torch.rand(num_envs, n_total, device=self.device), dim=1)
            amp_raw = torch.gather(amp_raw, 1, perm)

        t_min_cfg, t_max_cfg = self.cfg.event_time_range_s
        upper = torch.minimum(torch.full((num_envs,), t_max_cfg, device=self.device), path_end_time)
        lower = torch.minimum(torch.full((num_envs,), t_min_cfg, device=self.device), upper)
        path_duration = upper - lower

        slot_duration = path_duration / n_total
        slot_centers = (torch.arange(n_total, device=self.device, dtype=torch.float) + 0.5) / n_total
        base_times = lower.unsqueeze(1) + path_duration.unsqueeze(1) * slot_centers.unsqueeze(0)

        jitter_range = self.cfg.event_jitter_ratio * slot_duration
        jitter = (torch.rand(num_envs, n_total, device=self.device) * 2 - 1) * jitter_range.unsqueeze(1)
        mu_raw = torch.clamp(base_times + jitter, lower.unsqueeze(1), upper.unsqueeze(1))

        sigma_raw = torch.empty(num_envs, n_total, device=self.device).uniform_(*self.cfg.event_sigma_s_range)
        sigma_raw = torch.clamp_min(sigma_raw, 1.0e-3)

        amp[:, :n_total] = amp_raw
        mu_t[:, :n_total] = mu_raw
        sigma_t[:, :n_total] = sigma_raw
        active[:, :n_total] = True
        return amp, mu_t, sigma_t, active
