# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command terms for path-conditioned locomotion (Phase A skeleton)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class WaypointWindowCommand(CommandTerm):
    """Minimal waypoint-window command skeleton for Phase A.

    This class intentionally keeps only the public command-term contract and minimal
    state buffers required by downstream terms. The full playback implementation is
    scheduled for Phase B.
    """

    cfg: WaypointWindowCommandCfg

    def __init__(self, cfg: WaypointWindowCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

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

        self.command_buffer = torch.zeros(self.num_envs, self.cfg.num_waypoints * 3, device=self.device)
        self.waypoint_window = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)

        self.path_time_ref = torch.zeros(self.num_envs, device=self.device)
        self.path_duration = torch.full((self.num_envs,), duration_min, device=self.device)
        self.speed_scale = torch.full((self.num_envs,), speed_min, device=self.device)
        self.progress_delta = torch.zeros(self.num_envs, device=self.device)

        # Keep these diagnostics as the canonical command-side tracking signals.
        self.e_xy = torch.zeros(self.num_envs, device=self.device)
        self.e_z = torch.zeros(self.num_envs, device=self.device)

        # Downstream terms still read these names in Phase A.
        self.cross_track_error_xy = self.e_xy
        self.height_error = self.e_z

        self.metrics["e_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["e_z"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_time_ref"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "WaypointWindowCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tNum waypoints: {self.cfg.num_waypoints}, waypoint_dt: {self.cfg.waypoint_dt}\n"
        msg += f"\tPath dt: {self.cfg.path_dt}, speed_scale_range: {self.cfg.speed_scale_range}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    def _update_metrics(self):
        self.metrics["e_xy"] += self.e_xy
        self.metrics["e_z"] += self.e_z
        self.metrics["path_time_ref"] += self.path_time_ref

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids_tensor = self._resolve_env_ids(env_ids)
        if env_ids_tensor.numel() == 0:
            return

        speed_min, speed_max = self.cfg.speed_scale_range
        duration_min, duration_max = self.cfg.path_duration_s_range

        self.speed_scale[env_ids_tensor] = torch.empty(env_ids_tensor.numel(), device=self.device).uniform_(
            speed_min, speed_max
        )
        self.path_duration[env_ids_tensor] = torch.empty(env_ids_tensor.numel(), device=self.device).uniform_(
            duration_min, duration_max
        )

        self.path_time_ref[env_ids_tensor] = 0.0
        self.progress_delta[env_ids_tensor] = 0.0

        self.waypoint_window[env_ids_tensor] = 0.0
        self.command_buffer[env_ids_tensor] = 0.0

        self.e_xy[env_ids_tensor] = 0.0
        self.e_z[env_ids_tensor] = 0.0

    def _update_command(self):
        dt = float(self._env.step_dt)

        path_time_next = self.path_time_ref + self.speed_scale * dt
        clamped_path_time = torch.minimum(path_time_next, self.path_duration)

        self.progress_delta[:] = clamped_path_time - self.path_time_ref
        self.path_time_ref[:] = clamped_path_time

        self.e_xy[:] = torch.linalg.norm(self.waypoint_window[:, 0, :2], dim=1)
        self.e_z[:] = self.waypoint_window[:, 0, 2].abs()

        self.command_buffer[:] = self.waypoint_window.reshape(self.num_envs, -1)

        finite_mask = torch.isfinite(self.command_buffer)
        if not torch.all(finite_mask):
            invalid_env_mask = ~torch.all(finite_mask, dim=1)
            invalid_env_ids = torch.nonzero(invalid_env_mask, as_tuple=False).squeeze(-1)
            invalid_count = int(invalid_env_ids.numel())
            raise RuntimeError(
                "Non-finite values detected in waypoint-window command buffer. "
                f"invalid_env_count={invalid_count}, "
                f"invalid_env_ids={invalid_env_ids.tolist()[:32]}"
            )

    def _set_debug_vis_impl(self, debug_vis: bool):
        del debug_vis

    def _debug_vis_callback(self, event):
        del event

    def _resolve_env_ids(self, env_ids: Sequence[int]) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)


@configclass
class WaypointWindowCommandCfg(CommandTermCfg):
    """Configuration for the waypoint-window command skeleton."""

    class_type: type = WaypointWindowCommand

    asset_name: str = MISSING

    num_waypoints: int = MISSING
    path_dt: float = MISSING
    waypoint_dt: float = MISSING

    speed_scale_range: tuple[float, float] = MISSING
    resample_period_range_s: tuple[float, float] = MISSING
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

    debug_vis: bool = False

    def __post_init__(self):
        # Base env cfg leaves many fields as MISSING and task cfgs fill them later.
        # Defer validation to command-term runtime construction.
        if self.resample_period_range_s is MISSING:
            return

        # Keep compatibility with the base CommandTerm scheduler while exposing
        # spec-consistent naming to task configs.
        self.resampling_time_range = self.resample_period_range_s
