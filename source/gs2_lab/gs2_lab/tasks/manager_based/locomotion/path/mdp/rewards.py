# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for path-command locomotion (walk-first minimal set)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import isaaclab.sim as sim_utils
from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import WaypointWindowBaseCommand


_TERRAIN_WARP_MESH_CACHE: dict[str, Any] = {}


def _get_or_create_terrain_warp_mesh(terrain_prim_path: str, device: str):
    if terrain_prim_path in _TERRAIN_WARP_MESH_CACHE:
        return _TERRAIN_WARP_MESH_CACHE[terrain_prim_path]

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

    _TERRAIN_WARP_MESH_CACHE[terrain_prim_path] = warp_mesh
    return warp_mesh


def _get_path_term(env: ManagerBasedRLEnv, command_name: str) -> WaypointWindowBaseCommand:
    """Get the path command term from the command manager."""
    return env.command_manager.get_term(command_name)


def path_progress_tanh(env: ManagerBasedRLEnv, command_name: str, delta_s_scale: float = 0.02) -> torch.Tensor:
    """Reward positive progress along the path using a soft saturation.

    The progress signal is provided by the command term as `progress_delta` (shape: (num_envs,)).
    We use `tanh` to avoid overly preferring rare large progress spikes over smooth and stable tracking.
    """
    if delta_s_scale <= 0.0:
        raise ValueError(f"Expected delta_s_scale > 0.0, got {delta_s_scale}.")

    term = _get_path_term(env, command_name)
    delta_s = torch.clamp(term.progress_delta, min=0.0)
    return torch.tanh(delta_s / delta_s_scale)


def track_path_xy_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward XY cross-track accuracy with an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")

    term = _get_path_term(env, command_name)
    error = term.e_xy
    return torch.exp(-torch.square(error / std))


def track_path_z_abs_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward absolute Z-height tracking accuracy with an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")

    term = _get_path_term(env, command_name)
    error = term.e_z.abs()
    return torch.exp(-torch.square(error / std))


def track_path_heading_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    degenerate_neutral: bool = True,
    min_tangent_norm: float = 0.0,
) -> torch.Tensor:
    """Reward heading alignment to path tangent in command frame using an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")
    if min_tangent_norm < 0.0:
        raise ValueError(f"Expected min_tangent_norm >= 0.0, got {min_tangent_norm}.")

    term = _get_path_term(env, command_name)
    tangent_dir_c = term.tangent_dir_c

    cos_error = torch.clamp(tangent_dir_c[:, 0], min=-1.0, max=1.0)
    heading_error = torch.arccos(cos_error)
    reward = torch.exp(-torch.square(heading_error / std))

    if degenerate_neutral:
        tangent_norm = torch.linalg.norm(tangent_dir_c, dim=1)
        degenerate_mask = term.degenerate_path | (tangent_norm < min_tangent_norm)
        reward = torch.where(degenerate_mask, torch.zeros_like(reward), reward)

    return reward


def _select_primary_jump_event(
    term: WaypointWindowBaseCommand, amp_min: float = 0.03
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the active positive jump event that is closest to current path reference time."""
    if amp_min < 0.0:
        raise ValueError(f"Expected amp_min >= 0.0, got {amp_min}.")

    tau = term.path_time_ref
    active_positive = term.event_active_mask & (term.event_amp > amp_min)
    has_jump_intent = torch.any(active_positive, dim=1)

    abs_delta_t = torch.abs(term.event_mu_t - tau.unsqueeze(1))
    inf_value = torch.full_like(abs_delta_t, float("inf"))
    masked_abs_delta_t = torch.where(active_positive, abs_delta_t, inf_value)
    closest_idx = torch.argmin(masked_abs_delta_t, dim=1, keepdim=True)

    amp = torch.gather(term.event_amp, dim=1, index=closest_idx).squeeze(1)
    mu = torch.gather(term.event_mu_t, dim=1, index=closest_idx).squeeze(1)
    sigma = torch.gather(term.event_sigma_t, dim=1, index=closest_idx).squeeze(1)
    sigma = torch.clamp_min(sigma, 1.0e-3)

    amp = torch.where(has_jump_intent, amp, torch.zeros_like(amp))
    mu = torch.where(has_jump_intent, mu, tau)
    sigma = torch.where(has_jump_intent, sigma, torch.ones_like(sigma))
    return has_jump_intent, amp, mu, sigma


def _gaussian_phase_gate(
    tau: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    center_offset_sigma: float = 0.0,
    width_scale: float = 1.0,
) -> torch.Tensor:
    """Compute a Gaussian phase gate centered at mu + center_offset_sigma * sigma."""
    if width_scale <= 0.0:
        raise ValueError(f"Expected width_scale > 0.0, got {width_scale}.")

    gate_center = mu + center_offset_sigma * sigma
    gate_width = torch.clamp_min(width_scale * sigma, 1.0e-3)
    normalized = (tau - gate_center) / gate_width
    return torch.exp(-0.5 * torch.square(normalized))


def _full_airborne_mask(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    contact_force_threshold: float,
) -> torch.Tensor:
    """Return whether all selected bodies are airborne in each environment."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = torch.linalg.norm(contact_forces, dim=-1).max(dim=1)[0] > contact_force_threshold
    return torch.sum(in_contact.to(torch.long), dim=1) == 0


def jump_flight_full_air(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    contact_force_threshold: float = 1.0,
    amp_min: float = 0.03,
    phase_beta: float = 1.3,
) -> torch.Tensor:
    """Reward full-air state during jump peak phase."""
    if contact_force_threshold < 0.0:
        raise ValueError(f"Expected contact_force_threshold >= 0.0, got {contact_force_threshold}.")
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")

    term = _get_path_term(env, command_name)
    has_jump_intent, _, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    peak_gate = _gaussian_phase_gate(term.path_time_ref, mu, sigma, center_offset_sigma=0.0, width_scale=phase_beta)

    full_airborne = _full_airborne_mask(env, sensor_cfg=sensor_cfg, contact_force_threshold=contact_force_threshold)
    return peak_gate * has_jump_intent.to(peak_gate.dtype) * full_airborne.to(peak_gate.dtype)


def path_feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    ref_speed_min: float = 0.1,
) -> torch.Tensor:
    """Reward foot air-time at touchdown when path reference speed is active.

    Compared with the velocity-task `feet_air_time`, this version uses path semantics
    for motion gating instead of velocity-command magnitude.
    """
    if threshold < 0.0:
        raise ValueError(f"Expected threshold >= 0.0, got {threshold}.")
    if ref_speed_min < 0.0:
        raise ValueError(f"Expected ref_speed_min >= 0.0, got {ref_speed_min}.")

    term = _get_path_term(env, command_name)

    if term.window_points_w.shape[1] >= 2:
        waypoint_dt = float(term.cfg.waypoint_dt)
        if waypoint_dt <= 0.0:
            raise ValueError(f"Expected waypoint_dt > 0.0, got {waypoint_dt}.")
        ref_speed = (
            torch.linalg.norm(term.window_points_w[:, 1, :2] - term.window_points_w[:, 0, :2], dim=1) / waypoint_dt
        )
    else:
        # Fallback for degenerate one-waypoint configs.
        ref_speed = torch.clamp_min(term.progress_delta / env.step_dt, 0.0)

    active_mask = ref_speed > ref_speed_min

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    return reward * active_mask.to(reward.dtype)


def path_stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    ref_speed_max: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint deviation from default pose when path reference speed is near zero."""
    if ref_speed_max < 0.0:
        raise ValueError(f"Expected ref_speed_max >= 0.0, got {ref_speed_max}.")

    term = _get_path_term(env, command_name)

    if term.window_points_w.shape[1] >= 2:
        waypoint_dt = float(term.cfg.waypoint_dt)
        if waypoint_dt <= 0.0:
            raise ValueError(f"Expected waypoint_dt > 0.0, got {waypoint_dt}.")
        ref_speed = (
            torch.linalg.norm(term.window_points_w[:, 1, :2] - term.window_points_w[:, 0, :2], dim=1) / waypoint_dt
        )
    else:
        # Fallback for degenerate one-waypoint configs.
        ref_speed = torch.clamp_min(term.progress_delta / env.step_dt, 0.0)

    stand_still_mask = ref_speed < ref_speed_max
    return mdp.joint_deviation_l1(env, asset_cfg) * stand_still_mask.to(dtype=term.progress_delta.dtype)


def feet_edge_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    terrain_prim_path: str = "/World/ground",
    edge_width_thresh: float = 0.05,
    contact_force_threshold: float = 1.0,
    ray_start_offset: float = 0.5,
) -> torch.Tensor:
    """Penalize feet that are on the edge of terrain gaps using ray-casting."""
    if edge_width_thresh <= 0.0:
        raise ValueError(f"Expected edge_width_thresh > 0.0, got {edge_width_thresh}.")
    if contact_force_threshold < 0.0:
        raise ValueError(f"Expected contact_force_threshold >= 0.0, got {contact_force_threshold}.")
    if ray_start_offset <= 0.0:
        raise ValueError(f"Expected ray_start_offset > 0.0, got {ray_start_offset}.")

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = torch.linalg.norm(contact_forces, dim=-1).max(dim=1)[0] > contact_force_threshold

    asset = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    device = foot_pos_w.device
    dtype = foot_pos_w.dtype

    offsets = torch.tensor(
        [
            [edge_width_thresh, 0.0, 0.0],
            [-edge_width_thresh, 0.0, 0.0],
            [0.0, edge_width_thresh, 0.0],
            [0.0, -edge_width_thresh, 0.0],
            [edge_width_thresh, edge_width_thresh, 0.0],
            [edge_width_thresh, -edge_width_thresh, 0.0],
            [-edge_width_thresh, edge_width_thresh, 0.0],
            [-edge_width_thresh, -edge_width_thresh, 0.0],
        ],
        device=device,
        dtype=dtype,
    )
    center_pos = foot_pos_w.unsqueeze(2)
    ring_pos = center_pos + offsets.view(1, 1, -1, 3)
    sample_pos = torch.cat([center_pos, ring_pos], dim=2)

    ray_starts = sample_pos.clone()
    ray_starts[..., 2] += ray_start_offset
    ray_dirs = torch.zeros_like(ray_starts)
    ray_dirs[..., 2] = -1.0

    terrain_mesh = _get_or_create_terrain_warp_mesh(terrain_prim_path, device=str(device))
    ray_hits = raycast_mesh(ray_starts, ray_dirs, mesh=terrain_mesh, max_dist=ray_start_offset + 5.0)[0]
    hit_mask = torch.isfinite(ray_hits[..., 2])
    hit_center = hit_mask[..., 0]
    hit_ring = hit_mask[..., 1:]
    edge_mask = hit_center & (~hit_ring).any(dim=-1)

    edge_contact = edge_mask & in_contact
    return torch.sum(edge_contact, dim=1).to(dtype)
