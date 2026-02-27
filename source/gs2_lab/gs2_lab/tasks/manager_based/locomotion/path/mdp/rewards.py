# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for path-command locomotion (walk-first minimal set)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import isaaclab.sim as sim_utils
from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshFloatingRingTerrainCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import WaypointWindowBaseCommand


_TERRAIN_WARP_MESH_CACHE: dict[str, Any] = {}
_SUB_TERRAIN_COL_RANGE_CACHE: dict[tuple[int, str], tuple[int, int]] = {}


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


def _resolve_sub_terrain_col_range(terrain_gen_cfg: Any, sub_terrain_name: str) -> tuple[int, int]:
    """Resolve [start_col, end_col] for a named sub-terrain under curriculum column assignment."""
    cache_key = (id(terrain_gen_cfg), sub_terrain_name)
    if cache_key in _SUB_TERRAIN_COL_RANGE_CACHE:
        return _SUB_TERRAIN_COL_RANGE_CACHE[cache_key]

    if sub_terrain_name not in terrain_gen_cfg.sub_terrains:
        available_names = list(terrain_gen_cfg.sub_terrains.keys())
        raise ValueError(
            f"Unknown sub-terrain '{sub_terrain_name}'. Available names: {available_names}."
        )

    num_cols = int(terrain_gen_cfg.num_cols)
    if num_cols <= 0:
        raise ValueError(f"Expected num_cols > 0, got {num_cols}.")

    proportions = [float(sub_cfg.proportion) for sub_cfg in terrain_gen_cfg.sub_terrains.values()]
    total = sum(proportions)
    if total <= 0.0:
        raise ValueError(f"Expected positive total sub-terrain proportion, got {total}.")

    proportions = [value / total for value in proportions]
    cumulative = torch.cumsum(torch.tensor(proportions, dtype=torch.float64), dim=0)
    sub_terrain_names = list(terrain_gen_cfg.sub_terrains.keys())
    target_index = sub_terrain_names.index(sub_terrain_name)

    col_ids = torch.arange(num_cols, dtype=torch.float64)
    ratios = col_ids / float(num_cols) + 1.0e-3
    col_sub_indices = torch.searchsorted(cumulative, ratios, right=False)
    target_cols = torch.nonzero(col_sub_indices == target_index, as_tuple=False).squeeze(-1)
    if target_cols.numel() == 0:
        raise ValueError(
            f"Sub-terrain '{sub_terrain_name}' does not map to any curriculum column with num_cols={num_cols}."
        )

    start_col = int(target_cols[0].item())
    end_col = int(target_cols[-1].item())
    _SUB_TERRAIN_COL_RANGE_CACHE[cache_key] = (start_col, end_col)
    return start_col, end_col


def ring_platform_full_air_nearby(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ring_sub_terrain_name: str,
    contact_force_threshold: float = 1.0,
    ring_margin_m: float = 0.15,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward full-air state near the floating-ring belt on a named ring sub-terrain."""
    if contact_force_threshold < 0.0:
        raise ValueError(f"Expected contact_force_threshold >= 0.0, got {contact_force_threshold}.")
    if ring_margin_m < 0.0:
        raise ValueError(f"Expected ring_margin_m >= 0.0, got {ring_margin_m}.")
    if len(ring_sub_terrain_name) == 0:
        raise ValueError("Expected non-empty ring_sub_terrain_name.")

    terrain = env.scene.terrain
    terrain_gen_cfg = terrain.cfg.terrain_generator
    if terrain_gen_cfg is None or not terrain_gen_cfg.curriculum:
        return torch.zeros(env.num_envs, device=env.device)

    target_sub_cfg = terrain_gen_cfg.sub_terrains.get(ring_sub_terrain_name)
    if target_sub_cfg is None:
        available_names = list(terrain_gen_cfg.sub_terrains.keys())
        raise ValueError(
            f"Unknown sub-terrain '{ring_sub_terrain_name}'. Available names: {available_names}."
        )

    if not isinstance(target_sub_cfg, MeshFloatingRingTerrainCfg):
        raise ValueError(
            f"Sub-terrain '{ring_sub_terrain_name}' must be MeshFloatingRingTerrainCfg, got {type(target_sub_cfg)}."
        )

    start_col, end_col = _resolve_sub_terrain_col_range(terrain_gen_cfg, ring_sub_terrain_name)
    col_mask = (terrain.terrain_types >= start_col) & (terrain.terrain_types <= end_col)

    asset = env.scene[asset_cfg.name]
    base_xy_w = asset.data.root_pos_w[:, :2]
    local_xy = base_xy_w - terrain.env_origins[:, :2]
    d_inf = torch.amax(torch.abs(local_xy), dim=1)

    ring_width_min, ring_width_max = target_sub_cfg.ring_width_range
    ring_width_ref = 0.5 * (float(ring_width_min) + float(ring_width_max))
    if ring_width_ref < 0.0:
        raise ValueError(f"Expected ring_width_ref >= 0.0, got {ring_width_ref}.")

    inner_half = 0.5 * float(target_sub_cfg.platform_width)
    outer_half = inner_half + ring_width_ref
    near_ring = (d_inf >= inner_half - ring_margin_m) & (d_inf <= outer_half + ring_margin_m)

    full_airborne = _full_airborne_mask(env, sensor_cfg=sensor_cfg, contact_force_threshold=contact_force_threshold)
    return col_mask.to(dtype=d_inf.dtype) * near_ring.to(dtype=d_inf.dtype) * full_airborne.to(dtype=d_inf.dtype)


def jump_peak_height_tracking_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    amp_min: float = 0.03,
    phase_beta: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    contact_force_threshold: float = 1.0,
    grounded_scale: float = 0.0,
) -> torch.Tensor:
    """Reward jump peak height only when feet are fully airborne (or scaled when grounded)."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")
    if contact_force_threshold < 0.0:
        raise ValueError(f"Expected contact_force_threshold >= 0.0, got {contact_force_threshold}.")
    if grounded_scale < 0.0:
        raise ValueError(f"Expected grounded_scale >= 0.0, got {grounded_scale}.")

    term = _get_path_term(env, command_name)
    has_jump_intent, amp, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    peak_gate = _gaussian_phase_gate(term.path_time_ref, mu, sigma, center_offset_sigma=0.0, width_scale=phase_beta)

    asset = env.scene["robot"]
    base_z_now = term.get_reference_base_z_now(term.path_time_ref)
    base_height_rel = asset.data.root_pos_w[:, 2] - base_z_now
    peak_height_error = base_height_rel - amp
    peak_height_tracking = torch.exp(-torch.square(peak_height_error / std))
    full_airborne = _full_airborne_mask(env, sensor_cfg=sensor_cfg, contact_force_threshold=contact_force_threshold)
    airborne_gate = torch.where(
        full_airborne,
        torch.ones_like(peak_height_tracking),
        torch.full_like(peak_height_tracking, grounded_scale),
    )
    return peak_height_tracking * peak_gate * has_jump_intent.to(peak_height_tracking.dtype) * airborne_gate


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


def jump_flight_no_air_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    contact_force_threshold: float = 1.0,
    amp_min: float = 0.03,
    phase_beta: float = 1.3,
    no_flight_penalty: float = 0.3,
) -> torch.Tensor:
    """Penalize non-flight state during jump peak phase."""
    if contact_force_threshold < 0.0:
        raise ValueError(f"Expected contact_force_threshold >= 0.0, got {contact_force_threshold}.")
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")
    if no_flight_penalty < 0.0:
        raise ValueError(f"Expected no_flight_penalty >= 0.0, got {no_flight_penalty}.")

    term = _get_path_term(env, command_name)
    has_jump_intent, _, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    peak_gate = _gaussian_phase_gate(term.path_time_ref, mu, sigma, center_offset_sigma=0.0, width_scale=phase_beta)

    full_airborne = _full_airborne_mask(env, sensor_cfg=sensor_cfg, contact_force_threshold=contact_force_threshold)
    no_air_mask = (~full_airborne).to(peak_gate.dtype)
    return peak_gate * has_jump_intent.to(peak_gate.dtype) * no_air_mask * no_flight_penalty


def jump_non_peak_vz_abs_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    amp_min: float = 0.03,
    phase_beta: float = 1.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize vertical velocity magnitude outside peak phase to discourage continuous hopping."""
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")

    term = _get_path_term(env, command_name)
    has_jump_intent, _, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    peak_gate = _gaussian_phase_gate(term.path_time_ref, mu, sigma, center_offset_sigma=0.0, width_scale=phase_beta)
    non_peak_gate = 1.0 - peak_gate

    asset = env.scene[asset_cfg.name]
    vz_abs = asset.data.root_lin_vel_w[:, 2].abs()
    return vz_abs * non_peak_gate * has_jump_intent.to(vz_abs.dtype)


def jump_takeoff_upward_velocity(
    env: ManagerBasedRLEnv,
    command_name: str,
    amp_min: float = 0.03,
    phase_alpha: float = 1.2,
    phase_beta: float = 1.3,
    std: float = 0.80,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward takeoff vertical velocity around amplitude-derived ballistic target speed."""
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")

    term = _get_path_term(env, command_name)
    has_jump_intent, amp, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    takeoff_gate = _gaussian_phase_gate(
        term.path_time_ref, mu, sigma, center_offset_sigma=-phase_alpha, width_scale=phase_beta
    )

    asset = env.scene[asset_cfg.name]
    # Ballistic estimate for peak-height target: v = sqrt(2 * g * A).
    target_vz = torch.sqrt(2.0 * 9.81 * torch.clamp_min(amp, 0.0))
    vz_error = asset.data.root_lin_vel_w[:, 2] - target_vz
    vz_tracking = torch.exp(-torch.square(vz_error / std))
    return vz_tracking * takeoff_gate * has_jump_intent.to(vz_tracking.dtype)


def jump_takeoff_tangent_speed_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    amp_min: float = 0.03,
    phase_alpha: float = 1.2,
    phase_beta: float = 1.3,
    std: float = 0.35,
    height_ratio: float = 0.2,
    gravity: float = 9.81,
    ref_speed_min: float = 0.0,
    ref_speed_max: float = 3.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward takeoff tangential speed tracking from jump spatial width and ballistic flight time.

    The reference speed is derived from:
    1) Jump spatial width in XY around event center `mu`, computed by thresholding Gaussian height
       at `height_ratio * amplitude` which gives boundary offsets `+/- beta * sigma`,
       where `beta = sqrt(2 * ln(1 / height_ratio))`.
    2) Ballistic flight-time estimate for peak height `amp`: `t_flight = 2 * sqrt(2 * amp / g)`.
    3) `v_ref = width_xy / t_flight`, then clamped into `[ref_speed_min, ref_speed_max]`.
    """
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")
    if height_ratio <= 0.0 or height_ratio >= 1.0:
        raise ValueError(f"Expected height_ratio in (0, 1), got {height_ratio}.")
    if gravity <= 0.0:
        raise ValueError(f"Expected gravity > 0.0, got {gravity}.")
    if ref_speed_min < 0.0 or ref_speed_min > ref_speed_max:
        raise ValueError(
            f"Expected ref_speed bounds to satisfy 0 <= min <= max, got min={ref_speed_min}, max={ref_speed_max}."
        )

    term = _get_path_term(env, command_name)
    has_jump_intent, amp, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    takeoff_gate = _gaussian_phase_gate(
        term.path_time_ref, mu, sigma, center_offset_sigma=-phase_alpha, width_scale=phase_beta
    )

    beta = torch.sqrt(torch.tensor(2.0 * math.log(1.0 / height_ratio), device=sigma.device, dtype=sigma.dtype))
    left_t = torch.clamp(mu - beta * sigma, min=0.0)
    right_t = torch.minimum(mu + beta * sigma, term.path_end_time)

    width_query_t = torch.stack([left_t, right_t], dim=1)
    width_points_xy = term._interpolate_vector(term.path_xy_w, width_query_t, term.path_vertex_count) # type: ignore
    width_xy = torch.linalg.norm(width_points_xy[:, 1, :] - width_points_xy[:, 0, :], dim=1)

    flight_time = 2.0 * torch.sqrt(2.0 * torch.clamp_min(amp, 0.0) / gravity)
    flight_time = torch.clamp_min(flight_time, 1.0e-3)
    ref_tangent_speed = width_xy / flight_time
    ref_tangent_speed = torch.clamp(ref_tangent_speed, min=ref_speed_min, max=ref_speed_max)

    tangent_vec = width_points_xy[:, 1, :] - width_points_xy[:, 0, :]
    tangent_norm = torch.linalg.norm(tangent_vec, dim=1)
    tangent_dir = tangent_vec / torch.clamp_min(tangent_norm.unsqueeze(1), 1.0e-6)

    asset = env.scene[asset_cfg.name]
    v_xy = asset.data.root_lin_vel_w[:, :2]
    v_tangent = torch.sum(v_xy * tangent_dir, dim=1)
    v_tangent = torch.clamp_min(v_tangent, 0.0)

    speed_error = v_tangent - ref_tangent_speed
    speed_tracking = torch.exp(-torch.square(speed_error / std))
    return speed_tracking * takeoff_gate * has_jump_intent.to(speed_tracking.dtype)


def jump_landing_stability_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    amp_min: float = 0.03,
    phase_alpha: float = 1.2,
    phase_beta: float = 1.3,
    vz_tol: float = 0.10,
    ang_vel_xy_scale: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hard landing and excessive body angular velocity near landing phase."""
    if phase_beta <= 0.0:
        raise ValueError(f"Expected phase_beta > 0.0, got {phase_beta}.")
    if vz_tol < 0.0:
        raise ValueError(f"Expected vz_tol >= 0.0, got {vz_tol}.")
    if ang_vel_xy_scale < 0.0:
        raise ValueError(f"Expected ang_vel_xy_scale >= 0.0, got {ang_vel_xy_scale}.")

    term = _get_path_term(env, command_name)
    has_jump_intent, _, mu, sigma = _select_primary_jump_event(term, amp_min=amp_min)
    landing_gate = _gaussian_phase_gate(
        term.path_time_ref, mu, sigma, center_offset_sigma=phase_alpha, width_scale=phase_beta
    )

    asset = env.scene[asset_cfg.name]
    downward_impact = torch.clamp_min(-asset.data.root_lin_vel_w[:, 2] - vz_tol, 0.0)
    ang_vel_xy = torch.linalg.norm(asset.data.root_ang_vel_w[:, :2], dim=1)
    landing_penalty = downward_impact + ang_vel_xy_scale * ang_vel_xy
    return landing_penalty * landing_gate * has_jump_intent.to(landing_penalty.dtype)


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
