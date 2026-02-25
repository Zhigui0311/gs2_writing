# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom height-field terrain for circular ring pits."""

from __future__ import annotations

import numpy as np
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


def _lerp_range(value_range: tuple[float, float], difficulty: float) -> float:
    return value_range[0] + difficulty * (value_range[1] - value_range[0])


@height_field_to_mesh
def hf_ring_pit_terrain(difficulty: float, cfg: "HfRingPitTerrainCfg") -> np.ndarray:
    """Generate a circular ring pit via radial masking on a flat height-field."""
    if not (0.0 <= difficulty <= 1.0):
        raise ValueError(f"Expected difficulty in [0, 1], got {difficulty}.")

    ring_inner_radius = _lerp_range(cfg.ring_inner_radius_range_m, difficulty)
    ring_width = _lerp_range(cfg.ring_width_range_m, difficulty)
    pit_depth = _lerp_range(cfg.pit_depth_range_m, difficulty)

    if ring_inner_radius <= 0.0:
        raise ValueError(f"Expected positive ring inner radius, got {ring_inner_radius}.")
    if ring_width <= 0.0:
        raise ValueError(f"Expected positive ring width, got {ring_width}.")
    if pit_depth <= 0.0:
        raise ValueError(f"Expected positive pit depth, got {pit_depth}.")

    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    if width_pixels <= 0 or length_pixels <= 0:
        raise ValueError(
            f"Invalid height-field resolution from size={cfg.size}, horizontal_scale={cfg.horizontal_scale}."
        )

    center_x = 0.5 * cfg.size[0] + cfg.ring_center_offset_xy_m[0]
    center_y = 0.5 * cfg.size[1] + cfg.ring_center_offset_xy_m[1]
    if not (0.0 <= center_x <= cfg.size[0]) or not (0.0 <= center_y <= cfg.size[1]):
        raise ValueError(
            f"Ring center ({center_x}, {center_y}) is outside terrain bounds size={cfg.size}. "
            "Check ring_center_offset_xy_m."
        )

    ring_outer_radius = ring_inner_radius + ring_width
    max_feasible_radius = min(center_x, cfg.size[0] - center_x, center_y, cfg.size[1] - center_y)
    if ring_outer_radius >= max_feasible_radius:
        raise ValueError(
            f"Ring outer radius {ring_outer_radius:.4f} exceeds terrain bounds (max {max_feasible_radius:.4f}). "
            "Reduce inner radius/width or center offset."
        )

    x_coords = np.arange(width_pixels, dtype=np.float32) * cfg.horizontal_scale
    y_coords = np.arange(length_pixels, dtype=np.float32) * cfg.horizontal_scale
    xx, yy = np.meshgrid(x_coords, y_coords, indexing="ij")
    rr = np.sqrt(np.square(xx - center_x) + np.square(yy - center_y))

    ring_mask = np.logical_and(rr >= ring_inner_radius, rr <= ring_outer_radius)
    depth_discrete = int(np.rint(pit_depth / cfg.vertical_scale))
    if depth_discrete <= 0:
        raise ValueError(
            f"Pit depth {pit_depth} is too small for vertical_scale={cfg.vertical_scale}; got {depth_discrete} cells."
        )

    heights = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    heights[ring_mask] = -depth_discrete
    return heights


@configclass
class HfRingPitTerrainCfg(HfTerrainBaseCfg):
    """Configuration for a circular ring pit height-field terrain."""

    function = hf_ring_pit_terrain

    ring_inner_radius_range_m: tuple[float, float] = (1.0, 1.4)
    ring_width_range_m: tuple[float, float] = (0.25, 0.45)
    pit_depth_range_m: tuple[float, float] = (0.12, 0.22)
    ring_center_offset_xy_m: tuple[float, float] = (0.0, 0.0)
