# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Isaac Sim Simulator first."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

"""Rest everything follows."""

import torch

from gs2_lab.tasks.manager_based.locomotion.path.mdp.commands.terrain_adaptive import (
    _apply_segment_linear_flatten,
    _build_special_band_mask,
    _extract_first_segment_indices,
    _map_levels_to_difficulty_row_center,
    _smooth_and_limit,
    _synthesize_single_event_from_segment,
)


def test_non_gap_profile_is_smoothed_and_limited():
    z_raw = torch.tensor([[0.0, 0.2, 0.0, 0.2, 0.0]], dtype=torch.float)
    z_smooth = _smooth_and_limit(z_raw, kernel=(0.2, 0.6, 0.2), passes=2, max_dz=0.06)
    assert torch.max(torch.abs(z_smooth[:, 1:] - z_smooth[:, :-1])) <= 0.06 + 1e-6


def test_map_levels_to_difficulty_row_center():
    levels = torch.tensor([0, 4, 9], dtype=torch.long)
    difficulty = _map_levels_to_difficulty_row_center(levels=levels, num_rows=10, difficulty_range=(0.0, 1.0))
    assert torch.allclose(difficulty, torch.tensor([0.05, 0.45, 0.95]))


def test_rule_band_with_tolerance_captures_near_boundary_vertices():
    path_xy = torch.tensor([[[0.49, 0.0], [0.51, 0.0], [0.62, 0.0]]], dtype=torch.float)
    env_origin_xy = torch.tensor([[0.0, 0.0]], dtype=torch.float)
    valid_vertices = torch.tensor([[True, True, True]])

    mask = _build_special_band_mask(
        path_xy=path_xy,
        env_origin_xy=env_origin_xy,
        valid_vertices=valid_vertices,
        r_in=torch.tensor([0.5]),
        r_out=torch.tensor([0.6]),
        tol=0.03,
        enabled=torch.tensor([True]),
    )
    assert torch.equal(mask, torch.tensor([[True, True, True]]))


def test_synthesize_single_event_from_segment_is_active():
    segment_mask = torch.tensor([[False, False, True, True, False, False]])
    valid_vertices = torch.tensor([[True, True, True, True, True, True]])
    end_index = torch.tensor([5])
    path_arc_s = torch.tensor([[0.0, 0.2, 0.4, 0.7, 0.9, 1.2]], dtype=torch.float)
    path_end_time = torch.tensor([1.0], dtype=torch.float)

    start_idx, end_idx, valid_segment = _extract_first_segment_indices(mask=segment_mask & valid_vertices, end_index=end_index)

    _, _, _, event_active, _, segment_ok = _synthesize_single_event_from_segment(
        start_idx=start_idx,
        end_idx=end_idx,
        valid_segment=valid_segment,
        path_arc_s=path_arc_s,
        path_end_time=path_end_time,
        path_dt=0.1,
        min_width_m=0.0,
        time_margin_s=0.25,
        jump_amp_scale=1.0,
        jump_amp_bias_m=0.05,
        jump_amp_clamp_m=(0.08, 0.3),
        jump_sigma_scale=1.0,
        jump_sigma_clamp_s=(0.12, 0.5),
    )

    assert bool(event_active[0, 0])
    assert bool(segment_ok[0])


def test_ring_flatten_only_changes_segment():
    z = torch.tensor([[0.2, 0.4, 0.6, 0.4, 0.2]], dtype=torch.float)
    start = torch.tensor([1], dtype=torch.long)
    end = torch.tensor([4], dtype=torch.long)
    use = torch.tensor([True])
    z_out = _apply_segment_linear_flatten(z_base=z, start_idx=start, end_idx=end, enabled=use)

    assert torch.allclose(z_out[:, :1], z[:, :1])
    assert torch.allclose(z_out[:, 4:], z[:, 4:])
