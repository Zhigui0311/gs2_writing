# Path Command Design (As Implemented)

This document describes the **path-shape command** used by the manager-based locomotion tasks under
`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/`. The description is **code-faithful** to the current
implementation (not a proposal).

## 1) High-level idea

Instead of commanding a single velocity or a single goal pose, the policy is conditioned on a **window of future
waypoints** sampled along a generated path. The window is **arc-length spaced** (shape-centric, no explicit timing),
and expressed as **relative vectors in the robot’s yaw-aligned body frame**.

The current implementation supports:

- A **2D quadratic Bezier** centerline in the environment frame (XY).
- An optional **vertical profile** (Z) composed of half-cosine “events” (bumps / dips) on top of a sampled base height.
- Per-environment **projection/tracking metrics** (progress and path-relative errors) and optional debug visualization.

## 2) Command representation

### 2.1 What the policy receives

The command term is `WindowedPathCommand` (`.../path/mdp/commands.py`). It exposes a flattened vector:

- `num_waypoints = 12`
- per waypoint: 3 values `[dx, dy, dz]`
- total command dim: `num_waypoints * 3 = 36`

These values are **not absolute waypoint coordinates**. They are **relative displacement vectors** from the robot base
to each waypoint, rotated into a yaw-only body frame.

### 2.2 Waypoint sampling along the path (shape-only)

Waypoints are sampled using **arc-length offsets**:

- Offsets: `offset_s[i] = i * waypoint_spacing`, with `waypoint_spacing = 0.10 m`
- The window therefore spans `(num_waypoints - 1) * waypoint_spacing = 1.1 m` ahead (including the 0-offset point).

Internally:

1. The robot’s current XY position is projected onto the Bezier curve to get a parametric coordinate `u_proj ∈ [0, 1]`.
2. `u_proj` is converted to arc-length `s_proj` using a precomputed LUT.
3. Future arc-lengths `future_s = clamp(s_proj + offset_s, max=path_len)` are mapped back to `future_u`.
4. The Bezier curve (XY) and vertical profile (Z) are evaluated at `future_u` to form environment-frame waypoints.

### 2.3 Coordinate frames (yaw-only body frame)

The command stored in `command_buffer` is computed as:

1. Environment frame waypoint positions `p_e` (relative to env origin) are computed.
2. Relative vectors in environment frame: `v_e = p_e - root_pos_e`.
3. Rotate into body frame using the **inverse yaw quaternion** only:
   `v_b = R_yaw(root_quat_w)^{-1} * v_e`.
4. Flatten `v_b` into `(num_envs, num_waypoints * 3)`.

This matches the “yaw-free” spirit: the policy sees future geometry in a **heading-aligned local frame**, without
explicit yaw command channels.

## 3) Path generation

### 3.1 Planar centerline (quadratic Bezier in env frame)

At (re)sample time, a single path is created per environment:

- `p0_xy`: robot base XY at sampling time (in environment frame).
- `p1_xy`: control point sampled inside terrain bounds (polar sampling inside a bounding box).
- `p2_xy`: end point sampled inside terrain bounds (also polar sampling).

An **arc-length LUT** is built by uniformly sampling the Bezier parameter `u` (`arc_lut_size = 33`) and summing segment
lengths. If the resulting `path_len` is shorter than `path_length_m = 6.0 m`, the control/end points are resampled up
to `path_resample_retry_limit = 16`.

### 3.2 Vertical profile (base height + bump/dip events)

The vertical profile is evaluated as:

- `z(u) = z0 + Σ event(u)`
- `z0` is sampled once at reset from `path_base_height_range = (0.28, 0.34) m` and held constant for the episode.
- Each event is a **half-cosine** bump/dip defined by:
  - signed amplitude (positive = bump, negative = dip)
  - center `u_center`
  - length `u_length`

The default rule provider is `FlatTerrainPathRuleProvider`, which samples events based on:

- `num_bumps`, `num_dips`
- amplitude ranges: `bump_amplitude_range`, `dip_amplitude_range`
- event placement limits: `event_u_min`, `event_u_max`, `event_min_separation_u`

The environment variants configure whether bumps are present:

- Walk: `num_bumps = 0`, `num_dips = 0`
- Jump: `num_bumps = 1`, `num_dips = 0`

## 4) Progress and tracking signals

The command term maintains per-env metrics:

- `progress_delta`: `s_proj(t) - s_proj(t-1)`
- `cross_track_error_xy`: `||proj_xy - root_xy||`
- `height_error`: `proj_z - root_pos_e[z]`

Projection uses a 2-stage method:

1. Coarse: choose closest anchor among `projection_anchor_count = 17` uniformly spaced `u`.
2. Refine: run `projection_newton_iters = 2` Newton steps with stability via `projection_eps`.

`u_proj` is enforced to be **non-decreasing** (`u_proj = max(clamp(u_proj), u_curr)`) so progress does not go backwards.

## 5) Terminations

Terminations (see `.../path_env_cfg.py`):

- time out
- illegal base contact (from contact sensor)

## 6) Task variants (Gym IDs)

Registration is in `.../path/config/go2/__init__.py`:

- `Gs2-Path-Walk-Unitree-Go2-v0` (training)
- `Gs2-Path-Walk-Unitree-Go2-Play-v0`, `...-Debug-v0` (smaller + debug vis)
- `Gs2-Path-Jump-Unitree-Go2-v0` (single bump profile)
- `Gs2-Path-Jump-Unitree-Go2-Play-v0`, `...-Debug-v0`
- `Gs2-Path-Flat-Unitree-Go2-v0` and `...-Play-v0` (aliases mapped to the walk config)

## 7) Debug visualization

When `debug_vis=True`, the command term draws:

- full path samples (`debug_path_points`)
- current future waypoint window (`num_waypoints`)

The default env configs enable this for play/debug variants.

## 8) How to run (smoke tests)

- List envs: `python scripts/list_envs.py`
- Random actions: `python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
- Debug visualization: `python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-Debug-v0 --num_envs 8`
