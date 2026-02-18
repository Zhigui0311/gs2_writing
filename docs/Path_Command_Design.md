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
- An optional **vertical profile** (Z) composed of half-cosine “events” (jumps / dips) on top of a sampled base height.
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

Waypoints are sampled using **arc-length offsets**, but the spacing is not a fixed constant.

- Spacing: each environment draws a `waypoint_spacing` uniformly from `waypoint_spacing_range_m`, which is
  `(0.02, 0.40) m` for the Go2 walk config. That spacing is held steady for the life of the current path and
  is resampled only when the command term regenerates the path.
- Offsets: `offset_s[i] = i * waypoint_spacing` with the sampled spacing.
- As a consequence, the window spans `(num_waypoints - 1) * waypoint_spacing` ahead, so the total look-ahead
  distance varies between roughly `0.22 m` and `4.4 m` depending on the draw (and the number of waypoints).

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

At resample time each environment generates a single Bezier path and keeps it for the episode (`resampling_time_range=(1e9, 1e9)`).

- `p0_xy`: robot base XY at sampling time (env frame).
- `p1_xy`: control point sampled inside the terrain sampling region using polar offsets.
- `p2_xy`: end point determined by `endpoint_distance_range_m = (0.0, 2.0)` and rotated by `endpoint_delta_theta_deg_range = (-45.0, 45.0)`.
- Control radius ratio is sampled from `control_radius_ratio_range = (0.3, 0.7)` and combined with `control_delta_theta_deg_range = (-45.0, 45.0)` to set the control point direction.

An **arc-length LUT** with `arc_lut_size = 33` entries is created, and samples are validated so the control/end points stay within the inferred sampling region (derived from the terrain spacing). Invalid candidates are retried up to `path_resample_retry_limit = 16`.

### 3.2 Vertical profile (base height + optional jump/dip events)

- Base height `z0` is drawn once from `path_base_height_range = (0.28, 0.34) m`.
- `FlatTerrainPathRuleProvider` builds jump/dip events via `num_jumps`, `num_dips`, and `event_*` ranges, but Go2 walk keeps both counts at zero, so the sampled path stays flat while the tensors are still populated for codepath compatibility.
- When `num_jumps` or `num_dips` are non-zero (jump variants), amplitudes follow `jump_amplitude_range = (0.12, 0.18)` and `dip_amplitude_range = (0.05, 0.14)`, centers lie within `[event_u_min, event_u_max] = [0.25, 0.75]`, separation respects `event_min_separation_u = 0.15`, and event lengths are sampled from `event_length_u_range = (0.08, 0.12)`.

## 4) Curriculum schedule for command ranges

Go2 walk ramps up endpoint and control ranges via a two-stage curriculum. Each stage applies after a fixed number of learning iterations and uses `CURRICULUM_NUM_STEPS_PER_ENV = 24`.

- Stage 1 (`learning_iteration = 300`): `endpoint_distance_range_m = (0.0, 4.0)`, `endpoint_delta_theta_deg_range = (-90.0, 90.0)`, `control_radius_ratio_range = (0.25, 0.75)`, `control_delta_theta_deg_range = (-90.0, 90.0)`.
- Stage 2 (`learning_iteration = 600` for endpoint distance, radius, and delta theta): ranges expand to `endpoint_distance_range_m = (0.0, 6.0)`, `endpoint_delta_theta_deg_range = (-180.0, 180.0)`, `control_radius_ratio_range = (0.2, 0.80)`, `control_delta_theta_deg_range = (-180.0, 180.0)`.

The play variant enforces either the inherited ranges or the stage-specific ranges determined by `PLAY_CURRICULUM_STAGE` (currently `1`) so you can preview Stage 1 behavior interactively.

## 5) Progress and tracking signals

The command term maintains per-env metrics:

- `progress_delta`: `s_proj(t) - s_proj(t-1)`
- `cross_track_error_xy`: `||proj_xy - root_xy||`
- `height_error`: `proj_z - root_pos_e[z]`

Projection uses a 2-stage method:

1. Coarse: choose closest anchor among `projection_anchor_count = 17` uniformly spaced `u`.
2. Refine: run `projection_newton_iters = 2` Newton steps with stability enforced via `projection_eps = 1e-6`.

`u_proj` is clamped to stay monotonic: `u_proj = max(clamp(u_proj), u_curr)`.

## 6) Rewards and regularization

Go2 walk reward weights:

- `path_progress.weight = 10.0` with `delta_s_scale = 0.02`.
- `track_path_xy_exp.weight = 0.2`, `std = 0.2`; `track_path_z_exp.weight = 0.2`, `std = 0.05`.
- `track_ref_vel_xy_exp.weight = 1.0`, `std = sqrt(0.25)`, `ref_step_dt = 0.2`, `ref_dir_steps = 4`.
- `track_path_heading_tangent_exp.weight = 0.2`, `std = 0.5`.
- Termination penalty `path_limit_termination.weight = -50.0`.
- Regularization: `flat_orientation_l2.weight = -2.5`, `lin_vel_z_l2.weight = -1.0`, `ang_vel_xy_l2.weight = -0.10`, `joint_torques_l2.weight = -2e-4`, `joint_acc_l2.weight = -2.5e-7`, `action_rate_l2.weight = -0.02`.
- Additional penalties: `stand_still_joint_deviation` targets `base_path`, uses spacing ratios 2.0/5.0, and references `SceneEntityCfg("robot")`; `feet_slide.weight = -0.5` monitors foot contact forces; `path_feet_air_time.weight = 0.3` rewards air time with `threshold = 0.5` and `s_min_spacing_ratio = 0.8`.

## 7) Terminations

Go2 walk ends when:

- `base_contact`: any force reading on the `base` link above `threshold = 1.0`.
- `path_limit`: XY deviation > `0.5 m` or Z deviation > `0.20 m`. The Z limit is looser than the earlier default to accommodate initial height offsets (root height ~0.40 m vs path base 0.28–0.34 m).

## 8) Task variants (Gym IDs)

Registration is in `.../path/config/go2/__init__.py`:

- `Gs2-Path-Walk-Unitree-Go2-v0` (training)
- `Gs2-Path-Walk-Unitree-Go2-Play-v0`, `...-Debug-v0` (smaller + debug vis)
- `Gs2-Path-Jump-Unitree-Go2-v0` (single jump profile)
- `Gs2-Path-Jump-Unitree-Go2-Play-v0`, `...-Debug-v0`
- `Gs2-Path-Flat-Unitree-Go2-v0` and `...-Play-v0` (aliases mapped to the walk config)

## 9) Debug visualization

When `debug_vis=True`, the command term draws:

- full path samples (`debug_path_points`, 121 for training variants, 201 for the debug config)
- current future waypoint window (`num_waypoints = 12`)

`UnitreeGo2PathWalkEnvCfg_PLAY`/`..._DEBUG` turn on debug vis, disable policy corruption, and raise `scene.num_envs` (`32` for play, `8` for debug) with `env_spacing = 12.0`. The debug config also increases `debug_path_points` to 201.

## 10) How to run (smoke tests)

- List envs: `python scripts/list_envs.py`
- Random actions: `python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
- Debug visualization: `python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-Debug-v0 --num_envs 8`
