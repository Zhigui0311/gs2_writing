# Path-Guided Jump Reward Design (Updated, Code-Aligned)

## Scope and Inputs

This design updates the previous jump reward draft to align with the current codebase under:

- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/rewards.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/jump_env_cfg.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/walk_env_cfg.py`

Note: the original requested file `docs/jump_reward_design.md` is not present in the repository at the time of writing. This update is based on `docs/jump_reward_design_draft.md`.

---

## 1. Current Code Reality (Important)

### 1.1 Signals already available from `WindowedPathCommand`

The command term already exposes all core path/jump state needed for reward shaping:

- `u_curr`, `progress_delta`, `window_arc_len`
- `cross_track_error_xy`, `height_error`
- `jump_active`
- `z_profile_params[:, 0:3] = [A, u_c, L_u]` (first event)

See `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py:240`, `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py:258`, `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py:390`.

### 1.2 Reusable path reward terms already implemented

The following terms in the draft directly map to existing implementations:

- Path progress: `path_progress_tanh`
- XY tracking: `track_path_xy_exp`
- Z tracking: `track_path_z_abs_exp`
- Heading/tangent alignment: `track_path_heading_tangent_exp`
- Path-aware feet air-time: `path_feet_air_time`
- Terminal stand-still posture prior: `path_stand_still_joint_deviation_l1`

See `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/rewards.py:31`.

### 1.3 Regularization terms already reusable (via imported velocity MDP)

These are already used in walk and can be reused for jump with new weights:

- `flat_orientation_l2`, `lin_vel_z_l2`, `ang_vel_xy_l2`
- `joint_torques_l2`, `joint_acc_l2`, `action_rate_l2`
- `feet_slide`

See `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/walk_env_cfg.py:352`.

### 1.4 Major gap in current jump environment

`UnitreeGo2PathJumpRewardsCfg` is currently empty (`pass`). This means no explicit jump reward set is configured yet.

See `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/jump_env_cfg.py:29`.

---

## 2. What Can Be Reused As-Is

### 2.1 Keep the path-following backbone

Retain:

\[r^{path}_t = \alpha_s r^{prog}_t + \alpha_{xy} r^{xy}_t + \alpha_z r^{z}_t + \alpha_{hdg} r^{hdg}_t\]

with existing functions:

- `r^{prog}` from `path_progress_tanh`
- `r^{xy}` from `track_path_xy_exp`
- `r^{z}` from `track_path_z_abs_exp`
- `r^{hdg}` from `track_path_heading_tangent_exp`

### 2.2 Keep existing regularization family

Retain the same structure used by walk:

\[r^{reg}_t = \lambda_{ori} r^{ori}_t + \lambda_{vz} r^{vz}_t + \lambda_{wxy} r^{wxy}_t + \lambda_{\tau} r^{\tau}_t + \lambda_{acc} r^{acc}_t + \lambda_{\Delta a} r^{\Delta a}_t + \lambda_{slip} r^{slip}_t\]

All terms already exist.

### 2.3 Keep path limit termination

Retain `path_limit` and tune thresholds for jump amplitude/training stability.

---

## 3. What Must Be Adjusted

### 3.1 Add jump-phase gated terms (new reward functions)

The draft includes takeoff/flight/landing logic, but those terms are not implemented in current `path/mdp/rewards.py`. We need new reward terms:

- `jump_takeoff_reward`
- `jump_flight_reward`
- `jump_landing_reward`
- `jump_anti_cheat_penalty`

### 3.2 Add phase gating from existing event params

From `z_profile_params = [A, u_c, L_u]`, build smooth gates:

\[S(x;\varepsilon)=\frac{1}{2}(1+\tanh(x/\varepsilon))\]

\[g_{pre}=1-S(u-(u_c-\tfrac{L_u}{2})),\; g_{to}=S(u-(u_c-\tfrac{L_u}{2}))(1-S(u-u_c))\]

\[g_{fl}=S(u-u_c)(1-S(u-(u_c+\tfrac{L_u}{2}))),\; g_{post}=S(u-(u_c+\tfrac{L_u}{2}))\]

No command-term interface change is required.

### 3.3 Implement contact events LO/TD and full-flight mask

Using contact sensor tensor outputs:

- \(C(t)=\sum_i c_i(t)\)
- \(F(t)=\mathbb{I}[C(t)=0]\)
- \(LO(t)\approx \mathbb{I}[F(t)]\cdot \mathbb{I}\left[\exists i,\;\text{first\_air}_i(t)\right]\)
- \(TD(t)\approx \mathbb{I}[\neg F(t)]\cdot \mathbb{I}\left[\exists i,\;\text{first\_contact}_i(t)\right]\)

Detailed explanation:

- Per-foot contact state: \(c_i(t)\in\{0,1\}\) is the binary contact state of foot \(i\) at time \(t\); for the current implementation, a direct and consistent choice is \(\;c_i(t)=\mathbb{I}[t^{\mathrm{contact}}_i(t)>0]\).
- Total contact count \(C(t)\): number of feet in contact at time \(t\), with range \(\{0,1,2,3,4\}\).
- Full-flight indicator \(F(t)\): equals 1 only when all feet are airborne; used to reward true aerial phase behavior.
- `first_air_i(t)`: foot \(i\) detached within the most recent `env.step_dt` window (`compute_first_air`).
- `first_contact_i(t)`: foot \(i\) established contact within the most recent `env.step_dt` window (`compute_first_contact`).
- Lift-off event \(LO(t)\): implemented as a near-edge event using “currently full-flight + at least one fresh detach”.
- Touchdown event \(TD(t)\): implemented as a near-edge event using “currently not full-flight + at least one fresh contact”.

Implementation mapping:

- Build current contact from contact-time state: `in_contact = (current_contact_time > 0)`, then compute \(C(t)\) and \(F(t)\).
- Use `compute_first_air(env.step_dt)` and `compute_first_contact(env.step_dt)` for per-foot near-edge signals, then aggregate to robot-level events.
- This avoids explicit \(C(t-1)\) bookkeeping and keeps implementation fully vectorized and concise.

This is implementable with batched tensor ops and no Python env loops.

### 3.4 Refine jump command ranges

Current jump command settings are extremely constrained:

- fixed center `event_u_min = event_u_max = 0.5`
- very long event window `event_length_u_range = (0.8, 0.9)`

See `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/jump_env_cfg.py:92`.

For clean phase learning, use narrower windows (for example, center range around mid path and shorter `L_u`).

### 3.5 Build jump rewards in a dedicated jump rewards config

Replace current empty reward config with a concrete class similar to walk style (explicit `RewTerm` declarations + explicit weights in `__post_init__`).

---

## 4. Updated Reward Design (Final Proposal)

### 4.1 Total reward

\[r_t = w_{path} r^{path}_t + w_{jump} r^{jump}_t - w_{reg} r^{reg}_t + r^{term}_t\]

Where:

- \(r^{path}_t\): reusable path backbone
- \(r^{jump}_t\): new jump-phase terms
- \(r^{reg}_t\): reusable regularization
- \(r^{term}_t\): existing termination penalty (e.g., path limit)

### 4.2 Path backbone (reuse existing)

\[r^{path}_t = \alpha_s \tanh(\Delta s_t / s_0) + \alpha_{xy}\exp(-(e_{xy}/\sigma_{xy})^2) + \alpha_{z}\exp(-(e_{z}/\sigma_{z})^2) + \alpha_{hdg}\exp(-((1-a_{hdg})/\sigma_{hdg})^2)\]

### 4.3 Jump-phase reward (new)

Takeoff:

\[r^{to}_t = g_{to}(u_t)\left[ \beta_{lo}LO(t) +\beta_{vz}\exp\left(-\left(\frac{v_z-v_z^*}{\sigma_{vz}}\right)^2\right) +\beta_{vf}\exp\left(-\left(\frac{v_{\parallel}-v_{\parallel}^*}{\sigma_{vf}}\right)^2\right) \right]\]

Flight:

\[r^{fl}_t = g_{fl}(u_t)\left[ \gamma_{air}F(t) +\gamma_h\exp\left(-\left(\frac{z-z^*(u_t)}{\sigma_h}\right)^2\right) -\lambda_{rp}\lVert\theta_{rp}\rVert_2^2 -\lambda_{\omega}\lVert\omega_{xy}\rVert_2^2 \right]\]

Landing:

\[r^{land}_t = g_{post}(u_t)\left[ \eta_{td}TD(t) -\lambda_{imp}TD(t)\lvert v_z\rvert -\lambda_{rp2}\lVert\theta_{rp}\rVert_2^2 \right]\]

Anti-cheat:

\[p^{early}_t = g_{pre}(u_t)F(t),\quad p^{noair}_t = g_{fl}(u_t)(1-F(t))\]

\[r^{jump}_t = \mathbb{I}[jump\_active]\left( r^{to}_t+r^{fl}_t+r^{land}_t -\lambda_{early}p^{early}_t -\lambda_{noair}p^{noair}_t \right)\]

Detailed explanation:

- Phase variables:
  - \(u_t\) is the current normalized path progress.
  - \(g_{to}, g_{fl}, g_{post}, g_{pre}\in[0,1]\) are smooth gates that localize each reward term to its intended phase.
- Reference quantities:
  - \(v_z\): base vertical velocity; \(v_z^*\): target vertical takeoff speed.
  - \(v_{\parallel}\): tangential (path-forward) speed component; \(v_{\parallel}^*\): its target value.
  - \(z^*(u_t)\): target flight height, commonly \(\;z^*(u_t)=z_{\mathrm{ref}}(u_t)+h_{\mathrm{margin}}\;\), where \(z_{\mathrm{ref}}\) is path reference height and \(h_{\mathrm{margin}}\) is clearance margin.
  - \(\theta_{rp}\): roll/pitch angle vector; \(\omega_{xy}\): roll/pitch angular velocity components.
- Kernel and norm penalties:
  - Keep exponential kernel only for height-tracking error: \(\exp(-((z-z^*)/\sigma_h)^2)\), preserving corridor-style clearance shaping.
  - Convert Flight/Landing attitude and angular-rate terms to \(L_2\) penalties (\(\lVert\cdot\rVert_2^2\)) for consistency with existing regularization style.
  - Convert landing impact term to \(L_1\) penalty (\(\lvert v_z\rvert\)) for simpler and more direct impact suppression.

Physical interpretation by term:

- Takeoff term \(r^{to}_t\):
  - \(\beta_{lo}LO(t)\): rewards a clear lift-off transition.
  - \(\beta_{vz}\) term: shapes vertical launch speed to avoid under-jump or overshoot.
  - \(\beta_{vf}\) term: preserves forward momentum so the policy does not learn purely vertical hops.
- Flight term \(r^{fl}_t\):
  - \(\gamma_{air}F(t)\): rewards true airborne state during the flight window.
  - \(\gamma_h\) term: tracks desired clearance profile \(z^*(u)\) (kept in exponential form).
  - \(\lambda_{rp}\), \(\lambda_{\omega}\) terms: apply \(L_2\) penalties on attitude and angular rates to reduce aerial instability.
- Landing term \(r^{land}_t\):
  - \(\eta_{td}TD(t)\): rewards a clear touchdown event.
  - \(\lambda_{imp}\) term: applies \(L_1\) penalty to vertical impact speed at touchdown.
  - \(\lambda_{rp2}\) term: applies \(L_2\) penalty to landing attitude deviation for smoother recovery.
- Anti-cheat penalties:
  - \(p^{early}_t\): penalizes taking off too early in pre-jump phase.
  - \(p^{noair}_t\): penalizes staying grounded inside flight phase.
  - Together they suppress both shortcut modes: early jumping and no-jump running.

Interpretation of total jump reward:

- \(\mathbb{I}[jump\_active]\) enables jump-specific supervision only when the sampled command actually contains a jump event.
- \(r^{to}+r^{fl}+r^{land}\) provides phase-consistent positive shaping across takeoff, flight, and landing.
- \(\lambda_{early}p^{early}+\lambda_{noair}p^{noair}\) enforces temporal consistency between commanded jump timing and realized contact transitions.

### 4.3.1 Quantity-to-Code Mapping for 3.3 and 4.3 (Current Repo)

This subsection maps all physical quantities used in `3.3` and `4.3` to tensors that already exist in the current codebase.

Velocity frame convention (following your suggestion):

- Use world-frame velocities consistently: `robot.data.root_lin_vel_w` and `robot.data.root_ang_vel_w`.
- Define \(v_{\parallel}\) as projection of world-frame base linear velocity onto the world-frame path tangent.

Prerequisite handles (inside reward functions):

- `term = env.command_manager.get_term("base_path")`
- `robot = env.scene["robot"]`
- `contact_sensor = env.scene.sensors["contact_forces"]`
- `foot_ids = sensor_cfg.body_ids` (typically `".*_foot"`)

Mapping for `3.3` contact-event quantities:

| Symbol | Meaning | Code source (directly available) | Notes |
|---|---|---|---|
| \(c_i(t)\) | Current contact state of foot \(i\) | `in_contact = (contact_sensor.data.current_contact_time[:, foot_ids] > 0.0)` | directly from contact-time state |
| \(\text{first\_air}_i(t)\) | Foot \(i\) freshly detached in current step window | `first_air = contact_sensor.compute_first_air(env.step_dt)[:, foot_ids]` | near-edge signal |
| \(\text{first\_contact}_i(t)\) | Foot \(i\) freshly contacted in current step window | `first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, foot_ids]` | near-edge signal |
| \(C(t)\) | Number of contacting feet now | `C_curr = in_contact.sum(dim=1)` | shape `(num_envs,)` |
| \(F(t)\) | Full-flight indicator | `F = (C_curr == 0)` | boolean tensor |
| \(LO(t)\) | Lift-off near-edge event | `LO = F & first_air.any(dim=1)` | concise and robust in reward shaping |
| \(TD(t)\) | Touchdown near-edge event | `TD = (~F) & first_contact.any(dim=1)` | concise and robust in reward shaping |

Additional note: this follows Isaac Lab’s intended first-event API semantics. It is a step-window event definition (not strict \(t-1 \rightarrow t\) edge equality), which is usually preferable for reward shaping due to simpler and more stable implementation.

Mapping for `4.3` jump-phase reward quantities:

| Symbol | Meaning | Code source (directly available) | Frame/notes |
|---|---|---|---|
| \(u_t\) | Current path progress parameter | `u_t = term.u_curr` | dimensionless, typically in `[0, 1]` |
| \(A, u_c, L_u\) | Jump event parameters | `A = term.z_profile_params[:, 0]`, `u_c = term.z_profile_params[:, 1]`, `L_u = term.z_profile_params[:, 2]` | from command-term event sampling |
| \(g_{pre}, g_{to}, g_{fl}, g_{post}\) | Phase gates | computed from `u_t, u_c, L_u` via the formulas | derived quantities |
| \(v_z\) | Base vertical velocity | `v_z = robot.data.root_lin_vel_w[:, 2]` | world frame |
| \(v_{\parallel}\) | Path-tangent forward speed | `t_hat = normalize(term.window_points_w[:, 1, :2] - term.window_points_w[:, 0, :2]); v_parallel = (robot.data.root_lin_vel_w[:, :2] * t_hat).sum(dim=1)` | world-frame projection (recommended) |
| \(z\) | Base height | `z = robot.data.root_pos_w[:, 2]` | world frame |
| \(z_{\mathrm{ref}}(u_t)\) | Path reference height at current progress | `z_ref = term.window_points_w[:, 0, 2]` (or `robot.data.root_pos_w[:, 2] + term.height_error`) | world frame |
| \(z^*(u_t)\) | Clearance target height | `z_star = z_ref + h_margin` | `h_margin` is a reward hyperparameter |
| \(\theta_{rp}\) | Roll/pitch attitude vector | `roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w); theta_rp = torch.stack([roll, pitch], dim=1)` | angle quantity |
| \(\omega_{xy}\) | Roll/pitch angular velocity | `omega_xy = robot.data.root_ang_vel_w[:, :2]` | world frame |
| \(LO(t), TD(t), F(t)\) | Contact events/full-flight mask | from the `3.3` mapping above | reusable |
| \(\mathbb{I}[jump\_active]\) | Jump-active indicator | `jump_mask = term.jump_active.to(dtype)` | cast bool to numeric dtype |
| \(v_z^*, v_{\parallel}^*, \sigma_{vz}, \sigma_{vf}, \sigma_h, \beta_*, \gamma_*, \eta_{td}, \lambda_*\) | Reward hyperparameters | from reward-term params / env cfg | not state tensors |

Conclusion from current code:

- All core physical quantities in `3.3` and `4.3` are obtainable from existing `WindowedPathCommand`, `Articulation.data`, and `ContactSensor.data`.
- No new sensor is required; implementation is mainly reward-side tensor composition.
- World-frame velocity representation is fully compatible with existing `*_w` data interfaces.

### 4.4 Regularization block (reuse existing)

Use existing regularization terms with jump-specific weights (typically weaker than walk for posture penalties during flight).

---

## 5. Suggested Implementation Plan

1. Add new jump reward functions to `path/mdp/rewards.py` (all tensor-batched).
2. Add `UnitreeGo2PathJumpRewardsCfg` with explicit `RewTerm` definitions (mirroring walk style).
3. Set concrete jump reward weights/params in `UnitreeGo2PathJumpEnvCfg.__post_init__`.
4. Keep reusable path/regularization terms and retune their weights for jump.
5. Tune command event ranges (`event_u_*`, `event_length_u_range`) to match clear phase segmentation.

---

## 6. Reuse vs Adjustment Summary

### Reuse directly

- Path tracking/progress reward kernels
- Most regularization terms
- Path-aware air-time and path-limit termination
- Command-side jump metadata (`jump_active`, `z_profile_params`, `u_curr`)

### Must add/adjust

- Jump phase gated reward terms (takeoff/flight/landing/anti-cheat)
- LO/TD/full-flight event extraction reward utilities
- Jump-specific reward config (currently empty)
- Jump event sampling ranges for better phase separability
