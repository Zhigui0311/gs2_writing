# 路径引导 Jump 奖励函数设计（更新版，和现有代码对齐）

## 范围与输入

本设计是在当前代码实现基础上，对 jump 奖励草案进行落地化更新，主要对应：

- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/rewards.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/jump_env_cfg.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/walk_env_cfg.py`

说明：仓库中当前不存在 `docs/jump_reward_design.md`，本次更新基于 `docs/jump_reward_design_draft.md`。

---

## 1. 当前代码现状（关键）

### 1.1 `WindowedPathCommand` 已提供的关键信号

命令项已经提供了 jump 奖励所需的大部分状态量：

- `u_curr`, `progress_delta`, `window_arc_len`
- `cross_track_error_xy`, `height_error`
- `jump_active`
- `z_profile_params[:, 0:3] = [A, u_c, L_u]`（第一个事件）

参考：`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py:240`, `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py:258`, `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py:390`。

### 1.2 草案中的路径项可直接复用

草案里的以下项可直接映射到现有实现：

- 路径进度：`path_progress_tanh`
- XY 跟踪：`track_path_xy_exp`
- Z 跟踪：`track_path_z_abs_exp`
- 朝向-切线对齐：`track_path_heading_tangent_exp`
- 路径感知的腾空时间：`path_feet_air_time`
- 路径末段站立姿态约束：`path_stand_still_joint_deviation_l1`

参考：`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/rewards.py:31`。

### 1.3 正则项可复用（来自 velocity MDP）

walk 已在使用，jump 可以直接复用（仅调权重）：

- `flat_orientation_l2`, `lin_vel_z_l2`, `ang_vel_xy_l2`
- `joint_torques_l2`, `joint_acc_l2`, `action_rate_l2`
- `feet_slide`

参考：`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/walk_env_cfg.py:352`。

### 1.4 目前 jump 环境的核心缺口

`UnitreeGo2PathJumpRewardsCfg` 目前是空类（`pass`），尚未配置可训练的 jump 奖励集合。

参考：`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/jump_env_cfg.py:29`。

---

## 2. 可直接复用的部分

### 2.1 保留路径跟踪主干

保留：

\[r^{path}_t = \alpha_s r^{prog}_t + \alpha_{xy} r^{xy}_t + \alpha_z r^{z}_t + \alpha_{hdg} r^{hdg}_t\]

其中函数映射为：

- `r^{prog}` <- `path_progress_tanh`
- `r^{xy}` <- `track_path_xy_exp`
- `r^{z}` <- `track_path_z_abs_exp`
- `r^{hdg}` <- `track_path_heading_tangent_exp`

### 2.2 保留现有正则化家族

沿用 walk 的结构：

\[r^{reg}_t = \lambda_{ori} r^{ori}_t + \lambda_{vz} r^{vz}_t + \lambda_{wxy} r^{wxy}_t + \lambda_{\tau} r^{\tau}_t + \lambda_{acc} r^{acc}_t + \lambda_{\Delta a} r^{\Delta a}_t + \lambda_{slip} r^{slip}_t\]

上述项均已有实现。

### 2.3 保留路径越界终止

保留 `path_limit` 终止项，仅针对 jump 振幅和稳定性重新调阈值。

---

## 3. 需要调整/新增的部分

### 3.1 新增 jump 分阶段奖励函数

草案中的 takeoff/flight/landing 逻辑当前尚未在 `path/mdp/rewards.py` 实现，需要新增：

- `jump_takeoff_reward`
- `jump_flight_reward`
- `jump_landing_reward`
- `jump_anti_cheat_penalty`

### 3.2 基于现有事件参数构造 phase gate

由 `z_profile_params = [A, u_c, L_u]` 构建平滑门控：

\[S(x;\varepsilon)=\frac{1}{2}(1+\tanh(x/\varepsilon))\]

\[g_{pre}=1-S(u-(u_c-\tfrac{L_u}{2})),\; g_{to}=S(u-(u_c-\tfrac{L_u}{2}))(1-S(u-u_c))\]

\[g_{fl}=S(u-u_c)(1-S(u-(u_c+\tfrac{L_u}{2}))),\; g_{post}=S(u-(u_c+\tfrac{L_u}{2}))\]

无需修改 command 接口。

### 3.3 新增接触事件提取（LO/TD/F）

用接触传感器张量直接构造：

- \(C(t)=\sum_i c_i(t)\)
- \(F(t)=\mathbb{I}[C(t)=0]\)
- \(LO(t)\approx \mathbb{I}[F(t)]\cdot \mathbb{I}\left[\exists i,\;\text{first\_air}_i(t)\right]\)
- \(TD(t)\approx \mathbb{I}[\neg F(t)]\cdot \mathbb{I}\left[\exists i,\;\text{first\_contact}_i(t)\right]\)

详细解释如下：

- 单足接触判定：\(c_i(t)\in\{0,1\}\) 是第 \(i\) 条腿在时刻 \(t\) 的接触状态；当前实现建议直接用接触持续时间判定，\(\;c_i(t)=\mathbb{I}[t^{\mathrm{contact}}_i(t)>0]\)。
- 总接触脚数 \(C(t)\)：表示当前有几只脚着地，取值范围为 \(\{0,1,2,3,4\}\)。
- 全腾空指示 \(F(t)\)：当且仅当四足都不接触地面时为 1，用于奖励“真正的飞行段”。
- `first_air_i(t)`：第 \(i\) 足在最近 `env.step_dt` 时间窗内刚离地（`compute_first_air`）。
- `first_contact_i(t)`：第 \(i\) 足在最近 `env.step_dt` 时间窗内刚触地（`compute_first_contact`）。
- 起跳事件 \(LO(t)\)（Lift-Off）：实现上采用“当前全腾空 + 至少一只脚刚离地”的近边沿判定。
- 落地事件 \(TD(t)\)（Touch-Down）：实现上采用“当前非全腾空 + 至少一只脚刚触地”的近边沿判定。

与实现对应关系：

- 当前接触可由 `in_contact = (current_contact_time > 0)` 构造，进而得到 \(C(t)\) 与 \(F(t)\)。
- 起跳/落地可分别由 `compute_first_air(env.step_dt)` 和 `compute_first_contact(env.step_dt)` 获得逐足近边沿事件，再按足聚合到机器人级。
- 该实现不需要显式读取 \(C(t-1)\)，代码更简洁；语义是“最近一个 step 窗口内刚发生事件”。

要求保持 batch-first 张量实现，不使用 Python env 循环。

### 3.4 调整 jump 命令采样范围

当前 jump 命令较“硬编码”：

- `event_u_min = event_u_max = 0.5`（中心固定）
- `event_length_u_range = (0.8, 0.9)`（事件窗口过长）

参考：`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/jump_env_cfg.py:92`。

建议缩短 `L_u`，并给中心一定范围，提升 phase 可分性。

### 3.5 在 jump 环境中建立独立奖励配置

把当前空的 jump reward cfg 替换为和 walk 一致的显式风格（显式 `RewTerm` + `__post_init__` 中显式参数/权重）。

---

## 4. 更新后的奖励设计（建议落地版）

### 4.1 总奖励

\[r_t = w_{path} r^{path}_t + w_{jump} r^{jump}_t - w_{reg} r^{reg}_t + r^{term}_t\]

其中：

- \(r^{path}_t\)：可复用路径主干
- \(r^{jump}_t\)：新增 jump 分阶段奖励
- \(r^{reg}_t\)：可复用正则项
- \(r^{term}_t\)：已有终止惩罚（如 path limit）

### 4.2 路径主干（复用）

\[r^{path}_t = \alpha_s \tanh(\Delta s_t / s_0) + \alpha_{xy}\exp(-(e_{xy}/\sigma_{xy})^2) + \alpha_{z}\exp(-(e_{z}/\sigma_{z})^2) + \alpha_{hdg}\exp(-((1-a_{hdg})/\sigma_{hdg})^2)\]

### 4.3 Jump 分阶段奖励（新增）

Takeoff:

\[r^{to}_t = g_{to}(u_t)\left[ \beta_{lo}LO(t) +\beta_{vz}\exp\left(-\left(\frac{v_z-v_z^*}{\sigma_{vz}}\right)^2\right) +\beta_{vf}\exp\left(-\left(\frac{v_{\parallel}-v_{\parallel}^*}{\sigma_{vf}}\right)^2\right) \right]\]

Flight:

\[r^{fl}_t = g_{fl}(u_t)\left[ \gamma_{air}F(t) +\gamma_h\exp\left(-\left(\frac{z-z^*(u_t)}{\sigma_h}\right)^2\right) -\lambda_{rp}\lVert\theta_{rp}\rVert_2^2 -\lambda_{\omega}\lVert\omega_{xy}\rVert_2^2 \right]\]

Landing:

\[r^{land}_t = g_{post}(u_t)\left[ \eta_{td}TD(t) -\lambda_{imp}TD(t)\lvert v_z\rvert -\lambda_{rp2}\lVert\theta_{rp}\rVert_2^2 \right]\]

Anti-cheat:

\[p^{early}_t = g_{pre}(u_t)F(t),\quad p^{noair}_t = g_{fl}(u_t)(1-F(t))\]

\[r^{jump}_t = \mathbb{I}[jump\_active]\left( r^{to}_t+r^{fl}_t+r^{land}_t -\lambda_{early}p^{early}_t -\lambda_{noair}p^{noair}_t \right)\]

详细解释如下：

- 相位变量：
  - \(u_t\) 是当前沿路径的归一化进度。
  - \(g_{to}, g_{fl}, g_{post}, g_{pre}\in[0,1]\) 是平滑门控，用于把不同奖励限制在对应阶段，减少相位混叠。
- 参考量：
  - \(v_z\) 为机身竖直速度；\(v_z^*\) 为期望起跳竖直速度。
  - \(v_{\parallel}\) 为沿路径切向（或局部前向）的速度分量；\(v_{\parallel}^*\) 为期望前向速度。
  - \(z^*(u_t)\) 为飞行阶段的目标高度，可写为 \(\;z^*(u_t)=z_{\mathrm{ref}}(u_t)+h_{\mathrm{margin}}\;\)，其中 \(z_{\mathrm{ref}}\) 为路径参考高度，\(h_{\mathrm{margin}}\) 为净空裕量。
  - \(\theta_{rp}\) 为机身 roll/pitch 角向量，\(\omega_{xy}\) 为机身横滚/俯仰角速度分量。
- 核函数与范数惩罚：
  - 高度误差项保留指数核：\(\exp(-((z-z^*)/\sigma_h)^2)\) 在净空误差小的时候给高奖励。
  - Flight/Landing 的姿态与角速度项改为 \(L_2\) 惩罚（\(\lVert\cdot\rVert_2^2\)），便于和现有正则项风格统一。
  - Landing 冲击项改为 \(L_1\) 惩罚（\(\lvert v_z\rvert\)），对大冲击更直接、实现更简单。

分项物理含义：

- Takeoff 项 \(r^{to}_t\)：
  - \(\beta_{lo}LO(t)\)：明确奖励“离地瞬间”。
  - \(\beta_{vz}\) 项：约束起跳竖直速度，避免“跳不起来”或“过冲”。
  - \(\beta_{vf}\) 项：约束起跳时前向速度，避免只向上弹跳而丢失路径推进。
- Flight 项 \(r^{fl}_t\)：
  - \(\gamma_{air}F(t)\)：鼓励在飞行窗内保持全腾空。
  - \(\gamma_h\) 项：约束机身高度跟随净空目标 \(z^*(u)\)（保留 `exp` 形式）。
  - \(\lambda_{rp}\)、\(\lambda_{\omega}\) 项：以 \(L_2\) 形式惩罚姿态偏差和角速度，减少空中翻转与失稳。
- Landing 项 \(r^{land}_t\)：
  - \(\eta_{td}TD(t)\)：鼓励明确落地事件。
  - \(\lambda_{imp}\) 项：在触地瞬间以 \(L_1\) 惩罚过大竖直冲击速度。
  - \(\lambda_{rp2}\) 项：以 \(L_2\) 形式惩罚落地姿态偏差，减少“拍地”与二次弹跳。
- 反作弊项：
  - \(p^{early}_t\)：若在 pre-jump 阶段提前腾空则惩罚。
  - \(p^{noair}_t\)：若在 flight 窗内仍未腾空则惩罚。
  - 两项组合可抑制“提前跳”和“不跳只跑”两类策略漏洞。

总 jump 奖励解释：

- \(\mathbb{I}[jump\_active]\) 表示仅在该环境存在 jump 事件时启用 jump 奖励，避免对无 jump 轨迹引入错误监督。
- \(r^{to}+r^{fl}+r^{land}\) 提供“起跳-腾空-落地”的阶段性正向引导。
- \(\lambda_{early}p^{early}+\lambda_{noair}p^{noair}\) 提供阶段一致性约束，保证行为时序与命令事件对齐。

### 4.3.1 3.3/4.3 物理量到代码量映射（当前仓库）

本节把 `3.3` 与 `4.3` 中使用的物理量，映射到当前代码可直接获取或可直接派生的张量。

速度坐标系约定（采纳你的建议）：

- 建议统一使用世界坐标系速度，即 `robot.data.root_lin_vel_w` 和 `robot.data.root_ang_vel_w`。
- 路径前向速度 \(v_{\parallel}\) 用“世界系线速度在世界系路径切向上的投影”定义。

前置对象（在 reward 函数内部）：

- `term = env.command_manager.get_term("base_path")`
- `robot = env.scene["robot"]`
- `contact_sensor = env.scene.sensors["contact_forces"]`
- `foot_ids = sensor_cfg.body_ids`（通常对应 `".*_foot"`）

`3.3` 接触事件量映射：

| 符号 | 含义 | 代码来源（可直接用） | 备注 |
|---|---|---|---|
| \(c_i(t)\) | 第 \(i\) 足当前接触状态 | `in_contact = (contact_sensor.data.current_contact_time[:, foot_ids] > 0.0)` | 由接触持续时间直接判断 |
| \(\text{first\_air}_i(t)\) | 第 \(i\) 足最近一步刚离地 | `first_air = contact_sensor.compute_first_air(env.step_dt)[:, foot_ids]` | 近边沿信号 |
| \(\text{first\_contact}_i(t)\) | 第 \(i\) 足最近一步刚触地 | `first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, foot_ids]` | 近边沿信号 |
| \(C(t)\) | 当前接触足数量 | `C_curr = in_contact.sum(dim=1)` | 形状 `(num_envs,)` |
| \(F(t)\) | 全腾空指示 | `F = (C_curr == 0)` | 布尔张量 |
| \(LO(t)\) | 起跳近边沿事件 | `LO = F & first_air.any(dim=1)` | 实现简单、稳定 |
| \(TD(t)\) | 落地近边沿事件 | `TD = (~F) & first_contact.any(dim=1)` | 实现简单、稳定 |

补充：该写法与 Isaac Lab 的 `compute_first_air/compute_first_contact` 设计一致。它是“step 时间窗内首事件”而非严格 \(t-1 \rightarrow t\) 边沿，但在奖励塑形里通常更鲁棒、实现更简洁。

`4.3` Jump 分阶段奖励量映射：

| 符号 | 含义 | 代码来源（可直接用） | 坐标系/备注 |
|---|---|---|---|
| \(u_t\) | 当前路径进度参数 | `u_t = term.u_curr` | 无量纲，范围约 `[0, 1]` |
| \(A, u_c, L_u\) | jump 参数 | `A = term.z_profile_params[:, 0]`, `u_c = term.z_profile_params[:, 1]`, `L_u = term.z_profile_params[:, 2]` | 来自 command 采样事件 |
| \(g_{pre}, g_{to}, g_{fl}, g_{post}\) | 相位门控 | 由 `u_t, u_c, L_u` 按文档公式计算 | 纯派生量 |
| \(v_z\) | 机身竖直速度 | `v_z = robot.data.root_lin_vel_w[:, 2]` | 世界系 |
| \(v_{\parallel}\) | 路径前向速度分量 | `t_hat = normalize(term.window_points_w[:, 1, :2] - term.window_points_w[:, 0, :2]); v_parallel = (robot.data.root_lin_vel_w[:, :2] * t_hat).sum(dim=1)` | 世界系速度投影（推荐） |
| \(z\) | 当前机身高度 | `z = robot.data.root_pos_w[:, 2]` | 世界系 |
| \(z_{\mathrm{ref}}(u_t)\) | 当前进度对应路径高度 | `z_ref = term.window_points_w[:, 0, 2]`（或 `robot.data.root_pos_w[:, 2] + term.height_error`） | 世界系 |
| \(z^*(u_t)\) | 净空目标高度 | `z_star = z_ref + h_margin` | `h_margin` 为超参数 |
| \(\theta_{rp}\) | roll/pitch 姿态向量 | `roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w); theta_rp = torch.stack([roll, pitch], dim=1)` | 角度量 |
| \(\omega_{xy}\) | roll/pitch 角速度 | `omega_xy = robot.data.root_ang_vel_w[:, :2]` | 世界系 |
| \(LO(t), TD(t), F(t)\) | 接触事件与全腾空 | 见上表 `3.3` | 可直接复用 |
| \(\mathbb{I}[jump\_active]\) | jump 是否启用 | `jump_mask = term.jump_active.to(dtype)` | `bool -> float` |
| \(v_z^*, v_{\parallel}^*, \sigma_{vz}, \sigma_{vf}, \sigma_h, \beta_*, \gamma_*, \eta_{td}, \lambda_*\) | 奖励超参数 | 由 `RewardTermCfg.params` 或 env cfg 指定 | 非状态量，配置项 |

结论（基于当前代码）：

- `3.3` 和 `4.3` 所需核心状态量都可以由现有 `WindowedPathCommand`、`Articulation.data`、`ContactSensor.data` 获得。
- 不需要新增观测传感器；主要是把这些现有张量组织成 jump reward 计算逻辑。
- 采用世界坐标系速度表达完全可行，且与现有 `*_w` 数据接口天然一致。

### 4.4 正则块（复用）

继续使用现有正则函数，但在 jump 场景下降低空中姿态惩罚强度，避免抑制起跳/滞空。

---

## 5. 建议实现步骤

1. 在 `path/mdp/rewards.py` 新增 jump 分阶段奖励函数（全部张量并行实现）。
2. 在 `UnitreeGo2PathJumpRewardsCfg` 中补齐显式 `RewTerm` 定义。
3. 在 `UnitreeGo2PathJumpEnvCfg.__post_init__` 中设置 jump 权重和超参数。
4. 复用已有路径主干与正则项，并按 jump 目标重调权重。
5. 调整 `event_u_*` 和 `event_length_u_range`，提升阶段可分性。

---

## 6. 复用/调整结论

### 可直接复用

- 路径跟踪与进度奖励核
- 大部分正则项
- 路径感知腾空时间和 path limit 终止
- command 端 jump 元信息（`jump_active`, `z_profile_params`, `u_curr`）

### 需要新增/调整

- jump 分阶段奖励（起跳/腾空/落地/反作弊）
- LO/TD/F 事件提取工具
- jump 专用奖励配置（当前为空）
- jump 事件采样范围（提升 phase 可分性）

---

## 7. Implementation Update (2026-02-22)

This section documents the concrete implementation aligned with the latest plan.

### 7.1 Decision Record

- Keep `g_pre` unchanged for anti-cheat (`jump_early_flight_penalty`).
- Add a new pre-takeoff finite-window gate `g_crouch` only for crouch shaping.
- Use base vertical drop relative to local reference as crouch metric:
  - `dz = max(z_ref - z, 0)`.
- Do not add dynamic gating to `track_path_z_exp` in code; resolve conflict by weight tuning.

### 7.2 New Crouch Window Gate

Given jump center and length:

\[
u_{\text{left}} = u_c - \frac{L_u}{2}, \quad
u_{\text{start}} = u_{\text{left}} - \rho L_u
\]

\[
g_{\text{crouch}}(u_t) =
S(u_t - u_{\text{start}}; \epsilon)
\cdot
\left(1 - S(u_t - u_{\text{left}}; \epsilon)\right),
\quad
S(x;\epsilon)=\frac{1}{2}\left(1+\tanh\left(\frac{x}{\epsilon}\right)\right)
\]

where `rho = crouch_window_ratio`.

### 7.3 New Reward Term

Added reward term: `jump_crouch_prep_exp`.

\[
r_{\text{crouch}} =
g_{\text{crouch}}
\cdot
\exp\!\left(
-\left(\frac{dz-dz^*}{\sigma_{dz}}\right)^2
\right)
\cdot
\mathbb{I}[\text{jump\_active}]
\]

- `z_ref = term.window_points_w[:, 0, 2]`
- `z = robot.data.root_pos_w[:, 2]`
- `dz = max(z_ref - z, 0)`

Input validation:
- `sigma_dz > 0`
- `crouch_window_ratio > 0`
- `gate_eps_u > 0`
- `dz_target >= 0`

### 7.4 Initial Hyper-parameters

In `UnitreeGo2PathJumpEnvCfg`:

- `jump_crouch_prep_exp.params["dz_target"] = 0.15`
- `jump_crouch_prep_exp.params["sigma_dz"] = 0.15`
- `jump_crouch_prep_exp.params["crouch_window_ratio"] = 0.30`
- `jump_crouch_prep_exp.params["gate_eps_u"] = 0.03`
- `jump_crouch_prep_exp.weight = 0.20`
- `track_path_z_exp.weight: 0.40 -> 0.25`

### 7.5 Why Keep `g_pre` Unchanged

`jump_early_flight_penalty` uses `g_pre` to cover the entire pre-jump phase. Replacing `g_pre` with a narrower window would reduce anti-cheat coverage and may re-open early-takeoff loopholes. Using a separate `g_crouch` preserves both behavior constraints and shaping flexibility.

### 7.6 Tuning Guide

| Symptom | Likely Cause | Adjustment |
|---|---|---|
| Almost no crouch before takeoff | Crouch reward too weak | Increase `jump_crouch_prep_exp.weight` by `+0.05 ~ +0.10` |
| Crouch is too deep / takeoff delayed | Target drop too aggressive or tolerance too loose | Reduce `dz_target` to `0.03`, or reduce `sigma_dz` to `0.02` |
| More early takeoff appears | Anti-cheat not strong enough after re-balance | Increase `|jump_early_flight_penalty.weight|` (e.g. `-1.2 -> -1.5`) |
| Agent over-focuses on crouch and hurts flight | Crouch reward dominates | Lower `jump_crouch_prep_exp.weight` or slightly raise takeoff/flight term weights |
