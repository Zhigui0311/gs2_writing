# Path Command 设计说明（以代码实现为准）

本文档描述 `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/` 下**当前已经实现**的 path-shape command
（路径形状指令）设计。内容以代码为准，不是提案。

## 1) 核心思想

与传统的“速度指令 / 单个目标点”不同，这里的策略网络输入包含一段**未来窗口（window）的路径航点**。航点按**弧长**
等间距采样（强调几何形状而非时间），并以**机器人 yaw 对齐的机体坐标系**表示为“从当前基座到航点的相对位移向量”。

当前实现包含：

- 环境坐标系（env frame）中的 **2D 二次 Bezier** 曲线作为路径中心线（XY）。
- 可选的 **Z 方向剖面**：在一个采样的基准高度上叠加半余弦形状的 jump/dip 事件（跳跃/凹陷）。
- 每个环境的**投影/跟踪指标**（进度与路径相对误差），以及可选的 debug 可视化。

## 2) Command 表示（策略网络真正看到的是什么）

### 2.1 维度与格式

command term 为 `WindowedPathCommand`（`.../path/mdp/commands.py`），输出一个扁平化向量：

- `num_waypoints = 12`
- 每个 waypoint 三维：`[dx, dy, dz]`
- 总维度：`12 * 3 = 36`

注意：策略网络看到的不是 waypoint 的绝对坐标，而是**从当前基座指向未来 waypoint 的相对位移**，再做**仅 yaw 的坐标
旋转**得到的机体坐标系向量。

### 2.2 航点采样方式（shape-only：没有显式时间戳）

航点按弧长偏移采样，但实际的 spacing 不是固定的：

- 每个环境在 `waypoint_spacing_range_m = (0.02, 0.40) m` 内均匀抽一个 spacing，整个路径周期保持不变，只有在重新采样命令时才刷新。
- offset 由 `offset_s[i] = i * waypoint_spacing` 定义。
- 因此窗口覆盖距离为 `(num_waypoints - 1) * waypoint_spacing`，约在 `0.22 m` 到 `4.4 m` 之间浮动（取决于抽到的 spacing）。

内部流程（简化）：

1. 将当前机器人 base 的 XY 投影到 Bezier 曲线，得到 `u_proj ∈ [0, 1]`。
2. 通过 LUT 将 `u_proj` 转成弧长 `s_proj`。
3. 未来弧长 `future_s = clamp(s_proj + offset_s, max=path_len)` 再映射回 `future_u`。
4. 用 `future_u` 在曲线上求 XY，再在 Z-profile 上求 Z，得到 env frame 下的未来 waypoints。

### 2.3 坐标系处理（只用 yaw）

command 的计算方式本质是：

1. 在环境坐标系（相对 env origin）得到 waypoint 位置 `p_e`。
2. 相对向量：`v_e = p_e - root_pos_e`。
3. 只取 base 姿态的 yaw 旋转（`yaw_quat(root_quat_w)`），做逆旋转得到 `v_b`。
4. 将 `v_b` 展平存入 `command_buffer`。

这与对话里强调的 “yaw-free / heading-aligned local geometry” 一致：**不额外喂 yaw 通道**，但把几何放到**朝向对齐的
局部坐标**里，便于策略学习形状到动作的映射。

## 3) Path 生成（reset 后每个 episode 一条路径）

### 3.1 平面路径中心线：二次 Bezier（XY）

每个环境在采样时生成一条 Bezier 路径，并保持整集 Episode 不变（`resampling_time_range=(1e9, 1e9)`）：

- `p0_xy`：采样时刻基座的 XY（env frame）。
- `p1_xy`：在地形采样区域内用极坐标方式生成的控制点。
- `p2_xy`：通过 `endpoint_distance_range_m = (0.0, 2.0)` 的距离和 `endpoint_delta_theta_deg_range = (-45.0, 45.0)` 的朝向随机产生终点。
- 控制半径由 `control_radius_ratio_range = (0.3, 0.7)` 与 `control_delta_theta_deg_range = (-45.0, 45.0)` 决定，形成控制点方向。

使用 `arc_lut_size = 33` 构建弧长查表，并检查所有控制/终点是否仍在地形采样区域内部（由地形的 `env_spacing` 推断采样半宽度）。若无效，以 `path_resample_retry_limit = 16` 为上限重新采样，直到采样合法。

### 3.2 垂直剖面：基准高度 + 可选 jump/dip 事件

- 基准高度 `z0` 在 reset 时从 `path_base_height_range = (0.28, 0.34) m` 取样并在整个 episode 中保持。
- `FlatTerrainPathRuleProvider` 按 `num_jumps`、`num_dips` 以及 `event_*` 的范围生成 jump/dip 事件，Go2 walk 将两个数量都设为 0，使路径保持平坦，但仍会填充振幅、中心与长度张量以保持通用流程。
- 若 jump 任务启用 jump/dip，则 jump 的振幅范围为 `jump_amplitude_range = (0.12, 0.18)`，dip 的幅值区间为 `dip_amplitude_range = (0.05, 0.14)`；事件中心分布在 `[event_u_min, event_u_max] = [0.25, 0.75]`，最小间距 `event_min_separation_u = 0.15`，事件长度由 `event_length_u_range = (0.08, 0.12)` 采样。

## 4) 课程安排（命令范围逐步放宽）

Go2 walk 通过两阶段 curriculum 渐进 endpoint / control 的范围，每阶段都使用 `CURRICULUM_NUM_STEPS_PER_ENV = 24`：

- 阶段 1（`learning_iteration = 300`）：`endpoint_distance_range_m = (0.0, 4.0)`、`endpoint_delta_theta_deg_range = (-90.0, 90.0)`、`control_radius_ratio_range = (0.25, 0.75)`、`control_delta_theta_deg_range = (-90.0, 90.0)`。
- 阶段 2（`learning_iteration = 600` 用于距离、半径和 delta theta）：所有范围扩展到 `endpoint_distance_range_m = (0.0, 6.0)`、`endpoint_delta_theta_deg_range = (-180.0, 180.0)`、`control_radius_ratio_range = (0.2, 0.80)`、`control_delta_theta_deg_range = (-180.0, 180.0)`。

`UnitreeGo2PathWalkEnvCfg_PLAY` 可通过 `PLAY_CURRICULUM_STAGE`（当前值为 `1`）强制使用某个阶段的范围，便于交互式预览 Stage 1 的配置。

## 5) 进度与误差信号

command term 维护了每个 env 的指标：

- `progress_delta = s_proj(t) - s_proj(t-1)`
- `cross_track_error_xy = ||proj_xy - root_xy||`
- `height_error = proj_z - root_pos_e[z]`

投影采用两阶段：

1. 粗略：在 `projection_anchor_count = 17` 个等距 `u` 上找最近 anchor。
2. 精炼：执行 `projection_newton_iters = 2` 次 Newton 步（`projection_eps = 1e-6` 保证稳定）。

`u_proj` 被 clamp 并保持单调：`u_proj = max(clamp(u_proj), u_curr)`。

## 6) 奖励与正则化

Go2 walk 的奖励权重：

- `path_progress.weight = 10.0`，`delta_s_scale = 0.02`。
- `track_path_xy_exp.weight = 0.2`，`std = 0.2`；`track_path_z_exp.weight = 0.2`，`std = 0.05`。
- `track_ref_vel_xy_exp.weight = 1.0`，`std = sqrt(0.25)`，`ref_step_dt = 0.2`，`ref_dir_steps = 4`。
- `track_path_heading_tangent_exp.weight = 0.2`，`std = 0.5`。
- 终止惩罚 `path_limit_termination.weight = -50.0`。
- 正则化项：`flat_orientation_l2.weight = -2.5`、`lin_vel_z_l2.weight = -1.0`、`ang_vel_xy_l2.weight = -0.10`、`joint_torques_l2.weight = -2e-4`、`joint_acc_l2.weight = -2.5e-7`、`action_rate_l2.weight = -0.02`。
- 额外惩罚：`stand_still_joint_deviation` 以 `base_path` 为命令，spacing ratio 参数分别为 `2.0`/`5.0`，并通过 `SceneEntityCfg("robot")` 关联机器人；`feet_slide.weight = -0.5` 监控脚部接触力；`path_feet_air_time.weight = 0.3` 在 `threshold = 0.5` 且 `s_min_spacing_ratio = 0.8` 下奖励脚部离地时间。

## 7) 终止条件

Go2 walk 在以下情况下结束：

- `base_contact`：名为 `base` 的 link 上的接触力超过 `threshold = 1.0`。
- `path_limit`：XY 误差超 `0.5 m` 或 Z 误差超 `0.20 m`。Z 阈值比早期默认值宽松，避免初始根高度（~0.40 m）与路径基准高度（0.28–0.34 m）之间的偏差。

## 8) 任务变体与 Gym ID

注册位置：`.../path/config/go2/__init__.py`，包括：

- Walk：`Gs2-Path-Walk-Unitree-Go2-v0`（及 `-Play/-Debug`）
- Jump：`Gs2-Path-Jump-Unitree-Go2-v0`（及 `-Play/-Debug`）
- Flat：`Gs2-Path-Flat-Unitree-Go2-v0`（walk 的别名）

## 9) 调试可视化

当 `debug_vis=True` 时，命令 term 会画出：

- 全路径采样点（`debug_path_points`，训练/Walk=121，Debug=201）
- 当前未来窗口航点（`num_waypoints = 12`）

`UnitreeGo2PathWalkEnvCfg_PLAY`/`..._DEBUG` 打开 `debug_vis`、关闭观察噪声，并提高 `scene.num_envs`（Play=32，Debug=8）和 `env_spacing = 12.0`。Debug 配置额外把 `debug_path_points` 调高到 201。

## 10) 运行方式（快速验证）

- 列出环境：`python scripts/list_envs.py`
- 随机动作：`python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
- Debug 可视化：`python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-Debug-v0 --num_envs 8`
