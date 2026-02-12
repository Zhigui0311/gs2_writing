# Path Command 设计说明（以代码实现为准）

本文档描述 `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/` 下**当前已经实现**的 path-shape command
（路径形状指令）设计。内容以代码为准，不是提案。

## 1) 核心思想

与传统的“速度指令 / 单个目标点”不同，这里的策略网络输入包含一段**未来窗口（window）的路径航点**。航点按**弧长**
等间距采样（强调几何形状而非时间），并以**机器人 yaw 对齐的机体坐标系**表示为“从当前基座到航点的相对位移向量”。

当前实现包含：

- 环境坐标系（env frame）中的 **2D 二次 Bezier** 曲线作为路径中心线（XY）。
- 可选的 **Z 方向剖面**：在一个采样的基准高度上叠加半余弦形状的 bump/dip 事件（鼓包/凹陷）。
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

航点按弧长偏移采样：

- 偏移：`offset_s[i] = i * waypoint_spacing`，其中 `waypoint_spacing = 0.10 m`
- 所以窗口覆盖距离为 `(num_waypoints - 1) * waypoint_spacing = 1.1 m`（包含 `i=0` 的 0 偏移点）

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

采样时生成一条路径（默认一个 episode 保持不变，`resampling_time_range=(1e9, 1e9)`）：

- `p0_xy`：采样时刻机器人 base 的 XY（env frame）。
- `p1_xy`：控制点（在地形范围内用极坐标方式采样）。
- `p2_xy`：终点（同样在范围内采样）。

用 `arc_lut_size = 33` 对 `u` 进行均匀采样得到弧长 LUT，并计算 `path_len`。若 `path_len < path_length_m = 6.0 m`，
则最多重采样 `path_resample_retry_limit = 16` 次，直到路径足够长。

### 3.2 垂直剖面：基准高度 + bump/dip 事件

Z 剖面为：

- `z(u) = z0 + Σ event(u)`
- `z0` 在 reset 时从 `path_base_height_range = (0.28, 0.34) m` 采样，并保持整个 episode 不变。
- 每个 event 为半余弦形状，由：
  - signed amplitude（正= bump，负= dip）
  - 中心 `u_center`
  - 长度 `u_length`

当前默认 rule provider 为 `FlatTerrainPathRuleProvider`，按配置采样事件：

- `num_bumps`, `num_dips`
- 幅值范围：`bump_amplitude_range`, `dip_amplitude_range`
- 位置范围与间距：`event_u_min`, `event_u_max`, `event_min_separation_u`

不同任务配置是否启用 bump：

- Walk：`num_bumps = 0`，`num_dips = 0`
- Jump：`num_bumps = 1`，`num_dips = 0`

## 4) 进度与误差信号

command term 维护了（每个 env）：

- `progress_delta = s_proj(t) - s_proj(t-1)`
- `cross_track_error_xy = ||proj_xy - root_xy||`
- `height_error = proj_z - root_pos_e[z]`

投影到曲线使用两阶段方法：

1. 粗略：在 `projection_anchor_count = 17` 个 anchor 上找最近的 `u0`
2. 精炼：进行 `projection_newton_iters = 2` 次 Newton 更新（用 `projection_eps` 做数值稳定）

同时 `u_proj` 被强制为**单调不减**（不允许“倒退”进度）：`u_proj = max(clamp(u_proj), u_curr)`。

## 5) 终止条件

终止条件（`.../path_env_cfg.py`）：

- 超时
- base 非法接触（contact sensor 检测）

## 6) 任务变体与 Gym ID

注册位置：`.../path/config/go2/__init__.py`，包括：

- Walk：`Gs2-Path-Walk-Unitree-Go2-v0`（及 `-Play/-Debug`）
- Jump：`Gs2-Path-Jump-Unitree-Go2-v0`（及 `-Play/-Debug`）
- Flat：`Gs2-Path-Flat-Unitree-Go2-v0`（walk 的别名）

## 7) 可视化调试

当 `debug_vis=True` 时，会绘制：

- 全路径采样点（`debug_path_points`）
- 当前未来窗口航点（`num_waypoints`）

Play/Debug 配置默认启用。

## 8) 运行方式（快速验证）

- 列出环境：`python scripts/list_envs.py`
- 随机动作 smoke test：`python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
- Debug 可视化：`python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-Debug-v0 --num_envs 8`
