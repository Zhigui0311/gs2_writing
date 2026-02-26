# Path 任务 Command 设计说明（以当前实现为准）

> 范围：`path` 任务的 command 生成与时间播放机制
> 
> 依据实现：`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/`
> 
> 目的：从理论与数学角度说明当前 command 设计，公式与符号严格对应现有代码实现。

---

# 1. 总览

当前 `path` 任务的 command 采用“**整段路径 + 时间播放 + 未来窗口**”范式：

1. **低频重采样**（resample）：生成一条整段路径（world 系）并缓存。
2. **时间播放**（playback）：维护参考时间 `path_time_ref`，以速度缩放推进。
3. **未来窗口**（waypoint window）：在当前参考时间基础上采样未来若干个路径点，并转换到 yaw-only command 坐标系，作为策略输入。

核心输出：

- 每步输出 `num_waypoints` 个 3D 局部位移向量，拼接为长度 `3 * num_waypoints` 的 command 向量。

---

# 2. 符号与坐标系

## 2.1 坐标系

- 世界系：$w$。
- 机体系：$b$（包含 roll/pitch/yaw）。
- Command 系：$c$（yaw-only，$z$ 轴与 $w$ 平行）。

**yaw-only 四元数**：

$$q_{wc} = \text{yaw\_quat}(q_{wb})$$

表示从 $c$ 到 $w$ 的旋转，仅保留 base 的 yaw。

## 2.2 向量记号

- ${}_{w}p_b$：base 在 world 中的位置。
- ${}_{w}p_i$：第 $i$ 个路径点在 world 中的位置。
- ${}_{c}p_{ci}$：command 系下的局部位移向量（策略接收的 waypoint）。

坐标变换公式（实现使用 `quat_apply_inverse`）：

$${}_{c}p_{ci} = q_{wc}^{-1} \otimes ({}_{w}p_i - {}_{w}p_b)$$

---

# 3. 路径生成（Resample）

路径由三部分构成：

- XY 平面轨迹（world 系）
- Z 方向基线（base profile）
- Z 方向事件（jump/dip 或 gap jump）

记：路径顶点间隔为 `path_dt`，路径时长为 $T$。

## 3.1 采样路径长度与顶点

从配置中采样：

- `path_duration_s_range` 采样 $T \sim U(T_{\min}, T_{\max})$
- `path_dt` 为固定采样间隔

顶点数：

$$K = \lceil T / \Delta t_{\text{path}} \rceil + 1$$

并裁剪到 `[2, K_{\max}]`，其中：

$$K_{\max} = \lceil T_{\max} / \Delta t_{\text{path}} \rceil + 1$$

顶点时间：

$$t_k = k \cdot \Delta t_{\text{path}}, \quad k = 0, \ldots, K-1$$

## 3.2 XY 平面路径

初始状态（从当前 robot 状态获取）：

- ${}_{w}p_{0,xy}$：当前 base 平面位置
- $\theta_0$：当前 base yaw
- $v_0 \sim U(v_{\min}, v_{\max})$

每一步更新（仅对有效步骤 $k < K-1$）：

$$\Delta\theta_k \sim U(-\dot\psi_{\max}\Delta t_{\text{path}},\, \dot\psi_{\max}\Delta t_{\text{path}})$$

$$a_k \sim U(-a_{\max}, a_{\max})$$

$$\Delta s_k = v_k \Delta t_{\text{path}}$$

$$\begin{bmatrix}x_{k+1}\\y_{k+1}\end{bmatrix} = \begin{bmatrix}x_k\\y_k\end{bmatrix} + \Delta s_k
\begin{bmatrix}\cos\theta_k\\\sin\theta_k\end{bmatrix}$$

$$\theta_{k+1} = \theta_k + \Delta\theta_k$$

$$v_{k+1} = \text{clip}(v_k + a_k\Delta t_{\text{path}},\, v_{\min}, v_{\max})$$

其中：

- $v_{\min}, v_{\max}$ 来自 `xy_speed_range_m_s`
- $a_{\max}$ 来自 `xy_accel_max_m_s2`
- $\dot\psi_{\max}$ 来自 `yaw_rate_max_rad_s`

## 3.3 地形高度剖面

对 gap-adaptive 命令，会在 resample 时对路径顶点进行地形 raycast：

- 射线起点：$(x_k, y_k, z_{\text{origin}} + h_{\text{ray}})$
- 方向：$-z$
- 最大射程：`terrain_raycast_max_dist_m`

若命中失败，则使用 `env_origin` 高度作为回退（实现只支持该策略）。

记地形高度为 $z_{\text{terrain}}(t_k)$。

## 3.4 Z 方向基线（base profile）

### 3.4.1 Random Jump / Dip

基线高度为常数：

$$z_{\text{base}}(t_k) = h_0, \quad h_0 \sim U(h_{\min}, h_{\max})$$

其中 `path_base_height_range` 给出取值范围。

### 3.4.2 Gap Adaptive

基线高度跟随地形：

$$z_{\text{base}}(t_k) = z_{\text{terrain}}(t_k) + c$$

$$c \sim U(c_{\min}, c_{\max})$$

其中 `terrain_nominal_clearance_range_m` 为 clearance 采样范围。

---

# 4. Z 事件模型（高斯事件叠加）

Z 方向事件以高斯函数叠加建模。设有 $M$ 个事件：

$$z_{\text{rel}}(t) = \sum_{i=1}^{M} A_i \exp\left(-\frac{1}{2}\left(\frac{t - \mu_i}{\sigma_i}\right)^2\right)$$

最终 Z 轨迹：

$$z(t) = z_{\text{base}}(t) + z_{\text{rel}}(t)$$

事件参数张量（与实现一致）：

- `event_amp`：$A_i$
- `event_mu_t`：$\mu_i$
- `event_sigma_t`：$\sigma_i$
- `event_active_mask`：是否启用该事件

## 4.1 Random Jump / Dip 事件采样

设总事件数 $N = N_{\text{jump}} + N_{\text{dip}}$。

- Jump 幅值：$A > 0$，采样于 `jump_amplitude_range_m`
- Dip 幅值：$A < 0$，采样于 `dip_amplitude_range_m`

事件时间分为 $N$ 个槽（slot），每个槽在 $[t_{\min}, t_{\max}]$ 内均匀分布，并添加 jitter：

$$\mu_i = t_{\min} + \frac{i + 0.5}{N}(t_{\max}-t_{\min}) + \epsilon_i$$

其中：

$$\epsilon_i \sim U\big(-\rho\,\Delta t_{\text{slot}},\; \rho\,\Delta t_{\text{slot}}\big)$$

$\rho$ 对应 `event_jitter_ratio`。

事件宽度：

$$\sigma_i \sim U(\sigma_{\min}, \sigma_{\max})$$

对应 `event_sigma_s_range`。

## 4.2 Gap Adaptive 事件采样

gap-adaptive 仅生成 **一个**可能的 jump 事件。

### 4.2.1 gap 检测

定义：

- `terrain_hit_mask`：raycast 是否命中
- `gap_mask = (~hit) \wedge valid_vertices`

若存在 gap，则取第一个 gap 起点 `start_idx`，以及 gap 之后第一个非 gap 的 `end_idx`：

$$s_{\text{gap}} = s(\text{end\_idx}) - s(\text{start\_idx})$$

其中 $s(t_k)$ 为 XY 平面弧长累计（基于路径顶点）。

gap 有效条件：

$$s_{\text{gap}} \ge \text{gap\_min\_width\_m}$$

### 4.2.2 事件时间

gap 事件中心时间：

$$\mu = 0.5(\text{start\_idx} + \text{end\_idx})\,\Delta t_{\text{path}}$$

并裁剪到区间：

$$\mu \in [\min(m, T),\; \max(T - m,\; \min(m, T))]$$

其中 $m = \text{gap\_event\_time\_margin\_s}$，$T$ 为路径时长。

若 gap 无效，则使用：

$$\mu = 0.5 T$$

### 4.2.3 事件幅值

gap 宽度与幅值线性关联：

$$A = \text{clip}(\alpha\, s_{\text{gap}} + \beta,\, A_{\min}, A_{\max})$$

- $\alpha$：`gap_jump_amp_scale`
- $\beta$：`gap_jump_amp_bias_m`
- $[A_{\min}, A_{\max}]$：`gap_jump_amp_clamp_m`

若 gap 无效，则 $A = 0$ 且 `active=False`。

### 4.2.4 事件宽度

gap 的时间长度：

$$\Delta t_{\text{gap}} = (\text{end\_idx} - \text{start\_idx})\,\Delta t_{\text{path}}$$

事件宽度：

$$\sigma = \text{clip}(\gamma\,\Delta t_{\text{gap}},\, \sigma_{\min}, \sigma_{\max})$$

- $\gamma$：`gap_jump_sigma_scale`
- $[\sigma_{\min}, \sigma_{\max}]$：`gap_jump_sigma_clamp_s`

若 gap 无效，则 $\sigma = \sigma_{\min}$。

---

# 5. 路径播放（Time Playback）

维护 path 参考时间 $\tau$：

$$\tau_{t+1} = \min(\tau_t + s\,\Delta t,\; T)$$

其中：

- $\Delta t$：仿真步长 `env.step_dt`
- $s$：`speed_scale`（采样于 `speed_scale_range`）
- $T$：路径终止时间

重采样后第一步 **不推进** $\tau$（实现中使用 `just_resampled_mask`）。

---

# 6. Waypoint Window 生成

每个时间步采样未来窗口：

$$t_i = \min(\tau + (i+1)\,\Delta t_{\text{wp}},\; T),\quad i=0,\ldots,N-1$$

其中 $N = \text{num\_waypoints}$，$\Delta t_{\text{wp}} = \text{waypoint\_dt}$。

## 6.1 插值

路径与 Z 轨迹均按 `path_dt` 进行线性插值：

$$x(t) = x_{k} + \alpha (x_{k+1} - x_k)$$

其中：

$$k = \lfloor t / \Delta t_{\text{path}} \rfloor,\quad \alpha = t/\Delta t_{\text{path}} - k$$

插值对 XY 与 Z 统一处理，超出有效顶点索引时采用末端顶点进行夹持。

## 6.2 转换到 command 系

得到窗口点 ${}_{w}p_i$ 后，转换为 yaw-only command 系局部位移：

$${}_{c}p_{ci} = q_{wc}^{-1} \otimes ({}_{w}p_i - {}_{w}p_b)$$

输出 command：

$$\mathbf{C} = [w_0, w_1, \ldots, w_{N-1}]\in\mathbb{R}^{3N}$$

其中 $w_i = {}_{c}p_{ci}$。

---

# 7. 运行时信号（实现中的关键量）

虽然不是最终输出，但以下量在实现中维护，用于 debug / reward / 统计：

- $e_{xy} = \|w_0^{xy}\|$：当前最近 waypoint 平面距离
- $e_z = w_0^{z}$：当前最近 waypoint 高度误差
- `progress_delta`：相邻时间步沿弧长的前进量

路径切向量（用于一些上层逻辑）：

$$\hat{t} = \frac{w_1^{xy} - w_0^{xy}}{\|w_1^{xy} - w_0^{xy}\|}$$

若 $\|w_1^{xy} - w_0^{xy}\|$ 很小，则标记为退化路径。

---

# 8. 命令类型与适用场景

当前实现包含两类命令：

1. `WaypointWindowRandomJumpCommand`
   - 用随机 jump/dip 事件塑造 z 轨迹
   - 适合平地或随机地形的通用跳跃训练

2. `WaypointWindowGapAdaptiveCommand`
   - 基于 terrain raycast 识别 gap，生成对齐的跳跃事件
   - 适合 gap/坑类地形，需要跳跃时机与地形一致

---

# 9. 配置字段与物理含义（简表）

- `num_waypoints`：输出窗口内 waypoint 数
- `path_dt`：路径顶点时间间隔
- `waypoint_dt`：窗口采样时间间隔
- `speed_scale_range`：参考时间推进速度缩放范围
- `path_duration_s_range`：路径总时长范围
- `xy_speed_range_m_s`：平面速度范围
- `xy_accel_max_m_s2`：平面加速度上限
- `yaw_rate_max_rad_s`：偏航角速度上限
- `path_base_height_range`：随机基线高度范围（Random Jump）
- `terrain_nominal_clearance_range_m`：地形 clearance 范围（Gap Adaptive）

---

# 10. 结论

当前 `path` command 设计严格遵循：

- **几何路径**（XY + Z）与 **时间播放** 分离
- **future window** 作为唯一策略输入
- **Yaw-only command frame** 保证语义稳定
- **事件化 Z 轨迹** 支撑 jump/dip/gap 的统一建模

因此，只要保持上述张量语义与时间体系一致，reward 与训练逻辑可以在不同地形与策略之间复用。
