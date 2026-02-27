# Go2 Path Leap RL Task 理论评估与改进方向

本文对 `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/leap_env_cfg.py` 中的 Go2 Leap 强化学习任务做理论层面的系统评估。分析覆盖：MDP/POMDP 形式化、观测与命令的数学结构、路径/跳跃事件生成机制、奖励项的数学表达与符号解释、终止条件与课程学习含义，并指出现有设计不足及可落地的改进方向。

涉及的主要实现文件（便于交叉阅读）：
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/leap_env_cfg.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/path_env_cfg.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/rewards.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/base.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/terminations.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/curriculums.py`

## 1) 形式化：该任务对应的 MDP / POMDP

用离散时间控制步表示（不是仿真步）：
- 控制周期：\(\Delta t = \text{decimation}\cdot \text{sim.dt} = 4 \cdot 0.005 = 0.02\ \text{s}\)。
- 每回合时长：\(T=8.0\ \text{s}\)，步数 \(H = T/\Delta t = 400\)。

该任务更准确是 **POMDP**（部分可观测），因为观测里没有显式触地/接触状态、也没有显式“当前处于跳跃事件的哪一相位”等信息，但动力学强依赖接触。

- 隐含真实状态：\(s_t\)（刚体位姿/速度、关节状态、接触/地形等，仿真完整状态）。
- 观测：\(o_t = \phi(s_t)\) 来自 policy observation group（见 `path_env_cfg.py`）。
- 动作：\(a_t \in \mathbb{R}^{n_q}\)，关节位置目标（`JointPositionActionCfg(scale=0.25, use_default_offset=True)`）。
- 转移：\(s_{t+1} \sim P(\cdot\mid s_t,a_t)\) 由物理引擎+PD控制产生。
- 回报：最大化
  \[
  J(\pi)=\mathbb{E}_\pi\left[\sum_{t=0}^{H-1}\gamma^t r_t\right].
  \]

## 2) 观测与命令：Waypoint-Window Path Command 的数学结构

### 2.1 观测向量（policy group）

policy 观测可写为拼接：
\[
o_t = \Big[\,\hat v^b_t,\ \hat\omega^b_t,\ \widehat g_t,\ c_t,\ \hat q_t,\ \hat{\dot q}_t,\ a_{t-1}\Big]
\]

符号解释：
- \(\hat v^b_t\)：机体线速度（带噪）。
- \(\hat\omega^b_t\)：机体角速度（带噪）。
- \(\widehat g_t\)：投影重力向量（带噪）。
- \(\hat q_t,\hat{\dot q}_t\)：关节相对默认位姿的位移/速度（带噪）。
- \(a_{t-1}\)：上一时刻动作。
- \(c_t\)：路径命令（`generated_commands`），本任务是 waypoint-window 的扁平化向量，维度为 \(3N\)，\(N=12\)。

### 2.2 Waypoint-window 命令的定义

命令由 waypoint-window 的未来轨迹点构成（核心在 `commands/base.py::_refresh_command_buffers`）。

- 路径参考时间（由命令内部推进，而非由机器人真实进度决定）：
  \[
  \tau_{t}=\min(\tau_{t-1}+\alpha\,\Delta t,\ T_p),\quad \alpha=\text{speed\_scale}=1.
  \]
- 第 \(j\) 个前瞻 waypoint 的参考时间：
  \[
  \tau_{t,j} = \min(\tau_t + j\,\Delta t_w,\ T_p),\quad \Delta t_w=\text{waypoint\_dt}=0.20.
  \]
- 对应世界系参考点：\(\mathbf{p}^w(\tau_{t,j})\in\mathbb{R}^3\)（由内部采样出的 \(\mathbf{p}^w_k\) 插值得到）。
- 机器人当前根部位置：\(\mathbf{x}^w_t\in\mathbb{R}^3\)。
- 只用 yaw 的旋转（命令系/机体系近似）：\(R_z(\psi_t)\in SO(3)\)。

则窗口点在“命令坐标系”下的相对位移：
\[
\Delta \mathbf{p}^c_{t,j}=R_z(-\psi_t)\left(\mathbf{p}^w(\tau_{t,j})-\mathbf{x}^w_t\right).
\]

最终命令向量：
\[
c_t = \mathrm{vec}\left([\Delta \mathbf{p}^c_{t,1},\dots,\Delta \mathbf{p}^c_{t,N}]\right)\in\mathbb{R}^{3N}.
\]

### 2.3 跟踪误差（被奖励/终止直接使用）

- 横向误差：
  \[
  e^{xy}_t=\left\|\Delta \mathbf{p}^c_{t,1,xy}\right\|_2.
  \]
- 高度误差：
  \[
  e^{z}_t=\Delta \mathbf{p}^c_{t,1,z}.
  \]
- 航向切线方向（用前两个 waypoint 近似）：
  \[
  \mathbf{d}_t=\frac{\Delta \mathbf{p}^c_{t,2,xy}-\Delta \mathbf{p}^c_{t,1,xy}}{\|\Delta \mathbf{p}^c_{t,2,xy}-\Delta \mathbf{p}^c_{t,1,xy}\|_2+\varepsilon},
  \]
  并据此得到航向误差：
  \[
  e^\psi_t=\arccos(\mathrm{clip}(d_{t,x},-1,1)).
  \]

当切线退化（两点几乎重合）时该项被置为“中性/0奖励”（`degenerate_neutral=True`）。

## 3) Path 生成与“跳跃事件”的数学结构（决定 Leap 的本质难点）

本任务使用 `WaypointWindowTerrainAdaptiveCommand`（见 `commands/terrain_adaptive.py`），要点如下。

### 3.1 XY 路径是离散随机行走

- 每个 path 顶点时间间隔：\(\Delta t_p=\text{path\_dt}=0.05\)。
- 总时长固定：\(T_p=8.0\)。
- 速度 \(v\in[0.3,1.0]\)（m/s），角速度增量受 `yaw_rate_max` 约束，速度加速度受 `xy_accel_max` 约束。

### 3.2 地形高度查询与 gap 检测

沿路径顶点对地形做射线投射（从高处往下），命中则得到地形表面高度 \(z_\text{terrain}(k)\)，未命中视为 gap（`terrain_hit_mask=False`）。

以“未命中段”的起止索引估计 gap 宽度（沿 XY 弧长）：
\[
w_\text{gap} \approx s_{xy}(k_\text{end})-s_{xy}(k_\text{start}).
\]

### 3.3 参考高度（不含跳跃 bump）

- 采样一个名义离地间隙 \(c\sim U(0.30,0.36)\)。
- 原始基线：\(z_\text{raw}(k)=z_\text{terrain}(k)+c\)。
- 进行一维卷积平滑 + 每步高度变化裁剪（`terrain_follow_max_dz_per_step_m=0.10`）得到 \(z_\text{base}(k)\)。

### 3.4 跳跃事件（单个高斯 bump）

- 仅生成 **1 个事件槽**（`_get_max_events=1`）。
- 振幅（m）：
  \[
  A=\mathrm{clip}(k_w\cdot w_\text{gap}+b,\ A_{\min},A_{\max}),
  \]
  对应配置：`gap_jump_amp_scale=1.0, gap_jump_amp_bias_m=0.05, gap_jump_amp_clamp_m=(0.08,0.30)`。
- 宽度（时间标准差，s）：
  \[
  \sigma=\mathrm{clip}(k_\sigma\cdot \Delta t_\text{gap},\ \sigma_{\min},\sigma_{\max}),
  \]
  对应：`gap_jump_sigma_scale=1.0, gap_jump_sigma_clamp_s=(0.12,0.5)`。
- 事件中心时间 \(\mu\) 取 gap 中点附近，并加上 `gap_event_time_margin_s=0.25` 的边界裕度避免贴边。

最终路径高度：
\[
z(k)=z_\text{base}(k) + A\exp\left(-\tfrac12\left(\frac{t_k-\mu}{\sigma}\right)^2\right),
\quad t_k=k\Delta t_p.
\]

这意味着：**Leap 任务本质不是“学会检测 gap 再跳”，而是“给定一个未来窗口里包含 bump 的时空参考轨迹，学会按相位把身体抛上去并在峰值附近全脚离地”。**

## 4) 奖励函数：逐项数学化 + 符号解释

每步总奖励是线性加权和：
\[
r_t=\sum_i w_i\,\rho_i(t),
\]
权重来自 `leap_env_cfg.py`。

### 4.1 路径进度奖励（命令时间推进信号）

`path_progress_tanh`：
\[
\rho_\text{prog}(t)=\tanh\left(\frac{\max(\Delta s_t,0)}{\delta_s}\right),\quad w=10,\ \delta_s=0.1.
\]
其中
\[
\Delta s_t=s(\tau_t)-s(\tau_{t-1}),
\]
\(s(\tau)\) 是参考路径的弧长查表插值。

关键含义：这项更像 **存活奖励 / 不早终止奖励**。因为只要不被终止，它几乎会稳定发放。

### 4.2 轨迹跟踪三项（指数核）

- 横向：
  \[
  \rho_{xy}(t)=\exp\left(-\left(\frac{e^{xy}_t}{\sigma_{xy}}\right)^2\right),
  \quad w=1,\ \sigma_{xy}=0.20.
  \]
- 高度：
  \[
  \rho_{z}(t)=\exp\left(-\left(\frac{|e^{z}_t|}{\sigma_{z}}\right)^2\right),
  \quad w=1,\ \sigma_{z}=0.10.
  \]
- 航向：
  \[
  \rho_{\psi}(t)=
  \begin{cases}
  \exp\left(-\left(\frac{e^\psi_t}{\sigma_{\psi}}\right)^2\right), & \text{非退化}\\
  0, & \text{退化且 degenerate\_neutral=True}
  \end{cases}
  \quad w=0.2,\ \sigma_{\psi}=0.45.
  \]

### 4.3 跳跃相位全腾空奖励（Leap shaping 核心）

`jump_flight_full_air`：
\[
\rho_\text{flight}(t) = g(t)\cdot \mathbb{I}[\text{has\_jump\_intent}]\cdot \mathbb{I}[\text{full\_airborne}],
\quad w=8.
\]

其中相位门控（高斯门）：
\[
g(t)=\exp\left(-\tfrac12\left(\frac{\tau_t-\mu}{\beta\sigma}\right)^2\right),
\quad \beta=\text{phase\_beta}=1.0.
\]

`full_airborne` 基于足端接触力阈值（`contact_force_threshold=1.0`）判断四足是否全部离地。

### 4.4 ring_platform 附近全腾空奖励（额外偏置）

`ring_platform_full_air_nearby`：
\[
\rho_\text{ring}(t)=\mathbb{I}[\text{on ring\_platform terrain}]\cdot
\mathbb{I}[\text{near ring belt}]\cdot
\mathbb{I}[\text{full\_airborne}],\quad w=8.
\]

“near ring belt” 用 \(L_\infty\) 距离近似：令局部坐标 \(\mathbf{u}=\mathbf{x}^w_{t,xy}-\text{env\_origin}_{xy}\)，则
\[
d_\infty=\max(|u_x|,|u_y|),
\]
若 \(d_\infty\in[\tfrac12 W_\text{inner}-m,\ \tfrac12 W_\text{outer}+m]\) 则判定靠近 ring（这里 \(m=\) `ring_margin_m=0.05`）。

### 4.5 feet_edge_penalty（防踩边）

对“脚在接触且位于 gap 边缘”计数惩罚（射线检测中心点命中但周围采样点有未命中）：
\[
\rho_\text{edge}(t)=\sum_{i\in\text{feet}} \mathbb{I}[\text{edge\_contact}(i)],\quad w=-1.
\]

### 4.6 一系列正则项（平稳与能耗）

这些来自通用 locomotion MDP（`isaaclab_tasks.manager_based.locomotion.velocity.mdp`），此处强调其优化角色：
- `flat_orientation_l2`（\(w=-5\)）：抑制 roll/pitch 偏离。
- `ang_vel_xy_l2`（\(w=-0.05\)）：抑制机体绕 x/y 的角速度。
- `joint_acc_l2`（\(w=-2e{-7}\)）、`action_rate_l2`（\(w=-0.01\)）、`joint_torques_l2`（\(w=-2.5e{-4}\)）：平滑与能耗。
- `joint_deviation_l1_hip`（\(w=-0.1\)）：约束 hip 偏离默认位姿。
- `feet_air_time`（\(w=0.25\)）：鼓励步态的空中时间（与 Leap 的全腾空 shaping 可能存在相互作用）。
- `path_stand_still_joint_deviation_l1`（\(w=-0.1\)）：当参考速度很小才启用；但本任务速度下限 0.3 m/s，基本很少触发。
- `path_limit_termination`、`illegal_contact_termination`：以“负奖励项”形式加入（但主要效果来自“提前终止”而非这两个 reward term 本身）。

## 5) 终止条件与课程学习的理论含义

### 5.1 终止

- `path_limit`：\(|e^z_t|>0.25\) 或 \(e^{xy}_t>0.8\) 则终止（`leap_env_cfg.py` + `terminations.py`）。
- `illegal_contact`：base/腿/头等 body 接触力超过阈值终止；Leap 里 body_names 较严格，包含 hip/thigh/calf/head 等。

### 5.2 课程（terrain level）

`terrain_levels_path_progress` 用“本回合累计 progress_delta / 路径总弧长”判断是否升/降级。由于 `progress_delta` 基本由命令时间推进给定，所以**课程本质上奖励“活到足够久且不被终止”**，而不是奖励“真实走了多远”。

## 现有设计的主要不足（按影响优先级）

1) **`path_progress` 本质是常量存活奖励，可能稀释 Leap 关键稀有信号**  
   它不直接依赖机器人真实前进或跟踪质量，只要不早终止就稳定给分。这会让 PPO 的优势主要由“有没有被终止”主导，而 `jump_flight_full_air` / `ring_platform_full_air_nearby` 这类只在少数时空区域触发的项变成高方差 bonus，学习更不稳定。

2) **跳跃相位是隐变量，但观测里没有显式相位/事件特征**  
   policy 只能从未来 waypoint window 的 \(z\) bump 形状间接推断“快到峰值了”，但没有 \(\tau_t-\mu\)、\(\sigma\)、是否检测到 gap 等更直接的条件变量。结果常见是跳得太早/太晚（全腾空奖励 gate 很窄），或为追全腾空而产生不必要的纵向振荡。

3) **缺少落地质量/冲击约束，容易学到高冲击但短期高回报的跳法**  
   当前正则项对落地冲击约束较弱：没有显式 landing penalty（尽管 `rewards.py` 中已实现 `jump_landing_stability_penalty` 等）。另外 `flat_orientation_l2` 可能在起跳/落地需要的俯仰姿态上过度压制，导致策略用更糟方式补偿。

4) **`ring_platform_full_air_nearby` 可能引入“无事件也强迫跳”的偏置**  
   它不依赖 `has_jump_intent`，只要在 ring_platform 且靠近 ring belt 就加分，可能驱动策略在不需要时也跳，和路径跟踪稳定目标冲突。它把“在哪类地形跳”耦合进奖励，但命令事件生成仍主要依赖 gap 的 raycast miss；两套机制可能不同步。

5) **事件生成是“单事件槽 + 取第一个 gap 段”，对复杂地形不够表达**  
   ring/多 gap 情况下，最相关的 gap 未必是第一个 miss 段，从而导致 \((\mu,\sigma,A)\) 与真正需要跨越的结构不匹配，policy 会被迫学“错误时刻的跳”。

## 可能的解决方向（从理论到工程可落地）

1) **把进度奖励从存活常量改成跟踪质量调制或真实运动调制**  
   两种常见做法（都能降低奖励稀释）：
   - 调制型：
     \[
     \rho'_\text{prog}(t)=\rho_\text{prog}(t)\cdot \exp\left(-\left(\frac{e^{xy}_t}{\sigma}\right)^2\right)
     \]
     让进度只在“确实跟上了”时才发放。
   - 真实运动型：用机器人速度在切向方向的投影替代 \(\Delta s_t\)（更像“沿路前进”而非“时间走了”）。

2) **给 policy 增加低维事件相位/意图观测，改善可辨识性**  
   例如把以下量加入 observation（不需要泄露地形网格细节，也不需要额外传感器）：
   - \(\tau_t/T_p\)（归一化参考时间）；
   - `has_jump_intent`、\(A,\sigma,\mu-\tau_t\)（或至少 \(\mu-\tau_t\)）；
   - `terrain_raycast_miss_ratio`（命令里已有统计）。
   这能显著降低“从 bump 形状反推相位”的学习难度。

3) **引入落地质量项，并对起跳/落地阶段做相位分段的奖励设计**  
   已有实现可直接作为方向：
   - `jump_landing_stability_penalty`：对落地向下速度和角速度惩罚；
   - `jump_non_peak_vz_abs_penalty`：抑制非峰值阶段持续蹦跳；
   - `jump_peak_height_tracking_exp`：让跳跃高度对齐事件振幅 \(A\)，减少“只求全腾空但高度乱飞”。

   理论上等价于把任务从“满足一个峰值约束”改成“满足一段相位轨迹约束”，credit assignment 更平滑。

4) **对 `flat_orientation_l2` 做相位门控，避免阻碍必要的起跳姿态**  
   形式上把姿态/角速度正则乘上 \(1-g(t)\)，或在起跳/落地窗口降低权重，允许策略在关键相位使用非零俯仰获取冲量，但仍在巡航段保持平稳。

5) **把 ring 平台的必须跳逻辑和命令事件统一**  
   如果 ring 结构确实需要跳，建议让命令侧也产生对应事件（使 \(\mu,\sigma,A\) 与奖励 gate 同步），而不是单独给一个与事件无关的 `full_air_nearby` 奖励。否则容易出现“奖励要你跳，但命令窗口/事件没告诉你该怎么跳”的不一致。

6) **降低跨地形回报方差，改善 PPO 稳定性**  
   典型手段：
   - 课程阶段性启用（先学跟踪与稳定，再逐步加 `jump_flight_full_air` 等）；
   - 或按地形类型归一化/分组权重，让 flat 和 gap 场景的回报尺度更接近。

---

如果希望把“不足”进一步落到更具体的改动建议上（精确到 reward term、权重建议区间、以及是否需要改 observation），建议先明确两个目标取向：
1. 更看重“成功跨 gap 的成功率”还是“落地冲击小、动作更像真实 Go2”？
2. 是否允许 policy 使用“事件相位特征”（\(\mu-\tau\) 这类），还是坚持只靠 proprioception + waypoint window 自己推断？

