# Waypoints Command 设计规范 v2.0

> 适用范围：Unitree Go2 平地训练  
> 技能目标：walk / crouch-walk / jump  
> 控制范式：time-playback + local waypoint intent  
> 本文档只关注 **command 层理论设计规范**，不涉及代码实现细节。

---

# 0. 总体设计概述（必须先读）

## 0.1 设计目标

本系统将传统 RL locomotion 中的：

- ❌ velocity command  
- ❌ target pose  

升级为：

✅ **未来一段窗口的 3D local waypoints**

核心思想：

> **用 path 的几何形状直接表达运动意图（intent），而不是用离散技能标签或地形触发。**

例如：

- 上凸 path → 跳一下  
- 下凹 path → 低姿态通过  
- 平直 path → 正常行走  

## 0.2 Command 运行时流程（强制统一）

每个 env 在运行时循环执行：

### Step 1：resample path（低频）

周期性生成一条新的 **path（整段轨迹）**，并缓存：

- xy 顶点序列（world 系）  
- z 剖面参数（参考时间域）  
- path 顶点时间间隔：`path_dt`  
- waypoint 窗口时间间隔：`waypoint_dt`  
- path 参考时钟清零：`path_time_ref = 0`  

⚠️ 本规范统一使用术语：

> **path = 每次 resample 得到的一整条参考轨迹**

### Step 2：path 参考时钟推进（每步）

每个仿真步：

$$\tau_{\text{ref}} \leftarrow \tau_{\text{ref}} + s \Delta t$$

其中：

- $\tau_{\text{ref}}$：path 参考时间（reference playback time）  
- $\Delta t$：仿真步长  
- $s$：`speed_scale`（参考播放速度缩放）  

### Step 3：生成未来 waypoint window（每步）

根据当前 $\tau_{\text{ref}}$，采样未来窗口：

$$\{w_i\}_{i=0}^{N-1}$$

并统一转换到 **command 参考系（yaw-only）** 下，输出 3D 位移向量作为 waypoint window。

### Step 4：策略跟踪

策略只看到：

$$\text{observation} + \text{waypoint\_window}$$

策略**不知道**：

- 全局 path  
- path 相位  
- 技能标签  

## 0.3 关键术语（统一）

| 中文 | 英文 |
|------|------|
| 一整条参考轨迹 | `path` |
| 未来窗口 waypoints | `waypoint_window` |
| path 参考时间 | `path_time_ref` |
| 播放速度缩放 | `speed_scale` |
| path 顶点间隔 | `path_dt` |
| waypoint 窗口间隔 | `waypoint_dt` |
| command 参考系（yaw-only） | `command_frame` |
| 重采样间隔 | `resample_period` |

⚠️ 禁止再使用 `segment` 一词。

---

# 1. Command 输出定义

每个时间步输出给策略：

$$\mathbf{C} = \{w_i\}_{i=0}^{N-1}$$

其中：

$$w_i = (x_i, y_i, z_i)$$

表示：

> 在 **当前 command 参考系（yaw-only）** 下，从 base 指向未来参考点的位移。

语义补充：

- $x_i, y_i$：平面位移（相对于 base）  
- $z_i$：垂直位移（相对于 base），即“参考点高度 - 当前 base 高度”的相对高度差  

## 1.1 向量记号约定（强制）

本文统一使用：

$${}_{a}p_{ab}$$

表示：

> 在坐标系 $a$ 下，从 $a$ 指向 $b$ 的向量坐标。

例如：

- ${}_{w}p_b$：world 下 base 位置  
- ${}_{c}p_{ci}$：command 参考系下未来点位置  

---

# 2. 参考系与坐标变换（Frame Consistency）

⚠️ 这是整个系统语义一致性的核心。

## 2.1 坐标系定义

### world 系 $w$

- z 轴：重力向上  
- 固定惯性系  

### base 机体系 $b$

特点：

- 原点：base  
- 包含 roll/pitch/yaw（机体真实姿态）  

### command 参考系（yaw-only） $c$

特点（本规范的 command 输出参考系）：

- 原点：base  
- 只包含 yaw（不包含 roll/pitch）  
- $z$ 轴与重力对齐（与 $w$ 的 $z$ 轴平行）  

⚠️ 重要区分：

> $b$（机体系）与 $c$（yaw-only command 系）不是同一个坐标系。Command 相关向量一律用 $c$ 表示。

## 2.2 yaw-only 四元数

定义：

$$q_{wc} = \text{quaternion\_yaw}(\psi_b)$$

其中：

- $\psi_b$：从 base 姿态中提取的当前 yaw  
- $q_{wc}$：从 $c$ 到 $w$ 的 yaw-only 旋转  

## 2.3 world 点 → command 局部点（唯一正确公式）

未来参考点 $i$ 的 **原始 3D 位置**（来自 path 缓存）在 $w$ 系下表示为 ${}_{w}p_i$。将其转换到 $c$ 系：

$${}_{c} p_{ci} = q_{wc}^{-1} \otimes \left({}_{w}p_i - {}_{w}p_b\right)$$

其中：

- ${}_{w}p_i$：world 下参考点位置（3D）  
- ${}_{w}p_b$：world 下 base 位置（3D）  
- $\otimes$：四元数旋转作用  
- ${}_{c}p_{ci}$：在 command 参考系下的原始 local waypoint（3D）  


并约定 command 直接取：

$$w_i = {}_{c}p_{ci}$$

---

# 3. 时间体系（time playback）

## 3.1 path 参考时钟

每条 path 有独立参考时间：

$$\tau_{\text{ref}} \in [0, T_{\text{path}}]$$

更新（每个仿真步）：

$$\tau_{\text{ref}} \leftarrow \tau_{\text{ref}} + s \Delta t$$


数值安全处理（例如浮点累积误差）：

> 若 $\tau_{\text{ref}} > T_{\text{path}}$，则令 $\tau_{\text{ref}} \leftarrow T_{\text{path}}$，并将后续 waypoint 采样时间同样裁剪到 $[0, T_{\text{path}}]$。

## 3.2 waypoint 未来采样时间

定义：

- path 顶点时间间隔：$\Delta_{\text{path}}$（即 `path_dt`）  
- waypoint 窗口时间间隔：$\Delta_{\text{wp}}$（即 `waypoint_dt`）  
- speed scale：$s$  
- window 长度：$N$

未来采样时刻（参考时间域）：

$$t_i = \tau_{\text{ref}} + (i+1)\Delta_{\text{wp}},\quad i=0,\dots,N-1$$

## 3.3 speed_scale 的物理意义

$s$ 控制 reference 播放速度：

- $s > 1$：更快 reference 播放  
- $s < 1$：更慢 reference 播放  

⚠️ 重要约束：

> speed_scale 只影响 reference 时间，不改变控制频率。

---

# 4. Path 生成（xy 与 z 解耦）

采用路线 A：

- xy：dtheta + speed 积分（离散顶点，world 系）  
- z：独立时间函数（参考时间域）  

## 4.1 xy path 生成（离散顶点）

在 resample 时生成离散顶点：

$$\{ {}_{w}p_k^{xy} \}_{k=0}^{K-1}$$

顶点间隔为：

$$\Delta_{\text{path}} = \text{path\_dt}$$

### 4.1.1 朝向随机游走

$$\theta_{k+1} = \theta_k + \Delta\theta_k$$

$$\Delta\theta_k \sim \mathcal{U}[-\omega_{\max}\Delta_{\text{path}},\ \omega_{\max}\Delta_{\text{path}}]$$

含义：

- $\theta_k$：第 $k$ 步航向  
- $\omega_{\max}$：最大角速度  

### 4.1.2 速度更新

$$v_{k+1} = \text{clip}(v_k + a_k\Delta_{\text{path}},\ v_{\min}, v_{\max})$$

$$a_k \sim \mathcal{U}[-a_{\max}, a_{\max}]$$

### 4.1.3 位置积分

$${}_{w}p_{k+1}^{xy} = {}_{w}p_k^{xy} + v_k \Delta_{\text{path}} \begin{bmatrix} \cos\theta_k \\ \sin\theta_k \end{bmatrix}$$

⚠️ 强制规范：

> xy 顶点 **只在 resample 时生成一次**。

## 4.2 z 方向剖面（参考时间域）

首先，选取一个基础高度$z_0$，作为 path 的基准高度。然后，在此基础上叠加一个 z 方向的剖面函数 $z^*(t)$，该函数由多个高斯函数组成，每个高斯函数对应一个运动意图（如 crouch 或 jump）。通过调整高斯函数的幅值、中心位置和宽度，可以灵活地设计出不同的 z 方向剖面，以表达不同的运动意图。

定义 path 的 z 方向剖面增量：

$$z^*(t) = \sum_m z_m(t)$$

其中 $z_m(t)$ 是第 $m$ 个高斯函数，具体形式为下面两种之一：


### 4.2.1 crouch（下凹）

$$z_c(t) = - A_c \exp\left( -\frac{(t - t_c)^2}{2\sigma_c^2} \right)$$

### 4.2.2 jump（上凸）

$$z_j(t) = + A_j \exp\left( -\frac{(t - t_j)^2}{2\sigma_j^2} \right)$$

path中顶点的z坐标为上述剖面函数叠加到基准高度上：

$$
{}_{w}p^z (t) = z_0 + z^*(t) = z_0 + \sum_m z_m(t) \\
z_m \in \{z_c, z_j\}
$$

<!-- 剖面输出（用于构造参考点 world 系高度）：

$$z_{\text{rel},i} = z^*(t_i)$$

其中 $z_{\text{rel},i}$ 是相对于 path 基准高度 $z_0$ 的增量；参考点的 world 系高度可写为：

$$({}_{w}p_i)_z = z_0 + z_{\text{rel},i}$$

$z_0$ 为每条 path 在 resample 时采样的基准高度。 -->

## 4.3 从Path采样得到waypoints

本节定义：如何将 resample 时缓存的 `path`，在每个仿真步转换为 `waypoint_window`（唯一有效规范）。

### 4.3.1 输入（resample 时缓存）

假设每个环境在 resample 时缓存一条 path，包含：

- world 系离散 XY 顶点序列：

$$\{ {}_{w}p_k^{xy} \}_{k=0}^{K-1},\quad {}_{w}p_k^{xy}\in\mathbb{R}^2$$

- path 顶点时间间隔（见 4.1）：

$$\Delta_{\text{path}}=\text{path\_dt}$$

- 基准高度 $z_0$ 与垂直剖面函数（见 4.2）：

$$({}_{w}p^z)(t)=z_0+z^*(t)$$

- waypoint 采样时间间隔（见 3.2）：

$$\Delta_{\text{wp}}=\text{waypoint\_dt}$$

- 窗口长度 $N$（即 `num_waypoints`）。

定义 path 总时长：

$$T_{\text{path}}=(K-1)\Delta_{\text{path}}$$

### 4.3.2 输入（每个仿真步）

每个仿真步，对于每个环境我们有：

- 当前 base 位置 ${}_{w}p_b\in\mathbb{R}^3$
- 当前 base 的 yaw-only 四元数 $q_{wc}=\text{quaternion\_yaw}(\psi_b)$（见 2.2）
- 当前参考时间 $\tau_{\text{ref}}$（见 3.1）

### 4.3.3 未来窗口采样时刻

对 $i=0,\dots,N-1$，在 **reference time domain** 中定义未来采样时刻：

$$t_i=\tau_{\text{ref}}+(i+1)\Delta_{\text{wp}}$$

数值安全处理（硬裁剪）：

$$\tilde{t}_i=\text{clip}(t_i,\ 0,\ T_{\text{path}})$$

### 4.3.4 XY：按时间分段线性插值采样

对每个 $\tilde{t}_i$，计算所在 path 的索引与插值系数：

$$\sigma_i=\frac{\tilde{t}_i}{\Delta_{\text{path}}}$$

$$k_0=\lfloor \sigma_i\rfloor,\quad k_1=\min(k_0+1,\ K-1),\quad \alpha=\sigma_i-k_0$$

则 world 系下的 XY 位置为：

$${}_{w}p_i^{xy}=(1-\alpha)\,{}_{w}p_{k_0}^{xy}+\alpha\,{}_{w}p_{k_1}^{xy}$$

说明：

- 这是时间域的分段线性回放（与典型 trajectory generator 中 `calc_pos()` 的思路一致）。
- 当 $\tilde{t}_i=T_{\text{path}}$ 时，结果退化为最后一个顶点（此时 $k_0=k_1=K-1$）。

### 4.3.5 Z：由垂直剖面采样

在同一个裁剪时间点上评估垂直剖面：

$$({}_{w}p_i)_z = z_0 + z^*(\tilde{t}_i)$$

将 XY 与 Z 合并，得到 world 系下的 3D 参考点：

$${}_{w}p_i=\begin{bmatrix} {}_{w}p_i^{xy} \\ ({}_{w}p_i)_z \end{bmatrix}\in\mathbb{R}^3$$

### 4.3.6 world 点 → command 系 waypoint（yaw-only 局部位移向量）

将 world 系参考点转换到 yaw-only command 系（见 2.3）：

$$w_i = {}_{c} p_{ci} = q_{wc}^{-1} \otimes \left({}_{w}p_i - {}_{w}p_b\right)$$

每个仿真步的 command 输出为：

$$\mathbf{C}=\{w_i\}_{i=0}^{N-1}\in\mathbb{R}^{N\times 3}$$

### 4.3.7 实现约束（必须向量化，禁止 Python loops）

实现层面，上述所有计算必须对 env 维度与 waypoint 维度做 batch-vectorized：

该约束是强制的，用于保证性能与语义一致性。

---

# 5. 重采样（按固定间隔触发）

## 5.1 重采样触发规则

定义：

- 重采样间隔：$T_{\text{resample}}$（即 `resample_period`）  

当每个回合的时间大于 $n T_{\text{resample}}$ 时，触发第 $n$ 次重采样。

IsaacLab中已经有机制可以直接实现这个。

---

# 6. 无 yaw command 的朝向规则

采用：

> **turn-then-go**


## 6.1 切向方向与期望朝向

切向方向：

$$d = \text{normalize}\left( w_1^{xy} - w_0^{xy} \right)$$

其中 $w_i^{xy}$ 为 $w_i$ 的 $xy$ 分量（在 $c$ 系）。

期望朝向（以 $c$ 系为参考）：

$$\psi^* = \text{atan2}(d_y, d_x)$$

## 6.2 退化路径

若：

$$\|w_1^{xy} - w_0^{xy}\| < \epsilon$$

则考虑保持当前朝向不变（即不转向对齐），以避免策略在切向方向不明确时产生多模态不稳定。

## 6.3 侧向目标语义（重要）

当 command（waypoints） 在 y 方向偏移较大时：

系统语义固定为：

> **优先转向对齐，而不是侧移**

否则会产生策略多模态不稳定。

---


# 7. Command-side 诊断指标（最终版）

## 7.1 xy 跟踪误差

$$e_{xy} = \left\| w_0^{xy} \right\|_2$$

含义：

> 当前目标点在 command 局部系下的平面距离。


## 7.2 z 跟踪误差

$$e_z = |(w_0)_z|$$


# 附录 A：核心命名对齐

| 中文 | 英文 |
|------|------|
| path | `path` |
| 未来窗口 | `waypoint_window` |
| 机体系 | `base_frame` |
| yaw-only command 系 | `command_frame` |
| path 参考时间 | `path_time_ref` |
| path 顶点间隔 | `path_dt` |
| path 顶点 | `path_vertex` |
| waypoint 间隔 | `waypoint_dt` |
| 播放速度 | `speed_scale` |
| 重采样间隔 | `resample_period` |
| 切向方向 | `tangent_dir` |
| 路径退化 | `degenerate_path` |
| 阈值 | `degenerate_eps` |
| 先转再走 | `turn_then_go` |
