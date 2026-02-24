# 跑跳（Jump）任务训练机制方案（Waypoint Window Command 机制下）

> 适用范围：`path` 系列任务（Unitree Go2）  
> 控制范式：time-playback + local waypoint intent（见 `docs/design/waypoints_command_spec.md`）  
> 目标偏好：**带前进速度的跑跳**、**既要达到高度也要出现 flight phase**、**优先更容易学（软约束 + curriculum）**

---

## 1. 背景：Jump 在当前 command 语义下“是什么”

在 waypoint-window 机制里，策略每步只看到未来窗口：

$$\mathbf{C}=\{w_i\}_{i=0}^{N-1},\quad w_i=(x_i,y_i,z_i)$$

其中 \(w_i\) 是在 **yaw-only 的 command frame** 下、从 base 指向未来参考点的位移。

“跳跃意图”不是通过技能标签表达，而是通过 **path 的 Z 剖面上凸事件**表达（可理解为：参考轨迹在某段时间内抬升并回落）。

因此 Jump 任务训练的核心是：

> 策略从未来窗口的几何形状中“预见”上凸事件，并学会 **提前蓄力 → 起跳（takeoff）→ 腾空（flight）→ 落地恢复（landing）**，同时维持 XY 跟踪与稳定性。

---

## 2. Reward/Done 可直接用到的“强语义信息”

在本 repo 的实现中，reward/termination 端可以从 command term（`WaypointWindowCommand`）获取诊断信息（不需要仅依赖 `w_i`）：

- 参考时钟：`path_time_ref`（本文记为 \(\tau\)）
- 播放进度：`progress_delta`
- 跟踪误差：`e_xy`（cross-track）、`e_z`（height error）
- future window 的 world 参考点：`window_points_w`
- Z 事件参数（每个 env）：`event_amp` / `event_mu_t` / `event_sigma_t` / `event_active_mask`
- path 的 base height：`path_base_height`

这意味着：门控（gating）可以用 \(\tau\) 与事件参数来做“阶段对齐”，避免仅用窗口统计量（例如 \(\max_i z_i\)）造成的阶段混淆。

---

## 3. 门控（Gating）设计：用事件参数 + 参考时钟做阶段对齐（推荐）

### 3.1 为什么不建议只用 \(\max(z_i)\) 门控

当 `num_waypoints` 较多、`waypoint_dt` 较小时，未来窗口可能同时包含：

- 尚未到峰值的上升段点
- 已经过峰值的下降段点

仅用 \(\max_i z_i\) 或 \(\sum z_i\) 很难稳定区分 takeoff/peak/landing 三个阶段，导致 reward 信号“糊”。

### 3.2 事件对齐门控：核心思想

当前实现的 Z 剖面由若干高斯事件叠加得到（jump 为正幅值，dip 为负幅值）。对于 jump 事件（正幅值）：

- 幅值：\(A\)
- 中心时刻：\(\mu\)
- 宽度（标准差）：\(\sigma\)
- 参考时钟：\(\tau=\text{path\_time\_ref}\)

我们用 \((\tau,\mu,\sigma)\) 构造连续门控，从而稳定“锁定阶段”。

### 3.3 推荐的门控集合

**(1) Jump 意图门控（是否需要跳）**

用于只在确实存在 jump 意图时强调跳跃相关奖励：

$$g_{\text{intent}}=\mathbb{1}[\exists j: A_j>A_{\min}]$$

> 实践建议：先用硬门控（0/1），便于调试；后期可改为 soft 门控（按幅值归一化）。

**(2) 峰值附近门控（腾空/高度核心阶段）**

选择“与当前时间最相关”的正幅值 jump 事件（例如使 \(|\tau-\mu_j|\) 最小的那个），定义：

$$g_{\text{peak}}=\exp\Big(-\frac{1}{2}\big(\frac{\tau-\mu}{\sigma}\big)^2\Big)$$

**(3) Takeoff 门控（起跳阶段）**

用 \(\sigma\) 作为时间尺度，避免 curriculum 修改 \(\sigma\) 后门控失配：

$$g_{\text{takeoff}}=\exp\Big(-\frac{1}{2}\big(\frac{\tau-(\mu-\alpha\sigma)}{\beta\sigma}\big)^2\Big)$$

**(4) Landing 门控（落地阶段）**

$$g_{\text{land}}=\exp\Big(-\frac{1}{2}\big(\frac{\tau-(\mu+\alpha\sigma)}{\beta\sigma}\big)^2\Big)$$

其中 \(\alpha\in[1,2]\) 控制阶段偏移，\(\beta\ge 1\) 控制门控“宽度”。  
“更容易学”的策略：先取更宽的 \(\beta\)（门控更软），等能跳起来后再逐步收紧。

---

## 4. Reward 结构：基座项 + 跳跃专项项（由门控加权）

### 4.1 基座项（始终开启）

目的：保证“能跑、能跟、能稳”，给 Jump 提供可学习的基础运动能力。

建议沿用 walk 的最小集合（或同类项）：

- path progress（正向）：鼓励沿 path 前进（来自 `progress_delta`）
- XY tracking（正向）：抑制横向跑偏（来自 `e_xy`）
- Z tracking（正向）：跟随参考高度意图（来自 `e_z`）
- 稳定/能耗项（负向）：姿态、角速度、动作变化率、关节加速度/力矩等

### 4.2 跳跃专项项（建议先软约束，配合 curriculum）

跳跃项统一用 \(g_{\text{intent}}\) 或阶段门控乘权，避免无 jump 意图时诱发乱跳。

**(1) 高度达成（peak 阶段）**

- 在 \(g_{\text{peak}}\) 较大时，提高 Z tracking 的重要性（例如增大权重或缩小核宽度 `std`）。
- 目标：保证“跳起来了”，而不是仅用腿顶住误差。

**(2) Flight phase 证据（peak 阶段）**

目标偏好是“二者都要”，因此必须引入离地证据。建议采用从软到硬的训练方式：

- 早期（更容易学）：奖励“离地比例/离地时长”类软指标  
  - 例：基于足端接触传感器，计算每步的 `feet_in_air_ratio` 或 `sum(air_time)`。
- 后期（更像真跳）：逐步提高对“全足离地”或“至少 K 足离地”的奖励/门槛。

更直接的一种实现是：只用足端接触力判断 flight（推荐）。以 Go2 的四个脚为集合
\(\{\text{FL\_foot}, \text{FR\_foot}, \text{RL\_foot}, \text{RR\_foot}\}\)（可用正则 `.*_foot`），
从 `contact_forces`（`ContactSensorCfg(track_air_time=True)`）读取 `net_forces_w_history`，对 history 取最大值去噪：

- `is_contact(foot) = max_t ||F_foot(t)|| > threshold`
- `num_contacts = sum_foot is_contact(foot)`
- 软指标（更容易学）：`flight_score = 1 - num_contacts / 4`；硬指标（更像真跳）：`num_contacts == 0`

注意：flight 奖励必须用跳跃门控加权（至少 \(g_{\text{peak}}\)，建议再乘 \(g_{\text{intent}}\)），否则会把正常走路落脚错误惩罚。

将其作为：

$$r_{\text{flight}} \propto g_{\text{peak}}\cdot f(\text{air\_time / contact})$$

**(3) Takeoff（起跳质量）**

在 \(g_{\text{takeoff}}\) 较大时，鼓励合理的向上速度并抑制不稳定姿态：

- 正向：适度鼓励 \(v_z>0\)（base vertical velocity）
- 负向：roll/pitch、角速度过大惩罚

> 说明：这里建议“软鼓励”，避免变成硬指标导致 early training 发散。

**(4) Landing（落地质量）**

落地是最容易让训练崩溃的阶段之一。建议在 \(g_{\text{land}}\) 较大时：

- 惩罚过大的下落速度（过大 \(|v_z|\)）
- 惩罚过大的机体角速度/姿态偏离
- 可选：用接触力峰值/冲击指标做惩罚（若传感器易获得）

记为：

$$r_{\text{land}} \propto g_{\text{land}}\cdot \big(-|v_z| - \|\omega\| - \text{tilt}\big)$$

---

## 5. Termination（Done）设计：先安全与不可恢复，避免“跳失败即终止”

“更容易学”的原则下，不建议第一版加入“错过峰值/没跳起来就 done”这类稀疏成功判据。

建议的终止集合：

- `illegal_contact`：身体/大腿等非足端触地（安全）
- `path_limit`：跟踪误差超过上限（不可恢复状态截断）
  - 注意：Jump 的起跳/落地瞬间，`e_z` 波动更大，`max_z_error` 不宜过紧，避免误杀。
- 可选：倒地/翻滚终止（例如 base height 过低或 roll/pitch 超限），用于加速截断发散轨迹

---

## 6. Curriculum 建议（跑跳 & 更容易学）

Jump 能否学出来，curriculum 往往比 reward 权重更关键。推荐顺序：

1) **Jump 幅值 `A`**：从小到大  
   - 早期：3–6 cm（更容易“跳得起来”且不崩）  
   - 中期：6–10 cm  
   - 后期：10–18 cm（对齐目标范围）
2) **事件宽度 `sigma`**：从宽到窄  
   - 宽：上凸更“慢”，更像抬升跨越，稳定  
   - 窄：更接近真正跳跃的快起快落
3) **前进速度范围**：先低速再提速  
   - 早期：0.2–0.5 m/s  
   - 后期：逐步扩到 1.2 m/s
4) **事件发生时间范围**：先固定在中间再扩展  
   - 早期：集中在 episode 中段（例如 3–5 s）  
   - 后期：扩到更宽（例如 1–7 s）
5) **混合采样（泛化）**  
   - 后期混入 `num_jumps=0/1`，让策略学会“没上凸就不跳”

---

## 7. 调参检查清单（建议）

1) 先确保 walk 基座项能稳定跑（不跳也不崩）。  
2) 开启 jump 后，先观察：是否出现明显的 flight 证据（哪怕不是全足离地）。  
3) 若“不跳”：提高 \(g_{\text{peak}}\) 区域的高度/flight 权重，或降低 early amplitude。  
4) 若“乱跳”：加强 \(g_{\text{intent}}\) 门控（无意图时压制 flight 奖励），并提高能耗/动作变化率惩罚。  
5) 若“落地崩”：提高 landing 惩罚（\(|v_z|\)、角速度、倾斜），并在 curriculum 里先用更宽的 \(\sigma\)。

---

## 8. 实现备注（仅供后续落地参考）

- 本方案的门控依赖 command term 的内部状态（\(\tau,\mu,\sigma,A\)）。这些变量不需要暴露给策略观测，只用于 reward/done 计算即可。  
- 若后续要严格“二者都要”（高度 + flight），建议通过 curriculum 从软 flight 指标逐步过渡到更硬的判据，而不是一开始就硬约束。
