# 3D Path Command 数学公式说明

本文档说明当前实现对应的数学定义，代码位置为
`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py`。

## 1. 路径定义

设路径参数为 \(u \in [0,1]\)。

### 1.1 XY 几何（二维二次 Bezier）

\[
\mathbf{b}(u) = (1-u)^2 \mathbf{p}_0 + 2(1-u)u \mathbf{p}_1 + u^2 \mathbf{p}_2,\quad \mathbf{p}_i \in \mathbb{R}^2
\]

\[
\mathbf{b}'(u) = 2\left((1-u)(\mathbf{p}_1-\mathbf{p}_0) + u(\mathbf{p}_2-\mathbf{p}_1)\right)
\]

\[
\mathbf{b}''(u) = 2(\mathbf{p}_2 - 2\mathbf{p}_1 + \mathbf{p}_0)
\]

### 1.2 Z 轮廓（half-cos 事件叠加）

第 \(i\) 个事件参数：符号幅值 \(A_i\)、中心 \(c_i\)、长度 \(\ell_i>0\)。

\[
t_i(u) = \frac{u-c_i}{0.5\ell_i} = \frac{2(u-c_i)}{\ell_i}
\]

\[
\phi_i(u)=
\begin{cases}
\frac{1}{2}\left(1+\cos(\pi t_i(u))\right), & |t_i(u)| \le 1 \\
0, & |t_i(u)| > 1
\end{cases}
\]

\[
z(u)=z_0+\sum_i A_i\phi_i(u)
\]

在事件内部（\(|t_i|\le1\)）：

\[
\phi_i'(u) = -\frac{\pi}{\ell_i}\sin(\pi t_i(u)),\quad
\phi_i''(u) = -\frac{2\pi^2}{\ell_i^2}\cos(\pi t_i(u))
\]

\[
z'(u)=\sum_i A_i\phi_i'(u),\quad
z''(u)=\sum_i A_i\phi_i''(u)
\]

### 1.3 三维路径

\[
\mathbf{r}(u)=
\begin{bmatrix}
\mathbf{b}(u)\\
z(u)
\end{bmatrix}
\in \mathbb{R}^3
\]

## 2. 3D 投影

给定机器人当前位置 \(\mathbf{q}=[q_x,q_y,q_z]^\top\)，投影目标为：

\[
J(u)=\|\mathbf{b}(u)-\mathbf{q}_{xy}\|^2 + w_z\,(z(u)-q_z)^2
\]

其中 \(w_z=\texttt{projection\_z\_weight}>0\)。

一阶最优项：

\[
g(u)=\frac{1}{2}\frac{dJ}{du}
= (\mathbf{b}(u)-\mathbf{q}_{xy})\cdot\mathbf{b}'(u) + w_z\,(z(u)-q_z)\,z'(u)
\]

Newton 分母：

\[
h_{\text{newton}}(u)=
\mathbf{b}'(u)\cdot\mathbf{b}'(u)
+(\mathbf{b}(u)-\mathbf{q}_{xy})\cdot\mathbf{b}''(u)
+w_z\left((z'(u))^2+(z(u)-q_z)z''(u)\right)
\]

Gauss-Newton 回退分母：

\[
h_{\text{gn}}(u)=\mathbf{b}'(u)\cdot\mathbf{b}'(u)+w_z(z'(u))^2
\]

更新公式：

\[
u_{k+1}=\mathrm{clip}\left(u_k-\frac{g(u_k)}{h(u_k)},0,1\right)
\]

实现细节：
- 先在 anchor 点上按加权 3D 距离选初值 \(u_0\)。
- 若 \(h_{\text{newton}}\) 非有限或 \(|h_{\text{newton}}|<\epsilon\)，回退到 \(h_{\text{gn}}\)。
- 用 \(\epsilon=\texttt{projection\_eps}\) 做分母保护。
- 若更新结果非有限，则回退到 \(u_0\)。
- 最终仍执行单调约束：\(u_{\text{proj}} \leftarrow \max(u_{\text{proj}}, u_{\text{curr}})\)。

## 3. 3D 弧长与 LUT

参数速度：

\[
v(u)=\left\|\mathbf{r}'(u)\right\|=\sqrt{\|\mathbf{b}'(u)\|^2 + (z'(u))^2}
\]

弧长定义：

\[
s(u)=\int_0^u v(\tau)\,d\tau,\quad L=s(1)
\]

离散 LUT（\(u_k=\frac{k}{N-1}\)）：

\[
\Delta s_k \approx \frac{v_k+v_{k+1}}{2}\Delta u,\quad \Delta u=\frac{1}{N-1}
\]

\[
S_0=0,\quad S_{k+1}=S_k+\Delta s_k
\]

据此实现：
- `u_to_s`：在 \((u_k,S_k)\) 上线性插值。
- `s_to_u`：先在 \(S_k\) 中定位区间，再线性反插值。

因此，`path_len`、`s_curr`、`progress_delta`、`window_arc_len` 都是 **3D 弧长语义**。

## 4. 未来 waypoint 采样

设当前进度 \(s_{\text{curr}}\)、间隔 \(\Delta s_{\text{wp}}\)、索引 \(j\)：

\[
s_j=\min\left(s_{\text{curr}} + j\Delta s_{\text{wp}},\,L\right),\quad
u_j=s^{-1}(s_j),\quad
\mathbf{w}_j=\mathbf{r}(u_j)
\]

即 command window 现在是按 **3D 弧长等间距** 采样，而不是只按 XY 弧长。
