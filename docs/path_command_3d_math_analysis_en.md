# 3D Path Command: Mathematical Formulation

This document describes the current mathematical formulation implemented in
`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands.py`.

## 1. Path Definition

Let \(u \in [0,1]\) be the path parameter.

### 1.1 XY geometry (quadratic Bezier)

\[
\mathbf{b}(u) = (1-u)^2 \mathbf{p}_0 + 2(1-u)u \mathbf{p}_1 + u^2 \mathbf{p}_2,\quad \mathbf{p}_i \in \mathbb{R}^2
\]

\[
\mathbf{b}'(u) = 2\left((1-u)(\mathbf{p}_1-\mathbf{p}_0) + u(\mathbf{p}_2-\mathbf{p}_1)\right)
\]

\[
\mathbf{b}''(u) = 2(\mathbf{p}_2 - 2\mathbf{p}_1 + \mathbf{p}_0)
\]

### 1.2 Z profile (sum of half-cosine events)

For event \(i\): signed amplitude \(A_i\), center \(c_i\), length \(\ell_i > 0\).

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

Inside an event (\(|t_i|\le1\)):

\[
\phi_i'(u) = -\frac{\pi}{\ell_i}\sin(\pi t_i(u)),\quad
\phi_i''(u) = -\frac{2\pi^2}{\ell_i^2}\cos(\pi t_i(u))
\]

\[
z'(u)=\sum_i A_i\phi_i'(u),\quad
z''(u)=\sum_i A_i\phi_i''(u)
\]

### 1.3 3D path

\[
\mathbf{r}(u)=
\begin{bmatrix}
\mathbf{b}(u)\\
z(u)
\end{bmatrix}
\in \mathbb{R}^3
\]

## 2. 3D Projection

Given query point \(\mathbf{q}=[q_x,q_y,q_z]^\top\), the projection objective is:

\[
J(u)=\|\mathbf{b}(u)-\mathbf{q}_{xy}\|^2 + w_z\,(z(u)-q_z)^2
\]

where \(w_z=\texttt{projection\_z\_weight}>0\).

The stationarity term:

\[
g(u)=\frac{1}{2}\frac{dJ}{du}
= (\mathbf{b}(u)-\mathbf{q}_{xy})\cdot\mathbf{b}'(u) + w_z\,(z(u)-q_z)\,z'(u)
\]

Newton denominator:

\[
h_{\text{newton}}(u)=
\mathbf{b}'(u)\cdot\mathbf{b}'(u)
+(\mathbf{b}(u)-\mathbf{q}_{xy})\cdot\mathbf{b}''(u)
+w_z\left((z'(u))^2+(z(u)-q_z)z''(u)\right)
\]

Gauss-Newton fallback denominator:

\[
h_{\text{gn}}(u)=\mathbf{b}'(u)\cdot\mathbf{b}'(u)+w_z(z'(u))^2
\]

Update:

\[
u_{k+1}=\mathrm{clip}\left(u_k-\frac{g(u_k)}{h(u_k)},0,1\right)
\]

Implementation details:
- Initial guess \(u_0\) is selected from anchor samples by weighted 3D distance.
- Use \(h_{\text{newton}}\) when finite and \(|h_{\text{newton}}|\ge\epsilon\), else fallback to \(h_{\text{gn}}\).
- Apply denominator guard with \(\epsilon=\texttt{projection\_eps}\).
- Non-finite update falls back to \(u_0\).
- Final command progress enforces monotonicity: \(u_{\text{proj}} \leftarrow \max(u_{\text{proj}}, u_{\text{curr}})\).

## 3. 3D Arc Length and LUT

Speed w.r.t. parameter \(u\):

\[
v(u)=\left\|\mathbf{r}'(u)\right\|=\sqrt{\|\mathbf{b}'(u)\|^2 + (z'(u))^2}
\]

Arc length:

\[
s(u)=\int_0^u v(\tau)\,d\tau,\quad L=s(1)
\]

Discrete LUT with \(u_k=\frac{k}{N-1}\), \(k=0,\dots,N-1\):

\[
\Delta s_k \approx \frac{v_k+v_{k+1}}{2}\Delta u,\quad \Delta u=\frac{1}{N-1}
\]

\[
S_0=0,\quad S_{k+1}=S_k+\Delta s_k
\]

Then:
- `u_to_s`: linear interpolation on \((u_k, S_k)\).
- `s_to_u`: search interval in \((S_k)\), then linear inverse interpolation.

All command progress terms (`path_len`, `s_curr`, `progress_delta`, `window_arc_len`) use this 3D arc-length semantics.

## 4. Future Waypoint Sampling

Given current progress \(s_{\text{curr}}\), waypoint spacing \(\Delta s_{\text{wp}}\), and index \(j\):

\[
s_j=\min\left(s_{\text{curr}} + j\Delta s_{\text{wp}},\,L\right),\quad
u_j=s^{-1}(s_j),\quad
\mathbf{w}_j=\mathbf{r}(u_j)
\]

So the command window is uniformly spaced in **3D arc length**, not XY-only arc length.
