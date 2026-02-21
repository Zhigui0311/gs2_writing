# Path-Guided Quadruped Jump Reward Design (Structured Version)

This document summarizes the complete reward design discussed earlier.
It assumes the environment provides:

- Path progress parameter: `u_curr`
- Arc-length progress delta: `progress_delta`
- Cross-track error (XY): `cross_track_error_xy`
- Height error: `height_error`
- Jump parameters: `(A, u_c, L_u)`
- Jump activation flag: `jump_active`
- Foot contacts: `c_i(t)` for i = 1..4
- Root state: position z, velocity v, angular velocity ω, roll/pitch

---

# 1️⃣ Total Reward Structure

\[
r_t = w_{\text{pf}} r^{\text{path}}_t
      + w_{\text{jump}} r^{\text{jump}}_t
      - w_{\text{reg}} r^{\text{reg}}_t
\]

---

# 2️⃣ Path Following Reward

## (a) Cross-track tracking (XY)

\[
r^{xy}_t =
\exp\left(
-\frac{e_{xy}(t)^2}{\sigma_{xy}^2}
\right)
\]

\[
e_{xy}(t) = \texttt{cross\_track\_error\_xy}
\]

---

## (b) Height tracking

\[
r^{z}_t =
\exp\left(
-\frac{e_z(t)^2}{\sigma_z^2}
\right)
\]

\[
e_z(t) = \texttt{height\_error}
\]

---

## (c) Forward progress

\[
r^{\text{prog}}_t =
\tanh(k_s \, \Delta s_t)
\]

\[
\Delta s_t = \texttt{progress\_delta}
\]

---

## Combined path reward

\[
r^{\text{path}}_t =
\alpha_{xy} r^{xy}_t + \alpha_z r^{z}_t + \alpha_s r^{\text{prog}}_t
\]

---

# 3️⃣ Jump Phase Gating (Using Path Parameter u)

Define smooth step:

\[
S(x; \varepsilon)
= \frac12 \left(1 + \tanh\left(\frac{x}{\varepsilon}\right)\right)
\]

Let:

- current progress: \( u = u_{\text{curr}} \)
- jump center: \( u_c \)
- jump length: \( L_u \)

---

## Phase gates

### Pre-jump

\[
g_{\text{pre}}(u)
=1 - S\left(u - (u_c - \tfrac12 L_u)\right)
\]

---

### Takeoff

\[
g_{\text{to}}(u)
=S\left(u - (u_c - \tfrac12 L_u)\right)
\cdot
\left(1 - S(u - u_c)\right)
\]

---

### Flight

\[
g_{\text{fl}}(u)
=S(u - u_c)
\cdot
\left(1 - S(u - (u_c + \tfrac12 L_u))\right)
\]

---

### Post-landing

\[
g_{\text{post}}(u)
=S\left(u - (u_c + \tfrac12 L_u)\right)
\]

---

# 4️⃣ Contact & Event Definitions

\[
C(t) = \sum_{i=1}^{4} c_i(t)
\]

\[
F(t) = \mathbb{I}[C(t) = 0]
\]

\[
\text{LO}(t) =
\mathbb{I}[C(t-1) > 0 \land C(t) = 0]
\]

\[
\text{TD}(t) =
\mathbb{I}[C(t-1) = 0 \land C(t) > 0]
\]

---

# 5️⃣ Jump Reward Components

---

## (A) Takeoff Reward

\[
r^{\text{to}}_t
=g_{\text{to}}(u_t)
\Big(
\beta_{\text{lo}} \text{LO}(t)
+
\beta_{vz}
\exp\left(
-\frac{(v_z - v_z^*)^2}{\sigma_{vz}^2}
\right)
+
\beta_{vf}
\exp\left(
-\frac{(v_\parallel - v_\parallel^*)^2}{\sigma_{vf}^2}
\right)
\Big)
\]

---

## (B) Flight Reward

Define clearance reference:

\[
z^*(u)
=z_{\text{ref}}(u) + h_{\text{margin}}
\]

\[
r^{\text{fl}}_t
=g_{\text{fl}}(u_t)
\Big(
\gamma_{\text{air}} F(t)
+
\gamma_h
\exp\left(
-\frac{(z - z^*(u))^2}{\sigma_h^2}
\right)
+
\gamma_{rp}
\exp\left(
-\frac{\|\theta_{rp}\|^2}{\sigma_{rp}^2}
\right)
+
\gamma_\omega
\exp\left(
-\frac{\|\omega_{xy}\|^2}{\sigma_\omega^2}
\right)
\Big)
\]

---

## (C) Landing Reward

\[
r^{\text{land}}_t
=g_{\text{post}}(u_t)
\Big(
\eta_{\text{td}} \text{TD}(t)
+
\eta_{\text{imp}}
\text{TD}(t)
\exp\left(
-\frac{v_z^2}{\sigma_{\text{imp}}^2}
\right)
+
\eta_{rp}
\exp\left(
-\frac{\|\theta_{rp}\|^2}{\sigma_{rp2}^2}
\right)
\Big)
\]

---

## (D) Anti-cheating penalties

Early flight:

\[
p^{\text{early}}_t
=g_{\text{pre}}(u_t) F(t)
\]

No-flight in flight window:

\[
p^{\text{noair}}_t
=g_{\text{fl}}(u_t) (1 - F(t))
\]

---

## Jump reward (final)

\[
r^{\text{jump}}_t
=\texttt{jump\_active}
\cdot
\Big(
r^{\text{to}}_t+
r^{\text{fl}}_t+
r^{\text{land}}_t-
\lambda_{\text{early}} p^{\text{early}}_t-
\lambda_{\text{noair}} p^{\text{noair}}_t
\Big)
\]

---

# 6️⃣ Regularization Terms

---

## Torque penalty

\[
r^\tau_t = \|\tau(t)\|^2
\]

---

## Action smoothness

\[
r^{\Delta a}_t
=\|a(t) - a(t-1)\|^2
\]

---

## Attitude stabilization

\[
r^{\text{att}}_t
=\|\theta_{rp}\|^2
+
\kappa \|\omega_{xy}\|^2
\]

---

## Foot slip

\[
r^{\text{slip}}_t
=\sum_{i=1}^4
c_i(t)
\|v^{\text{foot}}_{i,xy}\|^2
\]

---

## Combined regularization

\[
r^{\text{reg}}_t
=\lambda_\tau r^\tau_t
+
\lambda_{\Delta a} r^{\Delta a}_t
+
\lambda_{\text{att}} r^{\text{att}}_t
+
\lambda_{\text{slip}} r^{\text{slip}}_t
\]

---

# End of Reward Specification
