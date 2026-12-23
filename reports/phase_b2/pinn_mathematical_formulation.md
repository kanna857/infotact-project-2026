# AeroTwin — Stage 3: Mathematical Formulation & Feasibility Audit

> **Status:** Phase A formulation and read-only Fluent 16.2 feasibility audit **complete**. Full PINN training (Phase D) has **not** started yet, pending approval of the proposed equations, frozen-closure vs coupled strategy, and loss design.
>
> **Artifact Integrity:** All Stage 1 dataset files and Stage 2 baseline artifacts (`outputs/baseline/`, `reports/baseline_training_report.md`) remain completely untouched.

---

## 1. Verified Reference Scales & Nondimensionalization

All physical properties below were verified directly against the original ANSYS Fluent 16.2 double-precision files (`NACA_0012_M03_AoA10_static_C0435.cas` and `.dat`), not assumed or fabricated.

### 1.1 Reference Scales (Consistent with Stage 1 & Stage 2)

| Symbol | Meaning | Value | Source |
|---|---|---:|---|
| $L_{\text{ref}} = c$ | Airfoil chord | `0.435 m` | Prompt / CAS `reference-length = 0.4350000023841858` |
| $U_{\text{ref}} = U_\infty$ | Freestream speed ($M_\infty = 0.3$) | `102.0225 m/s` | Prompt / CAS `reference-velocity = 102.0225276220302` |
| $p_{\text{ref}} = p_\infty$ | Freestream absolute static pressure | `101,325.0 Pa` | CAS `operating-pressure = 0`, `far_field p = 101325` |
| $T_{\text{ref}} = T_\infty$ | Freestream static temperature | `288.0 K` | CAS `far_field T = 288` |
| $\rho_{\text{ref}} = \rho_\infty$ | Freestream density | `1.22570 kg/m³` | Prompt / CAS `reference-density = 1.225701948054398` |
| $q_{\text{ref}} = \tfrac{1}{2}\rho_\infty U_\infty^2$ | Dynamic pressure | `6,378.90785 Pa` | Derived from above |
| $\mu_{\text{ref}}$ | Reference dynamic viscosity | `1.7894 × 10⁻⁵ Pa·s` | CAS `reference-viscosity` |
| $\text{Re}_c = \frac{\rho_\infty U_\infty c}{\mu_{\text{ref}}}$ | Chord Reynolds number | `3.0398 × 10⁶` | Derived from above |
| $c_p$ | Specific heat at constant pressure | `1006.429993 J/(kg·K)` | CAS `air` material; verified vs `SV_H` (`max err = 6.98e-10 J/kg`) |
| $R_{\text{eff}}$ | Specific gas constant ($p/(\rho T)$) | `287.037903 J/(kg·K)` | Verified across all 593,208 DAT cells (`std = 2.94e-14`) |
| $c_v = c_p - R_{\text{eff}}$ | Specific heat at constant volume | `719.392090 J/(kg·K)` | Derived |
| $\gamma = c_p / c_v$ | Heat-capacity ratio (actual model) | `1.399001` | Note: CAS `reference-gamma = 1.4` for post-processing |
| $k_{\text{lam}}$ | Laminar thermal conductivity | `0.024200 W/(m·K)` | CAS `air` material (constant) |
| $\text{Pr}_t$ | Turbulent Prandtl number (energy) | `0.85` | CAS `keprt` / `wallprt` (verified default) |
| $\mu_0, T_0, S$ | Sutherland law constants | `1.716e-5 Pa·s`, `273.11 K`, `110.56 K` | CAS `air`; verified vs `SV_MU_LAM` (`max rel err = 6.75e-8`) |
| $\alpha$ | Angle of attack | `10.0°` | CAS `far_field (n_x, n_y) = (0.984807753, 0.173648178)` |

### 1.2 Dimensionless Variables (Phase B Network Outputs & Inputs)
$$
x^* = \frac{x}{L_{\text{ref}}}, \quad
y^* = \frac{y}{L_{\text{ref}}}, \quad
u^* = \frac{u}{U_{\text{ref}}}, \quad
v^* = \frac{v}{U_{\text{ref}}}, \quad
\rho^* = \frac{\rho}{\rho_{\text{ref}}}, \quad
T^* = \frac{T}{T_{\text{ref}}}, \quad
p^* = \frac{p}{\rho_{\text{ref}} U_{\text{ref}}^2}
$$
**Exact link to Stage 2 `Cp` and `p_star`:**
$$
p_{\infty}^* = \frac{p_\infty}{\rho_{\text{ref}} U_{\text{ref}}^2} = \frac{101{,}325}{12{,}757.8157} \approx 7.942190,
\qquad
C_p = \frac{p - p_\infty}{\tfrac{1}{2}\rho_{\text{ref}} U_{\text{ref}}^2} = 2\left(p^* - p_\infty^*\right)
$$
**Dimensionless viscosities, wall distance, and thermodynamic closure:**
$$
\mu_{\text{lam}}^* = \frac{\mu_{\text{lam}}}{\mu_{\text{ref}}}, \qquad
\mu_t^* = \frac{\mu_t}{\mu_{\text{ref}}}, \qquad
\mu_{\text{eff}}^* = \mu_{\text{lam}}^* + \mu_t^*, \qquad
\tilde{\nu}^* = \frac{\tilde{\nu}}{\mu_{\text{ref}}/\rho_{\text{ref}}}, \qquad
d^* = \frac{d}{L_{\text{ref}}}
$$
**Dimensionless ideal gas law (enforced identically or via residual):**
$$
p^* = \frac{1}{\gamma_{\text{scale}}} \rho^* T^*,
\qquad
\text{where}\quad
\frac{1}{\gamma_{\text{scale}}} \equiv \frac{R_{\text{eff}} T_{\text{ref}}}{U_{\text{ref}}^2} = \frac{287.037903 \times 288.0}{102.0225^2} \approx 7.942173
$$
*(Note: $\frac{\rho_{\text{ref}} R_{\text{eff}} T_{\text{ref}}}{p_{\text{ref}}} \approx 0.999998$, matching the CAS rounded reference values to $2 \times 10^{-6}$.)*

**Sutherland's law (dimensionless):**
$$
\mu_{\text{lam}}^*(T^*) = \frac{\mu_0}{\mu_{\text{ref}}}\left(\frac{T^* T_{\text{ref}}}{T_0}\right)^{3/2}\frac{T_0 + S}{T^* T_{\text{ref}} + S}
$$

**Positivity enforcement option for Phase B outputs:** To guarantee strictly positive $\rho^*, p^*, T^*$ (preventing division by zero or negative temperature in Sutherland's law during autograd), predict unconstrained network logits and apply smooth `softplus` (shifted near freestream values) or compute $p^* = (R_{\text{eff}} T_{\text{ref}}/U_{\text{ref}}^2)\,\rho^* T^*$ analytically from $(\rho^*, T^*)$ (reducing outputs from 5 to 4 while making the ideal gas law **exact** everywhere — or keep 5 outputs with an explicit `L_eos` residual to match the prompt's 5-output specification verbatim!). We recommend **keeping 5 outputs $(\rho^*, u^*, v^*, p^*, T^*)$** with explicit `L_eos` residual (and `softplus` positivity on $\rho^*, p^*, T^*$) so the Phase B interface matches the prompt verbatim.

---

## 2. Governing Equations (Steady 2D Compressible RANS, Favre-Averaged)

All derivatives below are in dimensionless coordinates $(x^*, y^*)$ with $\mathbf{u}^* = (u^*, v^*)$ and $\nabla^* = (\partial_{x^*}, \partial_{y^*})$.

### 2.1 Continuity Equation
Dimensional:
$$
\frac{\partial (\rho u)}{\partial x} + \frac{\partial (\rho v)}{\partial y} = 0
$$
Nondimensional residual:
$$
\mathcal{R}_{\text{cont}} = \frac{\partial (\rho^* u^*)}{\partial x^*} + \frac{\partial (\rho^* v^*)}{\partial y^*} = 0
$$

### 2.2 Compressible Momentum Equations (Stokes' Hypothesis, SA Boussinesq Closure)
Define the effective dynamic viscosity and viscous/Reynolds stress tensor (under Stokes' hypothesis $\lambda = -\frac{2}{3}\mu_{\text{eff}}$; note that 1-equation Spalart–Allmaras does **not** carry $k$, so the isotropic $-\frac{2}{3}\rho k\,\delta_{ij}$ term is absent):
$$
\mu_{\text{eff}} = \mu_{\text{lam}} + \mu_t,
\qquad
\tau_{ij} = \mu_{\text{eff}}\left(\frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i} - \frac{2}{3}\left(\frac{\partial u_k}{\partial x_k}\right)\delta_{ij}\right)
$$
In 2D explicitly:
$$
\tau_{xx}^* = \mu_{\text{eff}}^*\left(\frac{4}{3}\frac{\partial u^*}{\partial x^*} - \frac{2}{3}\frac{\partial v^*}{\partial y^*}\right), \quad
\tau_{yy}^* = \mu_{\text{eff}}^*\left(\frac{4}{3}\frac{\partial v^*}{\partial y^*} - \frac{2}{3}\frac{\partial u^*}{\partial x^*}\right), \quad
\tau_{xy}^* = \mu_{\text{eff}}^*\left(\frac{\partial u^*}{\partial y^*} + \frac{\partial v^*}{\partial x^*}\right)
$$
Nondimensional $x$- and $y$-momentum residuals (conservative flux-divergence form):
$$
\mathcal{R}_{x\text{-mom}} = \frac{\partial (\rho^* {u^*}^2 + p^*)}{\partial x^*} + \frac{\partial (\rho^* u^* v^*)}{\partial y^*} - \frac{1}{\text{Re}_c}\left(\frac{\partial \tau_{xx}^*}{\partial x^*} + \frac{\partial \tau_{xy}^*}{\partial y^*}\right) = 0
$$
$$
\mathcal{R}_{y\text{-mom}} = \frac{\partial (\rho^* u^* v^*)}{\partial x^*} + \frac{\partial (\rho^* {v^*}^2 + p^*)}{\partial y^*} - \frac{1}{\text{Re}_c}\left(\frac{\partial \tau_{xy}^*}{\partial x^*} + \frac{\partial \tau_{yy}^*}{\partial y^*}\right) = 0
$$

### 2.3 Total-Energy Equation (Included in Phase B — All Required Properties Verified!)
Because `rf-energy? = #t` and every material constant ($c_p$, $k_{\text{lam}}$, $\text{Pr}_t$, $R_{\text{eff}}$, Sutherland) is verified from the CAS file, the steady 2D total-energy equation **can** be formulated without inventing parameters.

Dimensional specific total energy $E$ and specific total enthalpy $H$:
$$
E = c_v T + \tfrac{1}{2}(u^2 + v^2), \qquad H = E + \frac{p}{\rho} = c_p T + \tfrac{1}{2}(u^2 + v^2)
$$
Effective thermal conductivity:
$$
k_{\text{eff}} = k_{\text{lam}} + k_t = k_{\text{lam}} + \frac{c_p \mu_t}{\text{Pr}_t}, \qquad \text{Pr}_t = 0.85 \quad (\text{CAS `keprt`/`wallprt`})
$$
Dimensional steady total-energy equation (viscous heating + heat conduction, zero volumetric heat source, zero radiation):
$$
\nabla \cdot (\rho \mathbf{u} H) - \nabla \cdot \left(k_{\text{eff}} \nabla T + \boldsymbol{\tau} \cdot \mathbf{u}\right) = 0
$$
Define the Eckert/temperature normalization factor using $H_{\text{ref}} = U_{\text{ref}}^2$ and $T_{\text{ref}}$:
$$
H^* = \frac{c_p T_{\text{ref}}}{U_{\text{ref}}^2} T^* + \tfrac{1}{2}\left({u^*}^2 + {v^*}^2\right),
\qquad
\text{Pe}_{\text{lam}} = \frac{\rho_{\text{ref}} U_{\text{ref}} L_{\text{ref}} c_p}{k_{\text{lam}}},
\qquad
k_{\text{eff}}^* = \frac{k_{\text{lam}} + c_p \mu_t / \text{Pr}_t}{k_{\text{lam}}}
$$
Wait — normalizing the conduction flux by $\frac{c_p T_{\text{ref}}}{U_{\text{ref}}^2} \frac{1}{\text{Pe}_{\text{lam}}}$ gives the exact dimensionless total-energy residual:
$$
\mathcal{R}_{\text{energy}} =
\frac{\partial (\rho^* u^* H^*)}{\partial x^*}
+ \frac{\partial (\rho^* v^* H^*)}{\partial y^*}
- \frac{c_p T_{\text{ref}}}{U_{\text{ref}}^2}\frac{1}{\text{Pe}_{\text{lam}}}
\left[
\frac{\partial}{\partial x^*}\left(k_{\text{eff}}^* \frac{\partial T^*}{\partial x^*}\right)
+ \frac{\partial}{\partial y^*}\left(k_{\text{eff}}^* \frac{\partial T^*}{\partial y^*}\right)
\right]
- \frac{1}{\text{Re}_c}
\left[
\frac{\partial}{\partial x^*}\left(u^* \tau_{xx}^* + v^* \tau_{xy}^*\right)
+ \frac{\partial}{\partial y^*}\left(u^* \tau_{xy}^* + v^* \tau_{yy}^*\right)
\right]
= 0
$$
*(Note: $\frac{c_p T_{\text{ref}}}{U_{\text{ref}}^2} \approx 27.8495$, $\text{Pr}_{\text{lam}} = \frac{c_p \mu_{\text{ref}}}{k_{\text{lam}}} \approx 0.74418$, and $\text{Pe}_{\text{lam}} = \text{Re}_c\,\text{Pr}_{\text{lam}} \approx 2.2621 \times 10^6$. Also note: since $T_0 \approx 293.17\text{ K}$ varies by only $\sim 2\%$ across the domain, we should monitor $\mathcal{R}_{\text{energy}}$ normalized by its characteristic convective scale $\sim \frac{c_p T_{\text{ref}}}{U_{\text{ref}}^2} \approx 27.85$ so it has $O(1)$ scaling alongside $\mathcal{R}_{\text{cont}}, \mathcal{R}_{x\text{-mom}}, \mathcal{R}_{y\text{-mom}}$!)*

### 2.4 Spalart–Allmaras Transport Equation (Fluent 16.2 Specification)
Fluent's `SV_NUT` (ID `500`) stores the **modified turbulent kinematic viscosity** $\tilde{\nu}$, **not** the raw eddy viscosity $\nu_t = \mu_t/\rho$. Verified identity across all 593,208 DAT cells (`max err = 8.67e-19 Pa·s`):
$$
\chi = \frac{\tilde{\nu}}{\nu_{\text{lam}}}, \qquad
\nu_{\text{lam}} = \frac{\mu_{\text{lam}}}{\rho}, \qquad
f_{v1} = \frac{\chi^3}{\chi^3 + c_{v1}^3}, \qquad
\mu_t = \rho \tilde{\nu} f_{v1}
$$
Steady compressible conservative form (as implemented in Fluent 16.2, without trip term $f_{t1}$):
$$
\frac{\partial (\rho u \tilde{\nu})}{\partial x} + \frac{\partial (\rho v \tilde{\nu})}{\partial y}
= G_\nu
+ \frac{1}{\sigma_{\tilde{\nu}}}\left[\nabla \cdot \left((\mu_{\text{lam}} + \rho\tilde{\nu})\nabla\tilde{\nu}\right) + c_{b2}\,\rho\,(\nabla\tilde{\nu}\cdot\nabla\tilde{\nu})\right]
- Y_\nu
$$
with standard production/destruction closures:
$$
G_\nu = c_{b1} \rho \tilde{S} \tilde{\nu}, \qquad
Y_\nu = c_{w1} \rho f_w \left(\frac{\tilde{\nu}}{d}\right)^2, \qquad
\tilde{S} = S + \frac{\tilde{\nu}}{\kappa^2 d^2} f_{v2}, \qquad
f_{v2} = 1 - \frac{\chi}{1 + \chi f_{v1}}
$$
$$
S = \left|\frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}\right| \quad (\text{vorticity magnitude; CAS `nut-prod-modify? = #f`}),
$$
$$
r = \min\!\left(\frac{\tilde{\nu}}{\tilde{S}\kappa^2 d^2},\, 10\right), \qquad
g = r + c_{w2}(r^6 - r), \qquad
f_w = g\left(\frac{1 + c_{w3}^6}{g^6 + c_{w3}^6}\right)^{1/6}, \qquad
c_{w1} = \frac{c_{b1}}{\kappa^2} + \frac{1 + c_{b2}}{\sigma_{\tilde{\nu}}}
$$

**Verified SA constants extracted from `.cas`:**

| Constant | Fluent RP-var | Value | Status |
|---|---|---:|---|
| $c_{b1}$ | `nut-cb1` | `0.1355` | Verified in CAS |
| $c_{b2}$ | `nut-cb2` | `0.622` | Verified in CAS |
| $c_{v1}$ | `nut-cv1` | `7.1` | Verified in CAS |
| $c_{w2}$ | `nut-cw2` | `0.3` | Verified in CAS |
| $c_{w3}$ | `nut-cw3` | `2.0` | Verified in CAS |
| $\kappa$ | `nut-kappa` | `0.41` | Verified in CAS |
| $\sigma_{\tilde{\nu}}$ | `nut-prt` | `0.667` ($\approx 2/3$) | Verified in CAS |
| $c_{w1}$ | Derived | `3.238867...` | Computed from verified constants above |
| Curvature correction | `curvature-correction?` | `#t` (`coeff = 1.0`) | **Enabled in CAS!** Modifies $G_\nu \to f_{r1} G_\nu$ |
| Compressibility mod | `turb-compress-mod?` / `turb-pk-compress?` | `#f` / `#f` | Disabled in CAS |
| Wall distance $d$ | DAT `SV_WALL_DIST` (ID 96) | `[1.776e-10, 90.055] m` | **Verified present in DAT** (`0` NaN, `0` Inf) |

> **Critical Curvature-Correction Finding:** Because `curvature-correction? = #t` (`c_r = 1.0`) in the CAS file, Fluent multiplies the SA production term by the **Spalart–Shur rotation/curvature correction factor** $f_{r1}(r^*, \tilde{r})$, where $\tilde{r}$ requires the **material derivative of the strain-rate tensor** $D S_{ij}/Dt = u_k \partial S_{ij}/\partial x_k$ — i.e., **second-order derivatives of $(u, v)$** multiplied against first-order derivatives (effective 3rd-order sensitivity in autograd backprop!). Omitting $f_{r1}$ would introduce a known discrepancy near the curved leading edge unless explicitly documented and justified.

---

## 3. Boundary Conditions (Verified from CAS & DAT)

| Boundary Zone | Faces | Physical BCs | Dimensionless Form |
|---|---:|---|---|
| `extrados` (zone 12, upper wall) | 678 | No-slip, adiabatic, SA wall | $u^* = 0$, $v^* = 0$, $\nabla^* T^* \cdot \mathbf{n} = 0$, $\tilde{\nu}^* = 0$ (verified `nut = 0` on all 678 faces) |
| `intrados` (zone 13, lower wall) | 678 | No-slip, adiabatic, SA wall | $u^* = 0$, $v^* = 0$, $\nabla^* T^* \cdot \mathbf{n} = 0$, $\tilde{\nu}^* = 0$ (verified `nut = 0` on all 678 faces) |
| `far_field` (zone 14, inflow) | subset of 2,858 | $M=0.3$, $p=101{,}325\text{ Pa}$, $T=288\text{ K}$, $\alpha=10^\circ$, $\mu_t/\mu=10$ | $\rho^* = 1$, $u^* = \cos 10^\circ \approx 0.984808$, $v^* = \sin 10^\circ \approx 0.173648$, $T^* = 1$, $p^* = p_\infty^*$ |
| `far_field` (zone 14, outflow / wake) | subset of 2,858 | Pressure far-field characteristic BC | **Important:** wake exits through zone 14 (`nut` reaches `1.48e-2 m²/s` on outflow faces!). Do **not** blindly enforce Dirichlet $\tilde{\nu}^* = \tilde{\nu}_\infty^*$ on outflow faces — apply inflow Dirichlet only where $\mathbf{u}_\infty \cdot \mathbf{n} < 0$! |

---

## 4. Feasibility Audit: Missing Data, Approximations & Hardware Risks

### 4.1 What Is Verified & Available
- All 593,208 cell records for $(x, y, p, u, v, T, \rho, \mu_{\text{lam}}, \tilde{\nu}, \mu_t)$ — **bit-exact** `float64`.
- `SV_WALL_DIST` (ID `96`, all 593,208 cells, `[1.776e-10, 90.055] m`, `0` NaN, `0` Inf) is **present** in the raw `.dat` file (not yet included in `naca0012_pinn_dataset.csv`).
- Exact wall nodes (zones 12 & 13: 1,356 faces, exact surface normals computable directly from CAS face segments) and far-field boundary nodes (zone 14: 2,858 faces).
- All thermodynamic constants ($c_p$, $k_{\text{lam}}$, $R_{\text{eff}}$, Sutherland law, $\text{Pr}_t = 0.85$) and core SA constants ($c_{b1}, c_{b2}, c_{v1}, c_{w2}, c_{w3}, \kappa, \sigma_{\tilde{\nu}}$).

### 4.2 Gaps, Caveats & Honest Disclosures
1. **No exported $\nabla\mu_t$ or $\nabla\tilde{\nu}$ in DAT:** Frozen-closure Phase B requires both $\mu_t^*(x^*, y^*)$ and $\nabla^* \mu_t^*$ at independent collocation points. Options:
   - *(Recommended for Phase B)* Train a small **frozen auxiliary `mu_t` surrogate** (fitting $\log_{10}(\mu_t^*)$ on the **Train split only** — no test leakage!) so $\mu_t^*(x^*, y^*)$ is smooth and $C^\infty$-differentiable via autograd at any collocation point; validate its interpolation accuracy against the CFD values on Val/Test *before* freezing it inside the RANS PINN!
   - *(Alternative)* Evaluate cell-centered $\mu_t$ directly **only at CFD cell centroids** using precomputed FVM/LSQ gradients (fails independence on arbitrary collocation points).
2. **Spalart–Shur curvature correction (`curvature-correction? = #t`):** Fluent enables $f_{r1}$ on this case. Full exact matching in Phase C requires second-order velocity derivatives inside the SA production term (expensive and stiff). If Phase C omits $f_{r1}$ as an approximation, it must be explicitly labeled **standard SA (without curvature correction)** rather than exact Fluent 16.2 SA.
3. **SA wall stiffness (`d ~ 4 × 10⁻¹⁰ c`):** $\tilde{\nu}/d^2$ spans **>20 orders of magnitude** across the domain and becomes numerically stiff near the wall; direct autograd on `nu_tilde` without careful log/scaled parameterization and adaptive collocation easily diverges on CPU.
4. **Embedded Fluent residual caveat (from Stage 1):** The raw `.dat` snapshot has final embedded residual-to-scale ratios of `~0.246` (continuity) and `~0.070` (energy) (`autosave/run-number 24`). Consequently, even the *exact* CFD solution does not satisfy $\mathcal{R}_{\text{cont}} = 0$ identically; overly aggressive PDE loss weights could fight the supervised data rather than improve generalization unless balanced carefully.
5. **No turbulence kinetic energy $k$:** Standard 1-eq SA omits $-\frac{2}{3}\rho k \delta_{ij}$ from the momentum equations; this matches Fluent's SA implementation.
6. **Hardware constraint (CPU-only):** This machine has **4 CPU cores and no CUDA GPU (`PyTorch 2.10.0+cpu`)**. In Stage 2, a pure MSE 6×128 MLP took `~5.2 s/epoch` on 417k points. With second-order autograd for compressible RANS viscous + energy residuals, training must use **smart mini-batch collocation** (e.g., `2,048–4,096` collocation points per step with leading-edge & wall oversampling, rather than differentiating all 417k points simultaneously).
7. **Single-condition scope:** The dataset covers **one** flow condition ($M=0.3$, $\alpha=10^\circ$, $\text{Re}_c \approx 3.04 \times 10^6$). Neither Phase B nor Phase C can claim generalization to other Mach numbers or angles of attack.

### 4.3 Phase C Feasibility Verdict
- **Phase B (Data-assisted compressible RANS PINN with frozen validated $\mu_t^*$ surrogate + continuity, x-mom, y-mom, energy, ideal-gas EOS, wall & far-field BCs):** **FEASIBLE & RECOMMENDED FIRST.** Every required material constant and BC is verified from CAS/DAT.
- **Phase C (Coupled SA $\tilde{\nu}$ transport equation):** **TECHNICALLY FEASIBLE (data + wall distance + core constants exist in raw CAS/DAT),** *but* **NOT recommended as an unvalidated leap on CPU** due to (i) extreme stiffness near $d^* \approx 4 \times 10^{-10}$, (ii) `curvature-correction? = #t` requiring $DS_{ij}/Dt$ inside $G_\nu$, and (iii) CPU-only runtime. Recommended path: **Complete Phase B thoroughly first**, verify residual reduction and baseline vs PINN test accuracy on the exact same Stage 2 polar test split, and then evaluate a **Phase C pilot** (clearly documenting whether curvature correction $f_{r1}$ is included or omitted as a justified simplification).

---

## 5. Proposed Phase B Architecture, Collocation & Loss Design (For Approval)

### 5.1 Architecture
- **Shared coordinate transform (smooth, $C^\infty$, identical philosophy to Stage 2):**
  $$\tilde{x} = \operatorname{asinh}\!\left(\frac{x^* - 0.5}{0.25}\right), \quad \tilde{y} = \operatorname{asinh}\!\left(\frac{y^*}{0.25}\right) \longrightarrow \text{StandardScaler (fit on Train only)}$$
  *(All PDE derivatives computed w.r.t. raw $(x^*, y^*)$ via PyTorch autograd through the transform!)*
- **Network:** Fully connected MLP `2 → [128] × 6 → 5` (`Tanh` activation, Xavier-uniform init; matches Stage 2 capacity fairly for an apples-to-apples comparison, with smooth `softplus`/offset positivity on $\rho^*, p^*, T^*$).
- **Frozen closure surrogate (Train-split only):** Separate smooth MLP `2 → [64] × 4 → 1` (`Tanh`) trained strictly on the **48 Train blocks** to predict $\log_{10}(\mu_t^*)$, validated independently on Val & Test before freezing (`requires_grad=False` on weights, differentiable w.r.t. `(x*, y*)`!).
- **Data partition:** **EXACT same Stage 2 `6 × 12` polar block split** (`417,074` Train / `91,748` Val / `84,386` Test, seed `42`) so baseline vs PINN comparisons are 100% fair and leak-free.

### 5.2 Collocation & Oversampling Strategy (Independent of CFD Training Grid)
At each step, evaluate PDE residuals on **independent collocation points** $(x_c^*, y_c^*)$ sampled **outside the airfoil interior** (verified via exact signed point-in-polygon check against zones 12 & 13):
- `40%` **Leading-edge & near-wall band** ($r \in [0, 0.35]c$ around LE/airfoil surface — resolving the high-gradient suction peak and boundary layer where Stage 2 peaked in error!)
- `30%` **Near-field & wake band** ($x^* \in [-0.8, 3.0], y^* \in [-1.2, 1.2]$)
- `20%` **Mid-field** ($r \in [1.5, 15]c$)
- `10%` **Far-field** ($r \in [15, 140]c$)
*(Plus boundary points directly on CAS wall faces zones 12 & 13 with exact outward normals, and inflow faces of zone 14 where $\mathbf{u}_\infty \cdot \mathbf{n} < 0$!)*

### 5.3 Normalized Total Loss Function
$$
\mathcal{L}_{\text{total}} =
w_{\text{data}}\,\mathcal{L}_{\text{data}}
+ w_{\text{eos}}\,\mathcal{L}_{\text{eos}}
+ w_{\text{pde}}\left(
\mathcal{L}_{\text{cont}} + \mathcal{L}_{x\text{-mom}} + \mathcal{L}_{y\text{-mom}} + \mathcal{L}_{\text{energy}}
\right)
+ w_{\text{wall}}\,\mathcal{L}_{\text{wall}}
+ w_{\text{ff}}\,\mathcal{L}_{\text{ff}}
$$
where:
- $\mathcal{L}_{\text{data}}$: MSE on standardized $(\rho^*, u^*, v^*, p^*, T^*)$ over Train mini-batches (weighted equally across fields so `v*` and `Cp` are not drowned out).
- $\mathcal{L}_{\text{eos}}$: $\operatorname{mean}\!\left(\left[\frac{p^* - (R_{\text{eff}} T_{\text{ref}}/U_{\text{ref}}^2)\,\rho^* T^*}{p_\infty^*}\right]^2\right)$ (normalized to $O(1)$).
- $\mathcal{L}_{\text{cont}}, \mathcal{L}_{x\text{-mom}}, \mathcal{L}_{y\text{-mom}}$: Mean squared residuals in dimensionless flux-divergence form (already $O(1)$ normalized).
- $\mathcal{L}_{\text{energy}}$: Mean squared $\mathcal{R}_{\text{energy}} / (c_p T_{\text{ref}} / U_{\text{ref}}^2)$ (scaled by `~27.85` so convective enthalpy flux matches momentum $O(1)$ magnitude!).
- $\mathcal{L}_{\text{wall}}$: $\operatorname{mean}(u^{*2} + v^{*2}) + \lambda_T\,\operatorname{mean}((\nabla^* T^* \cdot \mathbf{n})^2)$ on exact wall faces (zones 12 & 13 — directly targeting the Stage 2 no-slip wall smoothing failure!).
- $\mathcal{L}_{\text{ff}}$: MSE against $(\rho^*=1, u^*=\cos 10^\circ, v^*=\sin 10^\circ, p^*=p_\infty^*, T^*=1)$ on **inflow** far-field faces only.
- **Weighting & stabilization:** Two-stage curriculum + adaptive weighting (or GradNorm-lite / EMA inverse-magnitude scaling capped within `[1e-4, 1.0]`):
  1. **Warm-up (data + EOS + BCs only):** stabilizes smooth field before activating 2nd-order viscous/energy derivatives (avoids exploding gradients near `d* → 0`).
  2. **RANS-informed stage:** activates `L_cont`, `L_x-mom`, `L_y-mom`, `L_energy` with conservative initial `w_pde` (e.g., `1e-2` to `5e-2`, tuned in a short pilot run first), logging **every individual loss term** at every epoch!

### 5.4 Planned Evaluation & Deliverables (Phase E)
- Exact same Stage 2 held-out spatial Test set (`n = 84,386`) and Validation set (`n = 91,748`).
- Convert predicted `p_star` back to `Cp = 2 (p_star - p_inf_star)` for exact apples-to-apples comparison against Stage 2 (`u_star`, `v_star`, `Cp`: MAE, RMSE, Rel L2, R²), plus report `rho_star`, `p_star`, `T_star` metrics separately!
- Independent collocation-point evaluation of PDE residual maps (`|R_cont|`, `|R_xmom|`, `|R_ymom|`, `|R_energy|`).
- All required figures (`CFD vs PINN pressure`, `velocity contours`, `spatial error maps`, `physics residual maps`, `individual loss curves`, `baseline vs PINN comparison`) and reports (`pinn_training_report.md`, `baseline_vs_pinn_comparison.md`).
