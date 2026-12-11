# AeroTwin — Verification Task 6: Dataset Normalization and Non-Dimensionalization Audit

**Project Root:** `INFOTECH`  
**Audit Date:** December 10, 2026  
**Audit Scope:** Read-only mathematical, dimensional, and statistical audit of the baseline NACA 0012 dataset (`Mach = 0.3`, `AoA = 10°`, `c = 0.435 m`) and proposed PINN non-dimensionalization / scaling design.

---

## 1. Source Files Audited (Unmodified)

| Artifact | Path | Role |
|---|---|---|
| Fluent Case File | [`NACA_0012_M03_AoA10_static_C0435.cas`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas) | Source of Fluent `16.2.0` reference values & fluid properties |
| Fluent Data File | [`NACA_0012_M03_AoA10_static_C0435.dat`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat) | Source of `SV_WALL_DIST` and reference thermodynamic checks |
| Processed Cell Dataset | [`naca0012_cell_data.csv`](../datasets/processed/naca0012_cell_data.csv) | `593,208` rows × `10` columns audited read-only |
| Governing Formulation | [`pinn_mathematical_formulation.md`](pinn_mathematical_formulation.md) | Baseline PINN non-dimensionalization & loss design reviewed |
| Physics Checklist | [`physics_loss_design.md`](physics_loss_design.md) | Pre-training verification checklist reviewed |
| Generalization Plan | [`generalization_strategy.md`](../research/generalization_strategy.md) | Tier 1–4 anti-leakage rules reviewed |

---

## 2. Verified Baseline Reference Quantities (Fluent `.cas` & `.dat`)

Extracting section `37` reference parameters and `materials -> air` blocks directly from `.cas` and verifying ideal-gas behavior across all `593,208` cells in `naca0012_cell_data.csv` yields:

| Quantity | Symbol | Verified Value | Units | Exact Source & Verification Note |
|---|---|---|---|---|
| Chord Length | $c$ ($L_{\text{ref}}$) | `0.4350000023841858` | $\text{m}$ | `.cas` `(reference-length 0.4350000023841858)` & `reference-area` |
| Freestream Speed | $U_\infty$ ($V_{\text{ref}}$) | `102.0225276220302` | $\text{m/s}$ | `.cas` `(reference-velocity 102.0225276220302)` |
| Freestream Density | $\rho_\infty$ | `1.225701948054398` | $\text{kg/m}^3$ | `.cas` `(reference-density 1.225701948054398)` |
| Freestream Static Pressure | $p_\infty$ | `101,325.0000000004` | $\text{Pa}$ | `.cas` `(reference-pressure 101325.0000000004)`, `operating-pressure = 0.` |
| Freestream Temperature | $T_\infty$ | `288.0000000000019` | $\text{K}$ | `.cas` `(reference-temperature 288.0000000000019)` in section `37` *(note: `operating-temperature = 288.16 K` and standard formation `298.15 K` inside `air` are separate metadata)* |
| Reference Dynamic Viscosity | $\mu_{\text{ref}}$ | `1.7894e-05` | $\text{Pa}\cdot\text{s}$ | `.cas` `(reference-viscosity 1.7894e-05)` |
| Reference Kinematic Viscosity | $\nu_{\text{ref}} = \mu_{\text{ref}}/\rho_\infty$ | `1.459898144765439e-05` | $\text{m}^2/\text{s}$ | Derived from verified $\mu_{\text{ref}}$ and $\rho_\infty$ |
| Specific Heat ($p$-const) | $c_p$ | `1006.429992675781` | $\text{J/(kg}\cdot\text{K)}$ | `.cas` `air -> (specific-heat (constant . 1006.429992675781))` |
| Specific Gas Constant | $R$ | `287.03790283203125` | $\text{J/(kg}\cdot\text{K)}$ | Verified via $p / (\rho T)$ across all `593,208` cells (max dev `2.27e-13`; `molecular-weight = 28.966`) |
| Specific Heat Ratio | $\gamma$ | `1.399000638016989` (`thermo`) vs `1.4` (`ref`) | — | `.cas` lists `(reference-gamma 1.4)`, while ideal-gas $c_p/(c_p - R) = 1.399000638$ reproduces $0.3\sqrt{\gamma_{\text{thermo}} R T_\infty} = 102.022527622031\ \text{m/s}$ to `14` digits (`1.4` gives `102.0590 m/s`) |
| Freestream Speed of Sound | $a_\infty = \sqrt{\gamma_{\text{thermo}} R T_\infty}$ | `340.0750920734375` | $\text{m/s}$ | Derived (`(far-field-sound-speed 340.)` is a separate coarse value) |
| Freestream Mach Number | $M_\infty = U_\infty / a_\infty$ | `0.300000000000` | — | Exact match to zone `14` `(m (constant . 0.3))` |
| Angle of Attack | $\alpha$ | `10.0` | $\text{deg}$ | Zone `14` cosines `(0.984807753, 0.173648178, 0)` |
| Chord Reynolds Number | $\text{Re}_c = \frac{\rho_\infty U_\infty c}{\mu_{\text{ref}}}$ | `3,039,924.39` (`3.04e6`) | — | Derived strictly from verified `.cas` reference quantities |
| Laminar Conductivity | $k_{\text{lam}}$ | `0.02419999986886978` | $\text{W/(m}\cdot\text{K)}$ | `.cas` `air -> thermal-conductivity` (constant) |
| Laminar & Turbulent Prandtl | $\text{Pr}_{\text{ref}}, \text{Pr}_t$ | `0.744176`, `0.85` | — | $\text{Pr}_{\text{ref}} = c_p \mu_{\text{ref}} / k_{\text{lam}}$; `.cas` `keprt = wallprt = 0.85` |
| Reference Total Enthalpy | $H_\infty$ | `295,056.1359618185` | $\text{J/kg}$ | `.cas` `(reference-enthalpy ...)` $= c_p T_\infty + \frac{1}{2}U_\infty^2$ |
| Dynamic Pressure Scale | $\rho_\infty U_\infty^2$, $q_\infty$ | `12,757.8366`, `6,378.9183` | $\text{Pa}$ | Notice $p_\infty / (\rho_\infty U_\infty^2) = 1 / (\gamma_{\text{thermo}} M_\infty^2) = 7.9421773008$ |
| Far-Field Inflow SA Variable | $\tilde{\nu}_\infty$ | `4.79070462877e-04` | $\text{m}^2/\text{s}$ | Verified from zone `14` inflow `SV_NUT` (`32.815 * nu_ref`) |

---

## 3. Proposed Non-Dimensional Variables & Dimensional Verification

Using base reference dimensions $[L] = c$, $[V] = U_\infty$, $[M/L^3] = \rho_\infty$, $[\Theta] = T_\infty$, and $[M/(LT)] = \mu_{\text{ref}}$, every dimensionless variable carries unit dimension `[1]`:

| Physical Variable | Dimensions | Proposed Dimensionless Form | Alternate / Shifted Form & Recommendation |
|---|---|---|---|
| Coordinates $(x, y)$ | $\text{m}$ | $x^* = \frac{x}{c},\quad y^* = \frac{y}{c}$ | Verified: `[1]`. Range `[-142.8, +149.8]`. Retain linear scaling so $\nabla = \frac{1}{c}\nabla^*$ remains exact. |
| Velocities $(u, v)$ | $\text{m/s}$ | $u^* = \frac{u}{U_\infty},\quad v^* = \frac{v}{U_\infty}$ | Verified: `[1]`. Range `[-0.672, +2.607]`. Well centered around `O(1)`. |
| Pressure $p$ | $\frac{\text{kg}}{\text{m}\cdot\text{s}^2}$ | $p'^* = \frac{p - p_\infty}{\rho_\infty U_\infty^2}$ | **Preferred NN target** (`[-3.560, +0.512]`). Reconstruct absolute dimensionless pressure for EOS as $p_{\text{abs}}^* = p_\infty^* + p'^* = \frac{1}{\gamma M_\infty^2} + p'^*$. Reduces `float32` roundtrip error `4×` vs raw $p/(\rho_\infty U_\infty^2) \in [4.38, 8.45]$. |
| Temperature $T$ | $\text{K}$ | $T^* = \frac{T}{T_\infty}$ | In `[0.858, 1.019]` (`std = 0.0109`). For $\mathcal{L}_{\text{data}}$ / NN output head, predict perturbation $T'^* = \frac{T - T_\infty}{T_\infty M_\infty^2} \in [-1.583, +0.207]$ and recover $T^* = 1 + M_\infty^2 T'^*$ (cuts `float32` roundtrip error `11×`). |
| Density $\rho$ | $\text{kg/m}^3$ | $\rho^* = \frac{\rho}{\rho_\infty}$ | In `[0.555, 1.046]`. **Eliminate as independent NN output** by enforcing Ideal Gas EOS analytically: $\rho^* = \frac{1 + \gamma M_\infty^2 p'^*}{T^*}$. |
| Laminar Viscosity $\mu_{\text{lam}}$ | $\text{Pa}\cdot\text{s}$ | $\mu_{\text{lam}}^* = \frac{\mu_{\text{lam}}}{\mu_{\text{ref}}}$ | In `[0.885, 1.014]`. Computed inside autograd via Sutherland's law $\mu_{\text{lam}}^*(T^*)$. |
| Turbulent Viscosity $\mu_t$ | $\text{Pa}\cdot\text{s}$ | $\mu_t^* = \frac{\mu_t}{\mu_{\text{ref}}}$ | Derived via SA closure $\mu_t^* = \rho^* \tilde{\nu}^* f_{v1}(\chi)$ (`[9.7e-23, 1035.4]`). Note $\frac{\mu_t^*}{\text{Re}_c} \le 3.4 \times 10^{-4}$. |
| SA Working Variable $\tilde{\nu}$ | $\text{m}^2/\text{s}$ | $\tilde{\nu}^* = \frac{\tilde{\nu}}{\nu_{\text{ref}}}$ *(PDE basis)* or $\tilde{\nu}_{\text{ff}}^* = \frac{\tilde{\nu}}{\tilde{\nu}_\infty}$ *(NN head)* | $\tilde{\nu}/\nu_{\text{ref}} \in [1.32\times 10^{-5}, 1037.2]$, whereas $\tilde{\nu}/\tilde{\nu}_\infty \in [4.02\times 10^{-7}, 31.61]$ is much closer to `O(1)` in wake/far field. Link via fixed ratio $r_\nu = \tilde{\nu}_\infty / \nu_{\text{ref}} = 32.8153$. |
| Energy / Total Enthalpy $H$ | $\text{J/kg} = \frac{\text{m}^2}{\text{s}^2}$ | $H^* = \frac{H}{c_p T_\infty} = T^* + \frac{\text{Ec}}{2}(u^{*2} + v^{*2})$ | Notice Eckert number $\text{Ec} = \frac{U_\infty^2}{c_p T_\infty} = (\gamma - 1)M_\infty^2 = 0.03591$. Alternatively enthalpy deviation $H'^* = \frac{H - H_\infty}{U_\infty^2} \in [-0.682, +0.082]$ (`std = 0.0507`). |
| Wall Distance $d$ | $\text{m}$ | $d^* = \frac{d}{c}$ | Verified: `[1]`. Spans `4.08e-10` to `207.02`. Geometric auxiliary input (not a PDE residual target). |
| Time $t$ *(future unsteady only)* | $\text{s}$ | $t^* = \frac{t\,U_\infty}{c}$ | Convective chord time $t_{\text{ref}} = c/U_\infty = 4.2638 \times 10^{-3}\ \text{s}$ ($\text{St} = 1$). Not used in steady baseline. |

---

## 4. Non-Dimensional Governing Equations

Using $\nabla^* = c\nabla$, $\text{Re}_c = \frac{\rho_\infty U_\infty c}{\mu_{\text{ref}}} = 3.040 \times 10^6$, $\gamma = \gamma_{\text{thermo}} = 1.39900$, $\text{Ec} = \frac{U_\infty^2}{c_p T_\infty} = 0.03591$, $\text{Pr}_{\text{ref}} = \frac{c_p \mu_{\text{ref}}}{k_{\text{lam}}} = 0.74418$, and $\text{Pr}_t = 0.85$:

### 4.1 Continuity Equation
$$\frac{\partial (\rho^* u^*)}{\partial x^*} + \frac{\partial (\rho^* v^*)}{\partial y^*} = 0$$
- **Compressibility role:** $\rho^* = \frac{1 + \gamma M_\infty^2 p'^*}{T^*}$ couples $(p'^*, T^*)$ directly into continuity via $M_\infty$. As $M_\infty \to 0$, $\rho^* \to 1 / T^*$.

### 4.2 X- and Y-Momentum Equations
$$\frac{\partial (\rho^* u^{*2} + p'^*)}{\partial x^*} + \frac{\partial (\rho^* u^* v^*)}{\partial y^*} = \frac{1}{\text{Re}_c} \left( \frac{\partial \tau_{xx}^{\text{eff}*}}{\partial x^*} + \frac{\partial \tau_{xy}^{\text{eff}*}}{\partial y^*} \right)$$
$$\frac{\partial (\rho^* u^* v^*)}{\partial x^*} + \frac{\partial (\rho^* v^{*2} + p'^*)}{\partial y^*} = \frac{1}{\text{Re}_c} \left( \frac{\partial \tau_{xy}^{\text{eff}*}}{\partial x^*} + \frac{\partial \tau_{yy}^{\text{eff}*}}{\partial y^*} \right)$$
with dimensionless effective stress tensor ($\mu_{\text{eff}}^* = \mu_{\text{lam}}^* + \mu_t^*$):
$$\tau_{ij}^{\text{eff}*} = (\mu_{\text{lam}}^* + \mu_t^*) \left( \frac{\partial u_i^*}{\partial x_j^*} + \frac{\partial u_j^*}{\partial x_i^*} - \frac{2}{3}(\nabla^* \cdot \mathbf{u}^*)\delta_{ij} \right)$$
- Note $\frac{\partial p_{\text{abs}}^*}{\partial x_i^*} \equiv \frac{\partial p'^*}{\partial x_i^*}$, removing the `7.942` background mean from gradient computation.

### 4.3 Total Energy Equation
Dividing $\nabla \cdot (\rho \mathbf{u} H) = \nabla \cdot (k_{\text{eff}} \nabla T + \boldsymbol{\tau}_{\text{eff}} \cdot \mathbf{u})$ by $\frac{\rho_\infty U_\infty c_p T_\infty}{c}$:
$$\nabla^* \cdot \left( \rho^* \mathbf{u}^* \left[ T^* + \frac{\text{Ec}}{2}(u^{*2} + v^{*2}) \right] \right) = \frac{1}{\text{Re}_c} \nabla^* \cdot \left[ \left( \frac{1}{\text{Pr}_{\text{ref}}} + \frac{\mu_t^*}{\text{Pr}_t} \right) \nabla^* T^* + \text{Ec} \left( \boldsymbol{\tau}^{\text{eff}*} \cdot \mathbf{u}^* \right) \right]$$
- **Important `.cas` property nuance:** Fluent's air material sets **constant** $k_{\text{lam}} = 0.0242\ \text{W/(m}\cdot\text{K)}$ (`(thermal-conductivity (constant . 0.0242))`), whereas $\mu_{\text{lam}}(T)$ follows Sutherland's law; hence the laminar conduction coefficient in brackets is fixed $\frac{1}{\text{Pr}_{\text{ref}}}$ rather than $\frac{\mu_{\text{lam}}^*}{\text{Pr}_{\text{ref}}}$.
- **Mach/Eckert coupling:** $\text{Ec} = (\gamma - 1)M_\infty^2 \approx 0.0359$ governs kinetic-energy and viscous-dissipation scaling relative to thermal transport.
- **Unresolved Fluent toggles:** `.cas` sets `(energy/conservative-form? #t)` and `(viscous-energy-dissipation? #t)` alongside `(energy/kinetic? #f)` and `(energy/pressure-work? #f)` (Tasks 2 & 5 confirmed smooth-interior total energy balance holds closely at `1.36e-7` median, though exact discrete Fluent operator flags remain documented as an assumption).

### 4.4 Spalart–Allmaras Transport Equation
Using $\tilde{\nu}^* = \tilde{\nu} / \nu_{\text{ref}}$ and dividing the density-weighted SA equation by $\frac{\rho_\infty U_\infty \nu_{\text{ref}}}{c}$:
$$\nabla^* \cdot (\rho^* \mathbf{u}^* \tilde{\nu}^*) = C_{b1}\rho^* \tilde{S}^* \tilde{\nu}^* \left[f_{r1}^{\text{?}}\right] + \frac{1}{\sigma_{\tilde{\nu}}\text{Re}_c} \left[ \nabla^* \cdot \left( (\mu_{\text{lam}}^* + \rho^* \tilde{\nu}^*) \nabla^* \tilde{\nu}^* \right) + C_{b2}\rho^* |\nabla^* \tilde{\nu}^*|^2 \right] - \frac{C_{w1}}{\text{Re}_c} \rho^* f_w \left(\frac{\tilde{\nu}^*}{d^*}\right)^2$$
where:
- $\Omega^* = |\partial_{x^*} v^* - \partial_{y^*} u^*|$, $\chi = \frac{\rho^* \tilde{\nu}^*}{\mu_{\text{lam}}^*}$, $f_{v1} = \frac{\chi^3}{\chi^3 + C_{v1}^3}$, $f_{v2} = 1 - \frac{\chi}{1 + \chi f_{v1}}$
- $\tilde{S}^* = \Omega^* + \frac{f_{v2}}{\text{Re}_c (\kappa d^*)^2}\tilde{\nu}^*$, $r = \min\!\left(\frac{\tilde{\nu}^*}{\text{Re}_c\,\tilde{S}^*(\kappa d^*)^2}, 10\right)$, $g = r + C_{w2}(r^6 - r)$, $f_w = g\left(\frac{1 + C_{w3}^6}{g^6 + C_{w3}^6}\right)^{1/6}$
- Verified `.cas` constants: $C_{b1} = 0.1355$, $C_{b2} = 0.622$, $\sigma_{\tilde{\nu}} = 0.667$, $\kappa = 0.41$, $C_{v1} = 7.1$, $C_{w2} = 0.3$, $C_{w3} = 2.0$, $C_{w1} = \frac{C_{b1}}{\kappa^2} + \frac{1+C_{b2}}{\sigma_{\tilde{\nu}}} = 3.237852$.
- **Unresolved terms clearly marked (from Tasks 3 & 5):** Exact Fluent implementation of rotation/curvature correction $f_{r1}^{\text{?}}$ (`(curvature-correction? #t)`, coefficient `1.0`) and exact internal positivity limiter on $\tilde{S}^*$ (`2,348` baseline cells had raw $\tilde{S} \le 0$) remain unverified against Fluent's internal source code.

---

## 5. Dataset Distribution Audit (`naca0012_cell_data.csv` & `SV_WALL_DIST`)

All `593,208` cell records were verified read-only (`0` `NaN`, `0` `Inf` values in every field):

### 5.1 Original SI Distributions & Skewness

| Field | Units | Min | P01 | Median | Mean | Std | P99 | Max | Skewness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `x` | $\text{m}$ | `-62.072` | `-23.670` | `0.4135` | `3.1368` | `11.437` | `54.778` | `65.170` | `+2.187` |
| `y` | $\text{m}$ | `-62.110` | `-23.928` | `0.0114` | `0.5957` | `6.926` | `26.445` | `62.605` | `+0.184` |
| `p` | $\text{Pa}$ | `55,902.2` | `74,267.4` | `101,364.4` | `100,351.0` | `5,044.4` | `106,566.8` | `107,853.9` | `-4.196` |
| `u` | $\text{m/s}$ | `-68.517` | `-1.654` | `95.749` | `81.099` | `34.212` | `157.705` | `211.710` | `-0.829` |
| `v` | $\text{m/s}$ | `-11.858` | `-7.588` | `11.312` | `13.863` | `23.942` | `145.819` | `265.961` | `+5.585` |
| `T` | $\text{K}$ | `246.979` | `275.443` | `288.435` | `288.782` | `3.138` | `292.890` | `293.354` | `-3.832` |
| `rho` | $\text{kg/m}^3$ | `0.6801` | `0.9242` | `1.2252` | `1.2104` | `0.0555` | `1.2695` | `1.2816` | `-4.525` |
| `mu_lam` | $\text{Pa}\cdot\text{s}$ | `1.584e-5` | `1.728e-5` | `1.791e-5` | `1.793e-5` | `1.529e-7` | `1.812e-5` | `1.815e-5` | `-3.953` |
| `nut` | $\text{m}^2/\text{s}$ | `1.926e-10` | `9.467e-7` | `4.791e-4` | `2.240e-3` | `3.890e-3` | `1.486e-2` | `1.514e-2` | `+2.119` |
| `mu_t` | $\text{Pa}\cdot\text{s}$ | `1.730e-27` | `4.813e-13` | `5.813e-4` | `2.727e-3` | `4.762e-3` | `1.819e-2` | `1.853e-2` | `+2.120` |
| `V_mag` *(derived)* | $\text{m/s}$ | `5.013e-4` | `0.6352` | `97.303` | `85.097` | `35.656` | `188.706` | `305.466` | — |
| `d_wall` (`.dat`) | $\text{m}$ | `1.776e-10` | `3.640e-7` | `6.874e-2` | `5.191` | `12.602` | `61.161` | `90.055` | — |

### 5.2 Dimensionless Ranges & Inverse-SI Precision Verification
Checking exact algebraic recoverability ($\phi = \phi^* \cdot \text{scale} + \text{shift}$) across all `593,208` cells confirms zero loss in `float64` and `~10⁻⁸` relative error in `float32`:

| Scaled Variable | Min | P01 | Median | Mean | Std | P99 | Max | `float64` Max Abs Err | `float32` Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `x*` (`x / c`) | `-142.69` | `-54.41` | `0.951` | `7.211` | `26.29` | `125.93` | `149.82` | `7.11e-15 m` | `3.32e-06 m` |
| `y*` (`y / c`) | `-142.78` | `-55.01` | `0.026` | `1.369` | `15.92` | `60.79` | `143.92` | `7.11e-15 m` | `3.32e-06 m` |
| `u*` (`u / U_inf`) | `-0.672` | `-0.016` | `0.939` | `0.795` | `0.335` | `1.546` | `2.075` | `2.84e-14 m/s` | `1.21e-05 m/s` |
| `v*` (`v / U_inf`) | `-0.116` | `-0.074` | `0.111` | `0.136` | `0.235` | `1.429` | `2.607` | `2.84e-14 m/s` | `1.22e-05 m/s` |
| `p'*` (`(p-p_inf)/(rho U^2)`) | `-3.560` | `-2.121` | `0.003` | `-0.076` | `0.395` | `0.411` | `0.512` | `0.00e+00 Pa` | `1.52e-03 Pa` |
| `p_abs*` (`p/(rho U^2)`) | `4.382` | `5.821` | `7.945` | `7.866` | `0.395` | `8.353` | `8.454` | `1.46e-11 Pa` | `6.08e-03 Pa` |
| `T*` (`T / T_inf`) | `0.858` | `0.956` | `1.002` | `1.003` | `0.011` | `1.017` | `1.019` | `5.68e-14 K` | `1.72e-05 K` |
| `T'*` (`(T-T_inf)/(T_inf M^2)`) | `-1.583` | `-0.484` | `0.017` | `0.030` | `0.121` | `0.189` | `0.207` | `0.00e+00 K` | `1.54e-06 K` |
| `rho*` (`rho / rho_inf`) | `0.555` | `0.754` | `1.000` | `0.988` | `0.045` | `1.036` | `1.046` | `2.22e-16 kg/m³` | `7.31e-08 kg/m³` |
| `mu_lam*` (`mu_lam / mu_ref`) | `0.885` | `0.965` | `1.001` | `1.002` | `0.009` | `1.013` | `1.014` | `3.39e-21 Pa·s` | `1.07e-12 Pa·s` |
| `mu_t*` (`mu_t / mu_ref`) | `9.67e-23` | `2.69e-08` | `32.49` | `152.38` | `266.1` | `1016.4` | `1035.4` | `3.47e-18 Pa·s` | `1.09e-09 Pa·s` |
| `nut*` (`nut / nu_ref`) | `1.32e-05` | `0.065` | `32.82` | `153.45` | `266.5` | `1017.6` | `1037.2` | `1.73e-18 m²/s` | `8.91e-10 m²/s` |
| `nut_ff*` (`nut / nut_inf`) | `4.02e-07` | `0.002` | `1.000` | `4.676` | `8.120` | `31.01` | `31.61` | `8.67e-19 m²/s` | `4.57e-10 m²/s` |
| `d_wall*` (`d / c`) | `4.08e-10` | `8.37e-07` | `0.158` | `11.93` | `28.97` | `140.60` | `207.02` | `7.11e-15 m` | `3.32e-06 m` |

### 5.3 Assessment of Skewness, Physical Outliers & Scaling Choice
1. **Why physical scaling outperforms statistical standardization:** Sample means and standard deviations (`mean(x)=3.14 m`, `mean(d)=5.19 m`, `skew(v)=+5.59`) reflect C-grid mesh clustering around the airfoil rather than intrinsic flow scales, and z-score shifts alter $\rho, T$ signs and break conservation equations. Deterministic physical reference scaling keeps PDE coefficients exact and `p'*, T'*, u*, v*` all centered near `[-3.6, +2.6]`.
2. **Extreme values are physically real:** Minimum pressure/temperature/density (`55.9 kPa`, `247.0 K`, `0.680 kg/m³`) and maximum `v` (`266.0 m/s`) occur in the leading-edge near-sonic suction peak (`Ma = 0.9696`); near-wall `nut` (`1.93e-10 m²/s`) and `mu_t` (`1.73e-27 Pa·s`, `25` orders of magnitude range due to $\chi^3$ damping) reflect physical viscous-sublayer damping. **No cells may be clipped or trimmed** as outliers.
3. **Near-field coordinate dynamic range note:** Because $(x^*, y^*) \in [-142.8, +149.8]$ while the boundary layer sits within `1e-6 <= d* <= 0.1`, neural networks can use an internal differentiable multi-scale / Fourier / log-radius input encoding inside the first layer, **provided** raw $(x^*, y^*)$ remain the differentiation inputs to `torch.autograd.grad` so spatial PDE chain rules stay exact.

---

## 6. Data-Leakage Prevention Strategy

To enforce the strict protocol in [`generalization_strategy.md`](../research/generalization_strategy.md), two types of scaling parameters must remain strictly separated:

| Parameter Type | Examples | Source | Can Use Across Train/Val/Test? |
|---|---|---|---|
| **Fixed Physical Reference Constants** | $c$, $M_\infty$, $\alpha$, $p_\infty$, $T_\infty$, $\rho_\infty$, $U_\infty$, $\mu_{\text{ref}}$, $c_p$, $R$, $k_{\text{lam}}$, $\text{Pr}_t$, $\tilde{\nu}_\infty$ | Known geometry & boundary-condition specification | **Yes** — predefined problem parameters independent of any CFD interior solution fields |
| **Data-Dependent / Empirical Scalers** | Split-wise `mean/std` of `u,v,p,T,nut`, residual loss balancing stats, adaptive RAR quantile thresholds | Computed from interior CFD cell arrays | **Training split ONLY** — **NEVER** computed from validation, test, or held-out operating conditions |

### Mandatory Anti-Leakage Rules
1. Fit any optional empirical data scaler, residual weight initializer, or sampling quantile **exclusively on the training split** (`Train`), never on `Val` or `Test`.
2. Apply identical frozen training scaling parameters to `Val` and `Test` (and serialize exact constants + split manifest hashes alongside model metadata).
3. In future **Tiers 2–4** (unseen $\alpha$, unseen $M_\infty$, or joint holdouts), `0%` of interior/boundary cells from any held-out operating condition may be inspected when choosing normalization ranges or adaptive weights.

---

## 7. Positivity & Numerical Stability Recommendations

| Field | Mathematical Safeguard (`C^\infty` Smooth) | Avoids Arbitrary Clipping? | Rationale |
|---|---|---|---|
| **Temperature $T$** | Predict perturbation $\eta_T$, output $\hat{T}^* = T_{\min}^* + \text{softplus}(\Delta T_{\text{init}}^* + M_\infty^2 \eta_T)$ with $T_{\min}^* = 0.1$ (minimum in CFD is `0.858`) | **Yes** (smooth analytical floor far outside valid regime) | Guarantees $\hat{T} > 0$ so Sutherland's $(\hat{T}/T_0)^{3/2}$ and $a = \sqrt{\gamma R \hat{T}}$ never produce `NaN`. |
| **Pressure $p$** | Predict $\hat{p}'^*$, construct $\hat{p}_{\text{abs}}^* = p_{\min}^* + \text{softplus}(p_\infty^* - p_{\min}^* + \hat{p}'^*)$ with $p_{\min}^* = 0.1$ (minimum CFD $p_{\text{abs}}^*$ is `4.382`) | **Yes** | Ensures $\hat{p}_{\text{abs}}^* > 0$ cleanly while linearizing identically in the physical pressure range `[4.38, 8.45]`. |
| **Density $\rho$** | Derived analytically via $\hat{\rho}^* = \frac{\gamma M_\infty^2 \hat{p}_{\text{abs}}^*}{\hat{T}^*}$ | **Yes** (exact EOS identity) | Guarantees $\hat{\rho} > 0$ and zero EOS residual error by construction. |
| **Laminar Viscosity $\mu_{\text{lam}}$** | Derived via Sutherland's law using guarded $\hat{T}$ | **Yes** | Strictly positive and $C^\infty$ whenever $\hat{T} > 0$. |
| **SA Variable $\tilde{\nu}$ & $\mu_t$** | Wall-distance ansatz $\hat{\tilde{\nu}}_{\text{ff}}^* = \frac{d^*}{d^* + d_0^*} \cdot \text{softplus}(\eta_\nu)$ (or smooth non-negative `softplus` + wall BC), $\hat{\mu}_t^* = \hat{\rho}^*\hat{\tilde{\nu}}^* f_{v1}(\hat{\chi})$ | **Yes** (`ReLU` / `clamp` avoided because zeroed derivatives break 2nd-order AD) | Guarantees $\tilde{\nu} \ge 0$, $\chi \ge 0$, $f_{v1} \in [0, 1)$, and $\mu_t \ge 0$, while enforcing $\tilde{\nu} \to 0$ linearly at walls to prevent $(\tilde{\nu}/d)^2$ blowup at $d^* \sim 10^{-10}$. |

- **Floating-point precision safeguard:** `float32` roundtrip checks show `~1e-5` relative precision, sufficient for data losses, whereas second-order AD (`autograd.grad`) near sub-millimeter wall cells ($d^* \in [4\times 10^{-10}, 10^{-3}]$) should be explicitly tested in `float32` vs `float64` during Task 10 (GPU environment verification).

---

## 8. Multi-Condition Scaling Strategy *(Future Work — Untested on Current Baseline)*

> **Important Scope Notice:** Because only the single baseline CFD dataset (`M = 0.3, AoA = 10°`) exists today, **no multi-condition scaling claims have been experimentally tested**.

When future CFD cases (proposed Cases `2–6` spanning $M_\infty \in [0.2, 0.4]$ and $\alpha \in [0^\circ, 15^\circ]$, plus potential $\text{Re}_c$ variations) become available:

1. **Include Operating Parameters as Explicit Network Inputs:**
   - Pass $(x^*, y^*, M_\infty, \alpha)$ — or normalized $(\tilde{M}_\infty, \cos\alpha, \sin\alpha, \log_{10}\text{Re}_c)$ scaled via fixed nominal bounds to `[-1, 1]` — so the surrogate represents a conditioned family of solutions.
2. **Condition-Specific vs. Global-Fixed Reference Scaling:**
   - **Recommended: Condition-Specific Physical Scaling** using each case's own freestream $(U_\infty(i), \rho_\infty(i), p_\infty(i), T_\infty(i), \mu_{\text{ref}}(i))$ to form $(u^*, v^*, p'^*, T'*, \rho^*)$, while injecting each condition's exact $(M_\infty(i), \text{Re}_c(i), \text{Ec}(i))$ directly into the dimensionless PDE residuals and EOS $\rho^* = \frac{1 + \gamma M_\infty^2 p'^*}{T^*}$.
   - **Why:** Condition-specific normalization maps inflow velocity to $(\cos\alpha, \sin\alpha)$ and $p'^*$ to `[-O(1), +O(1)]` regardless of whether $M_\infty = 0.2$ or $0.4$ (avoiding the `4×` shift in dynamic pressure `q ~ M^2`), keeping target scales balanced across Mach and Reynolds regimes.
   - **Trade-off:** Condition-specific scaling assumes the physical reference conditions of every queried $(M_\infty, \alpha, \text{Re}_c)$ are known at inference time (which is always true for an aerodynamic digital twin queried at specified flight conditions). Shared fixed-baseline scaling (`M=0.3` constants) remains an optional baseline comparator once multi-case datasets exist.

---

## 9. Unresolved Mathematical Assumptions

1. **SA Curvature Correction & Limiter Scaling:** While `(curvature-correction? #t)` multiplies production in Fluent, exact algebraic normalization of its Lagrangian acceleration term in AD remains unverified until Task 7 unit tests.
2. **Fluent Thermodynamic $\gamma$ vs Reference $\gamma$:** PINN code must consistently choose $\gamma_{\text{thermo}} = c_p / (c_p - R) = 1.399000638$ (matching Fluent's actual cell EOS and speed of sound to `14` digits) rather than the nominal `1.4` reference metadata string, or explicitly align $c_p, R, \gamma$ when initializing future CFD cases.
3. **Energy Solver Flags:** Conservative Total Energy vs internal `energy/kinetic? #f`, `energy/pressure-work? #f` toggles (documented in Tasks 2 & 5).
4. **Future Operating Condition Ranges:** Multi-condition scaling across variable $M_\infty, \alpha, \text{Re}_c$ and far-field $\tilde{\nu}_\infty$ specification rules (`turb-viscosity-ratio = 10` vs `nut/default`) cannot be validated empirically until Cases 2–6 exist.

---

## 10. Category-by-Category Verification Verdicts

| Subtask | Verdict | Summary Evidence |
|---|---|---|
| 1. Baseline Reference Quantities | **PASS** | All `.cas` constants (`c`, $U_\infty$, $\rho_\infty$, $p_\infty$, $T_\infty$, $\mu_{\text{ref}}$, $c_p$, $k_{\text{lam}}$, $H_\infty$) verified; $R = 287.0379\ \text{J/(kg}\cdot\text{K)}$ verified to `2.27e-13`; $M_\infty = 0.300000000000$ matches $\gamma_{\text{thermo}} = 1.39900$. |
| 2. Candidate Non-Dimensional Variables | **PASS** | Dimensional consistency proved (`[1]`) for all variables; shifted `p'*` and `T'*` improve `f32` precision `4×` and `11×`; `nut_ff*` conditions `tilde_nu` to `[4e-7, 31.6]`. |
| 3. Dimensionless Governing Equations | **PASS WITH LIMITATIONS** | Continuity, X/Y momentum, EOS, total energy ($k_{\text{lam}}$ constant noted), and SA transport derived with exact $\text{Re}_c, M_\infty, \text{Ec}, \text{Pr}$; SA $f_{r1}$ / limiters marked unresolved. |
| 4. Dataset Distributions & Precision Audit | **PASS** | All `593,208` CSV rows + `SV_WALL_DIST` audited (`0` NaN/Inf); min/p01/median/mean/std/p99/max/skewness and `f64`/`f32` inverse SI roundtrip verified (`max_rel < 6e-8` in `f32`). |
| 5. Data-Leakage Prevention Strategy | **PASS** | Strict boundary established between deterministic reference constants and train-only empirical scalers aligned with `generalization_strategy.md`. |
| 6. Positivity & Numerical Stability | **PASS** | Smooth `C^\infty` guards (`softplus`, exact EOS density elimination, wall-distance ansatz for $\tilde{\nu}$) specified without non-physical clipping. |
| 7. Multi-Condition Scaling Strategy | **INCONCLUSIVE (DESIGN ONLY — UNTESTED)** | Theoretically sound condition-specific strategy defined; cannot be verified empirically until proposed CFD Cases 2–6 exist. |
