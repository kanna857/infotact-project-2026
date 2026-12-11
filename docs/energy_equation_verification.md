# AeroTwin – Compressible Energy Equation Verification

**Verification Date:** 2026-12-10  
**Project Root:** `INFOTECH`  
**Scope:** Phase 2 Pre-Training Verification Item #2 — Read-only verification of the energy model, thermal properties, Sutherland viscosity, adiabatic wall treatment, and finite-volume energy balance. No raw/processed files were modified, no simulations were run, no PINN training was started, and Spalart–Allmaras transport verification has not begun.

---

## 1. Source Files Inspected

- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`31,098,827` bytes, `fluent16.2.0 build-id: 10212`)
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` (`100,231,100` bytes, `fluent16.2.0 build-id: 10212`)
- `datasets/processed/naca0012_cell_data.csv` (`593,208` rows × `10` columns, unmodified SI units)

---

## 2. Exact Energy-Model Settings Inspected in `.cas`

### Explicit `.cas` Settings (Sections `37`, `39`, and `context/map`)
| Parameter | Exact `.cas` Entry | Meaning |
|---|---|---|
| Energy enabled | `(rf-energy? . #t)` | Energy equation active |
| Steady-state | `(rp-unsteady? . #f)` | Steady RANS formulation ($\partial/\partial t = 0$) |
| Coupled / segregated | `(rp-seg? . #f)`, `(flow/scheme 24)` in `pbns single-phase steady` | Pressure-based coupled solver (`20` also listed globally) |
| Conservative form | `(energy/conservative-form? . #t)` | Conservative divergence energy form |
| Viscous dissipation | `(viscous-energy-dissipation? . #t)` | Viscous work / dissipation included |
| Kinetic energy toggle | `(energy/kinetic? . #f)` | Scheme UI flag set `#f` (overridden internally in compressible solve; see Section 3) |
| Pressure-work toggle | `(energy/pressure-work? . #f)` | Scheme UI flag set `#f` (overridden internally in compressible solve; see Section 3) |
| Inlet / species diffusion | `(energy/inlet-diffusion? . #t)`, `(energy/species-diffusion? . #t)` | Thermal diffusion at boundaries active |
| Discretization | `(temperature/scheme 1)`, `(enthalpy/scheme 1)`, `(density/scheme 1)`, `(mom/scheme 1)`, `(pressure/scheme 12)` | Second-Order Upwind (`1`) for advection; Second Order (`12`) for pressure |
| Air $c_p$ | `(specific-heat (constant . 1006.429992675781) ...)` | Constant $c_p = 1006.43\ \text{J/(kg}\cdot\text{K)}$ |
| Air $k_{\text{lam}}$ | `(thermal-conductivity (constant . 0.02419999986886978))` | Constant $k_{\text{lam}} = 0.0242\ \text{W/(m}\cdot\text{K)}$ |
| Turbulent Prandtl number | `(keprt 0.85)`, `(wallprt 0.85)` | $\text{Pr}_t = 0.85$ |
| Air viscosity | `(viscosity (sutherland 1.716e-05 273.11 110.56) ...)` | Sutherland three-coefficient law |
| Reference pressure & temp | `(operating-pressure 0.)`, `(reference-pressure 101325.0000000004)`, `(reference-temperature 288.0000000000019)` | Absolute $p_{\text{ref}} = 101,325\ \text{Pa}$, $T_{\text{ref}} = 288.0\ \text{K}$ |
| Reference enthalpy | `(reference-enthalpy 295056.1359618185)` | $c_p T_{\text{ref}} + \frac{1}{2} V_{\text{ref}}^2 = 295,056.14\ \text{J/kg}$ |
| Residual convergence target | `(energy #t 0. #t 0.001 0. 0.05)` | Target scaled residual `0.001` |

### Explicit Setting vs. Inferred/Observed Solver Behavior
- **Important `.cas` Flag Discrepancy:** Just as `(materials -> air -> (density (ideal-gas . #f) ...))` reads `#f` in the Scheme alist even though `.dat` `SV_DENSITY` obeys $p = \rho R T$ across all `593,208` cells, `(energy/kinetic? #f)` and `(energy/pressure-work? #f)` read `#f` in `.cas` even though the `.dat` solution **strictly conserves total enthalpy** $H = c_p T + \frac{1}{2}(u^2 + v^2)$ across the compressible expansion. Specifically, in `.cas` `pbns single-phase steady`, `(compress/enhanced-numerics/on? #t)` is active and `(reference-enthalpy 295056.14)` equals $c_p(288.0) + \frac{1}{2}(102.0225)^2 = 289,851.84 + 5,204.30 = 295,056.14\ \text{J/kg}$.

---

## 3. Verified Governing Energy Equation

The `.dat` field data is consistent with the **2D steady compressible RANS conservative total-energy equation**:

$$\nabla \cdot (\rho \mathbf{u} H) = \nabla \cdot (k_{\text{eff}} \nabla T) + \nabla \cdot (\boldsymbol{\tau}_{\text{eff}} \cdot \mathbf{u})$$

where total enthalpy is:

$$H = h + \frac{u^2 + v^2}{2} = c_p T + \frac{u^2 + v^2}{2}$$

### Term-by-Term Explanation (SI Units: $\text{W/m}^3 = \text{J/(m}^3\cdot\text{s)}$)
1. **$\nabla \cdot (\rho \mathbf{u} H)$ — Total enthalpy advection:** Net transport of static enthalpy ($h = c_p T$) and kinetic energy ($\frac{1}{2}\rho|\mathbf{u}|^2$), plus pressure-flow work ($p\mathbf{u}$ combined with internal energy $e$: $\rho e + p = \rho h$), across control-volume faces.
2. **$\nabla \cdot (k_{\text{eff}} \nabla T)$ — Effective thermal conduction:** Molecular heat conduction ($k_{\text{lam}} \nabla T$) plus turbulent eddy heat flux ($k_t \nabla T$, with $k_t = c_p \mu_t / \text{Pr}_t$).
3. **$\nabla \cdot (\boldsymbol{\tau}_{\text{eff}} \cdot \mathbf{u})$ — Viscous stress work:** Rate of mechanical work done by laminar + turbulent Reynolds viscous stresses, decomposing into bulk acceleration work $\mathbf{u} \cdot (\nabla \cdot \boldsymbol{\tau}_{\text{eff}})$ and irreversible viscous dissipation $\Phi_{\text{eff}} = \boldsymbol{\tau}_{\text{eff}} : \nabla \mathbf{u}$.

### Equivalent Primitive Relationship
Using steady continuity ($\nabla \cdot (\rho\mathbf{u}) = 0$) and subtracting $\mathbf{u} \cdot (\text{momentum})$ yields the equivalent static-enthalpy/temperature form:

$$\nabla \cdot (\rho \mathbf{u} h) = \mathbf{u} \cdot \nabla p + \nabla \cdot (k_{\text{eff}} \nabla T) + \Phi_{\text{eff}}$$

Thus, omitting $\mathbf{u}\cdot\nabla p$ and kinetic energy is **invalid** for this dataset: across the suction peak ($T$ drops to `246.98 K`, $|V|$ rises to `305.47 m/s`), static enthalpy `SV_H` drops by `41,284 J/kg` while total enthalpy $H = c_p T + \frac{1}{2}|V|^2$ stays within `[287,958, 295,905] J/kg` (far-field mean `295,056.03 J/kg`, matching `.cas` `reference-enthalpy = 295,056.14 J/kg`).

---

## 4. Thermal-Property Verification

1. **Specific Heat Capacity ($c_p = 1006.43\ \text{J/(kg}\cdot\text{K)}$):**
   - Comparing `.dat` `SV_H` against `1006.429992675781 * SV_T` across all `593,208` cells yields:
     - `max_abs_err = 1.746230e-10 J/kg`, **`max_rel_err = 6.601758e-16`** (IEEE 754 `float64` machine precision).
   - Confirms Fluent used constant $c_p = 1006.43\ \text{J/(kg}\cdot\text{K)}$ and stored static enthalpy in `SV_H`.
2. **Laminar Thermal Conductivity ($k_{\text{lam}} = 0.0242\ \text{W/(m}\cdot\text{K)}$) & $\text{Pr}_t = 0.85$:**
   - Directly verified in `.cas` (`0.02419999986886978 W/(m·K)`, `keprt = 0.85`, `wallprt = 0.85`).
   - Implied laminar Prandtl number at reference conditions: $\text{Pr}_{\text{lam}} = c_p \mu_{\text{ref}} / k_{\text{lam}} \approx 0.744$.
3. **Effective Thermal Conductivity ($k_{\text{eff}} = k_{\text{lam}} + c_p \mu_t / \text{Pr}_t$):**
   - Note: `k_eff` is **not** stored as an explicit `SV_*` array in `.dat`, so it cannot be directly diffed against a `.dat` column; however, $c_p$, $k_{\text{lam}}$, $\text{Pr}_t$ are verified in `.cas` and $\mu_t$ (`SV_MU_T`) is verified in `.dat`:
     - $k_t = c_p \mu_t / \text{Pr}_t \in [2.05\times 10^{-24},\ 21.9361]\ \text{W/(m}\cdot\text{K)}$ (mean `3.2285 W/(m·K)`).
     - $k_{\text{eff}} \in [0.024200,\ 21.9603]\ \text{W/(m}\cdot\text{K)}$ (mean `3.2527 W/(m·K)`).

---

## 5. Sutherland Viscosity Validation (`593,208` Cells)

Evaluated $\mu_{\text{Suth}}(T) = \mu_0 \left(\frac{T}{T_0}\right)^{3/2} \frac{T_0 + S}{T + S}$ using `.cas` parameters $\mu_0 = 1.716 \times 10^{-5}\ \text{Pa}\cdot\text{s}$, $T_0 = 273.11\ \text{K}$, $S = 110.56\ \text{K}$ against `naca0012_cell_data.csv` `mu_lam`:

- **Maximum absolute error:** `1.210764e-12 Pa·s`
- **Mean absolute error:** `1.197321e-12 Pa·s`
- **Maximum relative error:** `6.750946e-08`
- **Mean relative error:** `6.679507e-08`
- **Outliers (`rel_err > 1e-6`):** **`0`** out of `593,208` cells
- **Units & Precision:** `Pa·s` (`float64`); residual `~6.7e-8` offset is consistent with single-precision constant rounding of $\mu_0 / T_0 / S$ inside Fluent's material evaluator.

---

## 6. Adiabatic Wall Verification (`extrados` Zone 12 & `intrados` Zone 13)

| Metric | `extrados` (Zone `12`, `678` faces) | `intrados` (Zone `13`, `678` faces) |
|---|---|---|
| `.cas` `thermal-bc` / `q` | `1` (heat flux) / `q = 0` (`t = 300` inactive) | `1` (heat flux) / `q = 0` (`t = 300` inactive) |
| `.dat` `SV_T` [K] | `[286.1179, 292.7810]`, mean `291.8968` | `[289.5332, 293.3544]`, mean `292.5470` |
| `\|SV_T - SV_WALL_T_INNER\|` | `0.000000e+00 K` | `0.000000e+00 K` |
| `.dat` `SV_HEAT_FLUX` [W/m²] | `[-2.6456e-10, +2.4156e-10]`, mean `\|q\| = 3.49e-12` | `[-1.7758e-10, +1.4903e-10]`, mean `\|q\| = 3.44e-12` |
| `.dat` `SV_RAD_HEAT_FLUX` | `0.0` | `0.0` |
| `\|T_wall - T_adj_cell\|` [K] | `[3.49e-09, 2.06e-03]`, mean `9.11e-05` | `[7.01e-08, 5.98e-04]`, mean `2.47e-04` |
| Wall-normal distance $d_n$ [m] | `[6.82e-10, 1.68e-06]` | `[6.82e-10, 1.20e-06]` |

**Conclusion:** A fixed `300 K` Dirichlet BC is **false** for this simulation. The walls are strictly **adiabatic** ($q_n = 0 \iff \frac{\partial T}{\partial n}\big|_{\text{wall}} = 0$), with surface temperatures following the viscous adiabatic recovery distribution (`286.12–293.35 K`). *(Note: simple 2-point `-k_lam*(Tw - T_adj)/dn` ratios amplify sub-millikelvin solver tolerances by $1/d_n \sim 10^9\ \text{m}^{-1}$, whereas Fluent's stored boundary flux `SV_HEAT_FLUX` is $\sim 10^{-12}\ \text{W/m}^2$.)*

---

## 7. Numerical Energy-Residual Investigation & Solver Convergence Residuals

### 7.1 Fluent Solver Convergence Residuals (`.dat` Section `3302`, `1,210` Iterations)
Distinct from PINN PDE residuals, Fluent's native iterative residual history ends at iteration `1210` with:
- `eq_id = 14` (`x-velocity`): ratio `3.1411e-05` (`< 1e-3`)
- `eq_id = 15` (`y-velocity`): ratio `5.2775e-05` (`< 1e-3`)
- `eq_id = 200` (`nut`): ratio `6.7072e-08` (`< 1e-3`)
- `eq_id = 1` (`continuity`): `final = 2.4809e+04`, `norm = 1.0070e+05`, ratio `2.4637e-01`
- `eq_id = 3` (`energy`): `final = 7.2571e+09`, `norm = 1.0400e+11`, ratio `6.9781e-02`

*(Continuity and energy global scaled residual ratios remained above `1e-3` at iteration `1210`; see Section 8.)*

### 7.2 Reconstructed Finite-Volume Flux Balance (`.cas` Mesh + `.dat` Fields)
Using exact `.cas` quad face areas/normals, `SV_FLUX` mass fluxes, and unweighted Green–Gauss cell gradients on `588,996` strict interior cells (and `470,339` cells with `wall_dist > 1 mm`), normalized by $S_E = \rho_{\text{ref}} V_{\text{ref}} H_{\text{ref}} / c = 8.4819 \times 10^7\ \text{W/m}^3$:

| Candidate Form | Interior (`588,996` cells) Median $\|R\|$ (Norm) | `wall_dist > 1 mm` (`470,339` cells) Median $\|R\|$ (Norm) | `wall_dist > 1 mm` RMS $\|R\|$ (Norm) |
|---|---|---|---|
| **Total Energy** ($\nabla\cdot(\rho\mathbf{u}H) - \nabla\cdot(k_{\text{eff}}\nabla T) - \nabla\cdot(\boldsymbol{\tau}_{\text{eff}}\cdot\mathbf{u})$, central $H$) | `47.48 W/m³` (**`5.60e-07`**) | `11.50 W/m³` (**`1.36e-07`**) | `9.18e+04 W/m³` (`1.08e-03`) |
| **Total Energy** (1st-order upwind $H$) | `93.44 W/m³` (`1.10e-06`) | `24.64 W/m³` (`2.91e-07`) | `9.21e+04 W/m³` (`1.09e-03`) |
| **Static Enthalpy WITHOUT $p$-work/kinetic** ($\nabla\cdot(\rho\mathbf{u}h) - \nabla\cdot(k_{\text{eff}}\nabla T) - \Phi$) | `1.697e+05 W/m³` (`2.00e-03`) | `7.376e+04 W/m³` (**`8.70e-04`**) | `3.489e+07 W/m³` (`4.11e-01`) |

**Key Evidence:** Outside the sub-millimeter wall layer, the Total Energy balance is **`6,413×` tighter** in median residual (`380×` tighter in RMS) than dropping kinetic energy and pressure work—confirming Fluent solved the full compressible Total Energy equation.

---

## 8. Limitations and Missing Evidence

1. **Exact Native Fluent Discrete Residual Cannot Be Reproduced Exactly:** `.dat` does not export Fluent's internal face gradients ($\nabla H_f, \nabla T_f$), 2nd-order upwind slope limiters, non-orthogonal/skewness diffusion corrections, or face-interpolated densities/velocities on interior zone `11`. On ultra-thin wall-adjacent cells (`cell_area` down to `3.82e-14 m²`), central Green–Gauss reconstruction produces large `1/Area` amplification (`full-domain RMS = 1.48e10 W/m³`), so reconstructed residuals are **approximations**, not Fluent's exact solver residuals.
2. **Unconverged `.dat` Energy/Continuity Scaled Residual Ratios (`3302`):** In `.dat`, continuity (`2.46e-1`) and energy (`6.98e-2`) residual ratios did not drop below `1e-3` by iteration `1210` (likely influenced by restart normalization and near-sonic `Ma = 0.9696` leading-edge gradients).
3. **`k_eff` Not Directly Exported in `.dat`:** Verified via `.cas` constants + `.dat` `SV_MU_T` rather than an exported conductivity array.

---

## 9. Subtask Verdicts

| Subtask | Verdict | Justification |
|---|---|---|
| 1. `.cas` energy settings inspection | **PASS** | All settings extracted; `(energy/kinetic? #f)` & `(energy/pressure-work? #f)` discrepancy flagged |
| 2. Governing energy equation identification | **PASS** | Total Energy equation confirmed by $H$ conservation and `6,413×` lower FV residual vs. $h$-only |
| 3. Thermal properties ($c_p, k_{\text{lam}}, \text{Pr}_t, k_{\text{eff}}$) | **PASS** | `SV_H = c_p * T` verified to `6.60e-16` rel err; $k_{\text{lam}}, \text{Pr}_t$ verified in `.cas` |
| 4. Sutherland viscosity validation | **PASS** | `max rel err = 6.75e-08`, `0` outliers across `593,208` cells |
| 5. Adiabatic wall verification | **PASS** | `SV_HEAT_FLUX` mean `~3.5e-12 W/m²`, `q = 0` BC, wall `T ∈ [286.12, 293.35] K` ≠ `300 K` |
| 6. Exact native discrete energy residual consistency | **INCONCLUSIVE** | Smooth-region Total Energy balance holds (`1.36e-7`), but full-domain exact native residual cannot be reconstructed without face gradients/limiters, and `.dat` `3302` energy residual ratio ended at `6.98e-02` |

---

## 10. Recommendations for PyTorch Automatic Differentiation

1. **Use the Conservative Total Energy Residual:**
   $$\mathcal{R}_{\text{energy}}^* = \nabla^* \cdot \left( \hat{\rho}^*\hat{\mathbf{u}}^*\hat{H}^* - \frac{c}{\rho_{\text{ref}} V_{\text{ref}} H_{\text{ref}}} \left[ \hat{k}_{\text{eff}} \nabla \hat{T} + \hat{\boldsymbol{\tau}}^{\text{eff}} \cdot \hat{\mathbf{u}} \right] \right)$$
   with $\hat{H} = c_p \hat{T} + \frac{1}{2}(\hat{u}^2 + \hat{v}^2)$, $c_p = 1006.43$, $k_{\text{eff}} = 0.0242 + c_p \hat{\mu}_t / 0.85$, and $\hat{\mu}_{\text{lam}}(\hat{T})$ via Sutherland's law (`1.716e-5, 273.11, 110.56`).
2. **Flux-First AD Differentiation:** Form the 2D flux vector $\mathbf{F}_e = (\hat{\rho}\hat{u}\hat{H} - \hat{k}_{\text{eff}}\partial_x\hat{T} - \hat{u}\hat{\tau}_{xx}^{\text{eff}} - \hat{v}\hat{\tau}_{xy}^{\text{eff}},\ \hat{\rho}\hat{v}\hat{H} - \hat{k}_{\text{eff}}\partial_y\hat{T} - \hat{u}\hat{\tau}_{xy}^{\text{eff}} - \hat{v}\hat{\tau}_{yy}^{\text{eff}})$ in `float64` (or mixed-precision-safe scaling) and compute $\partial_x F_{e,x} + \partial_y F_{e,y}$ via `autograd.grad(..., create_graph=True)` so spatial derivatives of $\hat{k}_{\text{eff}}$ and $\hat{\boldsymbol{\tau}}^{\text{eff}}$ are captured automatically.
3. **Adiabatic Wall Loss:** Enforce $\nabla \hat{T} \cdot \mathbf{n} = 0$ on `extrados` & `intrados` (`u = 0, v = 0, \tilde{\nu} = 0`), **never** $T = 300\ \text{K}$.
4. **Normalize Energy Residual by $S_E = \rho_{\text{ref}} V_{\text{ref}} H_{\text{ref}} / c$:** Keeps $\mathcal{R}_{\text{energy}}^* \sim O(1)$ compatible with dimensionless continuity and momentum losses.
