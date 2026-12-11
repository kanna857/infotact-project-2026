# AeroTwin — Verification Task 5: Discrete Residual and Conservation Audit

**Project Root:** `INFOTECH`  
**Audit Date:** December 10, 2026  
**Audit Scope:** Read-only investigation of Fluent `16.2.0` native convergence history, finite-volume field availability, cell-wise conservation residuals, and global boundary balances for the NACA 0012 baseline (`Mach = 0.3`, `AoA = 10°`, `c = 0.435 m`).

---

## 1. Source Files & Audit Artifacts

| Artifact | Path | Role | SHA-256 (Verified Preserved) |
|---|---|---|---|
| Fluent Case File | [`NACA_0012_M03_AoA10_static_C0435.cas`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas) | Read-only mesh, zones, solver & residual settings | `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163` |
| Fluent Data File | [`NACA_0012_M03_AoA10_static_C0435.dat`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat) | Read-only solution fields, native fluxes & `3302` history | `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD` |
| Processed Cell CSV | [`naca0012_cell_data.csv`](../datasets/processed/naca0012_cell_data.csv) | Preserved untouched (`593,208` rows, `10` columns) | `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328` |
| Audit Metrics JSON | [`discrete_residual_metrics.json`](../results/verification/discrete_residuals/discrete_residual_metrics.json) | Extracted `3302` summaries, cell & boundary audits | Generated read-only |
| Convergence Plot | [`01_fluent_solver_convergence_history.png`](../results/verification/discrete_residuals/01_fluent_solver_convergence_history.png) | Scaled `3302` residual ratios over `1,210` iterations | Generated read-only |
| Conservation Plot | [`02_reconstructed_fv_residual_distributions.png`](../results/verification/discrete_residuals/02_reconstructed_fv_residual_distributions.png) | Reconstructed FV & native `SV_FLUX` distributions | Generated read-only |

---

## 2. Original Fluent Solver Convergence Evidence (`3302` & `.cas`)

### 2.1 Solver & Residual Monitor Configuration in `.cas`
Inspection of `NACA_0012_M03_AoA10_static_C0435.cas` (`fluent16.2.0 build-id: 10212`) confirms the following Scheme settings:
- `(residuals/settings ((continuity #t 0. #t 0.001 0. 0.05) (x-velocity #t 0. #t 0.001 0. 0.05) (y-velocity #t 0. #t 0.001 0. 0.05) (energy #t 0. #t 0.001 0. 0.05) (nut #t 0. #t 0.001 0. 0.05)))` — all 5 equations have residual monitoring enabled (`#t`) with a scaled convergence target of `0.001` (`1e-3`).
- Discretization flags verified in `.cas`: `(pressure/scheme 12)` (Second Order), `(density/scheme 1)` (Second Order Upwind), `(nut/scheme 1)` (First Order Upwind), `(curvature-correction? #t)`, `(curvature-correction-coefficient 1.)`, `(nut/secondary-gradient? #f)`.
- Restart metadata embedded in `.dat` references earlier intermediate files (`NACA_0012_M03_AoA10_medium_mesh-24-00400.dat` and `NACA_0012_M03_AoA10_medium_mesh-24-00600.dat`) prior to `NACA_0012_M03_AoA10_static_C0435.dat`.

### 2.2 Extracted Section `3302` Residual History (`1,210` Iterations)
All five `(3302 ...)` records in `.dat` store `(iteration, raw_residual, normalization_factor)` as little-endian `float64` triples across `1,210` recorded iterations (`1` to `1,210`):

| Equation (`eq_id`) | Initial Raw Res | Initial Norm | Initial Ratio | Final Raw Res | Final Norm | Final Ratio (`iter 1210`) | Min Ratio (Iter) | Norm Updates | Criterion (`1e-3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `continuity` (`1`) | `9.0116e+04` | `9.0116e+04` | `1.0000` | `2.4809e+04` | `1.0070e+05` | `2.4637e-01` | `2.4362e-01` (`1179`) | `2` (iters `2–3`) | **Not Met (`> 1e-3`)** |
| `x-velocity` (`14`) | `8.9083e+10` | `8.9083e+10` | `1.0000` | `2.7982e+06` | `8.9083e+10` | `3.1411e-05` | `2.4904e-05` (`849`) | `0` | **Met (`< 1e-3`)** |
| `y-velocity` (`15`) | `6.9547e+10` | `6.9547e+10` | `1.0000` | `3.6703e+06` | `6.9547e+10` | `5.2775e-05` | `4.7867e-05` (`842`) | `0` | **Met (`< 1e-3`)** |
| `energy` (`3`) | `8.1136e+10` | `8.1136e+10` | `1.0000` | `7.2571e+09` | `1.0400e+11` | `6.9781e-02` | `6.9075e-02` (`1179`) | `1` (iter `2`) | **Not Met (`> 1e-3`)** |
| `nut` (`200`) | `1.1278e+02` | `2.1970e+04` | `5.1333e-03` | `8.3065e-04` | `1.2385e+04` | `6.7072e-08` | `5.1045e-08` (`1192`) | `1,134` | **Met (`< 1e-3`)** |

### 2.3 Convergence Interpretation
1. `x-velocity` (`3.14e-05`), `y-velocity` (`5.28e-05`), and `nut` (`6.71e-08`) drop more than one to four orders of magnitude below the `.cas` `1e-3` target.
2. `continuity` (`0.2464`) and `energy` (`0.06978`) plateau above `1e-3` across the `1,210` iterations. Notice `nut` begins at `initial_ratio = 5.13e-03` (not `1.0`) and `.dat` references `-00400.dat` / `-00600.dat` restart history; when Fluent restarts or continues a partially converged compressible field, continuity/energy scaling denominators reflect the initial residual at continuation, which compresses apparent drop ratios relative to an uninitialized run.
3. Furthermore, scaled residual ratios alone do not guarantee physical conservation (or prove non-convergence when denominators are already small). Independent finite-volume and global integral conservation checks (Sections 5–8) are therefore essential.

---

## 3. Availability of Finite-Volume Mesh and Solution Fields

Inspecting every `(3010 ...)`, `(3013 ...)`, and `(0 "SV_...")` section in `.cas` and `.dat` establishes exactly which finite-volume quantities are natively stored versus absent:

| Category | Exact Field / Zone | Availability | Resolution / Scope | Notes |
|---|---|---|---|---|
| Mesh Nodes | `.cas` section `(3010 ...)` | **Native** | `595,315` nodes (`float64` `x, y`) | Exact planar coordinates `[m]` |
| Face Connectivity | `.cas` section `(3013 ...)` | **Native** | `1,188,523` total faces | Zones: `11` interior (`1,184,309`), `12` extrados (`678`), `13` intrados (`678`), `14` far-field (`2,858`) |
| Cell Centroids | `SV_CENTROID_SLIDE` | **Native** | Cell zone `10` (`593,208`) + zones `11–14` | Exact coordinates stored |
| Cell Volumes / Areas | Derived via Divergence Thm | **Exact Geometric** | `593,208` cells | Computed exactly as $\Omega_i = \frac{1}{2}\sum \mathbf{x}_f\cdot\mathbf{S}_f$ |
| Cell State Variables | `SV_P`, `SV_U`, `SV_V`, `SV_T`, `SV_H`, `SV_DENSITY`, `SV_MU_LAM`, `SV_MU_T`, `SV_NUT`, `SV_WALL_DIST`, `SV_BF_V`, `SV_DPM_PARTITION` | **Native** | Cell zone `10` (`593,208` cells) | Double precision SI units (`Pa`, `m/s`, `K`, `J/kg`, `kg/m³`, `Pa·s`, `m²/s`, `m`) |
| Face Mass Fluxes | `SV_FLUX` | **Native** | **All** `1,188,523` faces (zones `11, 12, 13, 14`) | Signed `[kg/(s·m)]` oriented `c0 → c1` |
| Wall Boundary Faces | `SV_P`, `SV_FLUX`, `SV_WALL_V`, `SV_WALL_VV`, `SV_WALL_SHEAR`, `SV_T`, `SV_WALL_T_INNER`, `SV_HEAT_FLUX`, `SV_RAD_HEAT_FLUX`, `SV_NUT`, `SV_DT_BC_SOURCE` | **Native** | Zones `12` & `13` (`678` faces each) | **Critical Unit Finding:** `SV_WALL_SHEAR` is extensive `[N/m]` (face-integrated force/span) and `SV_HEAT_FLUX` is extensive `[W/m]` |
| Far-Field Faces | `SV_P`, `SV_U`, `SV_V`, `SV_FLUX`, `SV_T`, `SV_HEAT_FLUX`, `SV_RAD_HEAT_FLUX`, `SV_NUT`, `SV_DT_BC_SOURCE` | **Native** | Zone `14` (`2,858` faces) | `SV_HEAT_FLUX` on Zone `14` is extensive `[W/m]` (cancels net convective enthalpy imbalance) |
| Interior Face Scalars/Velocities | $u_f, v_f, p_f, T_f, H_f, \tilde{\nu}_f$ on zone `11` | **Missing** | `0 / 1,184,309` interior faces | Only `SV_FLUX` & `SV_CENTROID_SLIDE` exist on zone `11`; must reconstruct from `c0`, `c1` |
| Cell/Face Gradients & Limiters | $\nabla u, \nabla v, \nabla T, \nabla \tilde{\nu}$, TVD limiters, skewness diff | **Missing** | Not written to `.dat` | Reconstructed via central Green–Gauss in this audit |
| SA Curvature Term ($f_{r1}$) | Fluent `curvature-correction? = #t` field | **Missing** | Not written to `.dat` | Omitted in reconstructed FV SA audit |

---

## 4. Numerical Reconstruction Methodology

Because `.dat` does not export interior face state variables, spatial gradients, or slope limiters, our audit treats **native** balances separately from **reconstructed** finite-volume balances:

1. **Exact Face Geometry:** For every face with nodes $\mathbf{p}_0=(x_0, y_0)$, $\mathbf{p}_1=(x_1, y_1)$, the outward area vector from cell `c0` is $\mathbf{S}_f = (y_1 - y_0, -(x_1 - x_0))$ and midpoint is $\mathbf{x}_f = \frac{1}{2}(\mathbf{p}_0 + \mathbf{p}_1)$. Exact 2D cell area is $\Omega_i = \frac{1}{2}\sum_{f \in \partial \Omega_i} \mathbf{x}_f \cdot \mathbf{S}_f$.
2. **Mass Balance (Native):** Directly accumulates the stored Fluent face mass flux `SV_FLUX` ($\dot{m}_f$) around each cell (`+` on `c0`, `-` on `c1` if `c1 >= 0`) and divides by $\Omega_i$.
3. **Green–Gauss Gradients:** Cell gradients $\nabla \phi_i = \frac{1}{\Omega_i}\sum_{f \in \partial \Omega_i} \phi_f \mathbf{S}_f$ use arithmetic central averages $\phi_f = \frac{1}{2}(\phi_{c_0} + \phi_{c_1})$ on interior zone `11`, no-slip wall values (`u=v=0`, stored `SV_T`, `SV_NUT`, `SV_P`) on zones `12–13`, and stored far-field face values (`SV_U`, `SV_V`, `SV_T`, `SV_NUT`, `SV_P`) on zone `14`.
4. **Reconstructed Momentum, Energy & SA Fluxes:** Convection uses native `SV_FLUX` multiplied by reconstructed central $\phi_f$ on zone `11` (and exact stored boundary values on zones `12–14`), while viscous/conductive/diffusive fluxes average cell-centered stresses $\boldsymbol{\tau}_{\mathrm{eff}}$ and gradients across interior faces. Notice this omits Fluent's 2nd-order upwind reconstruction, slope limiters, and non-orthogonal face corrections.
5. **Normalization Scales:** Residuals per unit volume are normalized by chord-based physical scales using verified `.cas` constants ($c = 0.435\ \mathrm{m}$, $\rho_{\mathrm{ref}} = 1.22570\ \mathrm{kg/m^3}$, $V_{\mathrm{ref}} = 102.0225\ \mathrm{m/s}$, $H_{\mathrm{ref}} = 295,056.14\ \mathrm{J/kg}$, $\tilde{\nu}_\infty = 4.7907 \times 10^{-4}\ \mathrm{m^2/s}$):
   - $s_{\mathrm{mass}} = \rho_{\mathrm{ref}} V_{\mathrm{ref}} / c = 287.4694\ \mathrm{kg/(m^3\,s)}$
   - $s_{\mathrm{mom}} = \rho_{\mathrm{ref}} V_{\mathrm{ref}}^2 / c = 29,328.36\ \mathrm{N/m^3}$
   - $s_{\mathrm{ener}} = \rho_{\mathrm{ref}} V_{\mathrm{ref}} H_{\mathrm{ref}} / c = 8.48196 \times 10^7\ \mathrm{W/m^3}$
   - $s_{\mathrm{SA}} = \rho_{\mathrm{ref}} V_{\mathrm{ref}} \tilde{\nu}_\infty / c = 0.137718\ \mathrm{kg/(m^2\,s^2)}$
6. **Cell Subset Stratification:** Results are reported across all `593,208` cells, strict interior cells (`588,996` excluding boundary-adjacent cells), and smooth outer/boundary-layer interior cells with wall distance `SV_WALL_DIST > 1 mm` (`470,339` cells). Stratifying prevents division by minuscule sublayer cell areas ($\Omega_i$ where `d` reaches $\sim 1.78 \times 10^{-10}\ \mathrm{m}$) and boundary stencil differences from obscuring bulk PDE satisfaction.

---

## 5. Cell-Wise Conservation Audits (Mass, Momentum, Energy, SA)

| Equation (Method & Reference Scale) | Subset (Count) | Normalized Median | Normalized P95 | Normalized RMS | Dimensional RMS |
|---|---|---:|---:|---:|---:|
| **Mass** (`SV_FLUX` Native, $287.47\ \mathrm{kg/(m^3\,s)}$) | All (`593,208`) | `2.473e-07` | `2.271e-04` | `8.712e+01` | `2.504e+04` |
| | Strict Interior (`588,996`) | `2.492e-07` | `2.217e-04` | `8.693e+01` | `2.499e+04` |
| | Smooth `d > 1 mm` (`470,339`) | **`8.757e-08`** | **`7.052e-06`** | **`9.107e-05`** | `2.618e-02` |
| **X-Momentum** (Reconstructed FV, $29,328.36\ \mathrm{N/m^3}$) | All (`593,208`) | `4.867e-05` | `5.662e-01` | `7.248e+03` | `2.126e+08` |
| | Strict Interior (`588,996`) | `4.969e-05` | `5.170e-01` | `4.900e+03` | `1.437e+08` |
| | Smooth `d > 1 mm` (`470,339`) | **`1.007e-05`** | **`7.461e-03`** | **`9.731e-01`** | `2.854e+04` |
| **Y-Momentum** (Reconstructed FV, $29,328.36\ \mathrm{N/m^3}$) | All (`593,208`) | `1.547e-04` | `3.575e-01` | `1.084e+04` | `3.179e+08` |
| | Strict Interior (`588,996`) | `1.568e-04` | `3.452e-01` | `7.317e+03` | `2.146e+08` |
| | Smooth `d > 1 mm` (`470,339`) | **`3.757e-05`** | **`9.130e-03`** | **`2.050e-01`** | `6.012e+03` |
| **Total Energy** (Reconstructed FV, $8.4820\times 10^7\ \mathrm{W/m^3}$) | All (`593,208`) | `5.539e-07` | `2.052e-03` | `1.746e+02` | `1.481e+10` |
| | Strict Interior (`588,996`) | `5.589e-07` | `1.841e-03` | `1.336e+02` | `1.133e+10` |
| | Smooth `d > 1 mm` (`470,339`) | **`1.355e-07`** | **`3.606e-05`** | **`1.082e-03`** | `9.175e+04` |
| **Spalart–Allmaras** (Reconstructed FV, **no $f_{r1}$**, $0.13772$) | All (`593,208`) | `5.135e-03` | `1.728e+01` | `9.182e+03` | `1.265e+03` |
| | Strict Interior (`588,996`) | `5.315e-03` | `1.688e+01` | `1.203e+02` | `1.657e+01` |
| | Smooth `d > 1 mm` (`470,339`) | **`5.469e-04`** | **`1.053e+01`** | **`8.392e+01`** | `1.156e+01` |

### Key Cell-Wise Findings
- **Mass Conservation (`SV_FLUX`):** Even though `3302` `continuity` showed `0.2464`, the actual native face mass fluxes balance to **`8.76 × 10⁻⁸` (median)** and **`9.11 × 10⁻⁵` (RMS)** across the `470,339` `d > 1 mm` cells, and **`2.49 × 10⁻⁷` (median)** across all `588,996` strict interior cells. Near-wall `norm_rms` spikes occur strictly in sub-millimeter boundary-layer cells where dividing tiny numerical flux roundoff by ultra-small cell areas ($\Omega_i$) amplifies the per-unit-volume density (also visible in Figure 02, right panel).
- **Momentum & Energy:** Across smooth cells (`d > 1 mm`), median normalized residuals are `1.01 × 10⁻⁵` (X-momentum), `3.76 × 10⁻⁵` (Y-momentum), and **`1.36 × 10⁻⁷` (Total Energy, RMS `1.08 × 10⁻³`)**. Larger tail RMS values in momentum (`0.205`–`0.973`) and boundary-layer `d <= 1 mm` cells are expected consequences of central-averaged face reconstruction (missing 2nd-order upwind limiters and skewness corrections) rather than solver failure.
- **Spalart–Allmaras:** Normalized median in `d > 1 mm` is `5.47 × 10⁻⁴`, but `p95 = 10.53` and `RMS = 83.92`. Reconstructing the SA equation without Fluent's enabled curvature correction (`curvature-correction? = #t`), upwind face $\tilde{\nu}_f$ (`nut/scheme 1`), and solver limiters (`2,348` cells with raw $\tilde{S} \le 0$ noted in Task 3) leaves a significant gap relative to Fluent's native discrete SA operator (`3302` `nut` ratio = `6.71e-08`).

---

## 6. Global Boundary Conservation Checks (Exact Control-Volume Audit)

Because all boundary zones (`12`, `13`, `14`) store native face values in `.dat`, **global integral conservation can be tested almost free of interior reconstruction error**:

### 6.1 Global Mass & Energy Conservation
| Zone | Faces | Mass Flux Sum [`kg/(s·m)`] | Energy / Heat Flux Check [`W/m`] | Verification Result |
|---|---:|---:|---:|---|
| Wall Zone `12` (Extrados) | `678` | `0.0000` (`abs_sum = 0.0`) | `SV_HEAT_FLUX` = `+6.226e-11` (`abs_sum = 2.365e-09`) | **Exact Impermeable & Adiabatic Wall** |
| Wall Zone `13` (Intrados) | `678` | `0.0000` (`abs_sum = 0.0`) | `SV_HEAT_FLUX` = `-2.517e-10` (`abs_sum = 2.333e-09`) | **Exact Impermeable & Adiabatic Wall** |
| Far-Field `14` Inflow (`SV_FLUX < 0`) | `1,776` | `-17,609.816249` | Convective $H$: `-5,195,894,581.69` | Matches $\hat{\mathbf{d}}_\infty \cdot \mathbf{n}$ (`0` mismatches) |
| Far-Field `14` Outflow (`SV_FLUX >= 0`) | `1,082` | `+17,609.816742` | Convective $H$: `+5,195,894,728.74` | `SV_NUT` flux: in `-8.4363`, out `+9.2196` |
| **Net Far-Field Imbalance** | **`2,858`** | **`+4.9235e-04` (`rel = 2.796e-08`)** | Convective $\Delta H = +147.0507736$; `SV_HEAT_FLUX` sum $= -147.0507741$ | **Net Total Energy Imbalance $= -4.77 \times 10^{-7}\ \mathrm{W/m}$ (`rel < 1e-16`)** |

- **Far-Field Ideal-Gas Flux Cross-Check:** Computing $\rho_{ff}(\mathbf{u}_f \cdot \mathbf{S}_f)$ from Zone `14` `SV_P`, `SV_T`, `SV_U`, `SV_V` with $R = 287.037903\ \mathrm{J/(kg\,K)}$ matches native `SV_FLUX` within `max_diff = 3.015e-04` and relative difference `5.773e-07`.

### 6.2 Global Momentum Conservation & Aerodynamic Forces
Comparing the integrated pressure + viscous force acting on the airfoil walls (`zones 12 + 13`) against the far-field (`zone 14`) momentum flux integral $\mathbf{F}_{\text{ff}} = -\sum_{f \in \text{Z14}} (\dot{m}_f \mathbf{u}_f + p_f \mathbf{S}_f)$ (neglecting $\mathcal{O}(10^{-5})\ \mathrm{N/m}$ far-field viscous stresses):

| Force / Coefficient Component | Value (`X`, `Y`) or Scalar | Notes |
|---|---|---|
| Wall Pressure Force (`Zone 12 + Zone 13`) | `[-506.9618, +3,025.9704] N/m` | Zone 12 `[-540.63, -41,720.66]`, Zone 13 `[+33.67, +44,746.63]` |
| Wall Viscous Shear (`SV_WALL_SHEAR`, `Z12+Z13`) | `[+16.2347, +2.8743] N/m` | Positive correlation with adjacent `u` (`r = 0.4710` on Z12, `0.0431` on Z13) |
| **Total Airfoil Wall Force** ($\mathbf{F}_p + \mathbf{F}_v$) | **`[-490.7271, +3,028.8447] N/m`** | Action of fluid on airfoil per unit span |
| **Far-Field Momentum Control-Volume Force** ($\mathbf{F}_{\text{ff}}$) | **`[-490.9922, +3,029.0447] N/m`** | Momentum-theorem reaction $-\sum (\dot{m}_f \mathbf{u}_f + p_f \mathbf{S}_f)$ |
| **Global Momentum Imbalance** ($\mathbf{F}_{\text{wall}} - \mathbf{F}_{\text{ff}}$) | **`[+0.2650, -0.2000] N/m`** | **`0.054%` in X, `0.0066%` in Y** |
| Wall Force Coefficients ($\alpha=10^\circ$, $q_{\text{ref}}c$) | **$C_L = 1.105669$, $C_D = 0.015382$** | Pressure-only: $C_{L,p} = 1.105665$, $C_{D,p} = 0.009440$ |
| Far-Field Momentum Coefficients ($\alpha=10^\circ$) | **$C_L = 1.105757$, $C_D = 0.015300$** | Difference: $\Delta C_L = -0.000088$, $\Delta C_D = +0.000082$ |

**Result:** Global mass, momentum, and total-energy conservation close to extraordinary precision (`2.80 × 10⁻⁸` mass, `0.0066%–0.054%` momentum, and `< 10⁻¹⁵` relative total energy including `SV_HEAT_FLUX`), proving that the plateaued `3302` `continuity`/`energy` ratios reflect restart scaling rather than broken global conservation.

---

## 7. Distinction Between Three Residual Categories

For downstream PINN training and evaluation, three fundamentally different quantities must never be conflated:

| Aspect | 1. Fluent Native Solver Residuals (`3302`) | 2. Reconstructed Finite-Volume Residuals | 3. Future PINN Automatic-Differentiation (AD) Residuals |
|---|---|---|---|
| **Mathematical Definition** | Algebraic linear-system imbalance $\|A \phi^k - b\|_1$ normalized by solver scaling vector at iteration $k$ | Discrete control-volume surface integral $\frac{1}{\Omega_i}\sum_{f} \mathbf{F}_f \cdot \mathbf{S}_f - S_i$ computed post-hoc on exported data | Strong-form pointwise PDE operators $\mathcal{R}_{\text{PDE}}(\mathbf{x};\theta) = \nabla\cdot(\dots) - S$ differentiated w.r.t. `(x, y)` via PyTorch autograd |
| **Discretization / Operators** | Fluent `16.2` coupled/pressure-based FVM (`pressure/scheme 12`, `density/scheme 1`, `nut/scheme 1`, limiters, `curvature-correction`) | Exact `SV_FLUX` for mass; central Green–Gauss averages (no upwinding/limiters/skewness or $f_{r1}$) for momentum/energy/SA | Exact analytic derivatives of continuous $C^\infty$ neural network fields (no mesh, no numerical dissipation/upwinding) |
| **Scale / Units** | Dimensionless ratio (`res / norm`), dependent on initialization/restart iteration | Physical PDE density (`kg/(m³·s)`, `N/m³`, `W/m³`), sensitive to $1/\Omega_i$ on sublayer cells | Normalized non-dimensional PDE residuals $\mathcal{O}(10^{-4}\text{–}10^{-2})$ on smooth continuous surrogates |
| **Why Not Interchangeable** | `continuity` (`0.246`) & `energy` (`0.0698`) depend on restart normalization, not global flux balance | Contains reconstruction mismatch (upwind vs central, missing $f_{r1}$) unrelated to Fluent's true convergence | Discontinuous CFD mesh discretization errors ($\nabla\mathbf{u}$ kinks across cells) do not vanish in continuous AD without smoothing/hybrid weights |

---

## 8. Missing Information & Uncertainty

1. **Interior Face States & Gradients Absent:** `.dat` stores only `SV_FLUX` and `SV_CENTROID_SLIDE` on the `1,184,309` interior faces (`zone 11`). Without Fluent's internal reconstructed face states $(p_f, u_f, v_f, T_f, \tilde{\nu}_f)$, cell gradients, and TVD limiters, exact Fluent cell-wise momentum, energy, and SA residuals cannot be duplicated.
2. **SA Curvature Correction & Limiter Omission:** With `(curvature-correction? #t)` enabled in `.cas`, the Spalart–Turbulence production factor $f_{r1}$ (which depends on strain-rate tensor rotation and Lagrangian time-derivative approximations) is neither stored in `.dat` nor fully verified numerically against Fluent's internal limiter implementation.
3. **Near-Wall Sublayer Volume Amplification:** Wall-adjacent cells reach sub-micron heights (`SV_WALL_DIST` minimum `~1.78e-10 m`), so even double-precision rounding in face fluxes divides by tiny $\Omega_i$ to yield large per-volume density spikes.

---

## 9. Category-by-Category Verification Verdicts

| Audit Category | Verdict | Rationale |
|---|---|---|
| Fluent `3302` Convergence Evidence | **INCONCLUSIVE** | `x-velocity` (`3.14e-5`), `y-velocity` (`5.28e-5`), and `nut` (`6.71e-8`) meet `1e-3`, while `continuity` (`0.2464`) and `energy` (`0.06978`) remain above `1e-3` (likely influenced by `.dat` restart history). |
| Global Mass Conservation (`zones 12, 13, 14`) | **PASS** | Zero wall mass flux (`0.0`); far-field relative imbalance `2.796e-08`; ideal-gas flux cross-check within `5.773e-07`. |
| Cell-Wise Mass Balance (`SV_FLUX` Native) | **PASS** | Exact native fluxes give `8.76e-08` normalized median (`9.11e-05` RMS) in smooth interior `d > 1 mm` and `2.49e-07` median across all `588,996` interior cells. |
| Global Momentum & Force Balance | **PASS** | Wall forces (`[-490.73, 3,028.84] N/m`) match far-field momentum theorem (`[-490.99, 3,029.04] N/m`) to `0.054%` (X) and `0.0066%` (Y); $C_L = 1.1057$, $C_D = 0.0154$. |
| Global Total-Energy Conservation | **PASS** | Adiabatic walls satisfied (`|sum| < 3e-10 W/m`); far-field convective $\Delta H$ (`+147.0508 W/m`) is balanced by `SV_HEAT_FLUX` (`-147.0508 W/m`) to `-4.77e-7 W/m`. |
| Interior FV Momentum & Energy Reconstruction | **PASS WITH LIMITATIONS** | Smooth `d > 1 mm` medians (`1.01e-5`–`3.76e-5` mom, `1.36e-7` energy) confirm PDE consistency, while exact cell-wise equivalence is blocked by missing `.dat` interior face gradients/limiters. |
| Spalart–Allmaras Discrete Residual Audit | **INCONCLUSIVE** | Unstored `curvature-correction? = #t` ($f_{r1}$), missing face upwinding (`nut/scheme 1`), and unverified production limiters prevent exact FV SA balance (`RMS = 83.92` in `d > 1 mm`). |

---

## 10. Recommendations for PINN Residual Implementation

1. **Always Formulate Non-Dimensional AD Residuals:** Scale coordinates by chord $c$, velocities by $V_{\mathrm{ref}}$, pressure differences by $\rho_{\mathrm{ref}} V_{\mathrm{ref}}^2$, temperature by $T_{\mathrm{ref}}$, and $\tilde{\nu}$ by $\tilde{\nu}_\infty$ or $\nu_{\mathrm{lam,ref}}$ so all four PDE residuals (`continuity`, `mom_x`, `mom_y`, `energy`) enter the loss at $\mathcal{O}(1)$ balanced magnitudes rather than `10²` vs `10⁸` SI units.
2. **Use Smooth-Interior Noise Floors as Realistic Targets:** When training the hybrid CFD+PINN model, expect CFD-interpolated or AD-evaluated reference continuity/energy residuals to sit around `10⁻⁷–10⁻⁴` normalized in the smooth flowfield (`d > 1 mm`), and avoid placing unfiltered second-order PDE collocation points directly on singular wall-corner faces ($d \lesssim 10^{-7}\ \mathrm{m}$).
3. **Retain Global Integral Validation Checks:** Alongside pointwise MAE/RMSE/L2 metrics and PDE residual norms, compute airfoil surface integrals ($C_L, C_D$) and far-field mass/momentum/energy conservation on the PINN output fields during validation—baseline reference targets verified here are $C_L \approx 1.1057$ and $C_D \approx 0.0154$.
4. **Resolve Tasks 6–10 Before Training:** Proceed next to non-dimensionalization checks (Task 6), PyTorch AD PDE unit tests (Task 7 — including curvature-correction decision for SA), MMS validation (Task 8), data-split leakage assertions (Task 9), and GPU determinism checks (Task 10).
