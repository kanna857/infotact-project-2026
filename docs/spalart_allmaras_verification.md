# AeroTwin – Spalart–Allmaras Turbulence Model Verification

**Verification Date:** 2026-12-10  
**Project Root:** `INFOTECH`  
**Source Files (Read-Only, Unmodified):**
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`31,098,827` bytes, `fluent16.2.0 build-id: 10212`)
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` (`100,231,100` bytes, `fluent16.2.0 build-id: 10212`)
- `datasets/processed/naca0012_cell_data.csv` (`593,208` rows × `10` columns)

**Scope:** Phase 2 Pre-Training Verification Item #3 — Read-only verification of Fluent's Spalart–Allmaras (SA) configuration, constants, $\mu_t$ closure, transport equation, wall-distance dependency, and FV residual limitations. No simulations, wall-distance verification (Task #4), or PINN training were started.

---

## 1. Fluent Configuration Evidence (`.cas` Sections `37` & `39`)

| Setting Category | Exact `.cas` Entry | Verified Meaning |
|---|---|---|
| Turbulence model | `(rp-turb? . #t)`, `(rp-sa? . 1)`, `(rp-ke? . #f)`, `(rp-kw? . #f)`, `(rp-les? . #f)`, `(des-sa-on? . #f)` | Steady RANS Spalart–Allmaras one-equation model |
| Production formulation | `(nut-prod-modify? #f)`, `(nut-prod-const 2.)` | Standard **vorticity-based** production ($\Omega = |\partial_x v - \partial_y u|$); strain/vorticity modification OFF |
| Curvature correction | `(curvature-correction? #t)`, `(curvature-correction-coefficient 1.)` | **Spalart–Shur rotation/curvature correction ON** ($C_{\text{curv}} = 1.0$) |
| Compressibility modification | `(turb-compress-mod? #f)` | Compressibility destruction term ($-C_5 \dots$) OFF |
| Wall treatment | `(nut/wall-value? #t)`, `(nut/damping? #t)`, `(nut/enh-wall-treatment? #t)` | Near-wall $f_{v1}$ damping & enhanced wall treatment; wall $\tilde{\nu} = 0$ (`SV_NUT = 0` verified on zones `12`, `13`) |
| Discretization & solver | `(nut/scheme 1)`, `(nut-imp-diff? #t)`, `(nut/secondary-gradient? #f)`, `(recon/lim/filter/svars ... (sv_nut . 1))` | Second-Order Upwind advection with gradient limiter; implicit diffusion; no secondary gradient |
| Numerical safeguards | `(turb-viscosity/max-limit 100000.)`, `(nut/pseudo-specific? #t)` | Turbulent viscosity upper cap `100,000 Pa·s` |
| Wall-distance method | `(wall-distance/method 2)`, `(wall-distance-legacy? #f)`, `(wall-distance/quad-correction? #f)` | Modern Fluent wall-distance computation (`method 2`, multi-threaded) |
| Boundary settings | Zone `12`/`13`: `SV_NUT = 0.0`; Zone `14` (`ke-spec = 3`): `(nut/default 0.0004790715339902641)` | Wall Dirichlet $\tilde{\nu} = 0$; inflow $\tilde{\nu} \approx 4.7907\times 10^{-4}\ \text{m}^2/\text{s}$; outflow wake-extrapolated |

---

## 2. SA Variant Identification

This baseline is **not** a plain textbook incompressible laminar-eddy-viscosity SA model. Based on `.cas` evidence, Fluent solved:
- **Density-weighted (compressible) RANS Spalart–Allmaras** (variable $\rho$ and $\mu_{\text{lam}}(T)$ coupled to energy and ideal-gas state),
- **Vorticity-based production** (`nut-prod-modify? #f`),
- **With Spalart–Shur Rotation/Curvature Correction (`curvature-correction? #t`, $C_{\text{curv}} = 1.0$)**,
- **Without compressibility modification (`turb-compress-mod? #f`)**, and
- **Without DES (`des-sa-on? #f`)**.

---

## 3. Verified Model Constants

| Constant | Symbol | `.cas` Value | Source in `.cas` |
|---|---|---|---|
| Production coefficient | $C_{b1}$ | **`0.1355`** | `(nut-cb1 0.1355)` |
| Cross-diffusion coefficient | $C_{b2}$ | **`0.622`** | `(nut-cb2 0.622)` |
| Turbulent Prandtl number (diffusion) | $\sigma_{\tilde{\nu}}$ | **`0.667`** | `(nut-prt 0.667)` |
| von Kármán constant | $\kappa$ | **`0.41`** | `(nut-kappa 0.41)` |
| Viscous damping constant | $C_{v1}$ | **`7.1`** | `(nut-cv1 7.1)` |
| Wall destruction constant | $C_{w2}$ | **`0.3`** | `(nut-cw2 0.3)` |
| Wall destruction constant | $C_{w3}$ | **`2.0`** | `(nut-cw3 2.)` |
| Curvature correction coefficient | $C_{\text{curv}}$ | **`1.0`** | `(curvature-correction-coefficient 1.)` |
| Derived wall destruction constant | $C_{w1}$ | **`3.237852`** | **Not stored explicitly in `.cas`**; derived via $\frac{C_{b1}}{\kappa^2} + \frac{1 + C_{b2}}{\sigma_{\tilde{\nu}}}$ |

---

## 4. Turbulent-Viscosity Closure Validation (`593,208` Cells)

Evaluated directly against `.dat` `SV_MU_T`, `SV_DENSITY`, `SV_NUT`, and `SV_MU_LAM`:

$$\chi = \frac{\rho \tilde{\nu}}{\mu_{\text{lam}}}, \qquad f_{v1} = \frac{\chi^3}{\chi^3 + C_{v1}^3}\ (C_{v1} = 7.1), \qquad \mu_t = \rho \tilde{\nu} f_{v1}$$

| Metric | Observed Value (`593,208` cells) |
|---|---|
| $\chi$ range / mean | `[1.3592e-05, 1034.2146]`, mean `152.33` |
| $f_{v1}$ range / mean | `[7.0162e-18, 1.000000]`, mean `0.9027` |
| `SV_MU_T` range / mean [Pa·s] | `[1.7305e-27, 0.018527]`, mean `0.002727` |
| **Max absolute error** | **`4.336809e-19 Pa·s`** |
| **Mean absolute error** | **`4.244815e-22 Pa·s`** |
| **Max relative error** (all cells & `mu_t > 1e-12`, `n = 586,768`) | **`4.835723e-16`** |
| **Mean relative error** (`mu_t > 1e-12`) | **`4.244352e-18`** |
| **Outliers (`abs_err > 1e-12` or `rel_err > 1e-9`)** | **`0`** |

**Result:** Exact IEEE 754 `float64` identity across all `593,208` cells.

---

## 5. Transport Equation Supported by `.cas`

In steady 2D density-weighted conservative form consistent with Fluent's compressible SA solver (`turb-compress-mod? #f`, `nut-prod-modify? #f`, `curvature-correction? #t`):

$$\nabla \cdot (\rho \mathbf{u} \tilde{\nu}) = G_\nu + \frac{1}{\sigma_{\tilde{\nu}}} \left[ \nabla \cdot \big( (\mu_{\text{lam}} + \rho \tilde{\nu}) \nabla \tilde{\nu} \big) + C_{b2} \rho |\nabla \tilde{\nu}|^2 \right] - Y_\nu$$

where:
- **Production term (with Spalart–Shur curvature factor $f_{r1}$):**
  $$G_\nu = C_{b1} \rho \tilde{S} \tilde{\nu} \, f_{r1}$$
- **Vorticity-based modified strain/vorticity ($\tilde{S}$):**
  $$\Omega = \left| \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y} \right|, \qquad f_{v2} = 1 - \frac{\chi}{1 + \chi f_{v1}}, \qquad \tilde{S}_{\text{raw}} = \Omega + \frac{\tilde{\nu}}{\kappa^2 d^2} f_{v2}$$
  **Critical Positivity Safeguard Evidence:** Direct evaluation on the `.dat` solution reveals **`2,348` interior cells where $\tilde{S}_{\text{raw}} \le 0$** and **`3,651` interior cells where $\tilde{S}_{\text{raw}} < 0.3\,\Omega$**. Therefore, a positivity limiter (such as Fluent/Allmaras clipping $\tilde{S} = \max(\tilde{S}_{\text{raw}},\, 0.3\,\Omega)$ or smooth lower bound) is essential to keep $r = \frac{\tilde{\nu}}{\tilde{S}\kappa^2 d^2} > 0$.
- **Destruction term:**
  $$Y_\nu = C_{w1} \rho f_w \left(\frac{\tilde{\nu}}{d}\right)^2, \qquad r = \min\left(\frac{\tilde{\nu}}{\tilde{S}\kappa^2 d^2},\ 10\right), \qquad g = r + C_{w2}(r^6 - r), \qquad f_w = g \left(\frac{1 + C_{w3}^6}{g^6 + C_{w3}^6}\right)^{1/6}$$
- **Diffusion & cross-diffusion:** Molecular + turbulent diffusivity $(\mu_{\text{lam}} + \rho\tilde{\nu})/\sigma_{\tilde{\nu}}$ and non-conservative cross-diffusion $C_{b2}\rho|\nabla\tilde{\nu}|^2 / \sigma_{\tilde{\nu}}$ (all units: $\text{kg}/(\text{m}^3\cdot\text{s})$).
- **Important Difference from Standard Textbook SA:** Standard textbook SA omits (i) variable $\rho$ inside advection/diffusion/source terms, (ii) the `curvature-correction? #t` factor $f_{r1}$ (which in 2D steady flow depends on strain-rate tensor $S_{ij}$, rotation tensor $\Omega_{ij}$, and convective derivative $\mathbf{u}\cdot\nabla S_{ij}$ along streamlines), and (iii) positivity clipping on $\tilde{S}$. Note also that whether $f_{t2}$ is active in Fluent when `(nut/damping? #t)` is set is not explicitly written as an `ft2` parameter in `.cas`.

---

## 6. Wall-Distance Dependency (`SV_WALL_DIST`)

- **Observed `.dat` representation:** `SV_WALL_DIST` (`section 96`, `593,208` `float64` values) ranges over **`[1.776288e-10, 90.055072] m`** (`p01 = 3.640e-07 m`, `median = 0.06874 m`, `0` non-positive/NaN/Inf values).
- **`.cas` settings:** `(wall-distance/method 2)`, `(wall-distance-legacy? #f)`, `(wall-distance/quad-correction? #f)`.
- **Unresolved Dependency (Verification Task #4):** Because wall distance $d$ enters $\tilde{S}$ as $1/d^2$ and destruction $Y_\nu$ as $(\tilde{\nu}/d)^2$, geometric distance to the NACA 0012 surface (`extrados` + `intrados`) **must** be verified directly against `SV_WALL_DIST` in Task #4 before PINN SA residuals can be trusted.

---

## 7. SA Residual Investigation & Limitations

Three distinct residual concepts must not be conflated:

1. **Fluent Native Solver Residual (`.dat` Section `3302`, `eq_id = 200`, `1,210` iterations):**
   - `init_res = 1.1278e+02`, `final_res = 8.3065e-04`, `norm = 1.2385e+04`, scaled ratio **`6.7072e-08`** (`< 1e-3` target). Fluent's internal `nut` equation converged tightly.
2. **Reconstructed Approximate Finite-Volume SA Residual (using `.cas` mesh, `SV_FLUX`, Green–Gauss $\nabla u, \nabla v, \nabla\tilde{\nu}$, without $f_{r1}$):**
   - Characteristic SA transport rate scale: $S_{\text{SA}} = \rho_{\text{ref}} V_{\text{ref}} \tilde{\nu}_{\text{in}} / c = 1.3772 \times 10^{-1}\ \text{kg}/(\text{m}^3\cdot\text{s})$.
   - `588,996` strict interior cells (central $\tilde{\nu}$): `median |R| = 7.3195e-04 kg/(m³·s)` (`5.31e-03` normalized), `p95 = 2.3717`.
   - `470,339` cells (`d > 1 mm`): `median |R| = 7.5311e-05` (`5.47e-04` normalized), `p95 = 1.4506`, `rms = 11.56` (`83.9` normalized).
   - **Why exact native Fluent SA residuals cannot be reconstructed from `.dat`:**
     - `.dat` does not store Fluent's Second-Order Upwind face values/limiters (`(recon/lim/filter/svars ... (sv_nut . 1))`), face gradients, skewness/non-orthogonal diffusion corrections, or the exact $f_{r1}$ curvature-correction field.
     - Thin near-wall cells ($A \sim 10^{-14}\ \text{m}^2$) and steep wake shear amplify cell-averaged Green–Gauss gradient discrepancies.
3. **PINN Automatic-Differentiation (AD) Residual:**
   - Evaluates the strong-form continuous PDE pointwise via smooth neural-network AD, which avoids finite-volume mesh skewness errors but requires exact closure ($f_{r1}$ decision, $\tilde{S}$ limiter, verified $d(x,y)$).

---

## 8. Subtask Verdicts

| Subtask | Verdict | Justification |
|---|---|---|
| 1. Fluent SA configuration inspection | **PASS** | All flags extracted from `.cas` (`rp-sa? = 1`, `nut-prod-modify? = #f`, `curvature-correction? = #t`, `turb-compress-mod? = #f`) |
| 2. SA model constants verification | **PASS** | $C_{b1}, C_{b2}, \sigma_{\tilde{\nu}}, \kappa, C_{v1}, C_{w2}, C_{w3}, C_{\text{curv}}$ verified in `.cas`; $C_{w1} = 3.237852$ derived |
| 3. Turbulent-viscosity closure ($\mu_t$) | **PASS** | Verified across all `593,208` cells to `max rel err = 4.84e-16`, `0` outliers |
| 4. Exact SA transport equation | **INCONCLUSIVE** | Core terms & `2,348`-cell $\tilde{S} \le 0$ limiter need confirmed; exact Fluent `curvature-correction? #t` ($f_{r1}$) and $f_{t2}$ behavior require verification |
| 5. Wall-distance verification | **INCONCLUSIVE (Pending Task #4)** | `SV_WALL_DIST` inspected (`[1.78e-10, 90.06] m`); geometric comparison deferred to Task #4 |
| 6. Finite-volume SA residual reconstruction | **INCONCLUSIVE** | Fluent `eq_id=200` converged (`6.71e-08`), while approximate FV reconstruction (`median 5.47e-04` norm for `d>1mm`, `rms 83.9`) cannot match native solver residuals without face limiters/$f_{r1}$ |

---

## 9. Recommended PyTorch Implementation Requirements

1. **Exact Verified $\mu_t$ Closure:** Implement $\chi = \hat{\rho}\hat{\tilde{\nu}}/\hat{\mu}_{\text{lam}}$, $f_{v1} = \chi^3/(\chi^3 + 7.1^3)$, and $\hat{\mu}_t = \hat{\rho}\hat{\tilde{\nu}}f_{v1}$ directly in `float64` (or properly scaled).
2. **Positivity & Smooth $\tilde{S}$ Safeguard:** Enforce $\hat{\tilde{\nu}} \ge 0$ (vanishing smoothly at walls via distance ansatz or softplus + BC loss) and apply a smooth/Allmaras positivity limiter $\tilde{S} \ge 0.3\,\Omega$ (since `2,348` CFD cells have raw $\tilde{S} \le 0$) plus safe clipping $r \le 10$ before $g$ and $f_w$.
3. **Include or Ablate Curvature Correction ($f_{r1}$):** Because `.cas` explicitly has `(curvature-correction? #t)`, implement/evaluate the Spalart–Shur $f_{r1}$ correction (or explicitly benchmark with vs. without $f_{r1}$ on `naca0012_cell_data.csv` using AD/high-order gradients) before locking $\mathcal{R}_{\text{SA}}$.
4. **Wall Distance Dependency:** Complete Verification Task #4 (`SV_WALL_DIST` vs. NACA 0012 polygon distance) before activating $\mathcal{R}_{\text{SA}}$ loss.
5. **Verified Boundary Values:** Enforce $\tilde{\nu} = 0$ on `extrados` & `intrados`, $\tilde{\nu}_{\text{in}} = 4.7907 \times 10^{-4}\ \text{m}^2/\text{s}$ on `far_field` inflow, and Neumann/extrapolated outflow (`far_field` outflow).
