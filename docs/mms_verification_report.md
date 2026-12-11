# AeroTwin — Verification Task 8: Method of Manufactured Solutions (MMS) Report

**Project Root:** `INFOTECH`  
**Verification Date:** December 10, 2026  
**Framework:** PyTorch `2.13.0+cpu`, SymPy `1.14.0`, NumPy `2.4.4`, `pytest 9.1.1`  
**Scope:** Independent symbolic-versus-autograd verification of `src/physics/` residual operators and boundary-condition AD routines over smooth 2D manufactured analytical fields. **Note:** MMS mathematically verifies continuous PyTorch derivative operators and flux signs against an analytical oracle; it does **not** constitute physical CFD validation, does **not** prove equivalence to Fluent's native finite-volume solver, and leaves incomplete SA transport terms explicitly marked `INCONCLUSIVE`.

---

## 1. Manufactured Analytical Solutions ($\Omega = [0.1, 1.1] \times [0.0, 0.8]\ \mathrm{m}$)

All fields are defined in `float64` using deterministic combinations of trigonometric, polynomial, and exponential functions free of domain singularities (`rho > 0`, `T > 0`, `p > 0`, `nut >= 0` across $\Omega$):

### 1.1 Interior Flow & Thermodynamic Manufactured Fields
$$\rho(x, y) = 1.15 + 0.12 \sin(2 x)\cos(1.5 y) + 0.05 e^{-0.4 x}$$
$$u(x, y) = 85.0 + 12.0 \sin(1.8 x + 0.3)\cos(2.1 y) + 4.0 x y$$
$$v(x, y) = 14.0 + 6.0 \cos(1.5 x)\sin(2.2 y - 0.2) + 2.5 y^2$$
$$p(x, y) = 101325.0 + 3200.0 \cos(1.7 x)\sin(1.9 y + 0.4) - 450.0 x^2$$
$$T(x, y) = 285.0 + 9.5 \sin(1.6 x - 0.1)\cos(1.4 y) + 3.0 e^{-0.5 y}$$
$$\tilde{\nu}(x, y) = 4.5 \times 10^{-4}\left(1.0 + 0.55 \sin(2.0 x)\sin(2.5 y + 0.3) + 0.25 x^2 e^{-0.3 y}\right)$$

From these, Sutherland's laminar viscosity $\mu_{\mathrm{lam}}(T)$, SA closure eddy viscosity $\mu_t(\rho, \tilde{\nu}, \mu_{\mathrm{lam}})$, effective viscosity $\mu_{\mathrm{eff}} = \mu_{\mathrm{lam}} + \mu_t$, and effective conductivity $k_{\mathrm{eff}} = k_{\mathrm{lam}} + c_p \mu_t / \mathrm{Pr}_t$ are evaluated analytically in both SymPy and PyTorch.

### 1.2 Wall-Compatible Manufactured Fields (Dedicated to Manufactured Wall BCs at $y = 0$)
$$u_{\mathrm{wall}}(x, y) = y\,(50.0 + 5.0\sin(2 x)), \qquad v_{\mathrm{wall}}(x, y) = y^2\,(3.0 + \cos x)$$
$$T_{\mathrm{wall}}(x, y) = 290.0 + 3.0\cos(2 x) + 4.0 y^2, \qquad \tilde{\nu}_{\mathrm{wall}}(x, y) = 1.0 \times 10^{-3}\,y\,(1.0 + 0.3\sin x)$$

*(These manufactured boundary fields are strictly distinct from the actual NACA 0012 CFD baseline conditions.)*

---

## 2. Independent Derivative Derivations & Autograd Comparison

All reference 1st, 2nd, and mixed spatial derivatives, conservative fluxes, viscous stresses, and flux divergences were generated symbolically in [`manufactured_oracle.py`](../tests/mms/manufactured_oracle.py) using **SymPy `1.14.0`** (`sp.diff`, zero PyTorch dependency) and evaluated via compiled `NumPy float64` functions.

Tested in [`test_analytical_derivatives.py`](../tests/mms/test_analytical_derivatives.py) (`25 × 25 = 625` grid points):
- Verified domain positivity (`rho, T, p, mu_lam, k_eff > 0` and `nut >= 0`, `0` NaN/Inf).
- Verified first derivatives (`du_dx`, `du_dy`, `dT_dx`, `dT_dy`, `dp_dx`, `dp_dy`, `drho_dx`, `drho_dy`), unmixed second derivatives (`d2u_dx2`, `d2u_dy2`, `d2T_dx2`, `d2T_dy2`), mixed derivatives (`d2u_dxdy`, `d2T_dxdy`), and `divergence_2d` against SymPy: **all passed within `rel_err < 1e-12` (`rtol=1e-12, atol=1e-11`)**.

---

## 3. PDE Operator & Closure Verification Results

### 3.1 Continuity MMS ([`test_continuity_mms.py`](../tests/mms/test_continuity_mms.py))
- Evaluated $R_c = \nabla\cdot(\rho\mathbf{u})$ and mass fluxes $(\rho u, \rho v)$ on `33 × 33 = 1,089` points: matched SymPy within **`rtol=1e-13, atol=1e-12`** (`fluxes rtol=1e-14`).
- Verified exact dimensionless equivalence (`nondimensionalize_coords/density/velocity` $\leftrightarrow$ `continuity_residual(..., scale_si_to_nondim=True)`) within **`rtol=1e-12, atol=1e-12`**.

### 3.2 Momentum MMS ([`test_momentum_mms.py`](../tests/mms/test_momentum_mms.py))
Each momentum contributor was isolated and verified separately before evaluating full `momentum_residuals`:
- Viscous stress components (`tau_xx`, `tau_xy`, `tau_yy`, including $-\frac{2}{3}\mu_{\mathrm{eff}}\nabla\cdot\mathbf{u}$ Stokes dilatation): matched SymPy (`rtol=1e-12, atol=1e-11`).
- Convective flux divergence (`div_conv_mx`, `div_conv_my`) and pressure gradients (`dp_dx`, `dp_dy`): matched SymPy (`rtol=1e-12` and `1e-13`).
- Viscous stress divergence (`div_tau_x`, `div_tau_y`) with spatially varying $\mu_{\mathrm{lam}}(T) + \mu_t$: matched SymPy (`rtol=1e-11, atol=1e-10`).
- Combined X- and Y-momentum residuals (SI & dimensionless via `1/Re_c`): matched SymPy (`rtol=1e-12, atol=1e-10`) and SI/nondim consistency (`rtol=1e-11`).

### 3.3 Total Energy MMS ([`test_energy_mms.py`](../tests/mms/test_energy_mms.py))
- Decomposed components tested against SymPy (`33 × 33`):
  - Total enthalpy $H = c_p T + \frac{1}{2}(u^2 + v^2)$: **`rtol=1e-13`**.
  - Convective, conductive ($-k_{\mathrm{eff}}\nabla T$ with varying $k_{\mathrm{eff}}$), and viscous-work ($-\boldsymbol{\tau}_{\mathrm{eff}}\cdot\mathbf{u}$) flux vectors: **`rtol=1e-12, atol=1e-11`**.
  - Individual divergences (`div_e_conv`, `div_e_cond`, `div_e_visc`) and total `energy_residual`: **`rtol=1e-11..1e-12, atol=1e-9`**.
  - Dimensionless total-energy residual (`nondim=True`) vs scaled SI residual: **`rtol=1e-11, atol=1e-11`**.
- *Caveat preserved:* Verifies our working conservative total-energy operator; `.cas` UI toggles `(energy/kinetic? #f)` / `(energy/pressure-work? #f)` and native discrete residual differences remain separate solver considerations.

### 3.4 Spalart–Allmaras Closure MMS ([`test_sa_closure_mms.py`](../tests/mms/test_sa_closure_mms.py))
- Verified algebraic values ($\chi, f_{v1}, \mu_t$) against SymPy within **`rtol=1e-12, atol=1e-15`**.
- Verified spatial derivatives via PyTorch autograd ($\nabla\chi, \nabla f_{v1}, \nabla\mu_t$) against SymPy within **`rtol=1e-12, atol=1e-13`**.
- Confirmed `SA_TRANSPORT_STATUS == "PROVISIONAL_INCONCLUSIVE"` and executed an **explicitly labeled `INCONCLUSIVE`** sanity check verifying finite AD divergence of convective/diffusive SA terms (omitting unverified $f_{r1}$ curvature correction and production limiter). No claim of full SA transport MMS validation is made.

### 3.5 Manufactured Boundary-Condition MMS ([`test_boundary_mms.py`](../tests/mms/test_boundary_mms.py))
- Wall ($y = 0$): `u_wall=0`, `v_wall=0`, $\partial_n T_{\mathrm{wall}} = 0 \implies q_n = 0$, $\tilde{\nu}_{\mathrm{wall}} = 0$ all passed within `atol=1e-15`; off-wall thermal normal gradient at $y=0.25$ matched SymPy $\partial T_{\mathrm{wall}} / \partial y$ within `rtol=1e-13`.
- Rectangular far-field (`left`, `bottom` classified inflow; `right`, `top` classified outflow at $\alpha=10^\circ$): inflow targets passed (`atol=1e-14`), and outflow AD normal derivatives (`dudn, dvdn, dTdn`) matched SymPy analytical normal derivatives (`rtol=1e-12, atol=1e-12`).

---

## 4. Multi-Resolution Grid-Refinement Results ([`test_mms_convergence.py`](../tests/mms/test_mms_convergence.py))

Evaluated across four uniformly refined grids over $[0.1, 1.1] \times [0.0, 0.8]\ \mathrm{m}$:

### 4.1 Pointwise Strong-Form PyTorch AD Errors vs. SymPy Oracle
Because analytical PyTorch AD differentiates exact coordinate expressions pointwise without finite-difference truncation error, errors sit uniformly at **IEEE `float64` machine precision** regardless of grid spacing:

| Grid | Continuity `rel_l2` (`max_abs`) | X-Momentum `rel_l2` (`max_abs`) | Y-Momentum `rel_l2` (`max_abs`) | Total Energy `rel_l2` (`max_abs`) |
|---|---|---|---|---|
| `17 × 17` | `1.359e-16` (`1.421e-14`) | `1.989e-16` (`3.638e-12`) | `1.684e-16` (`1.819e-12`) | `1.414e-15` (`3.725e-08`) |
| `33 × 33` | `1.405e-16` (`2.132e-14`) | `1.958e-16` (`3.638e-12`) | `1.546e-16` (`1.819e-12`) | `1.411e-15` (`3.725e-08`) |
| `65 × 65` | `1.427e-16` (`2.132e-14`) | `2.016e-16` (`4.547e-12`) | `1.614e-16` (`2.728e-12`) | `1.412e-15` (`4.098e-08`) |
| `129 × 129` | `1.401e-16` (`2.132e-14`) | `2.020e-16` (`4.547e-12`) | `1.617e-16` (`2.728e-12`) | `1.417e-15` (`4.098e-08`) |

### 4.2 Grid-Refinement Convergence of Discrete Comparators Against PyTorch AD
Comparing 2nd-order central finite-difference (FD) flux divergence and 2D trapezoidal Gauss divergence integrals directly against PyTorch AD residuals across mesh refinement confirms monotonic $\mathcal{O}(h^2)$ asymptotic decay:

| Benchmark | Grid | `max_abs` | `mean_abs` | `rel_l2` (or `abs_imbalance`) | Observed Rate $p$ |
|---|---|---:|---:|---:|---:|
| **Central FD vs AD (`mom_x`)** | `17 × 17` | `1.9896e+01` | `9.3507e+00` | `2.3398e-03` | — |
| | `33 × 33` | `5.2065e+00` | `2.3882e+00` | `5.8833e-04` | **`1.992`** |
| | `65 × 65` | `1.3298e+00` | `6.0300e-01` | `1.4743e-04` | **`1.997`** |
| | `129 × 129` | `3.3575e-01` | `1.5147e-01` | `3.6898e-05` | **`1.998`** |
| **Central FD vs AD (`energy`)** | `17 × 17` | `4.8578e+04` | `1.8005e+04` | `2.5893e-03` | — |
| | `33 × 33` | `1.2172e+04` | `4.5373e+03` | `6.4783e-04` | **`1.999`** |
| | `65 × 65` | `3.0449e+03` | `1.1394e+03` | `1.6198e-04` | **`2.000`** |
| | `129 × 129` | `7.6126e+02` | `2.8540e+02` | `4.0496e-05` | **`2.000`** |
| **Gauss Integral Balance (`cont`)** | `17 × 17` | — | — | `1.3761e-02` | — |
| | `33 × 33` | — | — | `3.4412e-03` | **`2.000`** |
| | `65 × 65` | — | — | `8.6037e-04` | **`2.000`** |
| | `129 × 129` | — | — | `2.1510e-04` | **`2.000`** |

*(Here $p \approx 2.00$ measures the expected 2nd-order spatial truncation error of the discrete FD/trapezoidal quadrature operators converging toward the exact PyTorch AD continuous operator.)*

---

## 5. Execution Command, Failures & Limitations

- **Command executed:**
  ```powershell
  C:\Python314\python.exe -m pytest tests/mms -v -s
  ```
- **Observed Result:** **`15 passed in 25.67s`** (`0` failed, `0` skipped).
- **Limitations & Unresolved Items:**
  - Complete SA transport MMS (`curvature-correction? = #t` $f_{r1}$, positivity limiter, $f_{t2}$) was **not** run because those Fluent implementation terms remain unresolved.
  - Analytical manufactured fields are infinitely smooth; shock discontinuities or sub-nanometer boundary-layer aspect-ratio numerical conditioning (`float32` vs `float64`) are deferred to Task 10 & ablation studies.

---

## 6. Component Verdicts

| Component | Verdict | Rationale |
|---|---|---|
| Analytical Derivatives (1st, 2nd, Mixed, Divergence) | **PASS** | `rel_err < 1e-12` vs independent SymPy oracle. |
| Continuity MMS (SI & Nondim) | **PASS** | `rel_l2 ~ 1.4e-16` across all 4 grids; exact dimensionless scaling verified. |
| X/Y Momentum MMS (Convective, Pressure, Viscous, Stokes) | **PASS** | All decomposed terms & totals match SymPy (`rel_l2 ~ 1.6e-16..2.0e-16`), FD $\mathcal{O}(h^2)$ rate `1.992–1.998`. |
| Total Energy MMS (Enthalpy, Fluxes, Dissipation) | **PASS (WITH CAVEAT)** | Matches SymPy (`rel_l2 ~ 1.4e-15`), FD $\mathcal{O}(h^2)$ rate `2.000`; Fluent `.cas` UI toggle caveat preserved. |
| SA Algebraic Closure & Gradients ($\chi, f_{v1}, \mu_t$) | **PASS** | Values & AD spatial gradients match SymPy (`rtol <= 1e-12`). |
| Manufactured Wall & Far-Field Boundary Operators | **PASS** | Wall Dirichlet/Neumann & outflow normal gradients verified against SymPy. |
| Full SA Transport Equation MMS | **INCONCLUSIVE** | Intentionally deferred pending $f_{r1}$ curvature-correction & production-limiter resolution. |
