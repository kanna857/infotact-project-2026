# AeroTwin — Task 14: Final Physics Formulation and Numerical Stability Audit

**Project Root:** `INFOTECH`  
**Audit Date:** December 11, 2026  
**Scope:** Forensic resolution and classification of remaining formulation, solver-flag, boundary-condition, and numerical-stability questions identified across Tasks 1–13 prior to any neural-network architecture or PINN training.  

> **Strict Restrictions Confirmed:**  
> - **No neural-network architecture created** (`src/models/` empty).  
> - **No PINN training or optimization started** (`src/training/`, `results/checkpoints/` empty).  
> - **No CFD simulations executed**; original `.cas`, `.dat`, processed `.csv`, EDA figures, and historical verification reports preserved untouched.

---

## 1. Evidence Reviewed

1. **Raw Fluent Case Scheme Settings (`NACA_0012_M03_AoA10_static_C0435.cas`):** Direct ASCII Scheme extraction of all `nut*`, `curvature*`, `compress/enhanced-numerics*`, `energy/*`, `viscous-energy-dissipation*`, and Zone `12/13/14` boundary keys.
2. **Existing Source & Test Code:** [`src/physics/`](../src/physics/__init__.py), [`src/data/baseline_pipeline.py`](../src/data/baseline_pipeline.py), [`tests/test_integrated_physics_residuals.py`](../tests/test_integrated_physics_residuals.py).
3. **Prior Verification Reports:** Tasks 1–13 reports (`docs/far_field_turbulence_verification.md` through `docs/integrated_physics_residual_validation.md`).
4. **Targeted Stability & Conditioning Diagnostic:** Deterministic reproduction of Task 13's `128` local quadratic patches (`train / val / test`, `seed = 42`, `wall_dist > 1 mm`) plus `sublayer (d < 100 um)` vs `outer (d >= 10 cm)` `float32`/`float64` checks.

---

## 2. Spalart–Allmaras Formulation Audit

### 2.1 Verified Facts vs. Unresolved Fluent Implementation Details
Inspection of `.cas` Scheme variables confirms the exact Fluent `16.2.0` SA setup:
- **Verified Model Constants & Algebraic Closure (`VERIFIED`):**
  - Constants: $C_{b1} = 0.1355$, $C_{b2} = 0.622$, $\sigma_{\tilde{\nu}} = 0.667$, $\kappa = 0.41$, $C_{v1} = 7.1$, $C_{w2} = 0.3$, $C_{w3} = 2.0$, derived $C_{w1} = \frac{C_{b1}}{\kappa^2} + \frac{1+C_{b2}}{\sigma_{\tilde{\nu}}} = 3.237852$.
  - Eddy viscosity closure: $\chi = \rho\tilde{\nu}/\mu_{\mathrm{lam}}$, $f_{v1} = \chi^3 / (\chi^3 + C_{v1}^3)$, $\mu_t = \rho\tilde{\nu}f_{v1}$, verified across `593,208` `.dat` cells (`max rel err = 4.84e-16`) and CSV partitions (`max rel err <= 2.52e-12`).
- **Modified Strain/Vorticity & Production Toggle (`PROVISIONAL` / `INCONCLUSIVE`):**
  - `.cas` sets `(nut-prod-modify? #f)` and `(nut-prod-const 2.)`. When `nut-prod-modify?` is `#f`, Fluent uses standard vorticity magnitude $\Omega = |\partial_x v - \partial_y u|$ (rather than the Dacles–Mariani strain/vorticity blend using `C_prod = 2.`).
  - However, evaluation on `.dat` (`spalart_allmaras_verification.md`) found **`2,348` cells where $\tilde{S}_{\mathrm{raw}} = \Omega + \frac{\tilde{\nu}}{\kappa^2 d^2}f_{v2} \le 0$** and `3,651` cells where $\tilde{S}_{\mathrm{raw}} < 0.3\,\Omega$. Fluent enforces an internal positivity floor (standard Allmaras `max(S_tilde_raw, 0.3*Omega)` or clipped positive branch), whose exact internal threshold is not exported in `.cas`/`.dat`.
- **Curvature Correction `f_r1` (`INCONCLUSIVE` / `BLOCKED`):**
  - `.cas` explicitly activates `(curvature-correction? #t)` with `(curvature-correction-coefficient 1.)`.
  - In Spalart–Shur / Fluent theory, $f_{r1}$ multiplies production $G_\nu = C_{b1}\rho\tilde{S}\tilde{\nu}\,f_{r1}$ and requires the Lagrangian substantial derivative $D S_{ij}/Dt = (\mathbf{u}\cdot\nabla) S_{ij}$, introducing **third-order spatial velocity derivatives** in continuous strong-form AD and requiring unstored gradient/rotation-frame conventions. Neither `f_r1` nor interior face `SV_NUT` limiters are exported in `.dat`, leaving reconstructed FV SA residuals inconclusive (`RMS = 83.92` in `d > 1 mm`).
- **Trip Term `f_t2` & Compressibility Modification:**
  - `(turb-compress-mod? #f)` is **`VERIFIED`** (`False` — no compressibility destruction term).
  - `(nut/damping? #t)`, `(nut/enh-wall-treatment? #t)`, and `(nut/wall-value? #t)` are enabled, while **no explicit `ft2` parameter appears in `.cas`**, leaving `f_t2` behavior near very low $\chi$ **`INCONCLUSIVE`**.
- **Wall Damping & Destruction Consistency:**
  - Verified $\tilde{\nu} = 0$ on all `1,356` wall faces and exact geometric wall distance (`r = 0.999999999999999`). The algebraic closure `sa_eddy_viscosity` is fully consistent with steady compressible RANS momentum and energy equations whenever $\tilde{\nu}$ is supervised from CFD data and damped cleanly to $0$ at walls (`sa_wall_damping_ansatz`).

**Decision for Baseline Prototype:** Keep **algebraic SA closure (`mu_t`) `VERIFIED` & active**, and keep the **full SA transport PDE (`enable_sa_transport=True`) `BLOCKED`** (disabled in Stage 1 prototype).

---

## 3. Energy Equation Audit

### 3.1 Explaining Fluent `.cas` Solver Flag Discrepancy
Inspection of all `energy/*` and `compress/enhanced-numerics/*` Scheme flags in `.cas` resolves why `.dat` satisfies Total Enthalpy $H = c_p T + \frac{1}{2}(u^2+v^2)$ despite `(energy/kinetic? #f)` and `(energy/pressure-work? #f)`:

- `.cas` explicitly records **`(rf-energy? . #t)`**, **`(energy/conservative-form? #t)`**, **`(viscous-energy-dissipation? #t)`**, **`(compress/enhanced-numerics/on? #t)`**, and **`(compress/enhanced-numerics/enthalpy/correct-ke? #t)`** alongside `(cpld/reporting-add-wall-dissipation-flux? #t)` and `(reference-enthalpy 295056.1359618185)` ($= c_p(288) + \frac{1}{2}(102.0225)^2$).
- Thus, `(energy/kinetic? #f)` and `(energy/pressure-work? #f)` reflect legacy/segregated UI toggles superseded by Fluent's active coupled compressible enhanced-numerics solver (`flow/scheme 24`). We do **not** silently reinterpret those UI flags; both the raw Scheme settings and the empirical `.dat` proof (`6,413×` tighter FV residual than static-enthalpy-only in `d > 1 mm`: `1.36e-7` vs `8.70e-4`, plus global far-field convective + `SV_HEAT_FLUX` balance to `-4.77e-7 W/m`) are documented side by side.
- **Thermal Properties:** Constant $c_p = 1006.43\ \mathrm{J/(kg\cdot K)}$ (`SV_H = c_p T` to `6.60e-16`), constant $k_{\mathrm{lam}} = 0.0242\ \mathrm{W/(m\cdot K)}$ (`Pr_ref = 0.74418`), $\mathrm{Pr}_t = 0.85$, Sutherland $\mu_{\mathrm{lam}}(T)$ (`max rel err = 6.75e-8`), and $k_{\mathrm{eff}} = k_{\mathrm{lam}} + c_p \mu_t / \mathrm{Pr}_t$ are **`VERIFIED`**.
- **Continuum vs. Solver `3302` Residual:** The continuum conservative total-energy equation
  $$\nabla \cdot (\rho \mathbf{u} H) = \nabla \cdot (k_{\mathrm{eff}}\nabla T) + \nabla \cdot (\boldsymbol{\tau}_{\mathrm{eff}} \cdot \mathbf{u})$$
  is **`PROVISIONAL`** (verified mathematically by SymPy MMS `rel_l2 = 1.41e-15` and closely satisfied across smooth CFD cells `1.36e-7`), while exact equivalence to Fluent's iterative `3302` `energy` residual (`0.06978` final ratio) remains **`INCONCLUSIVE`**. Safe for baseline prototype use while retaining a future ablation note against static-enthalpy variants.

---

## 4. Boundary Conditions Audit (Prescribed vs. Empirical Targets)

| Boundary Zone | Mathematically Prescribed BCs (`.cas` Rules) | Empirical `.dat` Targets & Caveats | Audit Status |
|---|---|---|---|
| **Airfoil Walls (`Zones 12, 13`, `1,356` faces)** | No-slip $(u, v) = (0, 0)$, SA wall $\tilde{\nu} = 0$, adiabatic heat flux `thermal-bc = 1`, `q = 0` ($\nabla T \cdot \mathbf{n} = 0$). `.cas` `(t . 300)` is an inactive placeholder. | `SV_FLUX = 0`, `SV_NUT = 0`, `SV_HEAT_FLUX < 3e-10 W/m`, recovery `SV_T in [286.12, 293.35] K` (never 300 K). | **`VERIFIED`** |
| **Far-Field Inflow (`Zone 14`, `1,776` faces, $\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\mathrm{out}} < 0$)** | Characteristic non-reflecting `pressure-far-field`: freestream $M_\infty = 0.3, \alpha = 10^\circ, p_\infty = 101,325\ \mathrm{Pa}, T_\infty = 288\ \mathrm{K}$ (`ke-spec = 3`, `ratio = 10`). | `.dat` `SV_NUT = 4.7907e-4 m²/s` (matches `.cas` `nut/default = 0.0004790715`, NOT `1e-4` or `1.76e-4`). Upstream origin of `nut/default` from `-00400.dat` import is unknown; `SV_P/U/V/T` vary by ~0.01% due to Riemann invariants. | **`PROVISIONAL`** (Empirical target **`VERIFIED`**; `.cas` origin **`INCONCLUSIVE`**) |
| **Far-Field Outflow (`Zone 14`, `1,082` faces, $\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\mathrm{out}} \ge 0$)** | Characteristic Riemann outflow: weak far-field $p \approx p_\infty$, advected $(u, v, T, \tilde{\nu})$ extrapolated via zero normal gradient ($\nabla \phi \cdot \mathbf{n} = 0$); `NaN`-masked in Dirichlet target vectors. | `87` wake-exit faces (`x = 65.25 m, y ~ 11.5 m`) carry wake `SV_NUT` up to `1.4834e-2 m²/s`; clamping outflow $\tilde{\nu}$ to freestream is invalid. | **`VERIFIED`** (for Baseline wake-preserving treatment) |

---

## 5. Numerical Stability Investigation (`3.58e4` Local-Patch RMSE Root Cause)

### 5.1 Exact Root Cause in `tests/test_integrated_physics_residuals.py`
Reproducing the exact `128` smooth (`wall_dist > 1 mm`) evaluation centers per split (`seed = 42`) with neighborhood SVD analysis proves that the **`r_momx_nd RMSE = 3.577e4`** (`coord_grad max = 1.579e14`) reported in Task 13 comes **entirely from two collinear C-grid trailing-edge wake-seam patches**, not from `src/physics/` AD instability:

| Split | `r_momx_nd` Median | `r_momx_nd` P95 | `r_momx_nd` RMSE | `cond_A` Median | `cond_A` Max | Top Extreme Patch Cell & Geometry |
|---|---:|---:|---:|---:|---:|---|
| **`train`** | `1.185e-03` | `0.352` | **`35,765.15`** | `6.75` | `6.37e+11` | **Cell `204154`** `(x=0.4402, y=0.00036 m, d=5.19 mm, h=1.25e-4 m)`: **`geom_AR = 2,313.5`**, **`cond_A = 5.34e+07`**, `|r_momx|=3.32e+05`, `|grad|=1.58e+14`. **Cell `203649`** `(x=0.4405, y=0.00040 m)`: **`geom_AR = 2,189.2`**, **`cond_A = 5.60e+07`**, `|r_momx|=2.31e+05`, `|grad|=2.47e+13`. Next highest in `train`: `|r_momx| = 27.97`. |
| **`val`** | `4.988e-04` | `0.557` | `2.536` | `7.08` | `6.69e+11` | Cell `286043` (`x=1.73, y=2.77 m`): `cond_A = 5.94e+07`, `|r_momx|=27.73`. Outer ray cell `293101`: `geom_AR = 2.72e+05`, `cond_A = 6.69e+11`, `|grad|=1,963.6`. |
| **`test`** | `5.085e-04` | `0.266` | `0.257` | `6.95` | `1.81e+12` | Cell `81785` (`x=1.10, y=-2.17 m`): `geom_AR = 3.17e+05`, `cond_A = 8.80e+11`, `|r_momx|=2.05`, `|grad|=5,495.2`. |

**Mechanism:** Around `x = 0.440 m, y = 0.0004 m` (immediately downstream of the sharp trailing edge at `c = 0.435 m`), wake-normal cell thickness is sub-micrometer while chordwise spacing is `~1e-4 m`. Picking the `24` nearest isotropic Euclidean neighbors selects cells clustered nearly along two parallel horizontal lines (`geom_AR > 2,100`), making the 6-column quadratic Vandermonde system $A$ nearly singular (`cond_A > 5e7`) and blowing up fitted quadratic curvatures divided by `h_patch = 1.25e-4 m`. We intentionally **do not delete these cells or alter Task 13 metrics**; instead, this proves that **future PINNs must differentiate smooth continuous coordinates directly via autograd rather than isotropic discrete mesh patches**.

### 5.2 Near-Wall `float32` vs. `float64` Sensitivity
Evaluating `sa_eddy_viscosity` and `wall_dist` rounding on `2,048`-cell stratified batches:
- **Sublayer (`d < 100 um`, `57,369` cells down to `8.07e-10 m`):** `wdist_f32_max_rel = 5.750e-08` (when cast from precomputed `float64` distance; **never** compute $d$ from raw `float32` coordinates near $d \sim 10^{-10}\ \text{m}$!), `mu_t` `f32` vs `f64` `rel_l2 = 1.024e-07`.
- **Outer field (`d >= 10 cm`, `280,305` cells up to `85.89 m`):** `wdist_f32_max_rel = 5.902e-08`, `mu_t` `f32` vs `f64` `rel_l2 = 5.830e-08`.
- **Guideline:** Precompute `wall_dist` in `float64`, validate AD PDE residuals in `float64`, and safeguard collocation sampling near the sub-nanometer trailing/wall corner against `(nu_tilde / d)^2` spikes when $\tilde{\nu} \to 0$ is enforced via `sa_wall_damping_ansatz`.

---

## 6. Consolidated Implementation Decisions

| Issue / Component | Formal Status | Safe for Baseline Prototype? | Mandatory Limitations to Disclose |
|---|---|---|---|
| **Nondimensionalization, EOS & Transport** (`c, U_inf, R, gamma_thermo, Sutherland, k_eff`) | **`VERIFIED`** | **Yes** | Single-condition `M=0.3, AoA=10°` only; `gamma_thermo=1.39900` vs `.cas` `1.4`; multi-condition scaling untested. |
| **Compressible Continuity & Momentum AD Operators** | **`VERIFIED`** | **Yes** | Exact Fluent native `3302` residual equivalence (`continuity = 0.2464`) not claimed. |
| **Total-Energy AD Operator** ($\nabla\cdot(\rho\mathbf{u}H) = \dots$) | **`PROVISIONAL`** | **Yes (with caveat)** | Legacy UI flags `(energy/kinetic? #f)`/`(energy/pressure-work? #f)` overridden by active `compress/enhanced-numerics/enthalpy/correct-ke? #t`; native `3302` energy ratio `0.0698`. |
| **SA Algebraic Closure** ($\chi, f_{v1}, \mu_t$) & Wall Ansatz | **`VERIFIED`** | **Yes** | Computes $\mu_t$ cleanly when $\tilde{\nu}$ is data-supervised + wall-damped; does not validate SA PDE transport. |
| **SA Curvature Correction (`f_r1`), $\tilde{S}$ Limiter, `f_t2` & Full SA PDE** | **`INCONCLUSIVE` / `BLOCKED`** | **No (`BLOCKED`)** | `curvature-correction? = #t` ($f_{r1}$), internal $\tilde{S} \le 0$ limiter (`2,348` cells), and `f_t2` unverified; keep `enable_sa_transport=False`. |
| **Geometric Wall Distance** (`float64` `cKDTree` + point-to-segment) | **`VERIFIED`** | **Yes** | Must precompute in `float64` (separate from SA) to avoid `float32` sub-nanometer coordinate cancellation. |
| **Wall BCs** (no-slip, adiabatic $q_n=0$, $\tilde{\nu}=0$) & **Outflow Wake Policy** | **`VERIFIED`** | **Yes** | Do not apply inactive `.cas` `t=300 K` or clamp outflow $\tilde{\nu}$ to freestream; filter `NaN` outflow targets before subtraction. |
| **Far-Field Inflow SA Value** ($\tilde{\nu}_{\mathrm{in}} = 4.7907\times 10^{-4}\ \mathrm{m^2/s}$) | **`PROVISIONAL`** | **Yes (`Baseline`)** | Matches `.dat` & `nut/default`, but `.cas` derivation vs `turb-viscosity-ratio = 10` (`1.76e-4`) remains `INCONCLUSIVE` for future cases. |
| **Tier 1 Buffered Spatial Split & Train-Only Scalers** | **`VERIFIED`** | **Yes (Tier 1 only)** | Single-condition spatial evaluation cannot demonstrate unseen-Mach/AoA generalization; Tiers `2–4` **`BLOCKED`** pending `Cases 2–6`. |
| **Local Isotropic KNN Patch Residuals & `float32` Sublayer AD** | **`PROVISIONAL`** | **Yes (with safeguards)** | Task 13 `3.58e4` RMSE caused by collinear C-grid trailing-edge KNN patches (`cond_A > 5e7`), not AD code; use continuous AD + `float64` verification checks. |
| **CPU Execution Environment vs. CUDA GPU Acceleration** | **`VERIFIED` (CPU) / `NOT VERIFIED` (GPU)** | **CPU Yes; CUDA Blocked** | Host runs `torch==2.13.0+cpu` with Intel Iris Xe only; CUDA & missing `pyvista/vtk/plotly/mlflow` unverified. |

---

## 7. Baseline Prototype Readiness Verdict

**Verdict: `READY FOR STAGE 1 BASELINE PROTOTYPE ARCHITECTURE DESIGN` (Strictly Scoped)**

1. **Cleared Scope for Next Engineering Milestone:** Designing a deterministic, Tier 1 (`M = 0.3, AoA = 10°`, CPU-validated `float64`/`float32`) hybrid CFD+PINN prototype that:
   - Predicts smooth dimensionless primitive + turbulence fields $(\hat{u}^*, \hat{v}^*, \hat{p}'^*, \hat{T}'^*, \hat{\tilde{\nu}}^*)$ with $C^\infty$ positivity & SA wall-vanishing ansatz;
   - Computes $\hat{\rho}^*$ via exact Ideal Gas EOS, $\hat{\mu}_{\mathrm{lam}}$ via Sutherland, $\hat{\mu}_t$ via verified SA closure, and $\hat{k}_{\mathrm{eff}}$ via constant $k_{\mathrm{lam}}$ + $\mathrm{Pr}_t$;
   - Enforces CFD data loss $\mathcal{L}_{\mathrm{data}}$ (strictly on `train` split), verified wall & inflow/outflow BCs, continuity, X/Y momentum, and provisional Total Energy residuals.
2. **Explicitly Remains Out-of-Bounds / Blocked Until Resolved Separately:**
   - Enabling `enable_sa_transport=True` (full SA transport PDE loss);
   - Claiming unseen operating-condition generalization (`Tiers 2–4`) before `Cases 2–6` exist;
   - Claiming CUDA GPU acceleration or Fluent native discrete solver residual equivalence.
