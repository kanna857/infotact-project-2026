# AeroTwin – Experimental Design & Multi-Condition Research Plan

> **Status:** Proposed experimental design (future work). Only the **Baseline** CFD dataset (`M = 0.3, AoA = 10°`) currently exists; Cases 2–6 are planned simulations and have **not** been executed yet. No PINN training has started.

---

## 1. Baseline Operating Condition (Existing Dataset)

- **Case ID:** `Baseline` (`NACA_0012_M03_AoA10_static_C0435`)
- **Geometry:** 2D NACA 0012 airfoil (`c = 0.435 m`)
- **Freestream Mach Number ($M_\infty$):** `0.3`
- **Angle of Attack ($\alpha$):** `10°`
- **Reference Reynolds Number ($\text{Re}_c$):** $\approx 3.04 \times 10^6$ (from $\rho_{\text{ref}} = 1.2257\ \text{kg/m}^3$, $V_{\text{ref}} = 102.0225\ \text{m/s}$, $c = 0.435\ \text{m}$, $\mu_{\text{ref}} = 1.7894\times 10^{-5}\ \text{Pa}\cdot\text{s}$)
- **Physical Model:** Steady, compressible RANS with energy equation enabled, ideal-gas air, and Spalart–Allmaras turbulence model
- **Cell Count:** `593,208` verified cell centroids (`datasets/processed/naca0012_cell_data.csv`)

---

## 2. Proposed Parameter Matrix (Future CFD Simulations)

To evaluate parametric learning and generalization across **angles of attack ($\alpha$)**, **freestream Mach numbers ($M_\infty$)**, and (where suitable and available) **Reynolds numbers ($\text{Re}_c$)**, the following simulation matrix is proposed:

| Case | Status | Mach Number ($M_\infty$) | Angle of Attack ($\alpha$) | Physical Role in Study |
|---|---|---:|---:|---|
| **Baseline** | **Available** (existing) | `0.3` | `10°` | Reference compressible turbulent case (`593,208` cells) |
| **Case 2** | Proposed (not run) | `0.3` | `0°` | Symmetric zero-lift baseline at $M_\infty = 0.3$ |
| **Case 3** | Proposed (not run) | `0.3` | `5°` | Moderate positive incidence interpolation point |
| **Case 4** | Proposed (not run) | `0.3` | `15°` | High-angle regime near stall / boundary-layer separation |
| **Case 5** | Proposed (not run) | `0.2` | `10°` | Lower compressibility regime at fixed $\alpha = 10^\circ$ |
| **Case 6** | Proposed (not run) | `0.4` | `10°` | Higher subsonic/transonic compressibility regime at fixed $\alpha = 10^\circ$ |

### Reynolds Number Extension (Conditional Future Scope)
- Reynolds-number ($\text{Re}_c$) variation is documented as an **additional future research dimension**, not an existing or completed experiment. Do not assume or fabricate Reynolds numbers for unexecuted cases.
- Where suitable and available, future cases may vary $\text{Re}_c$ independently (e.g., via adjusted freestream pressure, temperature, or reference chord) to decouple viscous Reynolds scaling from Mach compressibility effects.
- **Mandatory Verification for Each Proposed Simulation:** Every proposed case (`Cases 2–6` and any cross-combination or Reynolds-number case) requires:
  1. Verification of physically suitable freestream conditions.
  2. Consistent geometry and reference quantities.
  3. Appropriate Reynolds-number specification.
  4. Mesh quality assessment (including wall $y^+$ suitability at high AoA / Mach).
  5. Boundary-condition verification.
  6. Solver convergence assessment (iterative CFD residuals and steady/unsteady behavior).
  7. Force coefficient and flow-field plausibility checks.

---

## 3. Experimental Suites

1. **Experiment Group A — Tier 1 Same-Condition Spatial Evaluation (`Baseline` only):**
   - Evaluate spatially separated train, validation, and test regions from `Baseline` (`M = 0.3, AoA = 10°`), comparing data-only NN vs. hybrid compressible-RANS PINN.
   - Because neighboring CFD cells are spatially correlated, Tier 1 measures same-condition spatial reconstruction only and **cannot** be claimed as unseen-condition generalization.
2. **Experiment Group B — Tier 2 Angle-of-Attack Generalization (`Baseline`, `Case 2`, `Case 3`, `Case 4` — future):**
   - Hold out a complete unseen $\alpha$ simulation from both training and validation.
3. **Experiment Group C — Tier 3 Mach-Number Generalization (`Baseline`, `Case 5`, `Case 6` — future):**
   - Hold out a complete unseen $M_\infty$ simulation from both training and validation. *(Note: `Baseline M = 0.3` cannot be treated as unseen if included in training; valid splits require Cases 5 and 6 to be completed first.)*
4. **Experiment Group D — Tier 4 Jointly Unseen $(M_\infty, \alpha)$ Generalization (future):**
   - Requires additional cross-combination cases (e.g., `(M=0.2, AoA=5°)` or `(M=0.4, AoA=5°)`) beyond Cases 2–6 so a joint $(M_\infty, \alpha)$ test point can be held out completely from training and validation.

---

## 4. Quantitative Evaluation Metrics

All experiments must keep the following three metric categories strictly distinct (never interchangeable):

1. **Prediction Errors Against Reference CFD Data:**
   - `MAE`, `RMSE`, and `Relative L2 error` across predicted fields ($p, u, v, T, \rho, \tilde{\nu}, \mu_t$).
   - Dedicated **Pressure prediction error** ($p$ and surface $C_p$).
   - Dedicated **Velocity prediction error** ($u, v$, and $|V|$).
2. **Physics Residuals Evaluated from Governing Equations (PINN AD):**
   - **Mass conservation residual** ($\mathcal{R}_{\text{cont}}$)
   - **Momentum residuals** ($\mathcal{R}_{\text{mom},x}, \mathcal{R}_{\text{mom},y}$)
   - **Energy residual** ($\mathcal{R}_{\text{energy}}$)
   - *(Plus Spalart–Allmaras residual $\mathcal{R}_{\text{SA}}$ and BC violations.)*
3. **Solver Convergence Residuals from Reference CFD Solver:**
   - Iterative CFD solver residuals tracked separately during CFD data generation to verify reference solution convergence (not a PINN accuracy metric).
4. **Computational Performance:**
   - Measured wall-clock **inference time** vs. reference CFD simulation time under documented hardware.

> **Restriction:** No generalization or speedup claim may be made until these experiments are actually executed and measured against verified reference CFD solutions.
