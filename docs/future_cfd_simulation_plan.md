# AeroTwin – Future CFD Simulation Plan

> **Status:** Proposed future simulation plan. **Only the Baseline dataset (`M = 0.3, AoA = 10°`) currently exists.** None of Cases 2–6 have been generated or solved yet. Do not assume unexecuted solver convergence or invent Reynolds numbers/results for proposed cases.

---

## 1. Objective

Expand the AeroTwin reference database beyond the single existing baseline (`NACA_0012_M03_AoA10_static_C0435`) to enable multi-condition training and generalization testing across angle of attack ($\alpha$), freestream Mach number ($M_\infty$), and Reynolds number ($\text{Re}_c$, as an additional future research dimension where suitable and available).

---

## 2. Proposed CFD Parameter Matrix (2D NACA 0012, Steady Compressible RANS + SA)

| Case | Mach | AoA | Status | Notes |
|---|---:|---:|---|---|
| **Baseline** | `0.3` | `10°` | **Existing CFD data** | Verified `.cas`/`.dat` (`593,208` cells, `c = 0.435 m`, $p_{\text{ref}} = 101,325\ \text{Pa}$, $T_{\text{ref}} = 288\ \text{K}$, $V_{\text{ref}} = 102.0225\ \text{m/s}$, $\rho_{\text{ref}} = 1.2257\ \text{kg/m}^3$, $\mu_{\text{ref}} = 1.7894\times 10^{-5}\ \text{Pa}\cdot\text{s}$) |
| **Case 2** | `0.3` | `0°` | **Proposed** (not run) | Symmetric zero-incidence reference at $M_\infty = 0.3$ |
| **Case 3** | `0.3` | `5°` | **Proposed** (not run) | Intermediate positive incidence at $M_\infty = 0.3$ |
| **Case 4** | `0.3` | `15°` | **Proposed** (not run) | High-incidence regime; verify steady convergence vs. separation |
| **Case 5** | `0.2` | `10°` | **Proposed** (not run) | Lower-Mach compressibility comparison at $\alpha = 10^\circ$ |
| **Case 6** | `0.4` | `10°` | **Proposed** (not run) | Higher-Mach compressibility / near-transonic check at $\alpha = 10^\circ$ |

### Additional Future Dimensions
- **Reynolds-Number Variation:** Documented as an additional future research dimension (not an already completed experiment) to separate viscous Reynolds scaling from Mach compressibility effects once appropriate freestream pressure/temperature/chord settings are verified.
- **Additional Cross-Combinations:** Because Cases 2–6 vary either $M_\infty$ or $\alpha$ individually around `(0.3, 10°)`, additional cross-combination cases (e.g., `(M=0.2, AoA=5°)` or `(M=0.4, AoA=5°)`) may be required to evaluate **Tier 4** jointly unseen $(M_\infty, \alpha)$ operating conditions cleanly.

---

## 3. Mandatory Verification Requirements for Each Proposed Simulation

Before accepting any proposed simulation into `datasets/raw/` and `datasets/processed/`, each case requires:

1. **Verification of physically suitable freestream conditions** ($p_\infty, T_\infty, M_\infty, \alpha$, gas properties).
2. **Consistent geometry and reference quantities** (NACA 0012 profile, chord $c$, reference area/length/depth).
3. **Appropriate Reynolds-number specification** (computed and recorded explicitly from verified solver inputs, never assumed).
4. **Mesh quality assessment** (cell skewness/orthogonality and boundary-layer $y^+$ adequacy across $\alpha$ and $M_\infty$).
5. **Boundary-condition verification** (no-slip adiabatic/thermal wall settings and far-field inflow/outflow turbulence specifications).
6. **Solver convergence assessment** (documented CFD solver iterative residual history and mass/force monitor stability).
7. **Force coefficient and flow-field plausibility checks** ($C_l, C_d, C_p$, stagnation pressure, and physical bounds).

*(Note: Because ANSYS Fluent is not installed on the current workstation, running Cases 2–6 requires access to Fluent or a cross-validated compressible RANS solver verified against the Baseline Fluent case before mixing datasets.)*
