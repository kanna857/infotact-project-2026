# AeroTwin M5 — Independent Interface Sign-Convention Audit Report

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Scope:** Independent first-principles audit of `src/coupling/` normal orientation, Fourier heat-flux continuity, and convective Robin boundary-condition sign conventions (`NO TRAINING`, `NO SEALED TEST-SET ACCESS`, `NO REAL TURBINE CLAIM`).  
**Active Workspace:** `c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main` *(requested path `C:\Users\padma\OneDrive\Desktop\INFOTECH` absent on host)*  
**Audit Date:** `2026-12-14` (`Python 3.13.3`, `torch==2.10.0+cpu`, `sympy`)

---

## 1. Executive Verdict

1. **Fourier Heat-Flux Continuity & Normal Orientation (`config.py`, `interface.py`, `heat_flux.py:compute_normal_heat_flux`, `coupling_residuals.py`, `coupling_losses.py`):** **VERIFIED CORRECT** as originally written. Both `solid_to_fluid` and `fluid_outward_opposing` normal conventions produce exact energy conservation ($q_{f,n} - q_{s,n} = 0$) across all three thermal regimes.
2. **Convective Robin Fluid-Wall Boundary Condition (`heat_flux.py:non_adiabatic_fluid_wall_residual`):** **SIGN DEFECT IDENTIFIED AND CORRECTED.** Before the correction, `heat_flux.py:306` computed `q_target = h_val * (t_ref - t_flat)` ($h_{\mathrm{conv}}(T_\infty - T_w)$) instead of `h_val * (t_flat - t_ref)` ($h_{\mathrm{conv}}(T_w - T_\infty)$) along the canonical `solid_to_fluid` normal $\mathbf{n}_\Gamma$. On a physically consistent 1D analytical thermal boundary layer, this produced a $\mp 2,000\ \mathrm{W/m^2}$ residual (`total_loss = 4.0`) whenever $T_w \neq T_\infty$. After correcting line 306 and its accompanying docstring/reports, all residuals vanish to IEEE 754 `float64` machine precision (`< 1e-12`).

---

## 2. Independent First-Principles Sign Derivation

Consider a solid domain $\Omega_{\mathrm{solid}} = \{z \le 0\}$ and a fluid domain $\Omega_{\mathrm{fluid}} = \{z \ge 0\}$ separated by interface $\Gamma = \{z = 0\}$:
- **Canonical normal (`solid_to_fluid`):** $\mathbf{n}_\Gamma = +\hat{\mathbf{z}}$ (pointing from solid into fluid).
- **Fluid-outward normal (`fluid_outward_opposing`):** $\mathbf{n}_{f,\mathrm{out}} = -\hat{\mathbf{z}} = -\mathbf{n}_\Gamma$ (pointing out of fluid into solid).

### 2.1 Fourier Heat-Flux Continuity ($\mathbf{q} = -k \nabla T$)
- Fourier's law gives $\mathbf{q}_s = -k_s \nabla T_s$ and $\mathbf{q}_f = -k_{\mathrm{eff}} \nabla T_f$.
- Projecting onto the **common** canonical normal $\mathbf{n}_\Gamma$:
  $$q_{s,n} = \mathbf{q}_s \cdot \mathbf{n}_\Gamma = -k_s(\nabla T_s \cdot \mathbf{n}_\Gamma), \qquad q_{f,n} = \mathbf{q}_f \cdot \mathbf{n}_\Gamma = -k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma)$$
  - Positive $q_n > 0$ means heat flows **from solid into fluid** ($+\mathbf{n}_\Gamma$).
  - Negative $q_n < 0$ means heat flows **from fluid into solid** ($-\mathbf{n}_\Gamma$).
- Energy conservation requires $q_{f,n} = q_{s,n}$ (equivalently, using domain-outward normals $\mathbf{n}_{s,\mathrm{out}} = +\mathbf{n}_\Gamma$ and $\mathbf{n}_{f,\mathrm{out}} = -\mathbf{n}_\Gamma$, outgoing fluxes sum to zero: $q_{\mathrm{out},s} + q_{\mathrm{out},f} = 0$).

### 2.2 Convective Robin Boundary Condition
Let a fluid film at bulk/ambient reference temperature $T_\infty = T_{\mathrm{conv,ref}}$ exchange convective heat with the wall at $T_w = T_f|_{\Gamma}$ with $h_{\mathrm{conv}} \ge 0$:
- When **wall/solid is hotter than fluid** ($T_w > T_\infty$), heat flows from wall into fluid ($+\mathbf{n}_\Gamma$), so $q_{f,n} = +h_{\mathrm{conv}}(T_w - T_\infty) > 0$.
- When **fluid is hotter than solid** ($T_\infty > T_w$), heat flows from fluid into solid ($-\mathbf{n}_\Gamma$), so $q_{f,n} = -h_{\mathrm{conv}}(T_\infty - T_w) = +h_{\mathrm{conv}}(T_w - T_\infty) < 0$.
- When **equal temperatures** ($T_w = T_\infty$), $q_{f,n} = 0$.

Therefore, under canonical `solid_to_fluid` orientation $\mathbf{n}_\Gamma$ (to which `non_adiabatic_fluid_wall_residual` converts both `solid_to_fluid` and `fluid_outward_opposing` inputs via `compute_normal_heat_flux` $\to$ `orient_normals_solid_to_fluid`):
$$-k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma) = h_{\mathrm{conv}}\,(T_f - T_{\mathrm{conv,ref}})$$
In fluid-outward normal $\mathbf{n}_{f,\mathrm{out}} = -\mathbf{n}_\Gamma$, negating both sides gives $-k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_{f,\mathrm{out}}) = h_{\mathrm{conv}}(T_{\mathrm{conv,ref}} - T_f)$, which is mathematically identical.

---

## 3. 1D Analytical Fluid–Solid Heat-Transfer Example

Let $k_f = 0.05\ \mathrm{W/(m\cdot K)}$, $k_s = 1.50\ \mathrm{W/(m\cdot K)}$, $h_{\mathrm{conv}} = 25.0\ \mathrm{W/(m^2\cdot K)}$, boundary-layer length scale $\delta = k_f / h_{\mathrm{conv}} = 0.002\ \mathrm{m}$:
$$T_f(z) = T_\infty + (T_w - T_\infty)\,e^{-z/\delta} \quad (z \ge 0), \qquad T_s(z) = T_w - \frac{q_{\mathrm{s2f}}}{k_s} z \quad (z \le 0)$$
where $q_{\mathrm{s2f}} = h_{\mathrm{conv}}(T_w - T_\infty)$. At $z = 0$:
$$T_f(0) = T_s(0) = T_w, \qquad \frac{\partial T_f}{\partial z}\Big|_{0} = -\frac{T_w - T_\infty}{\delta}, \qquad q_{f,n} = -k_f \frac{\partial T_f}{\partial z}\Big|_{0} = h_{\mathrm{conv}}(T_w - T_\infty) = q_{s,n}$$

### Pre-Fix vs. Post-Fix Comparison (`heat_flux.py`, `coupling_residuals.py`, `coupling_losses.py`)

| Physical Regime | $T_w$ [K] | $T_\infty$ [K] | Expected $q_{\mathrm{s2f}}$ [$\mathrm{W/m^2}$] & Direction | `heat_flux.py` $q_{f,n}, q_{s,n}$ | Pre-Fix Robin Residual (s2f & fout) | Post-Fix Robin Residual (s2f & fout) | Post-Fix `CouplingLossEvaluator` Total Loss |
|---|---:|---:|---|---:|---:|---:|---:|
| **1. Fluid hotter than solid** | `300` | `340` | `-1000.0` (fluid $\to$ solid, $-\mathbf{n}_\Gamma$) | `-1000.0`, `-1000.0` | `-2000.0` (`loss=4.0`) | `0.0` (`< 1e-12`) | `0.0` (`< 1e-24`) |
| **2. Solid hotter than fluid** | `340` | `300` | `+1000.0` (solid $\to$ fluid, $+\mathbf{n}_\Gamma$) | `+1000.0`, `+1000.0` | `+2000.0` (`loss=4.0`) | `0.0` (`< 1e-12`) | `0.0` (`< 1e-24`) |
| **3. Equal fluid & wall temp** | `300` | `300` | `0.0` (equilibrium) | `0.0`, `0.0` | `0.0` | `0.0` (`< 1e-12`) | `0.0` (`< 1e-24`) |

---

## 4. SymPy Verification & New Audit Tests

1. **SymPy Independent Oracle (`_sympy_1d_conjugate_robin_oracle`):** Symbolically verifies `T_f(0) - T_s(0) == 0`, `q_f_n - q_s_n == 0`, `q_f_n - h*(T_w - T_inf) == 0` (under $\mathbf{n}_\Gamma$), and `q_f_fout - h*(T_inf - T_w) == 0` (under $\mathbf{n}_{f,\mathrm{out}}$).
2. **New Audit Test File Added:** [test_coupling_sign_convention_audit.py](../../tests/coupling/test_coupling_sign_convention_audit.py) (4 tests: 3 parametrized physical thermal regimes across `heat_flux.py`, `coupling_residuals.py`, and `coupling_losses.py` under both `solid_to_fluid` and `fluid_outward_opposing` conventions, plus 1 deliberate wrong-normal test confirming a `2 * q_n` conservation error).
3. **Suite Result (After Final Edit):**
   - Command: `python -m pytest tests/coupling -v --tb=short`
   - Result: **17 passed in 12.76s** (`EXIT=0`, 0 warnings, 0 skipped).

---

## 5. Corrections Applied

1. [heat_flux.py](../../src/coupling/heat_flux.py#L236-L241) & [heat_flux.py](../../src/coupling/heat_flux.py#L306-L310): Corrected `q_target = h_val * (t_ref - t_flat)` $\to$ `q_target = h_val * (t_flat - t_ref)` and updated the docstring explanation for `solid_to_fluid` normal orientation.
2. [test_coupling_continuity_and_flux.py](../../tests/coupling/test_coupling_continuity_and_flux.py#L88-L91): Corrected the physically contradictory test target `T_conv_ref_K=315.0` $\to$ `305.0` where `T_fluid` decreased away from the `310 K` wall (wall hotter than fluid).
3. [m5_interface_formulation.md](../../research/coupling/m5_interface_formulation.md#L46-L48) & [m5_coupling_foundation_report.md](m5_coupling_foundation_report.md#L49): Synchronized the convective Robin equation sign to $-k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma) - h_{\mathrm{conv}}(T_f - T_{\mathrm{conv,ref}}) = 0$.
