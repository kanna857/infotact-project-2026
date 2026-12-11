# AeroTwin — Verification Task 7: Physics Residual Unit-Test Framework

**Project Root:** `INFOTECH`  
**Verification Date:** December 10, 2026  
**Framework:** PyTorch `2.13.0+cpu` + `pytest 9.1.1` (Python `3.14.0`)  
**Scope:** Modular implementation and deterministic automated unit verification of verified AeroTwin physics operators. **Note:** Passing software unit tests verifies mathematical and autograd operator correctness on controlled inputs; it does **not** constitute physical CFD validation or solve unresolved Fluent turbulence-transport questions, and no PINN training or MMS verification (Task 8) was started.

---

## 1. Source Documentation Inspected

- [`research/governing_equations.md`](../research/governing_equations.md)
- [`research/boundary_conditions.md`](../research/boundary_conditions.md)
- [`docs/pinn_mathematical_formulation.md`](pinn_mathematical_formulation.md)
- [`docs/physics_loss_design.md`](physics_loss_design.md)
- [`docs/energy_equation_verification.md`](energy_equation_verification.md)
- [`docs/spalart_allmaras_verification.md`](spalart_allmaras_verification.md)
- [`docs/wall_distance_verification.md`](wall_distance_verification.md)
- [`docs/normalization_and_nondimensionalization_verification.md`](normalization_and_nondimensionalization_verification.md)

---

## 2. Implemented Modular Physics Architecture (`src/physics/`)

All physical operators live exclusively in `src/physics/`, decoupled from neural-network architectures (`src/models/`) and training loops (`src/training/`):

| Module | Responsibilities | Verification Basis |
|---|---|---|
| [`__init__.py`](../src/physics/__init__.py) | Unified public exports | — |
| [`nondimensionalization.py`](../src/physics/nondimensionalization.py) | `ReferenceConditions`, `BASELINE_NACA0012` constants, reversible dimensional $\leftrightarrow$ dimensionless transforms (`x, y, u, v, p_gauge, p_abs, T, T_dev, rho, mu, nut`) | Verified in Task 6 ([`normalization_and_nondimensionalization_verification.md`](normalization_and_nondimensionalization_verification.md)) |
| [`thermodynamics.py`](../src/physics/thermodynamics.py) | Ideal gas EOS ($p=\rho R T$, SI and dimensionless), speed of sound $a$, local Mach, static/total enthalpy ($h, H$), smooth $C^\infty$ `softplus` floor guard | Verified in Task 2 & Task 6 |
| [`transport_properties.py`](../src/physics/transport_properties.py) | Sutherland 3-coefficient viscosity ($\mu_0=1.716\times 10^{-5}$, $T_0=273.11\ \text{K}$, $S=110.56\ \text{K}$), $\mu_{\text{eff}}$, $k_{\text{eff}} = k_{\text{lam}} + c_p\mu_t/\text{Pr}_t$, dimensionless diffusion coeff | Verified in Task 2 ([`energy_equation_verification.md`](energy_equation_verification.md)) |
| [`compressible_rans.py`](../src/physics/compressible_rans.py) | Shared `grad_2d` (with constant-tensor guard) & `divergence_2d` AD operators, Stokes-hypothesis viscous stress tensor $\boldsymbol{\tau}_{\text{eff}}$, conservative continuity & X/Y momentum residuals (SI & dimensionless) | Verified in Task 5 & Task 6 |
| [`energy_equation.py`](../src/physics/energy_equation.py) | Decomposed conservative total-energy flux vectors (`convective`, `conductive`, `viscous_work`) and total-energy PDE residual (SI & dimensionless) | Working formulation from Task 2 (with documented `.cas` flags caveat) |
| [`spalart_allmaras.py`](../src/physics/spalart_allmaras.py) | Verified `.cas` `SAConstants`, overflow-safe `sa_chi`, `sa_fv1`, `sa_eddy_viscosity` ($\mu_t = \rho\tilde{\nu}f_{v1}$), smooth wall-damping ansatz `sa_wall_damping_ansatz`; marks full SA transport `PROVISIONAL_INCONCLUSIVE` | Closure verified in Task 3 ([`spalart_allmaras_verification.md`](spalart_allmaras_verification.md)); transport $f_{r1}$ deferred |
| [`boundary_conditions.py`](../src/physics/boundary_conditions.py) | Exact geometric point-to-segment distance (separate from SA), no-slip wall, adiabatic $q_n = -k_{\text{lam}}\partial_n T = 0$, wall $\tilde{\nu}=0$, far-field inflow/outflow classifier & distinct BCs | Verified in Tasks 1, 2 & 4 |

---

## 3. Pytest Suite Coverage, Test Cases & Tolerances (`tests/physics/`)

Every test uses deterministic inputs (or fixed `torch.manual_seed(42)`), `float64` reference precision (plus explicit `float32` roundtrip/stability tests), explicit physical units, and verified analytical references:

| Test File | Tests | Mathematical Components Tested | Tolerances |
|---|---:|---|---|
| [`test_nondimensionalization.py`](../tests/physics/test_nondimensionalization.py) | `3` | `.cas` derived scales ($\gamma_{\text{thermo}}, M_\infty, \text{Re}_c, \text{Pr}_{\text{ref}}, \text{Ec}$); `float64`/`float32` forward+inverse SI roundtrips; shifted $p'^*$ vs $p_{\text{abs}}^*$; freestream unit anchors | `rtol <= 1e-12` (params), `rtol <= 1e-14` (`f64` roundtrip), `abs < 1e-2 Pa` (`f32` $p'^*$) |
| [`test_thermodynamics.py`](../tests/physics/test_thermodynamics.py) | `4` | $p = \rho R T$ baseline & tensor shapes; SI vs dimensionless EOS consistency ($\gamma M_\infty^2 p_{\text{abs}}^* / T^*$); positivity `ValueError` guards; $h, H, H^*, a, \text{Ma}=0.3$, `smooth_positive_floor` autograd | `rtol <= 1e-11` to `1e-14` |
| [`test_transport_properties.py`](../tests/physics/test_transport_properties.py) | `3` | Sutherland viscosity (`246.98..293.35 K`, exact $\mu_0$ at $T_0$); $\mu_{\text{eff}}, k_{\text{eff}}$ SI vs dimensionless equivalence; non-positive temperature error guard | `rtol <= 1e-13` to `1e-15`, `atol <= 1e-19 Pa*s` |
| [`test_continuity.py`](../tests/physics/test_continuity.py) | `3` | Zero divergence on exact divergence-free compressible flux; analytical non-zero $\nabla\cdot(\rho\mathbf{u}) = 80 + 36x^2$; SI vs nondim residual equivalence; backward parameter gradient check | `atol <= 1e-12` to `1e-13`, `rtol <= 1e-12` to `1e-13` |
| [`test_momentum.py`](../tests/physics/test_momentum.py) | `4` | 2D Stokes dilatation stresses $-\frac{2}{3}\mu_{\text{eff}}\nabla\cdot\mathbf{u}$; variable-$\mu_{\text{eff}}$ Couette analytical residual ($10y^2 - 25$); 2nd-order compressible dilatation + SI/nondim equivalence; 2nd-order autograd propagation | `rtol <= 1e-11` to `1e-12`, `atol <= 1e-11` to `1e-14` |
| [`test_energy.py`](../tests/physics/test_energy.py) | `3` | Decomposed convective/conductive/viscous-work fluxes & exact analytical total residual $(6c_p - 32)y - 82\ \text{W/m}^3$; SI vs nondim consistency; zero uniform freestream residual | `rtol <= 1e-11` to `1e-12`, `atol <= 1e-10` to `1e-13` |
| [`test_spalart_allmaras_closure.py`](../tests/physics/test_spalart_allmaras_closure.py) | `4` | Verified constants & `SA_TRANSPORT_STATUS == "PROVISIONAL_INCONCLUSIVE"`; $\chi=0$, $\chi=C_{v1}\,(f_{v1}=0.5)$, far-field ($\mu_t \approx 5.813\times 10^{-4}$); large-$\chi$ `float32` (`1e12`) non-overflow & AD grad; negative-$\tilde{\nu}$ rejection & wall ansatz | `rtol <= 1e-12` to `1e-14`, `atol <= 1e-6` (`f32` unity limit) |
| [`test_boundary_conditions.py`](../tests/physics/test_boundary_conditions.py) | `3` | Geometric point-to-segment distance (`d=0` on wall, exact `d>0` off wall, separate from SA); no-slip, adiabatic $q_n=0$ / non-zero linear $T$ gradient, wall $\tilde{\nu}=0$; far-field `10°` inflow (`4.7907e-4`) vs outflow zero-normal-grad classification | `rtol <= 1e-13`, `atol <= 1e-14` to `1e-15` |

---

## 4. Test Execution Results & Issues Resolved During Development

### Initial Failure Analysis (Run 1 — Diagnosed & Fixed)
An initial `pytest` run produced `20 passed, 7 failed` due to three implementation/test precision findings (no physical inconsistencies):
1. **Constant-field autograd handling (`5` failures):** In `src/physics/compressible_rans.py::grad_2d`, passing spatially constant tensors (`requires_grad=False`, e.g., $v=0$ or constant $\rho, \tilde{\nu}$) to `torch.autograd.grad` triggered `RuntimeError: element 0 of tensors does not require grad`. Fixed in `grad_2d` by returning zero tensors of matching shape whenever `not f.requires_grad`.
2. **Double-precision literal precision in `cw1` assertion (`1` failure):** IEEE 754 `float64` evaluation of `0.1355 / 0.41**2 + (1.0 + 0.622) / 0.667` equals `3.2378519247217556` rather than the `3.23785199...` approximation (`6.7e-8` truncation from rounded intermediate digits). Updated test expectation to exact double-precision evaluation.
3. **Floating-point underflow on `softplus(-100.1)` (`1` failure):** Adding `F.softplus(-100.1) ~= 3.4e-44` to `floor = 0.1` underflows `float64` addition (`0.1 + 3.4e-44 == 0.1`), failing strict `>` while satisfying `>=`. Updated test to verify strict `>` in dynamic range (`raw >= -10.0`) and finite non-NaN floor stability (`>= 0.1`) at `raw = -100.0`.

### Final Verification Execution (Post-Fix)
Command executed from `C:\Users\padma\OneDrive\Desktop\INFOTECH`:
```powershell
C:\Python314\python.exe -m pytest tests/physics -v
```
Observed result:
- **`27 passed in 14.15s`** (`0 failed`, `0 skipped`, `0 warnings/errors`).

---

## 5. Unresolved Physical Assumptions & Scope Limits

1. **Spalart–Allmaras Transport Equation Remains `INCONCLUSIVE`:** `src/physics/spalart_allmaras.py` implements **only** verified `.cas` constants, the verified $\mu_t(\rho, \tilde{\nu}, \mu_{\text{lam}})$ closure, and the wall-damping ansatz. Full SA transport terms — specifically Fluent's active `(curvature-correction? #t)` ($f_{r1}$) multiplier, production positivity limiter (`2,348` cells with $\tilde{S}_{\text{raw}} \le 0$), and $f_{t2}$ status — are intentionally **not** finalized or claimed validated.
2. **Energy Solver Flags Caveat Preserved:** `src/physics/energy_equation.py` implements the conservative total-energy equation verified on the smooth flowfield (`1.36e-7` median normalized residual in Task 5), while retaining explicit documentation that `.cas` lists `(energy/kinetic? #f)` and `(energy/pressure-work? #f)` and `.dat` `3302` energy ratio ended at `0.0698`.
3. **Unit Tests $\ne$ Physical Validation or MMS:** These unit tests confirm analytical operator correctness, unit scaling, edge-case guards, and autograd gradient flow; systematic spatial convergence with analytical manufactured solutions (MMS) remains pending under Verification Task 8.

---

## 6. Verification Status Summary

| Component | Verdict | Evidence |
|---|---|---|
| Modular `src/physics/` Architecture | **PASS** | `8` clean, decoupled PyTorch modules created under `src/physics/`. |
| Thermodynamics, Transport & Nondim Tests | **PASS** | `10/10` pytest cases passed (`test_nondimensionalization`, `test_thermodynamics`, `test_transport_properties`). |
| Continuity, Momentum & Total-Energy AD Operators | **PASS** | `10/10` pytest cases passed (`test_continuity`, `test_momentum`, `test_energy`) with exact analytical derivatives and `loss.backward()` checks. |
| SA Closure (`chi, fv1, mu_t`) & Wall/Far-Field BCs | **PASS** | `7/7` pytest cases passed (`test_spalart_allmaras_closure`, `test_boundary_conditions`). |
| Complete SA Transport Equation ($f_{r1}$, limiter) | **INCONCLUSIVE (DEFERRED)** | Intentionally kept provisional (`SA_TRANSPORT_STATUS = "PROVISIONAL_INCONCLUSIVE"`). |
