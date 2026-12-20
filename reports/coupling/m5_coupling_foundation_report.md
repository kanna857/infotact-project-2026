# AeroTwin M5 — Aero-Thermal Coupling Foundation Report

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Status:** **FOUNDATION VERIFIED — PHYSICAL TURBINE CHT PENDING** *(Mathematical interface equations, normal-orientation checks, non-adiabatic fluid-wall operators, and differentiable loss assembly implemented under `src/coupling/` and verified against SymPy `float64` MMS oracles; zero fake coupled simulation or real turbine CHT validation claimed.)*  
**Active Workspace:** `c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main` *(requested path `C:\Users\padma\OneDrive\Desktop\INFOTECH` absent on this host)*  
**Execution Date:** `2026-12-14` (`Python 3.13.3`, `torch==2.10.0+cpu`, `CUDA: False`)

---

## 1. Executive Summary

Milestone 5 delivers the standalone mathematical and software foundation for fluid–solid aero-thermal interface coupling in `src/coupling/`, strictly decoupled from existing aerodynamic (`src/physics/`, `src/models/`), thermal (`src/thermal/`), geometry (`src/geometry/`), backend (`backend/`), and frontend (`frontend/`) implementations. All **13 tests** in `tests/coupling/` passed (`13 passed in 8.87s`, zero warnings), verifying `float64` temperature continuity, Fourier heat-flux conservation across constant and spatially varying conductivities, opposing normal validation, non-adiabatic fluid-wall residuals, M3 synthetic geometry sampling compatibility, and differentiable gradient backpropagation.

---

## 2. Files Created

- **Coupling Source Package (`src/coupling/`):**
  - `__init__.py`
  - `config.py`
  - `interface.py`
  - `temperature_continuity.py`
  - `heat_flux.py`
  - `coupling_residuals.py`
  - `coupling_losses.py`
  - `manufactured_solutions.py`
  - `evaluation.py`
- **Coupling Test Suite (`tests/coupling/`):**
  - `test_coupling_config_and_interface.py`
  - `test_coupling_continuity_and_flux.py`
  - `test_coupling_sympy_mms.py`
- **Research & Milestone Documentation:**
  - [m5_interface_formulation.md](../../research/coupling/m5_interface_formulation.md)
  - [m5_manufactured_solution_methodology.md](../../research/coupling/m5_manufactured_solution_methodology.md)
  - [m5_coupling_foundation_report.md](m5_coupling_foundation_report.md)

---

## 3. Interface Equations & Sign Conventions Implemented

1. **Canonical Interface Normal ($\mathbf{n}_\Gamma$, `solid_to_fluid`):** Unit normal ($\|\mathbf{n}_\Gamma\|_2 = 1$) pointing from $\Omega_{\mathrm{solid}}$ into $\Omega_{\mathrm{fluid}}$. Fluid-domain outward normals ($\mathbf{n}_{f,\mathrm{out}} = -\mathbf{n}_\Gamma$) are explicitly verified (`n_fluid_out . n_solid_out <= -0.95`) and flipped via `orient_normals_solid_to_fluid` before flux projection.
2. **Temperature Continuity (`temperature_continuity.py`):**
   $$\mathcal{R}_T = T_f|_{\Gamma} - T_s|_{\Gamma} = 0\ [\mathrm{K}], \qquad \mathcal{R}_{T,\mathrm{norm}} = \frac{T_f - T_s}{\Delta T_{\mathrm{ref}}}$$
3. **Heat-Flux Continuity (`heat_flux.py`, `coupling_residuals.py`):**
   $$q_{f,n} = -k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma), \qquad q_{s,n} = -k_s(\nabla T_s \cdot \mathbf{n}_\Gamma), \qquad \mathcal{R}_q = q_{f,n} - q_{s,n} = 0\ [\mathrm{W/m^2}]$$
   Reuses `effective_thermal_conductivity` (`src/physics/transport_properties.py`) when $(\mu_t, k_{\mathrm{lam}}, c_p, \mathrm{Pr}_t)$ are supplied and `evaluate_thermal_conductivity` (`src/thermal/physics/material_properties.py`) when `ThermalMaterialConfig` is supplied. Missing, `NaN`, `Inf`, or non-positive values are rejected with `ValueError`.
4. **Non-Adiabatic Fluid-Wall Interface (`non_adiabatic_fluid_wall_residual`):**
   - Prescribed / solid-coupled flux mode: $-k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma) - q_{\mathrm{target},n} = 0$.
   - Convective / Robin mode: $-k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma) - h_{\mathrm{conv}}(T_f - T_{\mathrm{conv,ref}}) = 0$.

---

## 4. Test Execution Results (Run Independently)

| Suite / Command | Observed Result | Notes |
|---|---|---|
| `python -m pytest tests/coupling -v --tb=short` | **13 passed in 8.87s** (`EXIT=0`) | Verifies config/normal validation, M3 synthetic interface sampling, temperature continuity, conductivity guards, non-adiabatic wall BC, backpropagation, and SymPy `float64` MMS |
| `python -m pytest tests/physics -v --tb=short` | **27 passed in 5.16s** (`EXIT=0`) | Existing aerodynamic physics operators intact |
| `python -m pytest tests/thermal -v --tb=short` | **14 passed, 1 failed in 9.33s** (`EXIT=1`) | Existing issue preserved honestly: `test_controlled_thermal_smoke_test_isolated_and_finite` fails at `tests/thermal/test_thermal_residuals.py:83` (`FileNotFoundError: 'results\\checkpoints'`) because empty `results/checkpoints/` is omitted from the archived repo |
| `python -m pytest tests/physics tests/thermal --collect-only -q` | **Collection Error** (`EXIT=2`) | Existing issue preserved honestly: `import file mismatch` between `tests/physics/test_boundary_conditions.py` and `tests/thermal/test_boundary_conditions.py` (identical basename without package `__init__.py`) |

---

## 5. SymPy Manufactured Analytical Verification (`float64`)

Zero PyTorch autograd was used in any SymPy reference oracle. Symbolic jumps simplified identically to `0` (`sp.Integer(0)`) on $\Gamma$:

| Benchmark Scenario | Temp Max Abs Error [K] | Flux Continuity Max Abs Error [$\mathrm{W/m^2}$] | $q_{f,n}$ vs SymPy Max Abs [$\mathrm{W/m^2}$] | $q_{f,n}$ Rel $L_2$ |
|---|---:|---:|---:|---:|
| **Planar 3D+t Constant-$k$** ($k_f=0.04, k_s=1.60, z_\Gamma=0.25, N=48$) | `0.0` | `1.1369e-13` | `1.1369e-13` | `1.0334e-16` |
| **Tilted 3D+t Varying-$k(\mathbf{x})$** ($\mathbf{n}=(1/3,-2/3,2/3), k_{f,0}=0.06, k_{s,0}=2.40, N=40$) | `5.1159e-13` | `1.1369e-13` | `3.4106e-13` | `1.8449e-16` |
| **Planar 2D Constant-$k$** ($k_f=0.03, k_s=1.20, y_\Gamma=0.0, N=25$) | `0.0` | `5.6843e-14` | `5.6843e-14` | `8.1993e-17` |

*(Non-adiabatic fluid-wall flux residual on the planar 3D+t oracle also matched to `1.1369e-13 W/m^2` max abs error; controlled $+2.5\ \mathrm{K}$ temperature perturbation returned `mae_K == 2.5` within `1e-12`.)*

---

## 6. Preservation, Readiness & Limitations

- **Existing Modules Unchanged:** Zero source edits to `src/physics/`, `src/models/`, `src/data/`, `src/training/`, `src/evaluation/`, `src/thermal/`, `src/geometry/`, `backend/`, or `frontend/`. Zero models trained; sealed Task 18 `test` partition untouched.
- **Readiness for Stage B / Stage C Coupling:** Software operators, normal-orientation checks, and differentiable `CouplingLossEvaluator` backprop are ready to plug into future **Stage B (one-way thermal forcing)** or **Stage C (two-way CHT)** training pipelines once physical inputs exist.
- **Missing Physical Inputs for Real Turbine Validation:**
  1. Real 3D turbine blade CAD / conformal or mapped fluid–solid interface mesh.
  2. Verified solid superalloy thermal properties ($\rho_s, c_{p,s}, k_s(T)$, optional $Q$).
  3. Physical thermal initial conditions $T_0(\mathbf{x})$ and cooling channel BCs ($h_c, T_{\mathrm{coolant}}$).
  4. Non-adiabatic 3D aerodynamic / conjugate heat transfer (CHT) CFD or experimental rig validation data, plus CUDA GPU compute and resolution of Stage 1 aerodynamic convergence / provisional fluid energy & SA transport equations.
