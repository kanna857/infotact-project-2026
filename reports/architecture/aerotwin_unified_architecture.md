# AeroTwin — Unified Aerodynamic and Thermal Digital Twin Architecture

**Official Project:** Infotact Solutions — AeroTwin: Physics-Informed Neural Networks  
**Document Type:** Synchronized Architecture & Implementation Specification  
**Traceability Matrix:** [requirements_traceability.md](requirements_traceability.md)  
**Master Progress Report:** [../project/aerotwin_master_progress_report.md](../project/aerotwin_master_progress_report.md)  
**Audit Basis:** Repository audit and non-destructive verification checks synchronized across M1–M4 (`NO TRAINING`, `NO SEALED TEST-SET ACCESS`, `NO UNVERIFIED CLAIMS`)

---

## 1. Unified Platform Overview

The AeroTwin platform evolves from a 2D NACA 0012 compressible RANS hybrid CFD-PINN research framework into a modular aerodynamic, thermal, geometry, and web-visualization prototype composed of five target subsystems:

1. **Aerodynamic PINN Subsystem (M1 — Implemented Baseline & Pilot; Accuracy Pending):** Predicts steady 2D compressible RANS velocity, pressure, temperature, density (EOS), and eddy-viscosity fields around NACA 0012 (`M = 0.3, AoA = 10°`), with 3D extension planned.
2. **Thermal PINN Subsystem (M2 — Analytical Foundation Verified; Real Case Pending):** Solves 3D transient solid heat conduction $\rho_s c_{p,s} \frac{\partial T}{\partial t} = \nabla \cdot (k_s \nabla T) + Q$ over $(x, y, z, t)$ in `src/thermal/`.
3. **3D Geometry & Mesh Pipeline (M3 — Implemented on Synthetic Demo Geometry; Real CAD Pending):** Multi-format mesh ingestion, validation, coordinate transforms, surface-zone tagging, collocation sampling, and frontend JSON export in `src/geometry/`.
4. **Digital Twin Backend & React/Three.js Dashboard (M4 — Implemented Read-Only Inspection Platform):** FastAPI read-only service (`backend/`) and React + TypeScript + Three.js + Recharts dashboard (`frontend/`).
5. **Coupled Aerodynamic–Thermal Interface (Planned M5+ — Not Implemented):** Fluid–solid interface temperature and heat-flux continuity (`src/coupling/`) for one-way thermal coupling and conjugate heat transfer (CHT).

---

## 2. Synchronized Repository Inventory (Actual Implementation)

### 2.1 Implemented Subsystems (M1–M4)

| Milestone / Layer | Actual Paths | Implemented Capabilities | Verified State & Caveats |
|---|---|---|---|
| **M1: Core Aerodynamic Physics** (`src/physics/`) | `nondimensionalization.py`, `thermodynamics.py`, `transport_properties.py`, `compressible_rans.py`, `energy_equation.py`, `spalart_allmaras.py`, `boundary_conditions.py` | 2D compressible continuity, X/Y momentum (Stokes tensor), provisional total energy, Ideal Gas EOS, Sutherland viscosity, $k_{\text{eff}}$, algebraic SA closure ($\chi, f_{v1}, \mu_t$), geometric wall-distance & BC residuals | `27/27` unit tests + `15/15` SymPy MMS checks pass (`float64`); total energy provisional; full SA transport PDE disabled (`PROVISIONAL_INCONCLUSIVE`) |
| **M1: Aerodynamic Model & Loss** (`src/models/`) | `pinn_baseline.py`, `losses.py` | `Stage1BaselinePINN` (`84,485` `float64` params, `MultiScaleCoordinateEncoder`, 6×128 `SiLU` MLP, freestream-anchored Softplus positivity guards, EOS/Sutherland/SA closures in AD graph); `Stage1PINNLoss` (8 terms + NaN outflow masking + optional `field_scales`) | `7/7` model tests pass; CPU `float64` |
| **M1: CFD Data & Splitting** (`src/data/`) | `fluent_reader.py`, `extract_naca0012.py`, `baseline_pipeline.py`, `spatial_split.py`, `condition_split.py`, `leakage_checks.py`, `split_metadata.py` | Legacy Fluent `.cas`/`.dat` reader; `BaselinePipelineBundle` (`593,208` cells); Tier 1 `2`-hop buffered split (`train 491,506`, `val 39,290`, `test 50,905`, `buffer 11,507`); `ConditionSplitPlan` for future `Cases 2–6` | Only 1 CFD condition (`M=0.3, AoA=10°`) exists; raw `.cas`/`.dat` & CSV are gitignored (`>100 MB`) in archived repo copies |
| **M1: Training, Eval & Vis** (`src/training/`, `src/evaluation/`, `src/visualization/`) | `config.py`, `samplers.py`, `safeguards.py`, `experiment_tracking.py`, `dry_run.py`, `pilot_runner.py`, `task19_experiments.py`, `pilot_validation.py`, `eda_naca0012.py` | Stratified & multi-region collocation, `SealedTestBundleProxy`, non-overwriting `ExperimentTracker`, frozen checkpoint evaluator (`max_parameter_delta == 0.0`), Delaunay contour visualization (`372,070` ROI cells) | Task 17 5-epoch pilot & Task 18 sealed evaluation complete (**accuracy not established**); Task 19 `19A–19D` diagnostics/screening run on `train`/`val` only |
| **M2: Thermal PINN Foundation** (`src/thermal/`) | `config.py`, `models/thermal_pinn.py`, `physics/{heat_equation,material_properties,boundary_conditions,initial_conditions}.py`, `data/{collocation,synthetic_benchmarks}.py`, `evaluation/{analytical_reference,thermal_metrics}.py` | Standalone 4D `(x, y, z, t)` `ThermalConductionPINN`, variable-$k(x,T)$ `autograd` residual $\rho_s c_{p,s}\partial_t T - \nabla\cdot(k_s\nabla T) - Q$, Dirichlet/Neumann/Robin BCs, validated material schema, SymPy 3D+t oracles, 5-step smoke test | `14/15` pytest pass in archived repo (1 failure strictly from missing empty `results/checkpoints/` directory; `15/15` on original host); synthetic rectangular domains only; `DeepXDE` not installed (`PENDING_NOT_INSTALLED`) |
| **M3: Geometry & Mesh Pipeline** (`src/geometry/`, `scripts/run_m3_geometry_pipeline.py`) | `config.py`, `mesh_loader.py`, `mesh_validation.py`, `mesh_processing.py`, `coordinate_transforms.py`, `surface_zones.py`, `geometry_metrics.py`, `synthetic_blade.py`, `collocation.py`, `visualization.py` | Pure-Python/NumPy/XML parsers (`STL`, `OBJ`, `PLY`, `VTK`, `VTU`, `Gmsh MSH`), watertightness/manifold audit, reversible `float64` transforms, zone tagging, area/volume collocation, `GeometryThermalAdapter`, Matplotlib 3D PNGs, frontend JSON export | `18/18` geometry tests pass on `synthetic_twisted_blade_demo_v1` (`1,278` verts, `2,552` faces, `SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD`) & `320`-tet box; **not real turbine CAD**; `vtk`/`pyvista`/`meshio`/`trimesh`/`plotly` not installed |
| **M4: Read-Only FastAPI Backend** (`backend/app/`) | `main.py`, `config.py`, `routes/{health,geometry,simulation}.py`, `schemas/{geometry,simulation}.py`, `services/{geometry_service,simulation_service}.py` | Six read-only `GET` endpoints (`/api/health`, `/api/geometry`, `/api/geometry/mesh`, `/api/simulation/{status,aerodynamics,thermal}`) serving M3 synthetic geometry and historical Task 17/18/M2 JSON summaries | `9/9` backend tests pass; enforces `405` on `POST`; never reads `naca0012_cell_data.csv` test rows |
| **M4: React + Three.js Frontend** (`frontend/src/`) | `App.tsx`, `services/{api,geometryService}.ts`, `types/{geometry,simulation}.ts`, `components/{layout,viewer,dashboard,charts,panels}/*`, `styles/*` | 6-tab engineering dashboard (`Overview`, `Digital Twin 3D`, `Aerodynamics`, `Thermal Analysis`, `Geometry & Mesh`, `System Status`); PBR/Engineering/Wireframe/Inspection/Transparent 3D viewer, object/auto rotation, camera presets, 2-pt/3-pt measurement, Recharts plots, persistent synthetic/pilot warnings | Built & unit-tested at M4 (`5/5` Vitest, `tsc -b && vite build` exit `0`); live Chrome DevTools automation blocked on original host (`DevToolsActivePort`); `node_modules/` gitignored in repo archive |

### 2.2 Planned / Not-Yet-Implemented Subsystems

| Planned Layer | Target Paths | Required Scope | Current Status |
|---|---|---|---|
| **Coupled Aero-Thermal Interface** | `src/coupling/{interface_conditions,heat_flux,temperature_continuity}/` | Fluid–solid interface temperature continuity ($T_f = T_s$), heat-flux continuity ($-k_{\mathrm{eff}}\nabla T_f \cdot \mathbf{n} = -k_s\nabla T_s \cdot \mathbf{n}$), non-adiabatic fluid wall BC, non-conformal surface projection | **NOT IMPLEMENTED** |
| **3D / Multi-Condition Aerodynamics** | `Cases 2–6` CFD + 3D wing/blade RANS CFD + `AeroPINN3D` | Multi-condition generalization (`Tiers 2–4`) and 3D compressible RANS ($x, y, z, w$) | **BLOCKED (Missing CFD datasets & GPU compute)** |

### 2.3 Actual Directory Layout

```text
AeroTwin/
├── backend/                           # M4 FastAPI read-only backend
│   ├── app/{main,config,routes,schemas,services}/
│   └── tests/
├── frontend/                          # M4 React + TypeScript + Three.js dashboard
│   ├── src/{components,services,styles,types}/
│   └── tests/
├── src/
│   ├── data/, physics/, models/, training/, evaluation/, visualization/   # M1 Aerodynamics
│   ├── thermal/                       # M2 Standalone 3D+t thermal conduction PINN
│   └── geometry/                      # M3 Multi-format 3D geometry & mesh pipeline
├── scripts/                           # Pipeline & experiment runners (M3, Task 17/18/19)
├── datasets/                          # Metadata & summaries (raw .cas/.dat & CSV gitignored)
├── docs/, research/, reports/         # Verification, methodology, architecture, milestone reports
├── results/                           # Saved Task 17/18/19, M2 smoke, M3 geometry, EDA outputs
└── tests/                             # Automated test suites across M1–M3
```

---

## 3. Aerodynamic Subsystem State (M1)

### 3.1 Verified Equations vs. Provisional Terms

- **Verified:** 2D steady compressible continuity $\nabla\cdot(\rho\mathbf{u}) = 0$, X/Y momentum with Stokes viscous stress tensor, ideal gas EOS $\rho = p/(RT)$, Sutherland viscosity $\mu_{\mathrm{lam}}(T)$, effective conductivity $k_{\mathrm{eff}} = k_{\mathrm{lam}} + c_p\mu_t/\mathrm{Pr}_t$, and algebraic Spalart–Allmaras eddy-viscosity closure ($\chi, f_{v1}, \mu_t$, matching `.dat` to `4.84e-16`).
- **Provisional / Disabled:** Total energy equation ($\nabla\cdot(\rho\mathbf{u}H) = \nabla\cdot(k_{\mathrm{eff}}\nabla T) + \nabla\cdot(\boldsymbol{\tau}_{\mathrm{eff}}\cdot\mathbf{u})$) remains marked `PROVISIONAL_ENERGY_FORMULATION` pending reconciliation of Fluent `.cas` UI toggles vs. enhanced-numerics flags; full SA transport PDE remains **disabled (`PROVISIONAL_INCONCLUSIVE`)** due to unexported Fluent curvature correction $f_{r1}$ and $\tilde{S}$ limiters.

### 3.2 Pilot & Diagnostic Validation Truth

- **Task 17 (`5` epochs, `100` steps, `data_weight = 0.1`):** Monotonic loss decay (`val_total_loss: 3.4688 -> 1.0809`), strictly finite weights/gradients, zero `test` access.
- **Task 18 One-Time `test` Evaluation (`50,905` cells, frozen checkpoint):** `u` MAE = `65.723 m/s` (Rel $L_2 = 0.8619$), `v` MAE = `6.466 m/s`, static $p$ MAE = `1,032.04 Pa` (gauge-$p$ Rel $L_2 = 0.9575$), $C_p$ MAE = `0.1618`, $C_p$ RMSE = `0.2000`. **Aerodynamic predictive accuracy is NOT established.**
- **Task 19 Diagnostics & Screening (`train`/`val` only; `test` sealed):** Identified `nut_ff_star` (`99.45%` of `train` `data_loss`) and `wall_bc` (`245x` gradient dominance over unscaled `u_star`) as primary causes of near-wall velocity collapse. In 20-epoch screening, `19B-w20` (`data_weight = 2.0`) reduced `val` `u` MAE from Task 17's `75.78 m/s` to `24.85 m/s` and `Cp RMSE` from `0.4688` to `0.4291` (`gauge_p Rel L2 = 0.8651`), still underfit and single-condition only.

---

## 4. Thermal PINN Subsystem Architecture (M2)

Implemented in `src/thermal/`:
- **Governing PDE:** $\rho_s c_{p,s} \frac{\partial T}{\partial t} = \nabla \cdot (k_s(\mathbf{x}, T)\,\nabla T) + Q(\mathbf{x}, t)$ over $(x, y, z, t) \in \Omega \times [t_{\min}, t_{\max}]$, computed via PyTorch `autograd` (`create_graph=True`) preserving full product-rule differentiation for spatially/temperature-varying $k_s$.
- **Residual & Flux Scaling:** $R_{\mathrm{scale}} = \max(k_s \Delta T_{\mathrm{ref}}/L_{\mathrm{ref}}^2,\ \rho_s c_{p,s}\Delta T_{\mathrm{ref}}/t_{\mathrm{ref}},\ |Q|,\ 10^{-12})\ [\mathrm{W/m^3}]$; $q_{\mathrm{scale}} = \max(k_s \Delta T_{\mathrm{ref}}/L_{\mathrm{ref}},\ h\Delta T_{\mathrm{ref}},\ 10^{-12})\ [\mathrm{W/m^2}]$.
- **Architecture (`ThermalConductionPINN`):** Affine coordinate scaling to $[-1, 1]^4$, Xavier-initialized MLP (`tanh`/`silu`/`gelu`), optional `softplus` positivity floor anchored at `T_ref_K`.
- **Material & Boundary Guards:** `ThermalMaterialConfig` rejects missing/`NaN`/`Inf`/non-positive properties; verified on `SeparableTransientBenchmark` and `build_sympy_varying_k_oracle` (`< 1e-12` error in `float64`) plus a 5-step optimization smoke test (`results/experiments/m2_thermal_smoke/`).
- **DeepXDE Status:** `DEEPXDE_AVAILABLE = False` (`PENDING_NOT_INSTALLED`); native PyTorch autograd runs all operators.

---

## 5. 3D Geometry & Mesh Pipeline Architecture (M3)

Implemented in `src/geometry/`:
- **Multi-Format Loaders (`mesh_loader.py`):** Pure-Python/NumPy/XML IEEE 754 `float64` readers for `STL` (ASCII/binary), `OBJ`, `PLY` (ASCII/LE binary), `VTK` (legacy ASCII), `VTU` (XML ASCII), and `Gmsh MSH 2.2`, with optional `meshio` fallback hooks. Units default to `"UNKNOWN"` unless configured; surface formats remain tagged `surface_only`.
- **Validation & Processing (`mesh_validation.py`, `mesh_processing.py`):** Non-destructive checks separating fatal errors from warnings, deduplication, connectivity, face/vertex normals, enclosed volume (watertight surfaces or valid tetrahedra only), and vertex-clustering simplification.
- **Transforms, Zones & Collocation (`coordinate_transforms.py`, `surface_zones.py`, `collocation.py`):** Reversible `< 1e-13` `RigidTransform3D`, `DomainNormalization3D`, and `cartesian_to_blade_coords`/`blade_to_cartesian_coords`; procedural/explicit surface zone mapping (unlabeled external meshes revert to `"UNKNOWN"`); area-weighted surface sampling, volume-weighted tetrahedral sampling (rejecting surface-only meshes), and `GeometryThermalAdapter` outputting `(N, 4)` `float64` tensors for `ThermalConductionPINN`.
- **Synthetic Demonstration Disclosure:** Verified on `synthetic_twisted_blade_demo_v1` (`1,278` vertices, `2,552` triangles, `3,828` unique edges, `enclosed_volume = 0.09501`, `SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD`) and `synthetic_tet_box_demo.vtk` (`320` positive-volume tetrahedra). **Zero real turbine blade CAD files exist in the repository.**

---

## 6. Digital Twin Backend & Dashboard Architecture (M4)

- **Backend (`backend/app/`):** FastAPI (`read_only_mode = True`, `allow_methods = ["GET"]`) serving `/api/health`, `/api/geometry`, `/api/geometry/mesh`, `/api/simulation/status`, `/api/simulation/aerodynamics`, and `/api/simulation/thermal`. Reads `results/geometry/processed/synthetic_blade_frontend.json`, `results/geometry/metadata/geometry_metrics.json`, `datasets/metadata/naca0012_m03_aoa10_metadata.json`, Task 17/18 JSON summaries, and M2 `smoke_summary.json`. Never reads sealed `test` rows from `naca0012_cell_data.csv`.
- **Frontend (`frontend/src/`):** React 19 + TypeScript + Vite + Three.js (`@react-three/fiber`, `@react-three/drei`) + Recharts 6-tab workspace (`Overview`, `Digital Twin 3D`, `Aerodynamics`, `Thermal Analysis`, `Geometry & Mesh`, `System Status`).
  - `TurbineViewer.tsx` supports PBR material presets (`brushed_titanium`, `polished_steel`, `dark_graphite`, `solid_metallic`, `zone_colors`, `wireframe_mat`, `xray`), 5 visualization modes, independent object X/Y/Z rotation & 360° turntable animation, camera presets/bookmarks, Perspective/Orthographic switching, raycast zone selection, 2-point distance / 3-point angle measurement, PNG export, and fullscreen.
  - Persistent UI warnings enforce synthetic geometry disclosure, pilot accuracy caveats, and `coupling: NOT IMPLEMENTED`.

---

## 7. Planned Aero-Thermal Coupling Architecture (M5+ — Not Implemented)

When real turbine geometry, solid alloy properties, and non-adiabatic/CHT CFD datasets are supplied, `src/coupling/` is planned to enforce across $\Gamma_{\mathrm{fsi}}$ (with $\mathbf{n}_{\mathrm{fluid}} = -\mathbf{n}_{\mathrm{solid}}$):
1. **Temperature Continuity:** $\mathcal{R}_{T,\Gamma} = (T_{\mathrm{fluid}} - T_{\mathrm{solid}}) / \Delta T_{\mathrm{ref}} = 0$.
2. **Heat-Flux Continuity:** $\mathcal{R}_{q,\Gamma} = \big((-k_{\mathrm{eff}}\nabla T_{\mathrm{fluid}}\cdot\mathbf{n}) - (-k_s\nabla T_{\mathrm{solid}}\cdot\mathbf{n})\big) / q''_{\mathrm{ref}} = 0$, upgrading the fluid wall BC from adiabatic (`adiabatic_wall_heat_flux_residual`) to conjugate exchange via staged progression (Stage A uncoupled $\rightarrow$ Stage B one-way thermal forcing $\rightarrow$ Stage C two-way CHT).

---

## 8. Missing Physical Inputs, Environment Gaps & Risks

1. **Missing Domain Assets:** Real 3D turbine blade CAD/volumetric mesh, verified superalloy properties ($\rho_s, c_{p,s}, k_s(T)$, optional $Q$), physical thermal IC/cooling channel BCs ($T_0, h_c, T_{\mathrm{coolant}}$), multi-condition 2D CFD (`Cases 2–6`), and 3D aero/CHT reference datasets.
2. **Aerodynamic Training Convergence:** Stage 1 PINN remains undertrained; requires extended training with balanced `field_scales` (`nut_ff_star` normalization) and multi-region sampling before re-evaluating accuracy.
3. **Environment & Toolchain Gaps:** CPU-only host (`CUDA: False`; `torch==2.10.0+cpu` in current Python `3.13.3` environment, `torch==2.13.0+cpu` on original Python `3.14.0` host); `vtk`, `pyvista`, `meshio`, `trimesh`, `plotly`, and `deepxde` not installed; `frontend/node_modules/` gitignored in repo archive; automated Chrome DevTools browser verification blocked on original host.
4. **Provisional Fluid Energy & SA Closure:** Fluid-side CHT heat flux $k_{\mathrm{eff}}\nabla T_f\cdot\mathbf{n}$ depends on resolving SA transport (`f_r1`) and Fluent energy-flag equivalence.
