# AeroTwin

**AeroTwin: A Hybrid Physics-Informed Neural Network Framework for Aerodynamic Flow Prediction, Thermal Conduction Modeling, and Digital Twin Simulation**

## Overview

AeroTwin is a modular research and engineering prototype combining Computational Fluid Dynamics (CFD) reference data, Physics-Informed Neural Networks (PINNs), 3D mesh processing, and an interactive read-only web Digital Twin dashboard.

The project spans four completed foundation/prototype milestones (**M1–M4**), while full aerodynamic predictive convergence, multi-condition generalization, aero-thermal conjugate heat transfer (CHT) coupling, real turbine CAD ingestion, and physical thermal validation remain pending.

## Current Milestone Status Summary

| Milestone | Scope | Actual State |
|---|---|---|
| **M1 — Aerodynamic Research & Baseline CFD-PINN Pipeline** | 2D NACA 0012 (`M = 0.3, AoA = 10°`) Fluent ingestion, Tier 1 leakage-free splitting, compressible RANS + algebraic SA closure operators, `Stage1BaselinePINN`, Task 17 pilot, Task 18 sealed evaluation, Task 19 diagnostics | **Completed (Infrastructure & Pilot); Accuracy Not Established** — Task 17 5-epoch pilot underpredicts flow (`u` test MAE `65.72 m/s`, $C_p$ MAE `0.1618`); Task 19 `19B-w20` improved `val` `u` MAE to `24.85 m/s` but remains underfit. Tier 1 `test` (`50,905` cells) is sealed post-Task 18. |
| **M2 — 3D Transient Thermal PINN Foundation** | Standalone 3D+t heat conduction engine (`src/thermal/`), `ThermalConductionPINN`, Dirichlet/Neumann/Robin BCs, SymPy `float64` MMS & separable analytical verification, 5-step smoke run | **Completed (Analytical Foundation)** — Verified against SymPy `float64` oracles (`< 1e-12` error) on synthetic rectangular domains. Real turbine blade CAD, superalloy properties, and physical thermal validation are **pending**. `DeepXDE` not installed; native PyTorch autograd active. |
| **M3 — 3D Geometry & Mesh Processing Pipeline** | Multi-format mesh ingestion (`STL`, `OBJ`, `PLY`, `VTK`, `VTU`, `Gmsh MSH`), validation, coordinate transforms, surface-zone tagging, collocation sampling, frontend JSON export (`src/geometry/`) | **Completed (Pipeline on Synthetic Demo Geometry)** — Verified on a procedural watertight twisted blade (`1,278` vertices, `2,552` triangles, `SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD`) and a `320`-tet box. **Not actual turbine CAD.** Optional `vtk`/`pyvista`/`meshio`/`trimesh`/`plotly` not installed. |
| **M4 — FastAPI Backend & React/Three.js Dashboard** | Read-only 6-route FastAPI API (`backend/`) and 6-tab React + TypeScript + Three.js (`@react-three/fiber`, `@react-three/drei`, Recharts) dashboard (`frontend/`) | **Completed (Read-Only Inspection Dashboard)** — Serves M3 synthetic blade mesh and historical Task 17/18/M2 summaries with explicit warning banners. Live browser WebGL automation blocked on original host (`DevToolsActivePort` missing). |
| **Aero-Thermal Coupling (CHT)** | Fluid–solid interface temperature & heat-flux continuity (`src/coupling/`) | **Not Implemented** — Fluid wall remains adiabatic (`q_n = 0`); aero and thermal PINNs are decoupled. |

> **Milestone Audit Reference:** See [reports/project/aerotwin_master_progress_report.md](reports/project/aerotwin_master_progress_report.md), [reports/architecture/aerotwin_unified_architecture.md](reports/architecture/aerotwin_unified_architecture.md), and [reports/architecture/requirements_traceability.md](reports/architecture/requirements_traceability.md).

## Core Research & Architecture Documents

- [problem_statement.md](problem_statement.md) — Background, problem definition, challenges, and expected outcomes
- [docs/aerotwin_research_proposal.md](docs/aerotwin_research_proposal.md) — Synchronized AeroTwin research overview, modules, governing physics, limitations, and future work
- [research_objectives.md](research_objectives.md) — Primary/specific objectives, research questions, and contributions
- [project_scope.md](project_scope.md) — Original physical configuration, variables, phases, and success criteria
- [reports/architecture/aerotwin_unified_architecture.md](reports/architecture/aerotwin_unified_architecture.md) — Synchronized unified platform architecture
- [reports/architecture/requirements_traceability.md](reports/architecture/requirements_traceability.md) — Evidence-based requirements traceability matrix
- [reports/project/aerotwin_master_progress_report.md](reports/project/aerotwin_master_progress_report.md) — Master progress report, test evidence, limitations, and M5 scope
- [final_paper/revised/final_scientific_audit_revised.md](final_paper/revised/final_scientific_audit_revised.md) — Revised pre-submission scientific audit, correction log, manuscript, and Excel workbook
- [reports/phase_b2/phase_b2_p6_full_training_report.md](reports/phase_b2/phase_b2_p6_full_training_report.md) — Stage 2 / Phase B / Phase B.2 P6 full training and ablation reports

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── dataset_summary.json
├── problem_statement.md
├── research_objectives.md
├── project_scope.md
├── research/                          # Aerodynamic, thermal, and geometry methodology docs
│   └── {thermal,geometry}/
├── datasets/                          # Metadata & processed summaries (raw .cas/.dat and CSV gitignored >100 MB)
│   ├── metadata/
│   └── processed/
├── notebooks/                         # Dataset inspection, extraction, and EDA notebooks
├── scripts/                           # M3 geometry runner, Task 17/18/19, packaging, & phase_b2/ training/audit scripts
├── src/
│   ├── data/                          # Fluent .cas/.dat reader, Tier 1 spatial split, leakage checks
│   ├── physics/                       # 2D compressible RANS, thermodynamics, Sutherland, SA closure, BCs
│   ├── models/                        # Stage1BaselinePINN and Stage1PINNLoss
│   ├── coupling/                      # M5: Aero-thermal fluid-solid interface continuity & SymPy MMS verification
│   ├── training/                      # Config, stratified samplers, safeguards, pilot & Task 19 runners
│   ├── evaluation/                    # Frozen checkpoint evaluator (pilot_validation.py)
│   ├── visualization/                 # NACA 0012 triangulation & EDA plotting
│   ├── thermal/                       # M2: 3D+t heat conduction PINN, physics, data, SymPy evaluation
│   └── geometry/                      # M3: Multi-format mesh I/O, validation, transforms, zones, collocation
├── backend/                           # M4: Read-only FastAPI backend (app/ & tests/)
├── frontend/                          # M4: React + TypeScript + Three.js + Recharts dashboard (src/ & tests/)
├── docs/                              # Verification reports, EDA reports, architecture & research proposal docs
├── final_paper/                       # Pre-revision manuscript/workbook baseline & revised/ submission-audit package
├── reports/                           # Milestone reports (task18, thermal, geometry, dashboard, coupling, aerodynamics, phase_b2, project)
├── results/                           # Experiment logs, figures, metrics (task17/18/19, m2, m6, stage2, stage3, phase_b2)
└── tests/                             # Automated pytest suites (physics, coupling, mms, data, models, training, evaluation, thermal, geometry)
```

## Baseline Aerodynamic Dataset & Operating Conditions

- **Available Case:** `NACA_0012_M03_AoA10_static_C0435` (`593,208` cells, `595,315` nodes, ANSYS Fluent `16.2.0`)
- **Geometry:** 2D NACA 0012 airfoil (`c = 0.435 m`)
- **Conditions:** $M_\infty = 0.3$, $\alpha = 10^\circ$, $\text{Re}_c \approx 3.04 \times 10^6$
- **Physics:** Steady, compressible RANS, energy equation enabled, ideal-gas air, Spalart–Allmaras turbulence model
- **Git Archive Note:** Per `.gitignore`, raw Fluent binaries (`.cas`/`.dat`) and the `118.7 MB` `datasets/processed/naca0012_cell_data.csv` (`593,208` rows, `10` columns) are excluded from Git tracking and must be present locally or regenerated from raw `.cas`/`.dat` via `src/data/extract_naca0012.py`. Metadata and summary artifacts remain tracked under `datasets/metadata/` and `datasets/processed/`.

| Case | Status | Mach Number | Angle of Attack |
|---|---|---:|---:|
| **Baseline** | Available (raw/CSV gitignored in archive) | `0.3` | `10°` |
| **Case 2** | Planned (not run) | `0.3` | `0°` |
| **Case 3** | Planned (not run) | `0.3` | `5°` |
| **Case 4** | Planned (not run) | `0.3` | `15°` |
| **Case 5** | Planned (not run) | `0.2` | `10°` |
| **Case 6** | Planned (not run) | `0.4` | `10°` |

## Aerodynamic Generalization Protocol & Verification Summary

- **Four-Tier Evaluation Protocol ([research/generalization_strategy.md](research/generalization_strategy.md)):**
  1. **Tier 1 (Executed for Task 18 Pilot):** Spatial holdout within `Baseline` (`train = 491,506`, `val = 39,290`, `test = 50,905`, `buffer = 11,507`; `0` shared edges). Tier 1 establishes same-condition spatial behavior only and is **not** evidence of cross-condition generalization.
  2. **Tiers 2–4 (Blocked):** Unseen $\alpha$, unseen $M_\infty$, and jointly unseen $(M_\infty, \alpha)$ require `Cases 2–6` and cross-combinations, which have not been generated.
- **Pre-Training & Equation Audits (Completed in M1):**
  - **Verified:** Continuity, X/Y momentum, ideal gas EOS, Sutherland viscosity, geometric wall distance (`r = 1.000000` vs. `SV_WALL_DIST`), far-field inflow/outflow SA classification, algebraic SA eddy-viscosity closure (`4.84e-16` max rel err), and SymPy `float64` MMS (`15/15`).
  - **Provisional / Disabled:** Total-energy formulation remains provisional (`PROVISIONAL_ENERGY_FORMULATION`) due to `.cas` flag discrepancies; full Spalart–Allmaras transport PDE remains disabled (`PROVISIONAL_INCONCLUSIVE`) because Fluent's curvature correction $f_{r1}$ and $\tilde{S}$ limiter are unexported.
- **Aerodynamic Pilot Status:**
  - Task 17 (`5` epochs, `100` steps) completed cleanly without touching `test`, then Task 18 evaluated `best_val_model.pt` once on the `50,905`-cell `test` set (`u` MAE `65.72 m/s`, gauge-$p$ Rel $L_2$ `0.9575`, $C_p$ MAE `0.1618`, RMSE `0.2000`). **Pilot accuracy is not established.**
  - Task 19 (`train`/`val` only) diagnosed `nut_ff_star` gradient dominance (`99.45%` of `train` `data_loss`) and `wall_bc` velocity collapse (`245x` gradient dominance); `19B-w20` (`w = 2.0`) reduced `val` `u` MAE to `24.85 m/s` (`Cp RMSE = 0.4291`), still requiring extended training and balanced normalization.

## Thermal, Geometry & Digital Twin Subsystems (M2–M4)

- **M2 Thermal PINN ([reports/thermal/m2_thermal_pinn_report.md](reports/thermal/m2_thermal_pinn_report.md)):** Standalone PyTorch `ThermalConductionPINN` solving $\rho_s c_{p,s} \partial_t T = \nabla \cdot (k_s \nabla T) + Q$ on synthetic rectangular domains with Dirichlet, Neumann, and Robin BCs, verified against SymPy `float64` oracles (`< 1e-12` error). Real turbine alloy properties and physical thermal validation are pending.
- **M3 Geometry Pipeline ([reports/geometry/m3_geometry_pipeline_report.md](reports/geometry/m3_geometry_pipeline_report.md)):** Pure-Python/NumPy/XML parsers (`STL`, `OBJ`, `PLY`, `VTK`, `VTU`, `Gmsh MSH`), watertightness/manifold checks, reversible transforms, zone tagging, collocation sampling, and `GeometryThermalAdapter`. Demonstrated exclusively on `synthetic_twisted_blade_demo_v1` (`SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD`, `1,278` vertices, `2,552` triangles) and `synthetic_tet_box_demo.vtk` (`320` tetrahedra) — **not real turbine CAD**.
- **M4 Digital Twin Dashboard ([reports/dashboard/m4_dashboard_report.md](reports/dashboard/m4_dashboard_report.md)):** Read-only FastAPI backend (`GET /api/health`, `/api/geometry`, `/api/geometry/mesh`, `/api/simulation/{status,aerodynamics,thermal}`) and React/Three.js frontend (`frontend/`) with PBR/wireframe/inspection modes, object/auto rotation, camera presets, measurement tools, and explicit synthetic/pilot/missing-coupling disclosures.

## Visualization Methodology Disclosure

- Phase 2 EDA figures (`results/figures/01`–`07`) and Task 18 ROI contour plots (`results/experiments/task18_evaluation/figures/01`–`09`, `10`, `12`) are Matplotlib Delaunay-triangulated interpolations of cell-centroid CFD/PINN values (`372,070` ROI cells, `735,926` triangles, `2,433` masked triangles), **not** exact native Fluent cell-wise renders.
- M4 3D viewer renders the M3 synthetic surface export (`synthetic_blade_frontend.json`) and never accesses the sealed Task 18 `test` partition.

## Running Safe Verification Checks & Dashboard

> **Important:** Run `tests/physics` and `tests/thermal` separately (or with `--import-mode=importlib`) because both directories contain a `test_boundary_conditions.py` module without package `__init__.py` files. Do not run `tests/evaluation/` or `tests/training/` unless authorized to access datasets or execute training checks.

```powershell
# Safe standalone Python test suites (CPU, no sealed test-partition access, no model training)
python -m pytest tests/physics -v
python -m pytest tests/mms -v
python -m pytest tests/models -v
python -m pytest tests/thermal -v
python -m pytest tests/geometry -v
python -m pytest backend/tests -v

# Read-only backend API server
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Frontend (requires Node.js dependencies installed via `npm install` in frontend/)
cd frontend
npm run test
npm run build
npm run dev
```
