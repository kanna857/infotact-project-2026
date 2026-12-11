# AeroTwin

**AeroTwin: A Hybrid Physics-Informed Neural Network Framework for Three-Dimensional Aircraft Aerodynamics Prediction and Digital Twin Simulation**

## Overview

AeroTwin is a research prototype combining Computational Fluid Dynamics (CFD) reference simulation data with Physics-Informed Neural Networks (PINNs) to predict aerodynamic flow fields around aircraft wings, starting from a 2D NACA 0012 airfoil and extending towards a finite-span 3D wing.

## Core Research Documents

- [problem_statement.md](problem_statement.md) — Background, problem definition, challenges, and expected outcomes
- [research_objectives.md](research_objectives.md) — Primary/specific objectives, research questions, and contributions
- [project_scope.md](project_scope.md) — Physical configuration, variables, technology stack, phases, and success criteria

## Project Structure

```text
INFOTECH/
├── README.md
├── requirements.txt
├── problem_statement.md
├── research_objectives.md
├── project_scope.md
├── research/
│   ├── literature_review.md
│   ├── governing_equations.md
│   ├── boundary_conditions.md
│   ├── research_gaps.md
│   ├── experimental_design.md
│   └── generalization_strategy.md
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_data_extraction.ipynb
│   └── 03_exploratory_data_analysis.ipynb
├── src/
│   ├── data/
│   ├── models/
│   ├── physics/
│   ├── training/
│   ├── evaluation/
│   └── visualization/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── checkpoints/
├── docs/
│   ├── system_architecture.md
│   ├── dataset_documentation.md
│   ├── dataset_inspection_report.md
│   ├── dataset_extraction_report.md
│   ├── cfd_eda_report.md
│   ├── eda_visualization_methodology.md
│   ├── pinn_mathematical_formulation.md
│   ├── physics_loss_design.md
│   ├── future_cfd_simulation_plan.md
│   └── week1_progress_report.md
└── tests/
```

## Baseline Operating Condition (Available Dataset)

- **Case:** `NACA_0012_M03_AoA10_static_C0435` (`593,208` cells, `595,315` nodes)
- **Geometry:** 2D NACA 0012 airfoil (`c = 0.435 m`)
- **Conditions:** $M_\infty = 0.3$, $\alpha = 10^\circ$, $\text{Re}_c \approx 3.04 \times 10^6$
- **Physics:** Steady, compressible RANS, energy equation enabled, ideal-gas air, Spalart–Allmaras turbulence model
- **Processed CSV:** [datasets/processed/naca0012_cell_data.csv](datasets/processed/naca0012_cell_data.csv) (`x, y, p, u, v, T, rho, mu_lam, nut, mu_t` in original SI units)

## Planned Additional Operating Conditions (Future Work)

Only the Baseline dataset currently exists. Additional CFD simulations are planned (see [research/experimental_design.md](research/experimental_design.md) and [docs/future_cfd_simulation_plan.md](docs/future_cfd_simulation_plan.md)) to cover varied $\alpha$, $M_\infty$, and Reynolds numbers (where suitable):

| Case | Status | Mach Number | Angle of Attack |
|---|---|---:|---:|
| **Baseline** | Available | `0.3` | `10°` |
| **Case 2** | Planned (not run) | `0.3` | `0°` |
| **Case 3** | Planned (not run) | `0.3` | `5°` |
| **Case 4** | Planned (not run) | `0.3` | `15°` |
| **Case 5** | Planned (not run) | `0.2` | `10°` |
| **Case 6** | Planned (not run) | `0.4` | `10°` |

## Generalization Evaluation Strategy

As detailed in [research/generalization_strategy.md](research/generalization_strategy.md), future experiments follow a four-tier protocol keeping complete operating conditions strictly separated across train/validation/test splits:
1. **Tier 1 — Same-condition spatial evaluation (`Baseline` only):** Spatially separated train/val/test regions within `M = 0.3, AoA = 10°`. Because neighboring CFD cells are spatially correlated, Tier 1 is **not** evidence of generalization to unseen operating conditions.
2. **Tier 2 — Unseen angle of attack (future, requires `Cases 2–4`):** Hold out an entire $\alpha$ simulation from training and validation.
3. **Tier 3 — Unseen Mach number (future, requires `Cases 5–6`):** Hold out an entire $M_\infty$ simulation (`Baseline M = 0.3` cannot be described as unseen if included in training).
4. **Tier 4 — Jointly unseen $(M_\infty, \alpha)$ conditions (future, requires `Cases 2–6` + cross-combinations):** Hold out complete joint $(M_\infty, \alpha)$ pairs absent from training and validation.

Evaluation metrics distinguish three non-interchangeable categories: (a) **CFD prediction errors** (`MAE`, `RMSE`, `Relative L2 error`, pressure error, velocity error), (b) **PINN governing-equation physics residuals** (mass conservation, momentum, energy), and (c) **CFD solver convergence residuals**, alongside measured inference time.

## EDA Visualization Methodology and Limitations

Phase 2 EDA outputs ([docs/cfd_eda_report.md](docs/cfd_eda_report.md), [docs/eda_visualization_methodology.md](docs/eda_visualization_methodology.md)) maintain a strict distinction between:
1. **Original CFD numerical data:** `naca0012_cell_data.csv` (`593,208` cell centroids) and `boundary_zone_summary.json`.
2. **Derived aerodynamic quantities:** `V_mag`, `Mach`, `Cp` in `results/metrics/eda_summary.json`.
3. **Interpolated contour visualizations (`01`–`07`):** Generated from scattered cell-centroid values via `matplotlib.tri.Triangulation` (unstructured Delaunay triangulation) over `372,070` ROI cells (`735,926` triangles, `2,433` masked airfoil-interior/long-edge triangles). **Figures 01–07 are interpolated visualizations of cell-centroid CFD values. They are not exact cell-wise Fluent contour renderings.**
4. **Actual computational mesh visualization (`08`):** Rendered directly from actual `.cas` node coordinates and face edges (not an interpolated contour).

## Current Status & Remaining Pre-Training Requirements

- Phases 1–3 documentation and EDA completed without starting PINN training (`INFOTECH/` root directory verified).
- **All 10 pre-training verification tasks remain unresolved** in [docs/physics_loss_design.md](docs/physics_loss_design.md) (far-field SA inflow/outflow BC, compressible energy form, SA closure details, geometric wall distance vs. `SV_WALL_DIST`, discrete CFD residual audit, normalization checks, physics unit tests, MMS testing, leakage checks, and GPU/reproducibility checks).
