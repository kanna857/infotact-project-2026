# AeroTwin — Physics-Informed Digital Twin for Turbine Analysis

## 1. Project Overview

**Project Name:** AeroTwin  
**Project Domain:** Scientific Machine Learning, Artificial Intelligence, Computational Fluid Dynamics and Digital Twins  
**Primary Technologies:** Python, PyTorch, PINNs, FastAPI, React, TypeScript, Three.js  
**Development Environment:** Google Antigravity IDE  
**Project Type:** Research-oriented industrial digital twin platform

AeroTwin is a research-oriented digital twin platform designed to combine physics-informed neural networks, computational fluid dynamics, thermal simulation and interactive 3D visualization.

The platform aims to investigate aerodynamic flow and thermal behaviour using physics-informed machine learning and connect these simulation components through a unified software architecture.

The initial aerodynamic foundation uses a NACA0012 airfoil CFD dataset. The thermal foundation implements heat-equation PINNs. The longer-term objective is to extend the platform towards turbine blade aerodynamic and thermal analysis.

**Important:** The current NACA0012 aerodynamic demonstration and synthetic turbine geometry must not be represented as experimentally validated real turbine simulations.

---

## 2. Project Objectives

1. Develop a physics-informed neural network for aerodynamic field reconstruction.
2. Develop a thermal PINN for temperature distribution prediction.
3. Implement mathematical coupling between fluid and solid thermal interfaces.
4. Develop a geometry processing pipeline for 3D engineering models.
5. Build an interactive 3D digital twin dashboard.
6. Integrate aerodynamic and thermal components into a unified architecture.
7. Evaluate numerical accuracy, physical consistency and computational performance.
8. Establish a pathway towards real turbine geometry and validated engineering data.

---

## 3. System Architecture

AeroTwin consists of five principal software modules.

### Module 1 — Aerodynamic PINN

Purpose:
Reconstruct aerodynamic flow fields using CFD-informed data and physics-based constraints.

Existing foundation:
- NACA0012 airfoil.
- Chord length: 0.435 m.
- Mach number: 0.3.
- Angle of attack: 10 degrees.
- Steady compressible RANS reference.
- Spalart–Allmaras turbulence-model foundation.
- Fluent 16.2 reference data.

Main outputs:
- Velocity components.
- Pressure distribution.
- Pressure coefficient.
- Flow-field reconstruction.
- PDE residual diagnostics.

Current limitations:
- Only one CFD operating condition is available.
- Total energy formulation remains provisional.
- Full Spalart–Allmaras transport PDE is not enabled.
- No wind-tunnel validation is available.

### Module 2 — Thermal PINN

Purpose:
Predict temperature distributions through physics-informed learning.

Implemented foundation:
- PyTorch temperature neural network.
- Heat-equation residual.
- Variable thermal conductivity.
- Material property functions.
- Initial conditions.
- Dirichlet boundary conditions.
- Neumann boundary conditions.
- Robin boundary conditions.
- Collocation point generation.
- Analytical reference benchmarks.
- Thermal evaluation metrics.

Governing equation:

\[
\rho_s c_{p,s}\frac{\partial T}{\partial t}
=
\nabla\cdot(k_s\nabla T)+Q
\]

Current limitations:
- Real turbine material properties have not been verified.
- Real turbine thermal boundary conditions are unavailable.
- Real sensor measurements are unavailable.

### Module 3 — Geometry Processing

Purpose:
Import and process 3D geometry for digital twin visualization and future simulation integration.

Reported supported formats:
- STL
- OBJ
- PLY
- VTK
- VTU
- Gmsh MSH

Existing demonstration:
- Synthetic twisted turbine blade.
- Synthetic tetrahedral volume mesh.
- Mesh topology and geometry validation.
- Surface area and volume calculations.

Important:
The current synthetic blade is demonstration geometry, not actual turbine CAD.

### Module 4 — Interactive Digital Twin Dashboard

Purpose:
Provide an interactive interface to inspect geometry and simulation information.

Technology:
- React
- TypeScript
- Vite
- FastAPI
- Three.js
- React Three Fiber

Reported dashboard sections:
1. Overview
2. 3D Viewer
3. Aerodynamics
4. Thermal
5. Geometry
6. System Status

Backend endpoints:
- `/api/health`
- `/api/geometry`
- `/api/geometry/mesh`
- `/api/simulation/status`
- `/api/simulation/aerodynamics`
- `/api/simulation/thermal`

The dashboard should clearly distinguish real CFD data, PINN predictions, synthetic demonstrations and unavailable simulation outputs.

### Module 5 — Aerodynamic–Thermal Coupling

Purpose:
Establish mathematical interfaces between fluid and solid thermal domains.

Implemented foundation:
- Interface configuration.
- Normal orientation.
- Temperature continuity.
- Heat-flux continuity.
- Coupling residuals.
- Coupling losses.
- Manufactured analytical solutions.
- SymPy-based verification.

Temperature continuity:

\[
T_f|_\Gamma=T_s|_\Gamma
\]

Heat-flux continuity:

\[
-k_{\mathrm{eff}}\nabla T_f\cdot\mathbf n_\Gamma
=
-k_s\nabla T_s\cdot\mathbf n_\Gamma
\]

Canonical normal:
\(\mathbf n_\Gamma\) points from the solid domain into the fluid domain.

The convective Robin convention is:

\[
q_{\mathrm{s2f}}=h_{\mathrm{conv}}(T_w-T_\infty)
\]

A previous sign defect in the Robin target was corrected according to the reported analytical audit.

Reported M5 verification:
- 17 coupling tests passed.
- Analytical fluid-hotter, solid-hotter and equal-temperature cases passed.
- Temperature and heat-flux residuals below the reported numerical tolerance.

These tests verify the mathematical software foundation, not real turbine conjugate heat-transfer accuracy.

---

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Scientific computing | NumPy, SciPy |
| Symbolic mathematics | SymPy |
| PINN framework | Native PyTorch; DeepXDE integration pending |
| Backend | FastAPI |
| Frontend | React, TypeScript, Vite |
| 3D visualization | Three.js, React Three Fiber |
| Testing | Pytest |
| Development environment | Google Antigravity |
| CFD reference | ANSYS Fluent 16.2 |

---

## 5. Development Milestone Status

### M1 — Aerodynamic Foundation
Status: Implemented foundation.

- NACA0012 reference CFD data.
- Aerodynamic model architecture.
- Initial training and validation experiments.
- Task 17 pilot.
- Task 18 read-only evaluation.
- Task 19 aerodynamic diagnostics.

The existing best reported validation checkpoint is from `exp_19B_data_weight_w20`, epoch 10.

Reported validation u MAE: 24.854 m/s.

This model still has wake reconstruction and physical residual limitations.

### M2 — Thermal PINN Foundation
Status: Implemented foundation.

- Heat equation.
- Material properties.
- Boundary and initial conditions.
- Analytical benchmarks.
- Thermal evaluation.

### M3 — Geometry Pipeline
Status: Implemented foundation.

- Geometry readers.
- Mesh processing.
- Synthetic geometry.
- Geometry validation.

### M4 — Interactive Dashboard
Status: Implemented foundation.

- FastAPI backend.
- React frontend.
- 3D geometry viewer.
- Aerodynamic and thermal dashboard sections.

### M5 — Coupling Foundation
Status: Implemented and analytically tested.

- Fluid-solid interface.
- Normal alignment.
- Temperature continuity.
- Heat-flux continuity.
- Convective Robin correction.
- Coupling loss functions.

### M6 — Aerodynamic Convergence Improvement
Status: Prepared; training blocked.

Five experiment configurations have been prepared:

1. `m6_00_baseline_w20`
2. `m6_01_balanced_field_scaling`
3. `m6_02_multiregion_collocation`
4. `m6_03_pde_reweight_cosine_lr`
5. `m6_04_extended_gpu_schedule`

The infrastructure audit identified two primary blockers:

- Original Fluent CFD files are unavailable.
- Current environment has CPU-only PyTorch and no compatible NVIDIA GPU.

The processed CSV is also unavailable.

M6 must not begin until the original CFD dataset has been recovered and the execution environment is ready.

---

## 6. Dataset Requirements

Required original files:

- `NACA_0012_M03_AoA10_static_C0435.cas`
- `NACA_0012_M03_AoA10_static_C0435.dat`
- `naca0012_cell_data.csv`

Expected dataset information from existing documentation:

- 593,208 rows.
- 10 SI columns.
- Expected CSV size: 118,683,398 bytes.

Expected SHA-256:

**CAS**
`6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`

**DAT**
`DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`

**CSV**
`3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`

Dataset recovery status: DATASET_NOT_FOUND according to the latest supplied investigation report.

Do not generate synthetic replacements for the original CFD dataset.

---

## 7. Scientific Validation Requirements

AeroTwin must distinguish between:

1. Software implementation verification.
2. Analytical mathematical verification.
3. Numerical convergence.
4. CFD reconstruction accuracy.
5. Independent test evaluation.
6. Experimental validation.
7. Real engineering digital twin validation.

Passing unit tests does not establish physical accuracy.

Validation must include:
- MAE.
- RMSE.
- Relative L2 error.
- Region-wise error analysis.
- PDE residuals.
- Boundary-condition satisfaction.
- Gradient stability.
- Independent reference comparisons.

The Task 18 test partition is sealed and must remain untouched during M6 training and tuning.

---

## 8. Future Development Roadmap

### M6 — Aerodynamic Convergence
- Recover original CFD dataset.
- Provision compatible GPU environment.
- Restore and verify processed CSV.
- Run controlled experiments.
- Improve wake and boundary-layer reconstruction.
- Improve physical residual consistency.

### M7 — Thermal Simulation Enhancement
- Introduce realistic turbine material properties.
- Define physically justified thermal boundary conditions.
- Investigate transient heat transfer.
- Add appropriate thermal reference cases.

### M8 — Unified Coupled Simulation
- Connect aerodynamic and thermal interfaces.
- Develop one-way coupling.
- Investigate two-way coupling.
- Verify conservation and stability.

### M9 — Advanced 3D Digital Twin
- Integrate real turbine CAD.
- Connect simulation outputs to 3D geometry.
- Develop simulation visualization and time-dependent playback.
- Add field inspection and comparison features.

### M10 — Final Evaluation and Documentation
- Comprehensive testing.
- Performance evaluation.
- Scientific limitations documentation.
- Technical report.
- Presentation.
- Demonstration.

---

## 9. Development and Safety Rules

All future development must follow these requirements:

1. Preserve existing verified checkpoints.
2. Never access the sealed Task 18 test partition during training or tuning.
3. Never replace missing real CFD data with synthetic data without explicitly labelling it.
4. Never claim experimental validation without experimental evidence.
5. Never present synthetic geometry as real turbine CAD.
6. Keep aerodynamic, thermal and coupling modules independently testable.
7. Use reproducible experiment configurations and random seeds.
8. Record checkpoint hashes and experiment metadata.
9. Preserve previous reports and experiment results.
10. Avoid unnecessary changes to previously verified modules.
11. Record all known scientific and numerical limitations.
12. Do not commit or push without explicit authorization.

---

## 10. Final Project Vision

The long-term vision of AeroTwin is to create a unified physics-informed digital twin platform that combines aerodynamic flow reconstruction, thermal field prediction, fluid-solid coupling and interactive 3D visualization.

The platform is intended to provide a research foundation for investigating turbine operating behaviour and exploring scientific machine learning approaches for engineering simulation.

The final goal is to move from isolated aerodynamic and thermal PINN foundations towards an integrated, validated, geometry-aware turbine simulation platform.

**Current overall position:** Software foundations and analytical coupling have been implemented according to the reported milestones. Aerodynamic convergence improvement and real turbine validation remain future work.
