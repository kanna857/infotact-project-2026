# AeroTwin — Unified Aerodynamic and Thermal Digital Twin Architecture

**Official Project:** Infotact Solutions — AeroTwin: Physics-Informed Neural Networks  
**Document Type:** Non-Destructive Architecture & Engineering Blueprint (Planning Only)  
**Project Root:** `C:\Users\padma\OneDrive\Desktop\INFOTECH`  
**Audit Basis:** Verified repository state as of December 11, 2026 (`NO TRAINING`, `NO TEST-SET ACCESS`, `NO CFD SIMULATION`, `NO DESTRUCTIVE RESTRUCTURING`)

---

## 1. Official Project Requirements

The AeroTwin roadmap evolves the existing 2D NACA 0012 aerodynamic hybrid CFD-PINN research framework into a unified **Aerodynamic and Thermal Digital Twin Platform** composed of five tightly defined subsystems:

1. **Aerodynamic PINN Module:** Predicts steady compressible RANS velocity, static pressure, $C_p$, density (EOS), and eddy-viscosity fields around lifting surfaces (preserving the verified 2D NACA 0012 implementation and preparing 3D extension).
2. **Thermal PINN Module:** Solves 3D transient solid heat conduction $\rho_s c_{p,s} \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$ over spatiotemporal coordinates $(x, y, z, t)$ with configurable material properties and boundary/initial conditions.
3. **Coupled Aerodynamic–Thermal Interface:** Formulates coordinate-consistent fluid–solid interface temperature and heat-flux continuity across a staged progression (separate PINNs $\rightarrow$ one-way thermal coupling $\rightarrow$ conjugate heat transfer).
4. **3D Turbine Blade Geometry & Mesh Pipeline:** Provides CAD/mesh ingestion, surface/volume mesh processing, coordinate normalization, boundary-zone tagging, collocation sampling, and 3D mesh inspection.
5. **React + Three.js Digital Twin Dashboard:** Serves interactive 3D visualization with distinct aerodynamic and thermal views, time-series playback, parameter/inference controls, and quantitative validation telemetry.

---

## 2. Phase 1 Repository Audit & Component Inventory

### 2.1 Existing Implemented Modules & Assets (Verified)

| Layer | Existing Files | Implemented Capabilities | Verified Status |
|---|---|---|---|
| **Core Physics** (`src/physics/`) | `nondimensionalization.py`, `thermodynamics.py`, `transport_properties.py`, `compressible_rans.py`, `energy_equation.py`, `spalart_allmaras.py`, `boundary_conditions.py` | 2D compressible continuity, X/Y momentum (Stokes tensor), provisional total energy, Ideal Gas EOS, Sutherland viscosity, $k_{\text{eff}}$, verified SA algebraic closure ($\chi, f_{v1}, \mu_t$), geometric wall-distance & BC residuals | `27/27` unit tests + `15/15` SymPy MMS checks pass on CPU `float64`; full SA transport remains `PROVISIONAL_INCONCLUSIVE` |
| **Neural Architecture & Loss** (`src/models/`) | `pinn_baseline.py`, `losses.py` | `Stage1BaselinePINN` (`84,485` `float64` params, `MultiScaleCoordinateEncoder`, `SiLU` 6×128 MLP, freestream-anchored Softplus positivity guards, EOS/Sutherland/SA closures inside AD graph); `Stage1PINNLoss` (8 terms + masked outflow `NaN` + optional `field_scales`) | `7/7` model tests pass; CPU-first `float64` |
| **CFD Data & Splitting** (`src/data/`) | `fluent_reader.py`, `extract_naca0012.py`, `baseline_pipeline.py`, `spatial_split.py`, `condition_split.py`, `leakage_checks.py`, `split_metadata.py` | Legacy Fluent `.cas`/`.dat` reader (pure Python/NumPy); `BaselinePipelineBundle` (`593,208` cells); Tier 1 buffered split (`train 491,506`, `val 39,290`, `test 50,905`, `buffer 11,507`; `labels_sha256`); future `Cases 2–6` `ConditionSplitPlan` | `7/7` data tests + `8/8` pipeline/residual integration tests pass; only 1 CFD condition exists |
| **Training & Safeguards** (`src/training/`) | `config.py`, `samplers.py`, `safeguards.py`, `experiment_tracking.py`, `dry_run.py`, `pilot_runner.py`, `task19_experiments.py` | Deterministic seeding, `SchedulerConfig`, `EarlyStoppingMonitor`, `GradClipConfig`, stratified collocation (`CollocationSampler`, `MultiRegionCollocationSampler`), `SealedTestBundleProxy`, non-overwriting `ExperimentTracker`, checkpointing, Task 19 diagnostic & screening runner | `16/16` Task 16/17 tests + `5/5` Task 19 suite tests pass |
| **Evaluation & Visualization** (`src/evaluation/`, `src/visualization/`) | `pilot_validation.py`, `eda_naca0012.py` | Read-only frozen checkpoint evaluator (`max_parameter_delta == 0.0`), $C_p$/regression/residual stats, Matplotlib Delaunay triangulation contours (`372,070` ROI cells, `2,433` masked triangles) | `5/5` Task 18 evaluation tests pass |
| **Datasets & Experiment Records** | `datasets/raw/` (`.cas`, `.dat`), `datasets/processed/naca0012_cell_data.csv`, `datasets/metadata/`, `results/experiments/task17*`, `task18_evaluation/`, `task19_training_improvement/` | Baseline CFD data (`M=0.3, AoA=10°`), immutable SHA-256 checksums, Task 17 5-epoch pilot checkpoints, Task 18 sealed `test` evaluation report (`reports/task18_pilot_evaluation_report.md`), Task 19 diagnostics & partial improvement runs | Fully preserved; `test` split strictly sealed after Task 18 |

### 2.2 Dependency & Runtime Environment Audit (Observed)

| Dependency / Runtime | Current Host State | Notes for Unified Platform |
|---|---|---|
| Python / PyTorch / SciPy Stack | Python `3.14.0`, `torch==2.13.0+cpu` (`CUDA: False`), `numpy==2.4.4`, `pandas==2.3.3`, `scipy==1.17.1`, `sympy==1.14.0`, `matplotlib==3.11.0`, `pytest==9.1.1` | Verified CPU `float64` compute stack; no NVIDIA CUDA GPU present |
| Backend API Stack | `fastapi==0.136.1`, `uvicorn==0.46.0` | Already installed in active Python environment for inference serving |
| 3D Mesh / Visualization Stack | `pyvista`, `plotly`, `vtk`, `meshio` listed in `requirements.txt` — **NOT INSTALLED** in active Python `3.14.0` environment | Must be installed and tested when 3D geometry pipeline begins |
| Frontend Stack (`frontend/`) | **MISSING** (no `frontend/` directory, `package.json`, React, or Three.js packages exist) | Planned new application layer |

### 2.3 Summary: Reusable vs. Missing Components

- **Directly Reusable (Zero Rewrite):** `src/physics/*` (7 verified continuum/closure modules), `src/models/{pinn_baseline,losses}.py`, `src/data/*` (Fluent parser, SHA-256 manifests, leakage checks, Tier 1 splitter), `src/training/*` (experiment tracker, safeguards, samplers, early stopping, gradient monitoring), `src/evaluation/pilot_validation.py`, and installed `fastapi`/`uvicorn`.
- **Missing Components:**
  1. Trained multi-condition 2D/3D aerodynamic datasets (`Cases 2–6`, 3D finite wing / turbine blade CFD) and improved Stage 1 convergence (full `19C/19D` `w=2.0` training + `train`-fitted scaling verification was intentionally stopped per `NO TRAINING` directive).
  2. Complete `src/thermal/` subsystem (3D+t conduction PINN, IC/BC/material/heat-generation handlers, transient heat-transfer datasets).
  3. Complete `src/coupling/` subsystem (non-adiabatic fluid wall energy BC, surface interpolation, FSI temperature/heat-flux continuity operators).
  4. Complete `src/geometry/` subsystem (CAD/mesh readers, 3D blade zone identification, 3D distance/normal fields, actual turbine blade CAD/mesh files).
  5. Complete `src/digital_twin/` API/inference engine + `frontend/` React/Three.js dashboard.
  6. CUDA GPU compute environment for 3D + transient PINN optimization.

---

## 3. Phase 2 — Proposed Unified Modular Architecture (Non-Destructive Adaptation)

To satisfy the target unified layout **without deleting, renaming, moving, or breaking any existing file, import, checksum, or test path**, new domain packages will sit cleanly alongside existing Stage 1 packages using lightweight compatibility facade re-exports under `src/aerodynamics/`:

```text
INFOTECH/
├── datasets/                          # PRESERVED UNMODIFIED (raw .cas/.dat, processed CSV, metadata)
├── docs/ & research/ & reports/       # PRESERVED; architectural specs added strictly under reports/architecture/
│   ├── research/aerodynamic/          # Future aerodynamic multi-case & 3D studies
│   ├── research/thermal/              # Future solid conduction & turbine material studies
│   ├── research/coupled_simulation/   # Future CHT formulation & benchmark designs
│   └── reports/architecture/          # THIS DOCUMENT + requirements_traceability.md
├── results/                           # PRESERVED UNMODIFIED (task17, task18_evaluation, task19_training_improvement)
├── src/
│   ├── physics/, models/, data/, training/, evaluation/, visualization/   # PRESERVED EXISTING STAGE 1 CORE
│   ├── aerodynamics/                  # Non-destructive unified facade + 3D wing/blade extensions
│   │   ├── models/                    # Re-exports Stage1BaselinePINN/Loss + future 3D AeroPINN3D
│   │   ├── physics/                   # Re-exports src.physics.* + future 3D RANS (z/w) operators
│   │   ├── data/                      # Re-exports src.data.* + future multi-case/3D loaders
│   │   └── evaluation/                # Re-exports src.evaluation.* + future 3D CL/CD/spanwise checks
│   ├── thermal/                       # NEW: 3D transient solid heat conduction PINN
│   │   ├── models/                    # ThermalConductionPINN, material/parameter encoders
│   │   ├── physics/                   # 3D+t heat PDE residual, Fourier k(T) flux, IC/BC residuals
│   │   ├── data/                      # FEM/CFD solid temperature loaders, IC/BC/collocation samplers
│   │   └── evaluation/                # Transient RMSE/MAE, energy conservation & Biot-number checks
│   ├── coupling/                      # NEW: Aerodynamic–Thermal FSI interface
│   │   ├── interface_conditions/      # Non-adiabatic fluid thermal BC & stage gating (Stage A/B/C)
│   │   ├── heat_flux/                 # Fluid k_eff*dT/dn vs solid k_s*dT/dn continuity residuals
│   │   └── temperature_continuity/    # T_fluid == T_solid interface projection & residual norms
│   ├── geometry/                      # NEW: 3D turbine blade CAD & mesh pipeline
│   │   ├── cad_ingestion/             # STEP/IGES/STL readers & geometric validators (external input)
│   │   ├── mesh_processing/           # VTK/Gmsh/CGNS surface & volume extraction, zone tagging
│   │   └── coordinate_transforms/     # Airfoil/blade normalization, spanwise/cylindrical transforms, 3D d_geom
│   └── digital_twin/                  # NEW: Serving & inference gateway (FastAPI/Uvicorn)
│       ├── api/                       # REST/JSON endpoints for Aero, Thermal, Coupling & Geometry metadata
│       ├── inference/                 # Read-only checkpoint registry, batched CPU/GPU field evaluation
│       └── visualization/             # Mesh-decimated glTF/JSON/contour serializers for frontend consumption
└── frontend/                          # NEW: React + TypeScript + Three.js application
    └── src/
        ├── components/                # UI controls, mode switcher, material input forms, status badges
        ├── views/                     # Dedicated Aerodynamic View, Thermal View, Geometry Inspector View
        ├── visualizations/            # Three.js R3F blade mesh, vector glyphs, vertex/texture colormaps
        └── dashboard/                 # Multi-panel layout, validation telemetry charts, playback timeline
```

*Adaptation Principle:* Every existing import path (`from src.physics...`, `from src.models...`, `from src.data...`, `from src.training...`, `from src.evaluation...`) remains 100% functional, and all existing `tests/` suites remain preserved untouched.

---

## 4. Phase 3 — Aerodynamic Module Specification & Current Baseline State

### 4.1 Verified Mathematical Formulation (2D Steady Compressible RANS)

Reused directly from `src/physics/`:
- **Continuity (`compressible_rans.py`):** $\nabla \cdot (\rho \mathbf{u}) = 0$ (verified operator + SymPy MMS + global mass balance `2.80e-8`).
- **X- & Y-Momentum (`compressible_rans.py`):** $\nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u} + p \mathbf{I} - \boldsymbol{\tau}_{\mathrm{eff}}) = \mathbf{0}$ using Stokes' hypothesis and $\mu_{\mathrm{eff}} = \mu_{\mathrm{lam}}(T) + \mu_t$, where $\mu_{\mathrm{lam}}$ follows Sutherland's law (`transport_properties.py`) and $\rho = p/(RT)$ (`thermodynamics.py`).
- **Total Energy (`energy_equation.py` — PROVISIONAL):** $\nabla \cdot (\rho \mathbf{u} H) = \nabla \cdot (k_{\mathrm{eff}} \nabla T) + \nabla \cdot (\boldsymbol{\tau}_{\mathrm{eff}} \cdot \mathbf{u})$ with $H = c_p T + \frac{1}{2}(u^2 + v^2)$ and $k_{\mathrm{eff}} = k_{\mathrm{lam}} + \frac{c_p \mu_t}{\mathrm{Pr}_t}$. Marked `PARTIAL / PROVISIONAL` because the `.cas` Scheme header flags `(energy/kinetic? #f)` and `(energy/pressure-work? #f)` while `.dat` balances $H$; exact native Fluent discrete equivalence is **not claimed**.
- **Spalart–Allmaras Closure vs. Transport (`spalart_allmaras.py`):** Algebraic eddy viscosity $\chi = \rho \tilde{\nu} / \mu_{\mathrm{lam}}$, $f_{v1} = \chi^3 / (\chi^3 + C_{v1}^3)$, $\mu_t = \rho \tilde{\nu} f_{v1}$ matches `.dat` to `4.84e-16` max relative error (`VERIFIED`). Full SA transport PDE $\mathcal{R}_{\mathrm{SA}}$ remains **DISABLED (`PROVISIONAL_INCONCLUSIVE`)** because Fluent's enabled curvature correction (`curvature-correction? #t`, $f_{r1}$) and $\tilde{S}$ production limiter are unexported and unverified.

### 4.2 Data Limitations & Honest Validation Status

- **Single Condition Only:** Baseline covers NACA 0012 at $M_\infty = 0.3$, $\alpha = 10^\circ$, $c = 0.435\ \text{m}$, $\mathrm{Re}_c \approx 3.04 \times 10^6$ (`593,208` cells). Planned multi-condition `Cases 2–6` and 3D wing/blade CFD cases do not exist yet.
- **Task 17 / Task 18 Pilot Evaluation Status:** On the untouched `test` partition (`50,905` cells), the 5-epoch (`100`-step) Task 17 checkpoint (`data_weight = 0.1`) **does not accurately predict the aerodynamic flow field** (`u` MAE = `65.72 m/s`, Rel $L_2 = 0.8619`; `v` MAE = `6.47 m/s`; `p` MAE = `1,032.04 Pa`, gauge-$p$ Rel $L_2 = 0.9575$; $C_p$ MAE = `0.1618`, RMSE = `0.2000`, nearly flat $C_p$).
- **Task 19 Root-Cause & Pre-Halt Screening Insights (`val` partition `39,290` cells; `test` strictly sealed):**
  - Diagnostics showed `nut_ff_star` ($\in [4.02\times 10^{-7}, 31.61]$) produced **`99.45%` of `train` `data_loss`** (`MSE = 79.10` vs. `p_prime_star` `0.189` and `u_star` `0.166`), while `wall_bc` (`grad = 2.008`) overpowered unscaled velocity data gradients by **`245x`**, collapsing early near-field velocities.
  - Screening experiments (`20` epochs, `15` steps/epoch): at `w=0.1` (`19A`) and `w=0.5` (`19B-w05`), aerodynamic early stopping halted at Epoch 8 back to Epoch 0. Increasing `data_weight` enabled learning past Epoch 0: `19B-w10` (`w=1.0`, best epoch 12) reduced `val u MAE` from Task 17's `75.78` to `26.35 m/s` (`Cp RMSE = 0.4540`), and `19B-w20` (`w=2.0`, best epoch 10) improved further to `u MAE = 24.85 m/s`, `gauge_p Rel L2 = 0.8651`, `Cp RMSE = 0.4291`. `19C`/`19D` follow-up at `w=2.0` with `train`-only field scaling was cleanly halted prior to completion to honor the `NO TRAINING` architecture phase rule.

---

## 5. Phase 4 — Thermal PINN Module Design (`src/thermal/`)

### 5.1 Governing Equation (Transient 3D Heat Conduction)

$$\rho_s c_{p,s} \frac{\partial T_s}{\partial t} = \nabla \cdot \big(k_s(\mathbf{x}, T_s)\,\nabla T_s\big) + Q(\mathbf{x}, t), \qquad (\mathbf{x}, t) = (x, y, z, t) \in \Omega_{\mathrm{solid}} \times [0, t_{\max}]$$

with variables and dimensional units:
- $T_s(\mathbf{x}, t)$: Solid temperature $[\mathrm{K}]$ (strict positivity $T_s > 0$ enforced).
- $\rho_s$: Solid material density $[\mathrm{kg/m^3}]$.
- $c_{p,s}$: Solid specific heat capacity $[\mathrm{J/(kg\,K)}]$.
- $k_s$: Solid thermal conductivity $[\mathrm{W/(m\,K)}]$ (supports constant isotropic $k_s$ and smooth analytical/tabulated $k_s(T_s)$).
- $Q(\mathbf{x}, t)$: Volumetric heat source/sink $[\mathrm{W/m^3}]$ (defaults to `None` / $0$ unless explicitly supplied).

**Nondimensional Formulation:** Using characteristic length $L_{\mathrm{ref}}$, thermal diffusivity $\alpha_0 = k_{\mathrm{ref}} / (\rho_{s,\mathrm{ref}} c_{p,\mathrm{ref}})$, Fourier time scale $t_{\mathrm{ref}} = L_{\mathrm{ref}}^2 / \alpha_0$, and temperature scale $(T_{\mathrm{ref}}, \Delta T_{\mathrm{ref}})$:
$$\mathbf{x}^* = \frac{\mathbf{x}}{L_{\mathrm{ref}}},\quad t^* = \frac{t}{t_{\mathrm{ref}}},\quad \theta = \frac{T_s - T_{\mathrm{ref}}}{\Delta T_{\mathrm{ref}}},\quad \hat{\rho}\hat{c}_p \frac{\partial \theta}{\partial t^*} = \nabla^* \cdot \big(\hat{k}(\theta)\,\nabla^* \theta\big) + Q^*$$

### 5.2 Network Architecture & Formulations (`src/thermal/`)

| Component | Design Specification |
|---|---|
| **`ThermalConductionPINN` (`models/`)** | Inputs: `(x*, y*, z*, t*)` + optional parametric material/operating vector `[Fo, Bi, T_hot*, T_cool*]`. Multi-scale Fourier/asinh spatial + time encoder (`C^inf`), residual `SiLU`/`Tanh` MLP backbone, scalar head mapping cleanly to $\theta$ and $T_s = T_{\min} + \mathrm{softplus}(\cdot)$ or hard IC ansatz $T_s(\mathbf{x}, t) = T_0(\mathbf{x}) + (1 - e^{-t^*/\tau_{\mathrm{ic}}})\,\Delta T_{\mathrm{ref}}\,\mathcal{N}_\theta(\mathbf{x}^*, t^*)$. |
| **Initial Condition (IC)** | Optional soft loss $\mathcal{L}_{\mathrm{IC}} = \mathrm{MSE}\big(T_s(\mathbf{x}, 0) - T_0(\mathbf{x})\big)/\Delta T_{\mathrm{ref}}^2$ or exact hard IC ansatz when $T_0(\mathbf{x})$ is analytically/smoothly defined on $\Omega_{\mathrm{solid}}$. |
| **Boundary Conditions (BCs)** | Disjoint tagged surface zones supporting: (a) **Dirichlet:** $T_s - T_D = 0$, (b) **Neumann / Insulated:** $-k_s (\nabla T_s \cdot \mathbf{n}) - q''_N = 0$, (c) **Robin Convective Cooling (e.g., internal channels):** $-k_s (\nabla T_s \cdot \mathbf{n}) - h_c (T_s - T_{\mathrm{cool}}) = 0$, and (d) **Coupled FSI Surface:** delegated to `src/coupling/`. |
| **Heat-Equation Residual (`physics/`)** | `heat_conduction_residual(coords_xyzt, T_s, rho_s, cp_s, k_s, Q)` computing exact 1st-order $\partial_t T_s$ and 2nd-order divergence $\nabla \cdot (k_s \nabla T_s)$ via PyTorch `autograd` (`create_graph=True`, `float64` reference verification + SymPy 3D+t MMS suite). |
| **Collocation & Data Sampling (`data/`)** | Deterministic stratified sampling over: (1) interior solid volume $\times [0, t_{\max}]$ (with optional causal time-weighting), (2) $t = 0$ IC manifold, (3) tagged external/internal-channel boundary triangles, and (4) optional transient FEM/CHT reference temperature field `L_data_T`. |
| **Explicit Configuration Schema** | `ThermalMaterialConfig(material_name, rho_s, cp_s, k_s_or_curve, valid_T_range_K)` and `ThermalBoundaryConfig(zone_type_map, h_conv, T_coolant, q_flux, T_init)` use **strictly optional/sentinel `MISSING_REQUIRED_INPUT` fields** — no turbine superalloy (e.g., Inconel/CMSX-4) properties or heat-transfer coefficients are fabricated. |

---

## 6. Phase 5 — Coupled Aerodynamic–Thermal Interface Design (`src/coupling/`)

### 6.1 Governing Interface Conditions ($\Gamma_{\mathrm{fsi}}$)

Let $\mathbf{n}$ denote the unit surface normal pointing from solid into fluid on $\Gamma_{\mathrm{fsi}}$:
1. **Temperature Continuity (`temperature_continuity/`):**
   $$\mathcal{R}_{T,\Gamma} = \frac{T_{\mathrm{fluid}}(\mathbf{x}) - T_{\mathrm{solid}}(\mathbf{x}, t)}{\Delta T_{\mathrm{ref}}} = 0 \qquad \forall \mathbf{x} \in \Gamma_{\mathrm{fsi}}$$
2. **Heat-Flux Continuity (`heat_flux/`):**
   $$\mathcal{R}_{q,\Gamma} = \frac{1}{q''_{\mathrm{ref}}}\Big[\underbrace{\big(-k_{\mathrm{eff}}(\mathbf{x})\,\nabla T_{\mathrm{fluid}}(\mathbf{x}) \cdot \mathbf{n}\big)}_{\text{Fluid-side conductive/turbulent flux}} - \underbrace{\big(-k_s(\mathbf{x}, T_s)\,\nabla T_{\mathrm{solid}}(\mathbf{x}, t) \cdot \mathbf{n}\big)}_{\text{Solid-side conductive flux}}\Big] = 0$$
   where $k_{\mathrm{eff}} = k_{\mathrm{lam}} + \frac{c_p \mu_t}{\mathrm{Pr}_t}$ reuses `effective_thermal_conductivity` (`src/physics/transport_properties.py`) evaluated along fluid surface boundary normals.

### 6.2 Coordinate & Mesh Alignment Requirements

- Both PINNs consume aligned dimensionless spatial coordinates $\mathbf{x}^* = (\mathbf{x} - \mathbf{x}_0)/L_{\mathrm{ref}}$ referenced to one common physical datum.
- Fluid surface normals and solid outward normals on $\Gamma_{\mathrm{fsi}}$ satisfy $\mathbf{n}_{\mathrm{fluid}} = -\mathbf{n}_{\mathrm{solid}}$ (verified explicitly by dot-product sign audit before loss assembly).
- **Mesh Interpolation:** When reference data come from distinct fluid and solid meshes (non-conformal $\Gamma_{\mathrm{fsi}}$), surface quantities ($T_w$, $q''_w$) use surface-triangle barycentric projection (`scipy.spatial.cKDTree` constrained by normal angle compatibility $\mathbf{n}_f \cdot \mathbf{n}_s < -0.95$) rather than unconstrained 3D nearest-neighbor interpolation, preventing suction/pressure or trailing-edge cross-contamination.

### 6.3 Three-Stage Coupling Progression (Strictly Separated)

| Stage | Definition | Fluid Wall Thermal Condition | Status |
|---|---|---|---|
| **Stage A — Uncoupled Separate PINNs** | Independent Aerodynamic PINN & Thermal PINN trained/evaluated on their own domains | Fixed isothermal or adiabatic ($q''_n = 0$, as in current NACA 0012 baseline) | Aero 2D baseline implemented; Thermal planned |
| **Stage B — One-Way Thermal Coupling** | Frozen Aerodynamic PINN predicts boundary-layer recovery/adiabatic wall $T_{\mathrm{aw}}(\mathbf{x})$ and convective coefficient $h(\mathbf{x})$ (or wall flux $q''_f(\mathbf{x})$) passed as external BC forcing to the transient Thermal PINN | Frozen fluid solution ($\frac{\partial T_f}{\partial n}$ unaffected by solid $T_s$) | Planned |
| **Stage C — Fully Coupled Conjugate Heat Transfer (CHT)** | Alternating/joint residual minimization enforcing $\mathcal{R}_{T,\Gamma} = 0$ and $\mathcal{R}_{q,\Gamma} = 0$; requires upgrading fluid wall BC from adiabatic (`adiabatic_wall_heat_flux_residual`) to conjugate flux exchange and steady/quasi-steady or unsteady fluid energy consistency | Active non-adiabatic conjugate wall ($T_f = T_s$, $k_{\mathrm{eff}}\partial_n T_f = k_s \partial_n T_s$) | **Planned / NOT YET IMPLEMENTED OR VALIDATED** |

---

## 7. Phase 6 — 3D Turbine Blade Geometry & Mesh Pipeline (`src/geometry/`)

### 7.1 Pipeline Stages

1. **CAD / Mesh Ingestion (`cad_ingestion/`):** Accept engineering CAD (`STEP`, `IGES`) via optional CAD kernels (`cadquery`/`OCP`) or discrete surface/volume meshes (`VTK`/`VTU`, `Gmsh .msh`, `CGNS`, `STL`) via `meshio`/`vtk`. Preserve unmodified source files under `datasets/raw/geometries/` with SHA-256 manifests.
2. **Surface & Volume Processing (`mesh_processing/`):** Extract surface boundary elements (`triangles`/`quads`), volume elements (`tetrahedra`/`hexahedra`/`wedges`), water-tightness checks, face unit normals, cell volumes, and explicit zone-ID mappings (`pressure_side`, `suction_side`, `leading_edge`, `trailing_edge`, `hub`, `shroud_tip`, `cooling_passage`, `fsi_interface`).
3. **Coordinate Normalization & Geometric Queries (`coordinate_transforms/`):** Affine normalization $\mathbf{x}^* = (\mathbf{x} - \mathbf{x}_{\mathrm{origin}})/c_{\mathrm{ref}}$, cylindrical/blade-aligned transforms $(r, \theta, z)$ for rotor/stator stages, and exact `float64` 3D point-to-surface-triangle distance (`cKDTree` + exact triangle projection) + solid/fluid inside-outside winding tests.
4. **Collocation & Visualization (`mesh_processing/` + `digital_twin/visualization/`):** Sample 3D fluid boundary-layer/wake/tip-clearance points, 3D solid interior/surface points, and $\Gamma_{\mathrm{fsi}}$ interface pairs; serialize decimated surface meshes (`glTF`/`BufferGeometry` JSON) for Three.js rendering.

### 7.2 Missing Geometry Disclosure

**No 3D turbine blade or 3D finite-span wing CAD/mesh file currently exists anywhere in `INFOTECH/`.** Existing geometry consists exclusively of the 2D NACA 0012 airfoil wall extracted from `NACA_0012_M03_AoA10_static_C0435.cas` (`1,356` 2D wall segments). **No synthetic/generic placeholder blade geometry has been invented or substituted as engineering geometry.**

---

## 8. Phase 7 — Digital Twin Frontend Architecture (`frontend/` + `src/digital_twin/`)

### 8.1 Backend Inference Service (`src/digital_twin/`, FastAPI + Uvicorn)

Leverages already-installed `fastapi==0.136.1` and `uvicorn==0.46.0` in pure read-only inference mode:
- `GET /api/v1/health` — environment (`CPU`/`CUDA`), model registry, checkpoint SHA-256 integrity status.
- `GET /api/v1/geometry/{asset_id}/mesh` — verified surface vertices, triangle indices, zone tags, chord/span scales.
- `POST /api/v1/predict/aerodynamics` — evaluates frozen Aero PINN checkpoint (`p, u, v, [w], Cp, M_local`) and physics residual diagnostics on requested surface/slice coordinates.
- `POST /api/v1/predict/thermal` — evaluates frozen Thermal PINN at time $t$ (or sequence $[t_0, \dots, t_k]$) and solid/material parameters ($\rho_s, c_{p,s}, k_s, Q$) within verified parameter bounds.
- `POST /api/v1/predict/coupled` — serves Stage B/C interface $T_\Gamma$ and heat-flux $q''_\Gamma$ profiles (gated until coupling modules exist and pass validation).
- `GET /api/v1/experiments/{exp_id}/metrics` — serves saved experiment curves, validation/test reports, and explicit model limitations.

### 8.2 React + Three.js Dashboard (`frontend/src/`)

| Subsystem | Components & Responsibilities | Visual Isolation Rule |
|---|---|---|
| **`views/`** | `AerodynamicView`, `ThermalView`, `CoupledInterfaceView`, `GeometryAuditView`, `ValidationMetricsView` | **Aerodynamic** (`p, Cp, u, v, w`) and **Thermal** ($T_s(t), \nabla T_s, q''$) render modes are strictly separated with distinct legends, colorbars, units (`Pa / m/s / -` vs. `K / W/m²`), and caveat banners (`CFD ref vs. unvalidated`). |
| **`visualizations/`** | `@react-three/fiber` Three.js 3D blade/wing viewer: vertex-colored scalar fields, surface streamlines/velocity vectors (Aero mode), animated solid temperature slices & hotspot contour overlays (Thermal mode), camera presets (`LE`, `TE`, `Tip`, `Root`) | Displays explicit *"Interpolated PINN/CFD Field — Not Direct Fluent Cell Output"* provenance tags matching Task 14–18 EDA rules. |
| **`components/`** | Mode switcher, `time` scrubber ($t \in [0, t_{\max}]$ playback with play/pause/step), operating condition inputs (Mach/AoA gated to supported trained ranges), thermal parameter estimation / sensitivity panel ($k_s, \rho_s, c_{p,s}, h, Q$), checkpoint & dataset SHA-256 badge | Unsupported/untrained operating conditions (e.g., unseen Mach/AoA or missing blade CAD) are visibly locked/flagged rather than silently extrapolated. |
| **`dashboard/`** | Layout shell + synchronized validation & training telemetry charts (MAE/RMSE/$C_p$, residual distributions, inference latency vs. CFD baseline) | Never fetches or tunes on sealed evaluation test splits dynamically. |

---

## 9. Missing Datasets & Physical Parameters Registry

| Category | Required Artifact / Parameter | Current State | Impact |
|---|---|---|---|
| **Multi-Condition 2D CFD** | NACA 0012 Fluent/OpenFOAM `Cases 2–6` ($M \in \{0.2, 0.3, 0.4\}$, $\alpha \in \{0^\circ, 5^\circ, 10^\circ, 15^\circ\}$) | **MISSING** | Blocks Tiers 2–4 generalization experiments |
| **3D Geometry** | 3D NACA finite-span wing + real turbine blade CAD (`STEP`/`IGES`) or volume/surface mesh (`.msh`/`.vtk`/`.cgns`) | **MISSING** | Blocks `src/geometry/` validation & Three.js blade viewer |
| **3D Aero / CHT CFD** | 3D wing / turbine passage compressible RANS CFD + interface heat flux $q''_w(\mathbf{x})$ reference data | **MISSING** | Blocks 3D Aerodynamic PINN & Stage B/C validation |
| **Solid Material Properties** | Blade alloy $\rho_s\ [\mathrm{kg/m^3}]$, $c_{p,s}\ [\mathrm{J/(kg\,K)}]$, $k_s(T)\ [\mathrm{W/(m\,K)}]$, volumetric heat $Q(\mathbf{x}, t)$ | **MISSING** | Required explicit inputs before running `src/thermal/` on physical turbine cases |
| **Thermal IC/BCs & Reference** | Initial temperature $T_0(\mathbf{x})$, internal cooling $h_c, T_{\mathrm{cool}}$, transient FEM/CHT reference $T_{\mathrm{ref}}(\mathbf{x}, t)$ | **MISSING** | Blocks empirical thermal & CHT validation |
| **Experimental Benchmarks** | Wind-tunnel $C_p$ or turbine rig thermal measurements (e.g., NASA/Mark II/C3X) | **MISSING** | Current validation is CFD-reference only |

---

## 10. Hardware Constraints & Compute Strategy

- **Current Host:** Windows 11 (`10.0.26300`), `12` logical CPUs, `15.72 GiB` RAM, **`torch==2.13.0+cpu`** (integrated Intel Iris Xe graphics only, **zero NVIDIA CUDA device available**).
- **Observed CPU Bottlenecks:** Task 17 (`5` epochs × `20` steps in `float64`) took `191.75 s`; Task 19 (`6` screening runs × `8–20` epochs × `15` steps in `float64`) took `26m 18s`.
- **Scaling Impact:** 3D compressible RANS (`+z, +w`) and 3D+t transient conduction (`+z, +t`) double/triple second-order AD graph sizes and collocation point requirements (`10^4`–`10^5` points/step).
- **Compute Plan:** Keep `float64` CPU verification as the permanent mathematical/MMS oracle and lightweight API inference fallback; provision a **CUDA GPU environment** (re-running Task 10 GPU tensor/AD/determinism verification cleanly) prior to 3D aerodynamic, thermal, or CHT PINN training.

---

## 11. Phased Development Milestones & Recommended Implementation Order

| Milestone | Scope | Entry Criteria | Exit Verification |
|---|---|---|---|
| **M0 — Stage 1 2D Aero Convergence (On Hold until Training Approved)** | Complete Task 19 `19C/19D` (`w=2.0`, 5-region sampling, train-std scaling) & extended training (`train`/`val` only), then one-time unsealing of Task 18 `test` set if validation accuracy meets targets | Human review & permission to train | Improved `val` & `test` MAE/RMSE/$C_p$ vs. Task 18 |
| **M1 — Unified Namespace & API Foundation** | Add non-destructive `src/aerodynamics/` re-export facade + `src/digital_twin/` read-only FastAPI backend (serving existing Task 17/18/19 artifacts & 2D NACA 0012 viewer data) | Architecture review approved (this doc) | `pytest` green (0 broken imports) + API endpoint contract tests |
| **M2 — Thermal Conduction Module (`src/thermal/`)** | Implement 3D+t heat conduction PDE + `ThermalConductionPINN` + SymPy 3D+t MMS + analytical benchmark tests (1D/3D Dirichlet/Robin slabs) | None (analytical MMS uses exact closed-form math) | 100% unit + SymPy MMS + analytical convergence tests pass |
| **M3 — 3D Geometry Ingestion (`src/geometry/`)** | Install `vtk`/`meshio`/`pyvista`; implement CAD/mesh loaders, normalization, zone tagging, `float64` 3D triangle `d_geom`; validate once real wing/turbine blade CAD/mesh arrives | Actual 3D wing/blade geometry file supplied | Mesh integrity, watertightness, normal orientation & distance tests pass |
| **M4 — Fluid–Solid Coupling (`src/coupling/`)** | Stage A/B one-way FSI operators + non-adiabatic fluid wall BC + Stage C CHT residual operators + coupled analytical MMS / literature benchmark | M2 + M3 + thermal/aero BCs defined | Coupled $T_\Gamma, q''_\Gamma$ continuity MMS + conservation tests pass |
| **M5 — React + Three.js Dashboard (`frontend/`)** | Build interactive React + Three.js UI connected to FastAPI (`Aerodynamic` vs. `Thermal` views, time playback, parameter panel, validation charts) | M1 + Node/Vite toolchain provisioned | E2E UI/API schema & rendering checks pass |
| **M6 — 3D & Multi-Condition Training / CHT Validation** | Generate/ingest `Cases 2–6` & 3D CHT datasets on CUDA GPU; train and validate Tiers 2–4 & CHT PINNs | M0–M4 + CUDA GPU + external CFD/CHT datasets | Held-out CFD/CHT benchmark accuracy & timing report |

---

## 12. Scientific Validation Strategy

1. **Level 1 — Closed-Form Calculus & SymPy MMS (CPU `float64`):** Every new PDE operator (`3D RANS`, `Transient Heat Equation`, `Interface Flux/Temp Continuity`) must pass independent SymPy analytical first/second/mixed derivative & PDE residual checks down to `float64` machine precision (`rel_l2 < 1e-12`) before any neural training.
2. **Level 2 — Software & Leakage Unit Tests:** Strict split isolation (`SealedTestBundleProxy`, zero shared boundary/mesh-edge leakage, train-only scaler fitting, SHA-256 weight immutability checks during inference, collision-safe `ExperimentTracker`).
3. **Level 3 — Canonical Analytical Benchmarks:** Validate `ThermalConductionPINN` against exact closed-form unsteady heat conduction benchmarks (e.g., 1D/3D separation-of-variables transient cooling with Robin/Dirichlet BCs) prior to using empirical turbine geometry.
4. **Level 4 — Multi-Tier Reference CFD / CHT Holdout:** Evaluate accuracy (`MAE`, `RMSE`, `Rel L2`, $C_p$, $T_w$, $q''_w$), unweighted AD physics residuals, and measured wall-clock speedup against held-out CFD/FEM/CHT simulations (`Tiers 1–4`). Never infer generalization from Tier 1 spatial splits or from training loss reduction alone.

---

## 13. Risks & Limitations

1. **Multi-Scale Stiffness & Loss Balancing:** Task 18/19 proved that unnormalized multi-field losses (`nut_ff_star` vs. $u, v, p'$) and strong boundary losses collapse aerodynamic predictions. Thermal-fluid coupling introduces additional multi-timescale stiffness (fluid convective vs. solid thermal Fourier scales $\sim 10^3$–$10^5\times$).
2. **Provisional Fluid Energy & SA Closure Equations:** Conjugate heat transfer depends directly on fluid wall heat flux $q''_f = -k_{\mathrm{eff}} \nabla T_f \cdot \mathbf{n}$; unresolved SA transport (`f_r1`) and Fluent energy-flag discrepancies directly limit fluid-side turbulent thermal transport $k_{\mathrm{eff}} = k_{\mathrm{lam}} + c_p \mu_t / \mathrm{Pr}_t$ until verified against non-adiabatic RANS benchmarks.
3. **Hardware & Library Readiness Gap:** Extending to 3D blades and 3D+t transient CHT is computationally infeasible for full training on CPU-only `torch==2.13.0+cpu`, and `pyvista`/`vtk`/`meshio`/`plotly` + React/Node packages are not yet installed.
4. **Missing Domain Assets:** Turbine blade geometry, solid alloy properties, and 3D CFD/CHT reference data do not yet exist in the workspace and must be externally supplied or simulated separately.
