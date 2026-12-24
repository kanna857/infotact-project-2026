# AeroTwin — Research Project

## Research Title

**Physics-Informed Neural Network-Based Digital Twin for Coupled Aerodynamic and Thermal Analysis of Turbine Blades**

## 1. Research Domain

- Artificial Intelligence and Machine Learning
- Scientific Machine Learning
- Physics-Informed Neural Networks (PINNs)
- Computational Fluid Dynamics (CFD)
- Heat Transfer
- Digital Twin Technology

## 2. Research Objective

To develop an integrated digital twin framework using Physics-Informed Neural Networks to investigate aerodynamic flow, thermal distribution, and fluid–solid heat transfer in turbine blade systems.

## 3. Dataset

**Dataset:** NACA 0012 Airfoil CFD Dataset

| Parameter | Value |
|---|---|
| Geometry | NACA 0012 |
| Chord length | 0.435 m |
| Mach number | 0.3 |
| Angle of attack | 10° |
| Flow | Steady compressible RANS |
| Turbulence model | Spalart–Allmaras |
| CFD software | ANSYS Fluent 16.2 |

### Dataset Variables

- `x`, `y`: Spatial coordinates (`m`)
- `p`: Static pressure (`Pa`)
- `u`, `v`: Velocity components (`m/s`)
- `T`: Static temperature (`K`)
- `rho`: Density (`kg/m^3`)
- `mu_lam`: Laminar dynamic viscosity (`Pa*s`)
- `nut`: Turbulent kinematic viscosity (`m^2/s`)
- `mu_t`: Turbulent dynamic viscosity (`Pa*s`)

Verified processed dataset size: `593,208` rows and `10` primary SI columns (`15` columns in the PINN training table adding `x_star`, `y_star`, `u_star`, `v_star`, `Cp`).

**Dataset recovery & verification status (Synchronized):** The original ANSYS Fluent `.cas` (`31,098,827` B, SHA-256 `6904fb70...baaed163`) and `.dat` (`100,231,100` B, SHA-256 `db48e2c1...86d34ad`) files were recovered locally, verified against documented SHA-256 checksums, packaged into [AeroTwin_Complete_Dataset](../AeroTwin_Complete_Dataset/reports/dataset_documentation.md), and locked in [final_dataset_manifest.json](../results/experiments/phase_b2_p6_lock/final_dataset_manifest.json) (raw binaries and `>100 MB` exports remain `.gitignore`d locally). Dual CSV export provenance (`118,684,396` B CAS-shoelace training CSV vs. `118,683,398` B DAT-centroid archival CSV; `0.0` difference across all 8 physical flow fields) is reconciled in [final_scientific_audit_revised.md](../final_paper/revised/final_scientific_audit_revised.md).

## 4. Project Modules

### M1 — Aerodynamic PINN

- CFD data processing.
- Neural network architecture.
- Physics-based loss functions.
- Velocity and pressure reconstruction.
- Aerodynamic validation.

### M2 — Thermal PINN

- Heat equation implementation.
- Temperature prediction.
- Material properties.
- Initial and boundary conditions.
- Analytical benchmarks.

### M3 — Geometry Processing

- 3D geometry import.
- Mesh processing.
- Surface and volume analysis.
- Synthetic turbine blade demonstration.

### M4 — Digital Twin Dashboard

- React frontend.
- FastAPI backend.
- Three.js visualization.
- Aerodynamic and thermal information.
- Interactive 3D viewer.

### M5 — Aerodynamic–Thermal Coupling

- Fluid–solid interface.
- Temperature continuity.
- Heat-flux continuity.
- Convective boundary conditions.
- Coupling residuals and losses.

### M6 — Aerodynamic Convergence & Phase B.2 Benchmark

- Balanced field scaling (`arcsinh` + `StandardScaler`, gradient-rebalanced data weights).
- Multi-region collocation & spatially separated `6 × 12` polar partition (`417,074 / 91,748 / 84,386`).
- Algebraic ideal-gas EOS, Huber PDE loss (`beta = 0.5`), curriculum weighting, and low-frequency Fourier encoding `(0.5, 1.0)`.
- Controlled CPU experiments and GPU-run configuration preparation.

Current status (Synchronized): CPU-only Stage 2 supervised baseline, Phase B RANS PINN, P1–P6 pilots, and Full Phase B.2 `P6` training (`57` epochs, `best_epoch = 32`) have been completed and audited in [phase_b2_p6_full_training_report.md](../reports/phase_b2/phase_b2_p6_full_training_report.md) and [final_scientific_audit_revised.md](../final_paper/revised/final_scientific_audit_revised.md); CUDA GPU acceleration for full Stage 1 M6 suites (`results/experiments/m6_*`) remains pending on this CPU-only host (`torch 2.10.0+cpu`, `cuda: False`).

## 5. Technology Stack

| Area | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Scientific Computing | NumPy, SciPy |
| Symbolic Mathematics | SymPy |
| Backend | FastAPI |
| Frontend | React, TypeScript |
| Visualization | Three.js |
| Testing | Pytest |
| IDE | Google Antigravity |

## 6. Governing Physics

### Heat Equation

$$
\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q
$$

### Temperature Continuity

$$
T_f = T_s
$$

### Heat-Flux Continuity

$$
-k_f \nabla T_f \cdot \mathbf{n}_\Gamma = -k_s \nabla T_s \cdot \mathbf{n}_\Gamma
$$

## 7. Current Research Limitations

1. Only one aerodynamic CFD operating condition (`M = 0.3, AoA = 10°`, `Re_c ≈ 3.04 × 10^6`) is currently available.
2. GPU-accelerated Stage 1 M6 sweeps remain unexecuted due to CPU-only local hardware; Stage 2 supervised baseline still outperforms Full Phase B.2 `P6` on held-out Test accuracy (`u* R^2 = 0.9051` vs. `0.2569`).
3. Independent PDE residual tails remain elevated at the early-stopped `P6` checkpoint, and source Fluent `.dat` section `3302` records final continuity residual ratio `0.2464` without stored `cl-1`/`cd-1` monitor histories.
4. Full coupled Spalart–Allmaras transport and Spalart–Shur curvature correction remain omitted (`mu_t*` uses a frozen Train-only surrogate in Phase B/B.2).
5. Real turbine CAD is not yet available (M3/M4 use synthetic demonstration geometry).
6. Real turbine material and thermal boundary-condition data are unavailable.
7. Experimental turbine validation has not been performed.

## 8. Future Work

- Execute GPU-accelerated convergence experiments across adaptive collocation, residual weighting, and coupled turbulence closures.
- Improve thermal PINN performance with realistic turbine alloy properties and boundary conditions.
- Integrate aerodynamic and thermal PINNs using the verified M5 coupling interfaces.
- Introduce real turbine CAD geometry.
- Investigate transient coupled simulations.
- Perform independent multi-condition CFD and experimental validation.
- Finalize peer-reviewed publications from the internal/preprint audit baseline ([aerotwin_research_paper_revised.pdf](../final_paper/revised/aerotwin_research_paper_revised.pdf)).

## 9. Research Contribution

The intended contribution is a unified PINN-based digital twin framework that combines aerodynamic reconstruction, thermal prediction, fluid–solid coupling, and interactive 3D visualization.

The research investigates how governing physical equations can be integrated into neural networks to improve physically consistent engineering predictions while honestly quantifying accuracy–physics trade-offs.

## 10. Expected Outcome

A modular research prototype demonstrating:

- Physics-informed aerodynamic reconstruction.
- Physics-informed thermal prediction.
- Mathematical fluid–solid coupling.
- Interactive 3D engineering visualization.
- Reproducible scientific evaluation.

**Project:** AeroTwin  
**Research Focus:** Coupled Aerodynamic and Thermal PINN-Based Digital Twin  
**Status:** Dataset recovered and SHA-256 locked; M1–M5 foundations, Phase B.2 P6 CPU benchmark, and revised pre-submission manuscript audit complete; GPU scaling, coupled CHT, real turbine CAD, and experimental validation pending.
