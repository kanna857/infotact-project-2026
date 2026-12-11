# AeroTwin – Literature Review (Structured Template)

> **Status:** Initial literature review scaffold created during Phase 1 (Project Organization & Dataset Setup). Specific papers, DOIs, and comparative findings are to be populated during systematic literature survey.

## 1. Review Scope & Themes

1. **Physics-Informed Neural Networks (PINNs) for Fluid Mechanics**
   - Original PINN formulation (automatic differentiation of PDE residuals + boundary/initial conditions).
   - Navier–Stokes PINN variants (velocity–pressure, streamfunction–vorticity, compressible Euler/Navier–Stokes).
2. **PINNs & Hybrid Surrogates for Airfoil Aerodynamics**
   - 2D airfoil flow prediction (e.g., NACA 0012 across angles of attack, freestream Mach numbers, and Reynolds regimes).
   - Multi-condition parametric PINNs and out-of-distribution generalization across unseen $(\text{Ma}_\infty, \alpha)$ operating points (see `research/experimental_design.md` and `research/generalization_strategy.md`).
   - Handling high-Reynolds-number compressible turbulent RANS flows (Spalart–Allmaras / eddy-viscosity closures + energy equation in PINNs).
   - Multi-scale / boundary-layer gradient challenges near airfoil walls and stagnation/suction peaks.
3. **Extension from 2D Airfoils to 3D Finite-Span Wings**
   - Coordinate parameterization and geometry encoding for 3D wings.
   - Tip-vortex and spanwise pressure distribution modelling.
4. **Aerodynamic Digital Twins & Mesh-Aware Scientific Visualization**
   - Surrogate inference vs. CFD turnaround time benchmarking methodology (distinguishing CFD prediction errors, PINN physics residuals, and CFD solver convergence residuals).
   - Unstructured mesh-aware visualization vs. cell-centroid Delaunay contour interpolation limitations: in AeroTwin's Phase 2 EDA (`docs/eda_visualization_methodology.md`), Figures 01–07 are interpolated visualizations of cell-centroid CFD values. They are not exact cell-wise Fluent contour renderings (whereas Figure 08 plots actual `.cas` computational mesh edges). Interactive 3D rendering (PyVista, Plotly) is planned for later phases.

## 2. Literature Tracking Table

| Study / Author (Year) | Geometry & Flow Regime | Governing Equations / Closure | Hybrid CFD Data + Physics? | Key Findings & Limitations |
|---|---|---|---|---|
| *To be populated* | — | — | — | — |

## 3. Next Actions

- Conduct targeted literature search across arXiv, Google Scholar, and aerospace/CFD journals covering turbulent RANS PINNs on NACA 0012 and 3D wing surrogates.
- Populate verified bibliographic entries and link findings to `research/research_gaps.md`.
