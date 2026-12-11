# AeroTwin – Research Gaps (Preliminary Framing)

> **Note:** Final research novelty claims will be established only after completing `research/literature_review.md`. Below are the concrete technical gaps and modelling challenges identified from our project scope and inspection of the NACA 0012 CFD dataset.

## 1. Domain-Specific Technical Gaps to Investigate

1. **Compressible vs. Incompressible Physics Mismatch:**
   - Standard introductory PINN fluid formulations enforce constant-density $\nabla \cdot \mathbf{u} = 0$, whereas realistic subsonic airfoil flows at $M_\infty = 0.3, \alpha = 10^\circ$ produce significant local density variations ($\rho \in [0.680, 1.282]\ \text{kg/m}^3$) near the leading-edge suction peak.
2. **Turbulent Closure Integration (Spalart–Allmaras RANS):**
   - Purely laminar Navier–Stokes residuals cannot match high-Reynolds-number RANS solutions where eddy viscosity $\mu_t$ (`SV_MU_T` up to `0.0185 Pa·s`) exceeds laminar viscosity (`~1.79e-5 Pa·s`) by orders of magnitude. Investigating how PINNs incorporate $\nu_{\text{eff}} = \nu + \nu_t$ or predict $\mu_t$ alongside $(u, v, p)$ is critical.
3. **Extreme Spatial Scale Separation (Boundary Layer vs. 150-Chord Far Field):**
   - The inspected mesh spans $X, Y \in [-65.25, +65.25]\ \text{m}$ around a `0.435 m` chord with near-wall cell distances down to `1.78e-10 m`. Uniform collocation sampling fails to resolve near-wall gradients without non-dimensionalization and wall-clustered sampling.
4. **Single-Condition vs. Multi-Condition Generalization & 2D-to-3D Extension:**
   - The currently available dataset covers a single operating point ($M = 0.3, \alpha = 10^\circ$). Generalizing across $(\text{Ma}, \alpha)$ and extending to 3D finite-span wings requires additional reference simulations and structured validation.
