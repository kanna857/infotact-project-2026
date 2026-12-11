# AeroTwin – System Architecture

## 1. Architectural Overview

AeroTwin is structured as a modular, stage-gated research pipeline combining reference CFD data with Physics-Informed Neural Networks (PINNs) and interactive flow-field visualization.

```text
[1. Raw CFD Data (datasets/raw/)]
   (ANSYS Fluent .cas / .dat)
               │
               ▼
[2. Data Extraction & Validation (src/data/, notebooks/)]
   - Parse Fluent Scheme/binary sections (NumPy / VTK)
   - Extract cell centroids (x, y) & fields (p, u, v, rho, T, mu_t, wall_dist)
   - Verify integrity, units, NaN/Inf absence -> datasets/processed/
               │
               ▼
[3. Physics & PINN Core (src/physics/, src/models/)]
   - Non-dimensionalization & boundary/collocation sampling
   - Neural network f_theta(x, y, [alpha, M]) -> (u, v, p, [rho])
   - Autograd PDE residuals (Continuity, Momentum, Energy/Closure)
               │
               ▼
[4. Hybrid Training & Tracking (src/training/)]
   - Combined loss: L = w_data * L_data + w_pde * L_pde + w_bc * L_bc
   - Checkpoints -> results/checkpoints/
               │
               ▼
[5. Validation & Benchmarking (src/evaluation/)]
   - Quantitative metrics (MAE, RMSE, relative L2) vs. CFD reference
   - Physical residual checks & measured inference-vs-CFD timing
   - Outputs -> results/metrics/
               │
               ▼
[6. Visualization & 3D Digital Twin (src/visualization/, results/figures/)]
   - 2D contour/streamline plots (Matplotlib, Plotly)
   - 3D wing extension & surface/volume rendering (PyVista)
```

## 2. Module Responsibilities (`src/`)

| Directory | Planned Responsibility |
|---|---|
| `src/data/` | Fluent `.cas`/`.dat` parsing, coordinate extraction, CSV/Parquet export, dataset splitting, scaling |
| `src/models/` | PyTorch PINN MLP / Fourier-feature / residual architectures |
| `src/physics/` | Automatic differentiation PDE residuals, boundary condition operators, non-dimensionalization |
| `src/training/` | Training loops, Adam/L-BFGS optimizers, loss weighting, checkpointing |
| `src/evaluation/` | Error metrics (MAE, RMSE, relative error), physics residual audit, inference benchmarking |
| `src/visualization/` | 2D airfoil contours/Cp plots and 3D PyVista/Plotly digital twin views |

## 3. Current Implementation State

- **Implemented:** Directory layout, raw CFD dataset preservation (`datasets/raw/`), metadata (`datasets/metadata/`), and verified binary inspection of `.cas`/`.dat`.
- **Pending:** CSV extraction (`datasets/processed/`), dependency installation (`vtk`, `pyvista`, `meshio`), EDA, and `src/` module implementation.
