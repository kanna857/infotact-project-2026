# AeroTwin — Stage 2: Baseline Aerodynamic Neural Network Training Report

> **Scope Disclaimer:** This model is a purely **supervised, data-driven baseline MLP** — it is **not** a Physics-Informed Neural Network (PINN). It was trained solely on cell-level CFD labels using MSE loss and does **not** enforce or guarantee compliance with the compressible Navier–Stokes equations, energy equation, ideal gas law, or Spalart–Allmaras turbulence closure.

## 1. Dataset & Integrity Verification
- **Source file (read-only, unmodified):** `AeroTwin_Complete_Dataset/datasets/processed/naca0012_pinn_dataset.csv`
- **Verified shape:** `593,208` rows × `15` columns (`0` NaN, `0` Inf)
- **Inputs:** `x_star`, `y_star`
- **Outputs:** `u_star`, `v_star`, `Cp`
- **Extrema handling:** All physically meaningful extrema (leading-edge suction peak, stagnation region, reversed-flow pocket) were preserved verbatim.

| Variable | Min | Median | Mean | Std | Max |
|---|---:|---:|---:|---:|---:|
| `x_star` | -142.6943 | 0.9505 | 7.2110 | 26.2923 | 149.8170 |
| `y_star` | -142.7807 | 0.0263 | 1.3694 | 15.9217 | 143.9187 |
| `u_star` | -0.6716 | 0.9385 | 0.7949 | 0.3353 | 2.0751 |
| `v_star` | -0.1162 | 0.1109 | 0.1359 | 0.2347 | 2.6069 |
| `Cp` | -7.1208 | 0.0062 | -0.1527 | 0.7908 | 1.0235 |

## 2. Spatially Separated Partition Design
Random point splitting alone overestimates generalization on dense CFD grids because neighboring cell centroids lie micrometers apart. Instead, the domain was divided into **72 disjoint 2D polar blocks** (`6` radial rings around mid-chord `(x*=0.5, y*=0.0)` × `12` angular sectors of `30°`), assigning **48 blocks to Train**, **12 blocks to Validation**, and **12 blocks to Test** (`2` non-adjacent sectors per ring for Val and `2` for Test; **0 block overlap**):

- **Train:** `417,074` cells (`70.31%`)
- **Validation:** `91,748` cells (`15.47%`)
- **Test:** `84,386` cells (`14.23%`)

This evaluates genuine spatial interpolation across unseen contiguous wedges covering the inner boundary layer, near-field, mid-field, wake, and far-field simultaneously. See `outputs/baseline/figures/spatial_split_map.png`.

## 3. Input & Output Scaling
Pilot benchmarking on CPU immediately showed that linear `StandardScaler` on raw `(x*, y*)` (`std ≈ 26.3 c`) compresses the entire airfoil chord `[0, 1]` into width `0.038`, stalling learning (`va_mse = 0.484` after 4 pilot epochs vs `0.295` with `asinh`). Therefore:
- **Inputs:** Smooth, invertible, $C^\infty$-differentiable coordinate transform $\tilde{x} = \operatorname{asinh}((x^* - 0.5)/0.25)$, $\tilde{y} = \operatorname{asinh}(y^*/0.25)$, followed by `StandardScaler` fit strictly on the **training split**.
- **Outputs:** `StandardScaler` fit strictly on the **training split** (zero validation/test leakage).

## 4. Model & Training Configuration
- **Architecture:** Fully connected MLP, `2 → [128] × 6 → 3` (`Tanh` activation, Xavier-uniform init with `tanh` gain)
- **Trainable parameters:** `83,331`
- **Optimizer:** `Adam` (initial `lr = 0.001`)
- **Scheduler:** `ReduceLROnPlateau` (`factor = 0.5`, `patience = 6`, `min_lr = 1e-05`)
- **Batch size / epochs:** `4096` / `80`
- **Hardware:** `cpu` (`cuda_available = False`, `4` CPU cores, PyTorch `2.10.0+cpu`)
- **Random seed:** `42` (Python, NumPy, PyTorch)
- **Total wall-clock runtime:** `492.89 s`

## 5. Actual Training & Evaluation Results
- **Best checkpoint:** Epoch `80` (`val_mse_scaled = 0.329466`, `train_mse_scaled = 0.147477`)
- **Final epoch (80):** `train_mse_scaled = 0.147477`, `val_mse_scaled = 0.329466`

### Test Set Metrics (Held-Out Spatial Blocks, `n = 84,386`)

| Output | MAE | RMSE | Relative L2 Error | R² | Max Abs Error |
|---|---:|---:|---:|---:|---:|
| `u_star` | `0.018271` | `0.037156` | `0.038518` | `0.905085` | `0.404412` |
| `v_star` | `0.006645` | `0.010603` | `0.068113` | `0.978223` | `0.127038` |
| `Cp` | `0.010849` | `0.020411` | `0.153127` | `0.976349` | `0.392241` |

### Validation Set Metrics (`n = 91,748`)

| Output | MAE | RMSE | Relative L2 Error | R² | Max Abs Error |
|---|---:|---:|---:|---:|---:|
| `u_star` | `0.064124` | `0.119905` | `0.148928` | `0.918411` | `0.609442` |
| `v_star` | `0.078534` | `0.207576` | `0.541433` | `0.617400` | `1.205267` |
| `Cp` | `0.076262` | `0.141837` | `0.184053` | `0.965900` | `0.607738` |

### Training Set Metrics (`n = 417,074`)

| Output | MAE | RMSE | Relative L2 Error | R² | Max Abs Error |
|---|---:|---:|---:|---:|---:|
| `u_star` | `0.036098` | `0.098003` | `0.114877` | `0.912897` | `1.177715` |
| `v_star` | `0.024734` | `0.130785` | `0.503933` | `0.670069` | `1.534475` |
| `Cp` | `0.018424` | `0.069416` | `0.078180` | `0.993558` | `1.766522` |

## 6. Overfitting & Error Analysis
**Assessment:** Mild/moderate generalization gap.

At best epoch 80, validation MSE (`0.329466`) is `2.23×` training MSE (`0.147477`). This reflects the genuine difficulty of predicting entire held-out spatial wedges (especially near steep leading-edge / wake gradients) with a pure data-driven MLP.

Reviewing `outputs/baseline/figures/spatial_error_maps.png` shows where the largest errors occur (typically concentrated in the sharp leading-edge suction/stagnation gradients and boundary-layer/wake edges where held-out wedges span rapid curvature changes).

## 7. Saved Artifacts
- Checkpoint: `outputs/baseline/checkpoints/best_model.pth`
- Training history: `outputs/baseline/metrics/training_history.csv`
- Test metrics: `outputs/baseline/metrics/test_metrics.json`
- Config, seeds & env: `outputs/baseline/logs/training_config.json`
- Training log: `outputs/baseline/logs/training_log.txt`
- Figures:
  - `outputs/baseline/figures/prediction_comparison.png`
  - `outputs/baseline/figures/spatial_error_maps.png`
  - `outputs/baseline/figures/training_curves.png`
  - `outputs/baseline/figures/spatial_split_map.png`
- Report: `reports/baseline_training_report.md`
