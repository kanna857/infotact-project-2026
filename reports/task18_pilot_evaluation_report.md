# AeroTwin — Task 18: Pilot Evaluation and Aerodynamic Validation Report

**Evaluation Scope:** Strictly Read-Only One-Time Final Evaluation of the Task 17 Pilot Checkpoint  
**Project Root:** `C:\Users\padma\OneDrive\Desktop\INFOTECH`  
**Evaluated Checkpoint:** `results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/best_val_model.pt` (`epoch = 5`, `checkpoint_label = "best_val"`)  
**Evaluation Date (UTC):** `2026-12-11T06:08:05Z` (`runtime = 173.01 s`, CPU `float64`)  

---

## 1. Executive Summary

This report presents a comprehensive, strictly read-only evaluation of the Task 17 Stage 1 PINN pilot (`best_val_model.pt`) against ANSYS Fluent `16.2.0` compressible RANS CFD reference data (`NACA 0012`, `M = 0.3`, `AoA = 10°`, `c = 0.435 m`) on the previously untouched **Tier 1 test partition (`50,905` cells)** plus full-ROI interpolated contour visualizations (`372,070` cells).

**Scientific Assessment:**  
**Does the Task 17 pilot model demonstrate promising baseline aerodynamic predictive performance? NO — not yet.**  
Although Task 17 optimization decreased training and validation losses monotonically over 5 epochs (`val_total_loss: 3.4688 -> 1.0809`), evaluation against the untouched `test` partition shows that after only `100` optimizer steps with `data` weight `0.1`, the pilot severely underpredicts flow velocities (`u` MAE `65.72 m/s`, Relative $L_2$ `0.8619`; `v` MAE `6.47 m/s`, Relative $L_2$ `0.7112`) and misses the airfoil suction/stagnation pressure extrema (`Cp` MAE `0.1618`, `Cp` RMSE `0.2000`, gauge pressure Relative $L_2$ `0.9575`). Near the far field (`far_field_outer`), errors are much smaller (`u` MAE `2.93 m/s`, `p` MAE `91.69 Pa`), whereas near the boundary layer and trailing-edge wake, strong early wall-BC enforcement pulls velocities near zero across an overly broad region (`u` mean `1.08 m/s` vs. CFD `78.33 m/s` in `upper_lower_bl_near`).

Conversely, all numerical, physical-constraint, and evaluation engineering checks passed cleanly: parameters remained bit-identical (`max_parameter_delta = 0.0`), zero test leakage occurred, all outputs and AD PDE residuals remained strictly finite, and the full verification suite cleanly diagnoses exactly where and why the short pilot underfits.

---

## 2. Checkpoint Information

- **Path:** [best_val_model.pt](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/best_val_model.pt)
- **File SHA-256:** `DCC41C9A66FF92CBC31ADA854852119B1EC9F9C45439A42D7E4338B4E28373FF`
- **Model Weights SHA-256 (Before == After Evaluation):** `48D40886142DED21EA6727BBA12E7CBDB7E5CBB6E2B354EEA24EAFD0D2D5DC86` (`max_parameter_delta = 0.0`)
- **Task 17 Experiment ID:** `task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5`
- **Architecture:** `Stage1BaselinePINN` (`hidden_width = 128`, `hidden_depth = 6`, `SiLU`, multi-scale coordinate encoder `coord_far_scale = 150.0`, `84,485` parameters, frozen `requires_grad = False`, `eval()` mode, `dtype = torch.float64`, `device = "cpu"`)
- **Logged Task 17 Checkpoint Metrics:** `val_total_loss = 1.08086` (`val_data = 10.8049`, `val_wall_bc = 1.9822e-4`), `train_eval_total_loss = 0.98191` (`epoch = 5`)

---

## 3. Dataset and Split Verification

Verified via [pilot_validation.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/src/evaluation/pilot_validation.py) and recorded in [evaluation_metadata.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/evaluation_metadata.json):
- **Task 17 Non-Access Confirmation:** Task 17 `experiment_manifest.json` and `post_training_evaluation.json` both confirm `test_partition_accessed = false`; `metrics.jsonl` contains only `["initial_eval", "epoch_summary"]` phases.
- **Tier 1 Split SHA-256 (`labels_sha256`):** `B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B` (`buffer_hops = 2`, `seed = 42`).
- **Partition Counts (`593,208` total cells):**
  - `train`: `491,506` (`82.86%`)
  - `val`: `39,290` (`6.62%`)
  - **`test`:** **`50,905`** (`8.58%`) — regime composition: `upper_lower_bl_near = 28,939`, `far_field_outer = 11,549`, `wake_region = 9,612`, `leading_edge_suction = 805`
  - `buffer`: `11,507` (`1.94%`)
- **Zero-Overlap Audit:** `train_val = 0`, `train_test = 0`, `val_test = 0`, `train_buffer = 0`, `val_buffer = 0`, `test_buffer = 0`.

---

## 4. Evaluation Methodology

1. Loaded `best_val_model.pt` into `Stage1BaselinePINN` (`float64`, CPU) with frozen weights (`requires_grad=False`, `eval()`).
2. Executed batched `torch.no_grad()` inference on all `50,905` untouched `test` cells to evaluate regression accuracy ($p$, $p' = p - p_\infty$, $u$, $v$, $V_{\mathrm{mag}}$, $C_p$).
3. Executed batched `float64` automatic differentiation (`batch_size = 2048`, coordinate gradients enabled cleanly per chunk without updating weights) on all `50,905` `test` cells to compute nondimensional continuity, X-momentum, Y-momentum, and provisional total-energy residuals.
4. Generated triangulated/interpolated ROI contour comparisons across `372,070` ROI cells (`x in [-0.30, 0.90] m`, `y in [-0.35, 0.40] m`; `735,926` Delaunay triangles, `2,433` airfoil/long-edge masked triangles) reusing [eda_naca0012.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/src/visualization/eda_naca0012.py), keeping consistent colorbar bounds between CFD and PINN fields and explicitly labeling every contour plot as an interpolated triangulation rather than native Fluent output.

---

## 5. Pressure Metrics (`test` Partition, `N = 50,905`)

From [test_prediction_metrics.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/metrics/test_prediction_metrics.json):

| Quantity | Unit | MAE | RMSE | Relative $L_2$ | Max Abs Error | CFD Range (Mean) | Pred Range (Mean) |
|---|---|---:|---:|---:|---:|---|---|
| **Static Pressure $p$** | `Pa` | `1,032.04` | `1,276.09` | `0.01264` * | `4,067.88` | `[98,285.1, 104,995.2]` (`100,982.3`) | `[100,821.0, 101,425.3]` (`101,035.6`) |
| **Gauge Pressure $p - p_\infty$** | `Pa` | `1,032.04` | `1,276.09` | **`0.95755`** | `4,067.88` | `[-3,039.9, +3,670.2]` (`-342.74`) | `[-504.0, +100.3]` (`-289.42`) |

*\*Mathematical Stability Note:* Raw static pressure Relative $L_2$ (`1.26%`) is artificially depressed by the `~101,325 Pa` atmospheric offset in $\|p_{\mathrm{CFD}}\|_2$; subtracting $p_\infty$ exposes the true aerodynamic pressure perturbation error (`95.75%` Relative $L_2$).

**Regime Breakdown ($p$ MAE / RMSE in `Pa`):**
- `far_field_outer` (`11,549` cells): MAE `91.69`, RMSE `115.06`
- `wake_region` (`9,612` cells): MAE `472.08`, RMSE `473.74`
- `upper_lower_bl_near` (`28,939` cells): MAE `1,544.62`, RMSE `1,600.61`
- `leading_edge_suction` (`805` cells): MAE `2,782.60`, RMSE `2,829.11` (Max `4,067.88 Pa`)

---

## 6. Velocity Metrics (`test` Partition, `N = 50,905`)

| Variable | Unit | MAE | RMSE | Relative $L_2$ | Max Abs Error | CFD Range (Mean) | Pred Range (Mean) |
|---|---|---:|---:|---:|---:|---|---|
| **X-Velocity $u$** | `m/s` | `65.723` | `78.388` | `0.8619` | `135.907` | `[0.498, 123.639]` (`87.142`) | `[-35.447, 102.938]` (`21.499`) |
| **Y-Velocity $v$** | `m/s` | `6.466` | `8.855` | `0.7112` | `55.223` | `[-8.469, 52.698]` (`7.229`) | `[-3.608, 19.189]` (`3.844`) |
| **Velocity Magnitude $V_{\mathrm{mag}}$** | `m/s` | `60.664` | `72.439` | `0.7891` | `122.448` | `[0.498, 123.834]` (`87.969`) | `[0.244, 104.386]` (`27.400`) |

**Regime Breakdown ($u$ / $v$ MAE in `m/s`):**
- `far_field_outer`: $u$ MAE `2.933` (`RMSE = 3.808`), $v$ MAE `2.030` (`RMSE = 2.657`)
- `leading_edge_suction`: $u$ MAE `62.306`, $v$ MAE `41.525` (`Max Δv = 55.223`)
- `upper_lower_bl_near`: $u$ MAE `77.254` (`pred_mean = 1.080` vs. `ref_mean = 78.325`), $v$ MAE `5.146`
- `wake_region`: $u$ MAE `106.733` (`pred_min = -35.447`, `pred_mean = -7.762` vs. `ref_mean = 98.971`), $v$ MAE `12.833`

---

## 7. Pressure Coefficient ($C_p$) Validation (`test` Partition, `N = 50,905`)

Using exact baseline constants consistent with `101325 Pa`, `1.2257 kg/m³`, `102.0225 m/s` (`q_inf = 6,378.89 Pa` in `BASELINE_NACA0012`):
- **$C_p$ MAE:** **`0.1618`**
- **$C_p$ RMSE:** **`0.2000`**
- **$C_p$ Relative $L_2$:** **`0.9575`** *(overall `test`); note that inside `wake_region` where `CFD Cp` averages `0.00353`, Relative $L_2$ inflates to `17.568` due to near-zero denominator instability even though `wake_region Cp` MAE is `0.0740`!*
- **$C_p$ Max Abs Error:** **`0.6377`** (`CFD Cp` spans `[-0.4766, +0.5754]`, `Pred Cp` stays nearly flat in `[-0.0790, +0.0157]`).
- **Caveat:** Evaluated strictly against CFD-derived $C_p$, not experimental wind-tunnel pressure taps. See Figure `10_cp_validation.png`.

---

## 8. Physics Residual Analysis (`test` Partition, `N = 50,905`)

From [test_physics_residuals.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/metrics/test_physics_residuals.json) (dimensionless PDE magnitudes; SA transport remains disabled):

| Residual Equation | Status | Mean Abs | Median Abs | 95th Pct | Max Abs | RMSE |
|---|---|---:|---:|---:|---:|---:|
| **Continuity** | `VERIFIED_OPERATOR` | `1.918e-2` | `1.020e-2` | `6.346e-2` | `1.208e-1` | `2.948e-2` |
| **X-Momentum** | `VERIFIED_OPERATOR` | `7.746e-3` | `7.031e-3` | `1.418e-2` | `3.748e-2` | `9.413e-3` |
| **Y-Momentum** | `VERIFIED_OPERATOR` | `1.387e-2` | `9.849e-3` | `3.035e-2` | `8.519e-2` | `1.788e-2` |
| **Energy** | `PROVISIONAL_ENERGY_FORMULATION` | `1.928e-2` | `1.028e-2` | `6.381e-2` | `1.215e-1` | `2.964e-2` |

**Spatial Distribution across Regimes:** Residuals are smallest in `far_field_outer` (`continuity median = 8.44e-4`), elevated across `upper_lower_bl_near` (`1.22e-2`) and `wake_region` (`1.23e-2`), and highest in `leading_edge_suction` (`5.62e-2`, `max = 1.21e-1`). See Figure `11_physics_residual_distributions.png`.

---

## 9. Visualization Results (`results/experiments/task18_evaluation/figures/`)

All 12 publication-quality figures were generated and saved without modifying any Task 17 artifacts or prior EDA figures:
1. [01_cfd_pressure_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/01_cfd_pressure_contour.png)
2. [02_pred_pressure_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/02_pred_pressure_contour.png)
3. [03_abs_pressure_error_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/03_abs_pressure_error_contour.png)
4. [04_cfd_x_velocity_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/04_cfd_x_velocity_contour.png)
5. [05_pred_x_velocity_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/05_pred_x_velocity_contour.png)
6. [06_abs_x_velocity_error_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/06_abs_x_velocity_error_contour.png)
7. [07_cfd_y_velocity_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/07_cfd_y_velocity_contour.png)
8. [08_pred_y_velocity_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/08_pred_y_velocity_contour.png)
9. [09_abs_y_velocity_error_contour.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/09_abs_y_velocity_error_contour.png)
10. [10_cp_validation.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/10_cp_validation.png)
11. [11_physics_residual_distributions.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/11_physics_residual_distributions.png)
12. [12_trailing_edge_wake_comparison.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/figures/12_trailing_edge_wake_comparison.png)

*Method Disclosure:* Figures `01`–`09`, the `Cp` contours in `10`, and `12` are Matplotlib cell-centroid Delaunay triangulated/interpolated visualizations across `372,070` ROI cells (`735,926` triangles, `2,433` masked interior/long-edge triangles), **not** exact native Fluent cell-wise contours.

---

## 10. Trailing-Edge Wake Analysis

Inspected in [trailing_edge_wake_metrics.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task18_evaluation/metrics/trailing_edge_wake_metrics.json) and Figure `12_trailing_edge_wake_comparison.png`:
- **Tier 1 Split Geometry Observation:** Inside the immediate trailing-edge box (`x in [0.40, 0.55] m, y in [-0.04, 0.04] m`), the Tier 1 `test` split contains `0` cells (`test` wake coverage begins slightly farther downstream in `wake_region`, where `9,612` `test` cells lie). Therefore, immediate trailing-edge C-grid seam comparison uses the full ROI window (`123,925` cells), cleanly distinguished from `test`-partition metrics.
- **Observed Trailing-Edge Behavior (`123,925` ROI cells):**
  - CFD exhibits a sharp `10°` upward-inclined wake shear deficit behind `x = 0.435 m` (`V_mag` spanning `0.008` to `103.57 m/s`, `mean = 56.21 m/s`) and a smooth trailing-edge pressure recovery zone peaking at `102,401.6 Pa` (`mean = 102,108.3 Pa`).
  - The 5-epoch PINN predicts an overly slow, smeared flow (`V_mag` in `[1.10, 13.12] m/s`, `mean = 7.87 m/s`, `MAE = 48.74 m/s`, `RMSE = 56.43 m/s`) and misses the trailing-edge pressure recovery peak (`pred` in `[100,955.4, 101,048.8] Pa`, `MAE = 1,115.45 Pa`, `RMSE = 1,135.74 Pa`), with local continuity residuals reaching `mean_abs = 0.0464`, `max_abs = 0.1203`.
  - **C-Grid Seam Note:** Because the PINN is evaluated continuously via PyTorch autograd wrt `(x*, y*)` rather than finite-difference KNN stencils across stretched quad cells, it avoids the `3.58e4` discrete KNN patch explosion seen in Task 13/14; all seam cells were preserved without filtering.

---

## 11. Explicit Limitations

1. **Single CFD Operating Condition Only:** Only `NACA 0012, M = 0.3, AoA = 10°` exists in the baseline CFD dataset.
2. **Short Five-Epoch Pilot Only:** Task 17 executed only `5` epochs (`100` optimizer steps total), leaving the network severely undertrained in the boundary layer and wake.
3. **CPU-Only Execution:** All training and evaluation ran purely on CPU (`CUDA` unavailable on this host).
4. **Provisional Total-Energy Formulation:** Energy residual solver-equivalence with Fluent remains provisional pending native solver flag confirmation.
5. **Spalart–Allmaras Transport PDE Disabled:** Full SA transport remains blocked (`PROVISIONAL_INCONCLUSIVE`); only the verified algebraic eddy-viscosity closure was active.
6. **CFD Reference Comparison Only:** Validation compares solely against ANSYS Fluent RANS CFD results, not experimental wind-tunnel measurements.
7. **No Multi-Condition Generalization Demonstrated:** A single-condition `test` evaluation establishes spatial holdout diagnostics only and does **not** establish generalization to unseen Mach numbers or angles of attack.

---

## 12. Automated Tests & Final Assessment

- **Evaluation Test Suite (`tests/evaluation/test_task18_evaluation.py`):**  
  `C:\Python314\python.exe -m pytest tests/evaluation -v` → **5 passed in 53.09s** (exit code `0`), verifying checkpoint freezing, split integrity, `Cp` & metric calculations, finite batched inference/residuals, triangulation masking, all 12 figure outputs, and zero weight modification.
- **Next Steps (Pending Human Review):**
  1. Rebalance loss weights (e.g., higher supervised `data` weight or staged curriculum: data/BC warmup or separate wall/far-field weighting so the no-slip wall does not collapse near-field velocity in early steps).
  2. Plan an extended Stage 1 training schedule with larger step counts (still keeping Tier 1 `test` completely untouched until final evaluation) and GPU acceleration where available before assessing whether baseline predictive accuracy meets aerodynamic targets.
