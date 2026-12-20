# AeroTwin M6 — Aerodynamic Validation & Experiment Comparison Report

**Scope:** Quantitative validation-only (`val` partition, `N = 39,290` cells) comparison of existing Task 17 and Task 19 runs plus the prepared M6 controlled experiment sequence.  
**Data Governance:** **Zero Task 18 `test` data, labels, metrics, or predictions are used.** All metrics below come strictly from `results/experiments/task19_training_improvement/metrics/experiment_comparison.json` and `metrics.jsonl` (`val` partition).  
**Companion Audit:** [m6_convergence_audit.md](m6_convergence_audit.md)

---

## 1. Overall Validation Metrics Comparison (`val` Partition, `N = 39,290`)

| Experiment | Best Epoch | `u` MAE [m/s] | `u` Rel $L_2$ | `v` MAE [m/s] | `v` Rel $L_2$ | Static $p$ MAE [Pa] | Gauge $p'$ Rel $L_2$ | $C_p$ MAE | $C_p$ RMSE | Max Pre-Clip Grad | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Task 17 Pilot** (`w=0.1`, 5ep) | `5` | `75.781` | `0.8731` | `8.935` | `0.7950` | `1,832.20` | `0.9453` | `0.2872` | `0.4688` | `6.52` | Undertrained (near-wall collapse) |
| **19A / 19B-w05 / 19C / 19D** (`w=0.1/0.5`) | `0` | `12.270` | `0.2215` | `7.007` | `0.6843` | `1,761.32` | `1.0014` | `0.2761` | `0.4967` | `8.27` | **Untrained Epoch-0 artifact** (`wall_bc=1.000`) |
| **19B-w1.0** (`w=1.0`, base, 20ep) | `12` | `26.353` | `0.3363` | `8.324` | `0.6648` | `1,782.94` | `0.9154` | `0.2795` | `0.4540` | `533.90` | Learned past Ep 0; still underfit |
| **19B-w2.0** (`w=2.0`, base, 18/20ep) | **`10`** | **`24.854`** | **`0.3266`** | `8.299` | `0.6789` | `1,814.99` | **`0.8651`** | `0.2845` | **`0.4291`** | `1,038.87` | **Current best trained checkpoint** |
| **19C-w2.0** (`w=2.0`, 5-reg, partial 12ep) | `10` | *(4096-pt monitor `u_mse=0.0949`)* | — | — | — | — | — | — | — | `612.46` | Halted Ep 12 (`tr_my=0.430` spike) |
| **M6-00 to M6-04** | — | — | — | — | — | — | — | — | — | — | **Prepared (`NO CUDA / NO CSV`)** |

---

## 2. Regime-Wise Analysis: Boundary Layer, Leading Edge, Wake & Far Field

### 2.1 Boundary Layer (`upper_lower_bl_near`, `N = 11,055`) & Leading-Edge Suction (`leading_edge_suction`, `N = 849`)

| Experiment | BL `u` MAE (`pred` / `ref` mean) | BL $p$ MAE [Pa] | BL $C_p$ MAE | LE `u` MAE (`pred` / `ref` mean) | LE $v$ MAE [m/s] | LE $p$ MAE [Pa] | LE $C_p$ MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Task 17 Pilot** | `96.668` (`3.20` / `99.86`) | `5,432.66` | `0.8517` | `105.316` (`9.41` / `114.73`) | `59.827` | `3,518.23` | `0.5515` |
| **19A (Epoch 0 Init)** | `37.070` (`100.47` / `99.86`) | `5,785.84` | `0.9070` | `14.296` (`100.43` / `114.73`) | `42.519` | `3,928.77` | `0.6159` |
| **19B-w1.0 (ep 12)** | `39.659` (`67.23` / `99.86`) | `5,262.98` | `0.8251` | `19.653` (`95.08` / `114.73`) | `47.816` | `3,245.53` | `0.5088` |
| **19B-w2.0 (ep 10)** | **`34.654`** (`74.18` / `99.86`) | **`4,903.12`** | **`0.7686`** | **`11.372`** (`103.68` / `114.73`) | `46.529` | **`3,021.52`** | **`0.4737`** |

- **Boundary-Layer Diagnosis:** Task 17 collapsed near-wall velocity (`pred_mean = 3.20 m/s` vs. `99.86 m/s`). Raising `data_weight` to `2.0` (`19B-w2.0`) recovered `74.18 m/s` mean BL velocity and cut LE `u` MAE nearly `10x` (`105.32 -> 11.37 m/s`), yet BL pressure (`4,903 Pa`, $C_p$ MAE `0.7686`) and LE vertical upwash $v$ (`46.53 m/s`) remain severely underpredicted.

### 2.2 Wake Recovery (`wake_region`, `N = 14,099`) & Far-Field Outer (`far_field_outer`, `N = 13,287`)

| Experiment | Wake `u` MAE (`pred` / `ref` mean) | Wake `v` MAE [m/s] | Wake $p$ MAE [Pa] | Wake $C_p$ MAE | Far-Field `u` MAE [m/s] | Far-Field $p$ MAE [Pa] |
|---|---:|---:|---:|---:|---:|---:|
| **Task 17 Pilot** | `110.362` (`-13.57` / `96.79`) | `12.305` | `483.97` | `0.0759` | `19.820` | `159.47` |
| **19A (Epoch 0 Init)** | `3.830` (`100.46` / `96.79`) | `4.535` | `60.70` | `0.0095` | `0.462` | `78.92` |
| **19B-w1.0 (ep 12)** | `35.702` (`61.09` / `96.79`) | `9.813` | `288.78` | `0.0453` | `5.790` | `379.51` |
| **19B-w2.0 (ep 10)** | `36.789` (`60.70` / `96.79`) | `11.635` | `796.90` | `0.1249` | `4.896` | `248.85` |

- **Wake Recovery Diagnosis:** Task 17 predicted spurious reverse flow in the wake (`u` mean `-13.57 m/s` vs. `96.79 m/s`). `19B-w2.0` eliminated reverse flow (`pred_mean = 60.70 m/s`), **but wake velocity still lags CFD by `36.1 m/s`** and wake static pressure error worsened (`288.78 -> 796.90 Pa`). Because `nut_ff_star` dominates unscaled `data_loss` in the turbulent wake (`99.45%`), wake velocity/pressure gradients are under-trained, and `baseline` sampling under-represents the trailing-edge wake shear layer.

---

## 3. Unweighted Physical Residuals on Validation Partition (`N = 39,290`)

| Experiment | Continuity Mean Abs (Max) | X-Momentum Mean Abs (Max) | Y-Momentum Mean Abs (Max) | Energy *(Provisional)* Mean Abs (Max) |
|---|---|---|---|---|
| **Task 17 Pilot** | `1.938e-2` (`1.208e-1`) | `1.030e-2` (`1.793e-1`) | `6.827e-3` (`6.975e-2`) | `1.952e-2` (`1.229e-1`) |
| **19A (Epoch 0 Init)** | `1.006e-3` (`4.956e-3`) | `1.376e-3` (`8.450e-3`) | `6.766e-4` (`1.794e-3`) | `1.037e-3` (`5.053e-3`) |
| **19B-w1.0 (ep 12)** | `3.358e-2` (`4.692e-1`) | `8.163e-2` (`9.282e-1`) | `7.442e-2` (`1.047e+0`) | `3.461e-2` (`4.724e-1`) |
| **19B-w2.0 (ep 10)** | `5.844e-2` (`8.914e-1`) | `7.820e-2` (`8.588e-1`) | `3.003e-2` (`6.993e-1`) | `5.989e-2` (`8.984e-1`) |

- **Scientific Observation:** Low Epoch-0 residuals (`~1e-3`) reflect a trivial constant freestream field (`wall_bc = 1.0`, $C_p \approx 0$) rather than physical flow fidelity. Conversely, `19B-w2.0` improved velocity accuracy at the cost of `~3–8x` higher continuity/momentum residuals than Task 17, demonstrating why M6 pairs `train`-std `field_scales` with stabilized Cosine LR and gradient clipping (`max_norm = 2.0`) rather than increasing `data_weight` blindly.

---

## 4. Collocation Sampling Sensitivity & Prepared M6 Artifacts

- **Observed Collocation Sensitivity (`19B-w2.0` vs. `19C-w2.0`):** Adding 5-region stratified sampling at `w = 2.0` (`19C-w2.0`) improved the 4,096-point monitor `val_u_mse` from `0.1094` (`19B-w2.0`) to `0.0949` by Epoch 10 (`val_monitor_loss: 0.2522 -> 0.2400`), **but** elevated `train_momentum_y` from `0.0239` to `0.4281` with `grad_norm_max = 612.46` due to steep near-wall gradients down to `1e-4 c`. M6 (`m6_02`+) raises `min_wall_dist_nd` to `5e-4` and introduces Cosine LR + `grad_clip = 2.0` (`m6_03`).
- **Generated Validation Comparison Figures (`results/experiments/m6_convergence_audit/figures/`):**
  - [01_m6_val_regime_mae_comparison.png](../../results/experiments/m6_convergence_audit/figures/01_m6_val_regime_mae_comparison.png) — Regime-wise `u`, `p`, and $C_p$ validation MAE comparison.
  - [02_m6_val_learning_and_grad_stability.png](../../results/experiments/m6_convergence_audit/figures/02_m6_val_learning_and_grad_stability.png) — Epoch trajectories for `val_u_mse`, `val_wall_bc`, `grad_norm_max`, and `train_momentum_y`.
  - [03_m6_val_residuals_vs_accuracy_tradeoff.png](../../results/experiments/m6_convergence_audit/figures/03_m6_val_residuals_vs_accuracy_tradeoff.png) — Validation PDE residuals vs. predictive accuracy tradeoff.
- **Prepared M6 Experiment Directories (Not Run — CUDA Unavailable):**
  - `results/experiments/m6_00_baseline_w20/`
  - `results/experiments/m6_01_balanced_field_scaling/`
  - `results/experiments/m6_02_multiregion_collocation/`
  - `results/experiments/m6_03_pde_reweight_cosine_lr/`
  - `results/experiments/m6_04_extended_gpu_schedule/`
