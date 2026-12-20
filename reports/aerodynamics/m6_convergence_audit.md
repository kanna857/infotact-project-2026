# AeroTwin M6 — Aerodynamic PINN Convergence & Validation Audit

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Status:** **AUDIT COMPLETE & EXPERIMENT SUITE PREPARED (TRAINING NOT LAUNCHED — CUDA UNAVAILABLE)**  
**Active Workspace:** `c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main` *(requested path `C:\Users\padma\OneDrive\Desktop\INFOTECH` absent on host)*  
**Audit Date:** `2026-12-14` (`Python 3.13.3`, `torch==2.10.0+cpu`, `cuda_available=False`, `device_count=0`)  
**Safeguards Verified:** Zero access to sealed Task 18 `test` partition (`50,905` cells); zero edits to `src/thermal/`, `src/coupling/`, `src/models/`, or `src/training/`; zero checkpoint overwrites; zero training executed without CUDA.

---

## 1. Phase 1 — Checkpoint, Split & Provenance Audit

### 1.1 Best Existing Trained Aerodynamic Checkpoint
- **Exact Path:** `results/experiments/task19_training_improvement/checkpoints/exp_19B_data_weight_w20/best_val_model.pt`
- **File Size & SHA-256:** `2,045,489` bytes | `CA4CC5479132673D8EEE02DB1E6147FEE641C1091DE20193E5D6C2C1CF5BE2D7`
- **Selection Audit Note:** `results/experiments/task19_training_improvement/metrics/experiment_comparison.json` originally listed `exp_19A_baseline_repro` (`best_val_epoch = 0`, untrained freestream initialization) as `overall_best_experiment` because `val_aero_score` rewarded low raw `u` MAE on far-field/wake cells at Epoch 0 despite `wall_bc = 1.000` and flat `Cp RMSE = 0.4967`. As confirmed in `scripts/run_task19_followup.py` (`_trained_selection_score` requiring `best_val_epoch >= 1`), **`exp_19B_data_weight_w20`** (`data_weight = 2.0`, `best_val_epoch = 10`) is the true best genuinely trained aerodynamic checkpoint evaluated on the full `val` partition (`N = 39,290`).
- **Additional Partial Follow-Up Checkpoint:** `results/experiments/task19_training_improvement/checkpoints/exp_19C_w20_multi_region/best_val_model.pt` (`EF12C3EC7D4880DB5FA4B548EF429234B5A869EC5F76B9BBD9792AB1F7656499`) logged 12 epochs in `metrics.jsonl` (`best_val_epoch = 10`, `val_u_mse = 0.0949` on the 4,096-pt monitor batch) before halting prior to full `val` evaluation (`validation_summary.json` absent).

### 1.2 Complete Preserved Checkpoint SHA-256 Registry (17 Files)

| Checkpoint Path (under `results/experiments/`) | Size (bytes) | SHA-256 (Pre-Work == Post-Work) |
|---|---:|---|
| `m2_thermal_smoke/thermal_smoke_checkpoint.pt` | `108,913` | `DA8AF723376BA37E87260D60CB3643763C3F11F1FB746ACC986DFBBEB16CC166` |
| `task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/initial_model.pt` | `682,612` | `7E83D47DFB3DBAA9867383ACBF5FE814BF8135691237DAF3D25320993762D7F5` |
| `task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/best_val_model.pt` | `2,045,617` | `DCC41C9A66FF92CBC31ADA854852119B1EC9F9C45439A42D7E4338B4E28373FF` |
| `task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/final_pilot_model.pt` | `2,045,806` | `F0AEE8E9BF4C16AE8F787713593235424D4F3F310ADCC05BBEE1BA85299F46E2` |
| `task19_training_improvement/checkpoints/exp_19A_baseline_repro/best_val_model.pt` | `682,633` | `8E690477E7C2AFB0B09754F4F0BEB6D82BE0AF2EE0A5AC47944116C143502AA5` |
| `task19_training_improvement/checkpoints/exp_19A_baseline_repro/final_model.pt` | `2,045,812` | `7011043DBF4AFE62C6E7DEDFC3674C5A335D9BDB493B7A1AA78F841AB73195B1` |
| `task19_training_improvement/checkpoints/exp_19B_data_weight_w05/best_val_model.pt` | `682,633` | `51537FCB5F037B9A65EFF94367FD74540C5B4056DC478106758CC899AD573338` |
| `task19_training_improvement/checkpoints/exp_19B_data_weight_w05/final_model.pt` | `2,045,812` | `CD0D3942F9046DE3BC5CD30FE12F70397F0780C6559F9BBE475385B4D28DBBE9` |
| `task19_training_improvement/checkpoints/exp_19B_data_weight_w10/best_val_model.pt` | `2,045,489` | `03CFCB4E18DB59C64F394D3E3E9DA9D31D5E7365E90050383EA2B751DB726EB2` |
| `task19_training_improvement/checkpoints/exp_19B_data_weight_w10/final_model.pt` | `2,045,812` | `EA7EE4B20C5DEBC2A4710709CDBE05B776B33D3F11164B07A6803EB1EC24D3B9` |
| `task19_training_improvement/checkpoints/exp_19B_data_weight_w20/best_val_model.pt` | `2,045,489` | **`CA4CC5479132673D8EEE02DB1E6147FEE641C1091DE20193E5D6C2C1CF5BE2D7`** |
| `task19_training_improvement/checkpoints/exp_19B_data_weight_w20/final_model.pt` | `2,045,812` | `296ED0985472D9AADA717502EED3101A418C93C3616511431964E4C032C4E050` |
| `task19_training_improvement/checkpoints/exp_19C_multi_region_sampling/best_val_model.pt` | `682,633` | `EADB54B43B912028F02FD10C1751B8E33B3BC079C3B8906988EB23E997E96D50` |
| `task19_training_improvement/checkpoints/exp_19C_multi_region_sampling/final_model.pt` | `2,045,812` | `5A62145CCD054A0CE9156C9B81A5C97753584BABFF5FF8D4F62E13EC1970126E` |
| `task19_training_improvement/checkpoints/exp_19C_w20_multi_region/best_val_model.pt` | `2,045,489` | `EF12C3EC7D4880DB5FA4B548EF429234B5A869EC5F76B9BBD9792AB1F7656499` |
| `task19_training_improvement/checkpoints/exp_19D_combined_balanced/best_val_model.pt` | `682,633` | `1D09797D26E526BE47DC0878EF7A8003425048A0E3DC24A85DA382386DDF5974` |
| `task19_training_improvement/checkpoints/exp_19D_combined_balanced/final_model.pt` | `2,045,812` | `C7E692824A5E6BD4DC6756CEB871434B91DA66C7C0AB3BA0E978CC8FD0D00416` |

### 1.3 Train / Validation Provenance & Sealed Test Isolation
- **CFD Origin:** `NACA_0012_M03_AoA10_static_C0435` (`593,208` cells, `M = 0.3`, `AoA = 10°`, `c = 0.435 m`, `Re_c ≈ 3.04e6`, ANSYS Fluent `16.2.0`).
- **Tier 1 Spatial Split (`labels_sha256 = B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B`, `buffer_hops = 2`, `seed = 42`):**
  - `train`: `491,506` cells (`82.86%`)
  - `val`: `39,290` cells (`6.62%` — `far_field_outer: 13,287`, `upper_lower_bl_near: 11,055`, `wake_region: 14,099`, `leading_edge_suction: 849`)
  - `buffer`: `11,507` cells (`1.94%`)
  - `test`: `50,905` cells (`8.58%` — **strictly sealed** via `SealedTestBundleProxy`, raising `PermissionError` on any non-`train`/`val` query).
- **Archive & Hardware Check:** Raw `.cas`/`.dat` and `datasets/processed/naca0012_cell_data.csv` are gitignored (`>100 MB`) and absent from this archived workspace copy, and `torch.cuda.is_available() == False`. Zero Task 18 `test` predictions or metrics are used anywhere in M6.

---

## 2. Phase 2 — Convergence Bottlenecks & Improvement Strategy

Analysis of [losses.py](../../src/models/losses.py), [pinn_baseline.py](../../src/models/pinn_baseline.py), [task19_experiments.py](../../src/training/task19_experiments.py), and recorded Task 19 `val` logs reveals five interacting barriers to Stage 1 convergence:

1. **Unscaled `nut_ff_star` Dominance (`99.45%` of `data_loss`):** `exp_19B_data_weight_w20` and `exp_19C_w20_multi_region` both ran with `use_train_field_scaling = False`. Because `nut_ff_star` spans `[4.02e-7, 31.61]` (`train` std `8.049`, init MSE `79.10`) whereas `u_star` (`0.346`, MSE `0.166`) and `p_prime_star` (`0.428`, MSE `0.189`) are `O(0.1)`, almost all supervised gradient capacity targets eddy viscosity instead of velocity/pressure.
   - **M6 Fix (`m6_01`):** Activate `use_train_field_scaling = True` using `train`-only std scales (`compute_train_only_field_scales`), keeping `val` and `test` completely unleaked.
2. **Pre-Clip Gradient Explosions (`max_grad = 612–1039`):** In `19B-w20`, `grad_norm_max` reached **`1,038.87`**; in `19C-w20`, `train_momentum_y` jumped from `0.022` to **`0.430`** and `grad_norm_max` spiked to **`612.46`** at Epoch 12 because `MultiRegionCollocationSampler` placed `20%` leading-edge and `25%` near-wall points down to `min_wall_dist_nd = 1e-4` under `lr = 1e-3` (`ReduceLROnPlateau` did not decay before Epoch 12).
   - **M6 Fix (`m6_02`, `m6_03`):** Increase `min_wall_dist_nd` to `5e-4` when enabling 5-region collocation (`m6_02`), then switch to `cosine_annealing` (`5e-4 -> 1e-5`), tighter `grad_clip = 2.0`, and `wall_bc_weight = 0.5` (`m6_03`) so boundary no-slip stiffness does not overwhelm interior momentum/pressure recovery.
3. **PDE-Residual vs. Velocity Tradeoff:** Increasing `data_weight` from `0.1` to `2.0` cut `val` `u` MAE (`75.78 -> 24.85 m/s` vs Task 17) and `Cp RMSE` (`0.4688 -> 0.4291`), but raised `val` `continuity` mean abs residual (`1.94e-2 -> 5.84e-2`) and `wake_region p` MAE (`483.97 -> 796.90 Pa`). Simply increasing `data_weight` without balanced field scaling and sufficient optimization steps cannot simultaneously satisfy RANS PDEs and pressure recovery.
4. **Coordinate Nondimensionalization:** `MultiScaleCoordinateEncoder(coord_far_scale=150.0)` maps `(x*, y*) -> [x*/150, y*/150, asinh(x*), asinh(y*), asinh(10*x*), asinh(10*y*)]` + `[M_inf, cos(alpha), sin(alpha)]`, which already bounds `[-150c, +150c]` smoothly and needs no architecture rewrite for single-condition Stage 1.
5. **Turbulence & Energy Model Limitations:** Full Spalart–Allmaras transport remains **disabled (`PROVISIONAL_INCONCLUSIVE`)** due to unexported Fluent $f_{r1}$ curvature correction and $\tilde{S}$ limiters, and total energy remains **`PROVISIONAL_ENERGY_FORMULATION`**.

---

## 3. Phase 3–4 — Prepared Controlled M6 Experiment Suite (No Training Executed)

Because `cuda_available == False` and `naca0012_cell_data.csv` is absent from the gitignored archive, **zero training runs were launched**. Five single-change experiment configurations were generated and dry-validated (`0` optimizer steps) under `results/experiments/`:

| Experiment ID | Single Experimental Change | `data_weight` | Field Scaling | Sampling | LR / Clip / Wall Weight | Budget | Execution Status |
|---|---|---:|---|---|---|---|---|
| `m6_00_baseline_w20` | Reproducible anchor matching `19B-w20` | `2.0` | `False` | `baseline` | Plateau `1e-3`, clip `5.0`, wall `1.0` | `20 × 15` | `PREPARED_NOT_RUN_CUDA_UNAVAILABLE` |
| `m6_01_balanced_field_scaling` | Enable `train`-only std `field_scales` | `2.0` | **`True`** | `baseline` | Plateau `1e-3`, clip `5.0`, wall `1.0` | `20 × 15` | `PREPARED_NOT_RUN_CUDA_UNAVAILABLE` |
| `m6_02_multiregion_collocation` | 5-region stratified sampling (`min_wd=5e-4`) | `2.0` | `True` | **`multi_region`** | Plateau `1e-3`, clip `5.0`, wall `1.0` | `20 × 15` | `PREPARED_NOT_RUN_CUDA_UNAVAILABLE` |
| `m6_03_pde_reweight_cosine_lr` | Cosine LR + tighter clip + `wall_bc=0.5` | `2.0` | `True` | `multi_region` | **Cosine `5e-4->1e-5`, clip `2.0`, wall `0.5`** | `20 × 15` | `PREPARED_NOT_RUN_CUDA_UNAVAILABLE` |
| `m6_04_extended_gpu_schedule` | Extended GPU batch & epoch budget | `2.0` | `True` | `multi_region` | Cosine `5e-4->1e-5`, clip `2.0`, wall `0.5` | **`50 × 40`** | `PREPARED_NOT_RUN_CUDA_UNAVAILABLE` |

### Numerical Convergence vs. Physical Validation Distinction
- **Numerical Convergence (Evaluated on `train`/`val`):** Monotonic `val_monitor_loss`, bounded pre-clip gradients (`grad_norm_max`), simultaneous reduction of `val` MAE/RMSE ($u, v, p, C_p$) AND unweighted `val` PDE residuals ($\mathcal{R}_{\mathrm{cont}}, \mathcal{R}_{\mathrm{mom},x}, \mathcal{R}_{\mathrm{mom},y}$), and consistent BC satisfaction.
- **Physical Validation (Strictly Separate & Currently Unmet):** Comparing against held-out CFD (`test` remains sealed), experimental wind-tunnel $C_p$, unseen operating conditions (`Cases 2–6` absent), or 3D turbine blade flows (no 3D CAD/CFD exists). Even full M6 convergence on `Baseline` establishes single-condition Tier 1 spatial reconstruction only.

---

## 4. Safe Tests Executed in This Session

- `python -m pytest tests/training/test_training_config_and_seeds.py tests/models -v --tb=short`: **16 passed in 4.47s** (`EXIT=0`).
- Dry instantiation & config checks across all 5 `m6_*` directories: **5/5 passed** (`84,485` `float64` parameters, `enable_sa_transport=False`, `0` optimizer steps, `test_partition_accessed=False`).
