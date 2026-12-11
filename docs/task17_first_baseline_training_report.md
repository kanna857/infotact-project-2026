# AeroTwin — Task 17: First Controlled Stage 1 PINN Training Experiment Report

**Experiment ID:** `task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5`  
**Verdict:** **PASS** *(Controlled 5-epoch optimization pilot completed cleanly with monotonic total/validation loss reduction, finite gradients/parameters, zero test-partition access, and preserved source checksums; no aerodynamic accuracy or multi-condition generalization is claimed from this short pilot.)*  
**Project Root:** `INFOTECH`  
**Execution Mode:** CPU (`torch==2.13.0+cpu`, CUDA unavailable), `float64` initial reference precision, Tier 1 `train` + `val` partitions only (`test` strictly untouched)

---

## 1. Pre-Training Verification Summary

Before running the pilot optimization, all verification suites ran and passed with exit code `0`:
- **Command:** `C:\Python314\python.exe -m pytest tests/physics tests/mms tests/data tests/models tests/test_baseline_pipeline_integration.py tests/test_integrated_physics_residuals.py tests/training -v`
- **Result:** **78 passed in 169.05s** (`27` physics, `15` MMS, `7` data, `7` models, `8` pipeline & integrated residual integration tests, `14` Task 16 training infrastructure tests; followed by **16 passed in 44.88s** on `tests/training` including [test_pilot_runner.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/tests/training/test_pilot_runner.py)).
- **Checksums Verified Unchanged:**
  - `.cas`: `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`
  - `.dat`: `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`
  - `naca0012_cell_data.csv`: `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`
  - `requirements.txt`: `6E4CFBDF22CE3141560B8D524760682618E65E6969EE1E938C4E96E882D66AA4`
  - Tier 1 `labels_sha256`: `B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B`

---

## 2. Exact Pilot Experiment Configuration

Executed via [run_task17_pilot.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/scripts/run_task17_pilot.py) and [pilot_runner.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/src/training/pilot_runner.py):

- **Baseline Operating Condition:** NACA 0012, `M = 0.3`, `AoA = 10°`, `c = 0.435 m`, steady compressible RANS
- **Architecture:** `Stage1BaselinePINN` (`84,485` trainable `float64` parameters; width `128`, depth `6`, `SiLU`, multi-scale coordinate encoder)
- **Precision & Hardware:** CPU (`device="cpu"`), `dtype=torch.float64`
- **Schedule & Budget:** `epochs = 5` (hard-capped at `5`), `steps_per_epoch = 20` (`100` optimizer steps total), `Adam` (`initial_lr = 1e-3`, `ReduceLROnPlateau` `factor = 0.5`, `patience = 2`, `min_lr = 1e-6`), gradient clipping (`max_norm = 5.0`), seeds `42 / 1042 / 2042`
- **Batches:** `collocation_batch_size = 512` (50% boundary layer, 30% wake, 20% far field), `train_data_batch_size = 1024`, `wall/inflow/outflow = 128`
- **Loss Weights:** `continuity=1.0`, `momentum_x=1.0`, `momentum_y=1.0`, `energy=1.0` *(provisional energy formulation)*, `wall_bc=1.0`, `inflow_bc=1.0`, `outflow_bc=1.0`, `data=0.1`, `enable_sa_transport=False` *(SA transport PDE disabled as `PROVISIONAL_INCONCLUSIVE`)*
- **Fixed Evaluation Sets (Strict `test` Exclusion):** `2,048` fixed `train` interior cells + `512` fixed collocation points; `2,048` fixed `val` interior cells + `val` boundary faces (`50` extrados wall, `0` intrados wall, `128` sampled inflow/outflow faces). The `test` partition (`50,905` cells) was never accessed.

---

## 3. Epoch-by-Epoch Training Metrics

Total script wall-clock runtime (including baseline dataset & mesh pipeline load): **`191.75 s`** (`epochs_completed = 5`, `stopped_early = false`).

| Epoch | Dur (s) | LR | Train Mean Total | Train Eval Total | Val Total | Continuity | X-Mom | Y-Mom | Energy | Wall BC | Inflow BC | Outflow BC | Train Data | Val Data | Grad Norm Mean / Max (After Clip) | Finite Flags |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **0 (Init)** | — | `1.0e-3` | — | `2.6985` | `3.4688` | `2.099e-6` | `5.794e-6` | `7.568e-7` | `2.212e-6` | `1.0001` | `1.257e-5` | `7.673e-6` | `16.9839` | `24.6867` | — | PASS |
| **1** | `23.58` | `1.0e-3` | `2.2487` | `1.8140` | `2.5493` | `0.01793` | `0.02669` | `0.00747` | `0.01959` | `0.6094` | `0.02393` | `0.00607` | `15.3756` | `23.7902` | `1.799 / 2.021 (1.799)` | PASS |
| **2** | `25.78` | `1.0e-3` | `1.3768` | `1.2795` | `1.9457` | `0.00814` | `0.00161` | `0.00074` | `0.00809` | `0.01471` | `0.01894` | `0.00198` | `13.2259` | `19.1049` | `1.555 / 3.499 (1.555)` | PASS |
| **3** | `31.56` | `1.0e-3` | `1.1393` | `1.1290` | `1.3966` | `0.00208` | `0.00053` | `0.00041` | `0.00208` | `0.00369` | `0.00360` | `0.00076` | `11.2615` | `13.9347` | `1.695 / 3.100 (1.695)` | PASS |
| **4** | `33.13` | `1.0e-3` | `1.0323` | `1.0392` | `1.2491` | `0.00263` | `0.00064` | `0.00037` | `0.00267` | `0.00179` | `0.00080` | `0.00013` | `10.2325` | `12.4809` | `1.739 / 3.300 (1.739)` | PASS |
| **5** | `34.82` | `1.0e-3` | `0.9519` | `0.9819` | `1.0809` | `0.00278` | `0.00173` | `0.00045` | `0.00285` | `0.00251` | `0.00046` | `5.172e-5` | `9.4106` | `10.8049` | `3.313 / 6.519 (3.122)` | PASS |

*(Note: Epoch 0 PDE and Train/Val Data/BC values are evaluated on the fixed evaluation sets; Epochs 1–5 per-component physics/BC/data columns show epoch training-step means while `Train Eval Total` and `Val Total` / `Val Data` come from the fixed isolated evaluation sets.)*

---

## 4. Initial vs. Final Post-Training Comparison (Isolated `train` & `val`)

| Metric | Initial (Epoch 0) | Final Pilot (Epoch 5) | Change |
|---|---:|---:|---:|
| **Val Total Loss** | `3.4688` | **`1.0809`** | **-68.84%** |
| **Val Data Loss** | `24.6867` | `10.8049` | -56.23% |
| **Val Wall BC Loss** | `1.00007` | `1.9822e-4` | -99.98% |
| **Val Inflow BC Loss** | `1.9959e-5` | `1.4962e-4` | +649.6% *(away from trivial uniform init)* |
| **Val Outflow BC Loss** | `1.1462e-5` | `2.3610e-5` | +106.0% *(masked, finite)* |
| **Train Eval Total Loss** | `2.6985` | **`0.9819`** | **-63.61%** |
| **Train Eval Data Loss** | `16.9839` | `9.6998` | -42.89% |
| **Train Eval Wall BC Loss** | `1.00010` | `2.6535e-3` | -99.73% |
| **Train Eval Continuity / Energy PDE** | `2.099e-6 / 2.212e-6` | `3.464e-3 / 3.530e-3` | Uniform init -> boundary-layer transition |

### Physical Interpretation & Gradient Stability
1. **Why PDE residuals rose from Epoch 0 to Epoch 1 and then dropped:** At Epoch 0, `Stage1BaselinePINN`'s small `0.1`-gain output head produces a nearly constant freestream field, which trivially has near-zero spatial derivatives (`continuity ~ 2.1e-6`) while failing the no-slip wall boundary (`wall_bc = 1.0001`) and interior aerodynamic solution (`data = 16.98`). In Epoch 1, optimization rapidly enforces the no-slip wall (`wall_bc -> 0.609 -> 0.0025`) and interior shear gradients, causing PDE residuals to peak (`continuity = 0.01793`) before decaying by an order of magnitude across Epochs 2–3 (`0.00208`) and stabilizing at Epoch 5 (`0.00278`).
2. **Gradient behavior:** All losses, gradients, and model weights remained strictly finite (`NaN = 0`, `Inf = 0`). At Epoch 5, pre-clip max gradient norm reached `6.519`, cleanly triggering the configured `max_norm = 5.0` gradient clipper (`grad_norm_after_clip_mean = 3.122`).

---

## 5. Saved Checkpoints, Experiment Files & Figures

All artifacts were written to the non-overwriting experiment directory `results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/`:
- **Checkpoints:**
  - [initial_model.pt](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/initial_model.pt) (`682,612` bytes, epoch `0`)
  - [best_val_model.pt](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/best_val_model.pt) (`2,045,617` bytes, epoch `5`, `val_total_loss = 1.08086`)
  - [final_pilot_model.pt](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/final_pilot_model.pt) (`2,045,806` bytes, epoch `5`)
- **Experiment Records:**
  - [experiment_manifest.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/experiment_manifest.json)
  - [training_config.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/training_config.json)
  - [metrics.jsonl](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/metrics.jsonl)
  - [epoch_metrics.csv](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/epoch_metrics.csv)
  - [post_training_evaluation.json](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/post_training_evaluation.json)
- **Visualizations:**
  - [training_curves.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/figures/training_curves.png)
  - [loss_components.png](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/figures/loss_components.png)

---

## 6. Known Limitations & Next Step Recommendation

1. **Short Pilot Only (No Aerodynamic Accuracy Claim):** After `100` optimizer steps, `val_data_loss` (`10.8049`) remains large in nondimensional velocity/pressure units; much longer optimization and loss-weight/LR tuning (strictly without using `test`) will be needed before evaluating flow-field accuracy.
2. **Provisional Energy & Disabled SA Transport:** The total-energy residual remains provisional pending exact Fluent conservative/kinetic/pressure-work flag confirmation, and the full Spalart–Allmaras transport PDE remains disabled (`PROVISIONAL_INCONCLUSIVE`).
3. **Single Operating Condition Only:** Only `M = 0.3, AoA = 10°` exists in the baseline CFD dataset; multi-condition generalization (Tiers 2–4) cannot be claimed until additional CFD cases are run.
4. **CPU Execution Only:** Executed purely on CPU (`191.75 s` total for 5 × 20 steps in `float64`); CUDA execution is unavailable on this host.

**Training stopped cleanly after 5 epochs per Task 17 protocol and awaits human review before any longer run.**
