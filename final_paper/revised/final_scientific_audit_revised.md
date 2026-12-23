# AeroTwin — Revised Final Scientific Audit

**Audit Date:** 2026-12-23
**Scope:** Post-review independent audit correcting all 5 technical review items against source code, binary Fluent files, checkpoints, JSON metrics, revised manuscript, and revised Excel workbook.
**Additional Training Launched:** **None** (audit and correction only).

---

## 1. Dual Dataset Checksum Reconciliation (Task 2)
Live SHA-256 verification resolved the `118,684,396` B (`18bfdf51...`) vs. `118,683,398` B (`3d37a19d...`) primary CSV discrepancy:

| Provenance Export | Relative Path | Size (bytes) | SHA-256 | Used in Training? |
|---|---|---:|---|---|
| `raw_shared` | `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` | 31,098,827 | `6904fb70bb8f6b3008e1f27d446946b3edc8aeed30a5695120a2b099baaed163` | Yes (shared source) |
| `raw_shared` | `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` | 100,231,100 | `db48e2c10955de1a17f3a40c38492e8ffcff81b77e0ebde5e800e029186d34ad` | Yes (shared source) |
| `dataset_area (CAS shoelace)` | `datasets/processed/naca0012_cell_data.csv` | 118,684,396 | `18bfdf51528ac5979970e80a1227a245f4642fd2cfacd2e3085811096aea97ae` | Yes (parent of pinn_dataset) |
| `dataset_area (CAS shoelace)` | `datasets/processed/naca0012_cell_data.parquet` | 49,974,483 | `bb4d8c8d5def054c97bc45510115b448a946a49f61217677b566f6ebe678dfb8` | Mirror of training cell CSV |
| `dataset_area (CAS shoelace)` | `datasets/processed/naca0012_pinn_dataset.csv` | 177,434,548 | `43790570e4e422b3c42b74a08a72fc73b6526ccaffea6360588e866a3ea00632` | YES — Direct training CSV (Stage 2, B, B.2) |
| `dataset_area (CAS shoelace)` | `datasets/processed/naca0012_pinn_dataset.parquet` | 75,066,812 | `7b6b9d7e9a68fb4697ea2e68daf7db2760c952b35c6cf022a01d3573c7be1811` | Mirror of direct training CSV |
| `repo (DAT SV_CENTROID_SLIDE)` | `datasets/processed/naca0012_cell_data.csv` | 118,683,398 | `3d37a19dbd85f4426e1aea4e36e4961dabbdb228b685f39ca209795955e27328` | No (archive export) |
| `repo (DAT SV_CENTROID_SLIDE)` | `datasets/processed/naca0012_cell_data.parquet` | 49,974,483 | `68d3dbd520690f5b73688b9c282b7f85c18bad31e41d1ca7957c3e35a79899a3` | No (archive export) |
| `repo (DAT SV_CENTROID_SLIDE)` | `datasets/processed/naca0012_pinn_training_data.csv` | 177,433,400 | `1e742af72606d107ab17404a6ddd09acb2c72cd13d0de55613cfbd672f969703` | No (archive export) |
| `repo (DAT SV_CENTROID_SLIDE)` | `datasets/processed/naca0012_pinn_training_data.parquet` | 75,066,812 | `0e4d3f1bdf39e88d006870af0062434a6341cc4366361499e41456d23ca7c627` | No (archive export) |

- **Exact Cause:** Both CSV exports originate from the identical `.cas` (`6904fb70...`) and `.dat` (`db48e2c1...`) binaries. `dataset area` (`aerotwin_pipeline.py`) computed cell centroids via shifted CAS shoelace geometry (`18bfdf51...`, `118,684,396` B), whereas the archival repository (`src/data/extract_naca0012.py`) exported Fluent's DAT `SV_CENTROID_SLIDE` directly (`3d37a19d...`, `118,683,398` B).
- **Numerical Comparison:** Element-wise difference across all 8 physical flow fields (`p, u, v, T, rho, mu_lam, nut, mu_t`) is identically **`0.000e+00`**; centroid difference across `(x, y)` is bounded by **`2.842e-14 m`** (~`2` IEEE-754 float64 ULPs in far-field `|x| ~ 65 m`).
- **Provenance Conclusion:** `training_config.json` and training scripts prove that **all** Stage 2, Phase B, and Phase B.2 models trained strictly on `dataset area/.../naca0012_pinn_dataset.csv` (`43790570...`).

## 2. P6 Fourier Encoding Verification (Task 1)
- **Source Inspection (`train_p6_full.py` lines 113–129):** `FourierAeroMLP` encodes the 2D standardized input `[x̃, ỹ]` across `freqs = (0.5, 1.0)` via `feats = [x]; for f in self.freqs: feats.append(sin(f*x)); feats.append(cos(f*x))` -> **`10` concatenated features**: `[x̃, ỹ, sin(0.5x̃), sin(0.5ỹ), cos(0.5x̃), cos(0.5ỹ), sin(1.0x̃), sin(1.0ỹ), cos(1.0x̃), cos(1.0ỹ)]`.
- **Checkpoint Verification:** Both `outputs/pinn_b2_full/checkpoints/best_model.pth` and `outputs/pinn_b2/P6_low_freq_fourier/best_pilot.pth` store `net.0.weight` of shape `(128, 10)`, `freqs = tensor([0.5, 1.0])`, `84,484` total parameters.
- **Manuscript Correction:** Fixed Section 7 (added Eq. 8) where the earlier draft had omitted `ỹ` and `sin/cos(ω ỹ)` in prose.

## 3. Ring-4 Wake Definition Reconciliation (Task 3)
- **Partition Origin & Bins (`train_baseline.py`, `training_config.json`):** Mid-chord origin `(x*, y*) = (0.5, 0.0)`, radius `r* ∈ [2.0, 15.0)` for Ring 4, angle `θ = atan2(y*, x* − 0.5) ∈ [−180°, 180°)` in 30° bins.
- **Live Cell-Count Verification (`n = 593,208`):** Ring 4 held-out Test sectors are `[[0°, 30°), [−180°, −150°)]` totaling **`53,722`** cells (`test_ring4_all`):
  - Downstream wake sector `[0°, 30°)` (`m_te_r4_wake = m_te & (r_idx == 4) & (|θ| < 30°)`): **`49,502`** cells.
  - Upstream sector `[−180°, −150°)`: **`4,220`** cells (`49,502 + 4,220 = 53,722`).
- **Resolution:** Both manuscript and Excel now document `(0.5, 0.0)` origin, `[0°, 30°)` wake filtering, and `53,722 = 49,502 + 4,220`. Wake metrics (`Cp RMSE = 0.0228`, `n = 49,502`) are confirmed unchanged.

## 4. Total Energy Formulation Verification (Task 4)
- Verified term-for-term against `train_p6_full.py` lines 250–261:
  - `H* = H / U_ref² = H_T T* + ½(u*² + v*²)`, with `H_T = c_p T_ref / U_ref² = 27.847367`.
  - `k_eff* = 1 + (c_p μ_ref / (k_lam Pr_t)) μ_t*` (`k_ratio = 0.875501`, `Pr_t = 0.85`, `Pe_lam = 2,262,234.45`).
  - Viscous work `∇*·(τ*·u*) = ∂/∂x*(u* τ_xx* + v* τ_xy*) + ∂/∂y*(u* τ_xy* + v* τ_yy*)`.
  - Product-rule implementation `(H* R_cont + ρ*(u* ∂H*/∂x* + v* ∂H*/∂y*) − (H_T/Pe_lam)∇*·(k_eff*∇*T*) − (1/Re_c)∇*·(τ*·u*)) / H_T` matches Eq. (4) algebraically.

## 5. Fluent Binary Convergence Verification (Task 5)
Direct parsing of `NACA_0012_M03_AoA10_static_C0435.dat` section `3302` (`1,210` iterations `1..1,210`) confirms:
- Continuity (`id=1`): initial `1.000000`, final `2.480901e+04 / 1.007001e+05 = 2.463653e-01`
- x-Velocity (`id=14`): initial `1.000000`, final `2.798216e+06 / 8.908330e+10 = 3.141123e-05`
- y-Velocity (`id=15`): initial `1.000000`, final `3.670325e+06 / 6.954729e+10 = 5.277452e-05`
- Energy (`id=3`): initial `1.000000`, final `7.257129e+09 / 1.039993e+11 = 6.978055e-02`
- SA `ν̃` (`id=200`): initial `5.133329e-03`, final `8.306512e-04 / 1.238450e+04 = 6.707182e-08`
- Header `(monitor/all-mon-values ((cl-1) (cd-1)))` at byte `2160` contains empty value lists (`0` force history samples).
- Extraction integrity does **not** prove CFD convergence.

## 6. Research-Readiness Decision
**READY FOR INTERNAL REVIEW** (and conditional **READY FOR PREPRINT** after author sign-off; **NOT READY FOR EXTERNAL SUBMISSION** as a finished RANS PINN breakthrough because Stage 2 supervised baseline outperforms P6 on held-out Test accuracy, PDE residual tails remain high at epoch 32, SA transport/curvature correction are omitted, and Fluent continuity residual ratio is `0.2464`).
