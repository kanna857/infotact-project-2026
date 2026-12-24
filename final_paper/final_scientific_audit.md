# AeroTwin — Final Scientific Audit

**Audit Date:** 2026-12-23
**Scope:** Independent, read-only verification of all datasets, checksums, checkpoints, configurations, mathematical equations, training logs, and reported metrics across Stage 1 (CFD Extraction), Stage 2 (Supervised Baseline), Stage 3 Phase B (Initial RANS PINN), Phase B.2 Controlled Pilots (P1–P6), and Full Phase B.2 P6.
**Additional Training Launched:** **None** (audit-only).

---

## 1. Dataset Integrity & Frozen Manifest Audit
All 6 raw and processed files in `AeroTwin_Complete_Dataset/` were re-hashed via SHA-256 and compared directly against `metadata/sha256_checksums.json`:

| Relative Path | Size (bytes) | SHA-256 Match |
|---|---:|:---:|
| `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` | 31,098,827 | **PASS** |
| `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` | 100,231,100 | **PASS** |
| `datasets/processed/naca0012_cell_data.csv` | 118,684,396 | **PASS** |
| `datasets/processed/naca0012_cell_data.parquet` | 49,974,483 | **PASS** |
| `datasets/processed/naca0012_pinn_dataset.csv` | 177,434,548 | **PASS** |
| `datasets/processed/naca0012_pinn_dataset.parquet` | 75,066,812 | **PASS** |

- Row count: `593,208` fluid cells; `15` columns in `naca0012_pinn_dataset.csv`; `0` NaN, `0` Inf, `0` duplicate `(x, y)` pairs.
- CAS-vs-DAT centroid agreement (`SV_CENTROID_SLIDE` ID `177`): median error `1.388e-17 m` (x), `4.337e-19 m` (y), max error `2.842e-14 m`.
- **Conclusion:** Original dataset and processed exports remain bit-identical to the frozen Stage 1 manifest.

## 2. Partition Exactness & Zero-Leakage Audit
- **Partition Manifest (`outputs/baseline/logs/training_config.json`):** `6 × 12 = 72` disjoint polar blocks centered at `(x*=0.5, y*=0.0)` (`48` train / `12` val / `12` test, zero block overlap).
- **Exact Counts Verified:**
  - Train: `417,074` (`70.31%`)
  - Validation: `91,748` (`15.47%`)
  - Test: `84,386` (`14.23%`)
  - Sum: `593,208` (`100.00%`) — **exact match** between Stage 2 `training_config.json` and `outputs/pinn_b2_full/metrics/p6_full_metrics.json`.
- **Leakage Check:** Source inspection of `train_p6_full.py` confirms **zero references** to `m_te`, `m_te_r4_all`, or `m_te_r4_wake` inside the training/validation/early-stopping loop. Scalers (`StandardScaler`), `mut_surrogate.pth`, LR scheduling, checkpoint selection, and early stopping used Train/Val only.

## 3. Checkpoint & Training Log Audit

| Checkpoint | Bytes | Verified Metadata |
|---|---:|---|
| `outputs/baseline/checkpoints/best_model.pth` | 1,017,397 | `epoch=80`, `seed=42`, `val_mse_scaled=0.329466` |
| `outputs/pinn/checkpoints/best_model.pth` | 340,341 | `epoch=67`, `phase=RANS`, `seed=42`, `val_data_mse_scaled=0.827259` |
| `outputs/pinn/checkpoints/mut_surrogate.pth` | 118,245 | `best_epoch=44`, Train-only fit |
| `outputs/pinn_b2/P5_combined_no_fourier/best_pilot.pth` | 339,125 | `best_epoch=18`, `params=83,460`, `freqs=None`, `seed=42` |
| `outputs/pinn_b2/P6_low_freq_fourier/best_pilot.pth` | 343,541 | `best_epoch=18`, `params=84,484`, `freqs=(0.5, 1.0)`, `seed=42` |
| `outputs/pinn_b2_full/checkpoints/best_model.pth` | 344,117 | `epoch=32`, `phase=RANS_1e-5`, `w_pde=1e-5`, `val_data_weighted=0.443384`, `val_cp_r2=0.834941`, `seed=42` |
| `outputs/pinn_b2_full/checkpoints/final_model.pth` | 344,138 | `epoch=57`, `phase=RANS_2e-3`, `w_pde=2e-3`, `val_data_weighted=0.539046`, `val_cp_r2=0.543282`, `seed=42` |

- `outputs/pinn_b2_full/metrics/training_history.csv`: `57` rows (`epoch 1..57`), `0` NaN/Inf, `is_best` flagged at `[21, 22, 25, 32]`.
- **Minor Observation on Early Stopping Accounting (Audit Note):** Because `EARLY_STOP_START_EP = 40` and `EARLY_STOP_PATIENCE = 18`, the counter incremented from epoch `40` through `57` (`18` non-improving epochs after `ep >= 40`, which is `25` epochs after best epoch `32`). This is exact and consistent with the logged rule.
- **Global Positivity & Gradient Norms:** `min_rho = 0.6416`, `min_p = 4.9453`, `min_T = 0.9538`; epoch-mean pre-clip grad norm `[2.663, 16.049]`, max single-step pre-clip grad norm `55.336` (clipped at `5.0`).

## 4. Scientific Formulation Audit

| Component | Audited Status | Evidence / Disclosure |
|---|---|---|
| Nondimensionalization | **PASS** | `L_ref=0.435 m`, `U_ref=102.0225 m/s`, `P_ref=101,325 Pa`, `T_ref=288 K`, `rho_ref=1.22570 kg/m³`, `mu_ref=1.7894e-5 Pa·s`, `Re_c=3.0399e6`, `Pr_lam=0.744176`, `Pe_lam=2.2622e6`, `p_inf*=7.942194`, `EOS_COEFF=7.942182`, `H_T_COEFF=27.847367`. |
| Continuity & Momentum | **PASS** | Steady 2D compressible Favre-averaged flux-divergence form with Stokes' hypothesis (`λ = -2/3 μ_eff`) and Sutherland laminar viscosity (`max rel err = 6.75e-8` vs DAT). |
| Total Energy Equation | **PASS** | Verified constant `cp=1006.43 J/(kg·K)` (`max err = 6.98e-10` vs `SV_H`), `k_lam=0.0242 W/(m·K)`, `Pr_t=0.85` (CAS `keprt`/`wallprt`), normalized by `H_T_COEFF=27.847`. |
| Algebraic Ideal-Gas EOS | **PASS** | `p* = EOS_COEFF * rho* * T*` enforces `R_EOS = 0.000e+00` everywhere and guarantees `p* > 0` via `softplus` on `rho*, T*`. |
| Effective Viscosity & Frozen Surrogate | **PASS (with disclosed gap)** | Train-only `mu_t*` surrogate (`log10(1+mu_t*)` + `log10(d*+1e-6)`): Train `R²=0.9893`, Val `R²=0.9813`, Test `R²=0.8150` (Ring-4 wake `n=49,502`: `log1p R²=0.7149`, `lin relL2=0.5419`). **Not** a coupled SA `ν̃` transport PINN; **Spalart–Shur curvature correction (`curvature-correction? = #t` in CAS) is omitted**. |
| Boundary Conditions | **PASS** | Exact CAS wall faces (`1,356` faces, no-slip + adiabatic; `1,350/1,356` inward normal check, `6` at TE cusp). Far-field zone 14 classified into `1,776` pure inflow (`u·n < 0`, `nut ~ 4.79e-4`) and `1,082` wake outflow (excluded from Dirichlet inflow BC). |
| Loss Weighting & Normalization | **PASS (trade-off documented)** | Huber (`β=0.5`) tames leading-edge residual spikes; gradual curriculum `1e-5 → 5e-4 → 2e-3`; data weights `[1.0, 1.0, 1.5, 3.0, 0.5]`; `w_wall_ns=1.0`, `w_wall_ad=0.01`, `w_ff=0.25`. |

## 5. Metric Verification Against Saved JSONs
Every headline metric requested for the manuscript matches the saved JSON files exactly:
- Stage 2 Baseline Test: `u* R² = 0.9051` (`0.905085`), `v* R² = 0.9782` (`0.978223`), `Cp R² = 0.9763` (`0.976349`). **Strongest overall predictive model.**
- Full Phase B.2 P6 Test: `u* R² = 0.2569` (`0.256944`), `v* R² = 0.8849` (`0.884891`), `Cp R² = 0.9011` (`0.901098`).
- Leading-edge `Cp` (`n = 53,048`): `R² = 0.9219` (`0.921943`), range `[-4.7195, 0.5319]` vs CFD `[-7.1208, 1.0235]`.
- Wall no-slip (`1,356` faces): `mean |u*| = 0.1879` (`0.187920`), `median = 0.1190`, `RMS = 0.3040`, `max = 1.0478`.
- Ring-4 wake (`n = 49,502`): `Cp RMSE = 0.0228` (`0.022758`), `u* RMSE = 0.0273`, `v* RMSE = 0.0088`.
- Independent PDE residuals (`n = 20,000`): median `|R_cont| = 6.910e-02`, `|R_xmom| = 8.832e-02`, `|R_ymom| = 8.180e-02`, `|R_energy| = 7.109e-02`, `|R_EOS| = 0.000e+00`; **high tail RMS residuals**: `R_cont = 9.348`, `R_xmom = 9.552`, `R_ymom = 18.500`, `R_energy = 9.271` (`p95`: `21.78`, `28.79`, `46.24`, `21.88`).

## 6. Critical Disclosures & Known Limitations
1. **CFD Convergence Limitation:** Source DAT `3302` residual records (`1,210` iterations, `autosave/run-number 24`) show final unscaled/scale ratios of `~0.246` (continuity), `~3.14e-05` (x-velocity), `~5.28e-05` (y-velocity), `~0.0698` (energy), and `~6.71e-08` (`nut_sa`), without embedded `cl-1`/`cd-1` history arrays. Data extraction integrity does **not** prove CFD numerical or grid convergence.
2. **Pressure-Accuracy vs Physics-Enforcement Trade-Off:** Validation early stopping selected epoch `32` (`w_pde = 1e-5`). Advancing to `w_pde = 5e-4` and `2e-3` reduced Huber PDE losses further (`R_ymom` dropped `~8.6 → 5.5`) while degrading `val_cp_r2` from `0.8349 → 0.5433` (at `final_model.pth`, ep 57).
3. **Prior Minor Reporting Typo (Resolved):** An informal Stage 3 chat reply previously cited `mean |u*| = 0.332` for Phase B; the exact verified value in `outputs/pinn/metrics/physics_residual_metrics.json` is **`0.288940`**. All reports, Excel tables, and manuscript text use the exact JSON value.
4. **Scope:** Single flow condition (`M = 0.3`, `AoA = 10°`, `Re_c ≈ 3.04 × 10⁶`), CPU-only hardware, frozen `mu_t*` closure (not coupled SA).

## 7. Overall Audit Verdict
**PASS WITH DISCLOSED LIMITATIONS.** All numerical claims, checksums, checkpoints, partitions, and mathematical derivations are verified and reproducible. Ready for transparent, non-overstated research reporting.
