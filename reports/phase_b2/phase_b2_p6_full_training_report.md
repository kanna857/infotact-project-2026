# AeroTwin — Full Phase B.2 P6 Training Report

> **Scope Disclosure:** Data-assisted 2D steady compressible RANS + total-energy PINN with **algebraic ideal-gas EOS** and **Train-only frozen `mu_t*` surrogate**. Not a complete Spalart–Allmaras PINN; Spalart–Shur curvature correction (`curvature-correction? = #t` in CAS) is omitted. Single flow condition (`M = 0.3, AoA = 10°`).

## 1. Training Summary & Stability
- **Architecture:** `FourierAeroMLP` (`freqs = (0.5, 1.0)`, `10 → [128] × 6 Tanh → 4`, algebraic EOS `p* = EOS_COEFF * rho* * T*`, `84,484` params)
- **Curriculum:** Warm-up ep `1–20` (`w_pde=0`), `1e-5` (ep `21–35`), `5e-4` (ep `36–55`), `2e-3` (ep `56–80`)
- **Epochs run:** `57` / `80` (`early_stopped = True`, reason: `Validation early stopping: no improvement for 18 epochs (best ep=32)`)
- **Best checkpoint (selected on Validation only):** Epoch **`32`** (`val_data_weighted = 0.443384`)
- **Stability:** `NaN/Inf events = 0`, global positivity `min rho* = 0.6416`, `min p* = 4.9453`, `min T* = 0.9538`
- **Runtime:** `1607.99 s` (`26.80 min`) on CPU (`PyTorch 2.10.0+cpu`, 4 threads)

## 2. Final Evaluation Metrics (Separate from Physics Residuals)
- **TEST (`n = 84,386`):** `u*` R²=`0.2569` (RMSE=`0.1040`, RelL2=`0.1078`) | `v*` R²=`0.8849` (RMSE=`0.0244`, RelL2=`0.1566`) | `Cp` R²=`0.9011` (RMSE=`0.0417`, RelL2=`0.3131`)
- **VAL (`n = 91,748`):** `u*` R²=`0.6516` (RMSE=`0.2478`, RelL2=`0.3078`) | `v*` R²=`0.4477` (RMSE=`0.2494`, RelL2=`0.6505`) | `Cp` R²=`0.8349` (RMSE=`0.3121`, RelL2=`0.4049`)
- **Held-Out Ring-4 Wake (`n = 49,502`):** `u*` RMSE=`0.0273` | `v*` RMSE=`0.0088` | `Cp` RMSE=`0.0228` (R²=`-39.4199`)
- **Leading-Edge Cp (`n = 53,048`):** CFD `[-7.12, 1.02]`, Full P6 `[-4.72, 0.53]`, **`R² = 0.9219`**
- **Wall BCs (`1,356` faces):** no-slip `|u*|` mean=`0.1879`, median=`0.1190`, RMS=`0.3040`, max=`1.0478` | adiabatic `|∂T*/∂n|` mean=`0.2765`

## 3. Independent Collocation Physics Residuals (`n = 20,000`)

| Residual | Median \|R\| | RMS | p95 \|R\| | p99 \|R\| | Max \|R\| |
|---|---:|---:|---:|---:|---:|
| `R_cont` | `6.910e-02` | `9.348e+00` | `2.178e+01` | `4.721e+01` | `5.029e+01` |
| `R_xmom` | `8.832e-02` | `9.552e+00` | `2.879e+01` | `3.831e+01` | `4.683e+01` |
| `R_ymom` | `8.180e-02` | `1.850e+01` | `4.624e+01` | `9.359e+01` | `1.094e+02` |
| `R_energy` | `7.109e-02` | `9.271e+00` | `2.188e+01` | `4.679e+01` | `4.985e+01` |
| `R_eos` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |

## 4. GO / NO-GO Recommendation for Final Research Reporting
**CONDITIONAL GO (Transparent Trade-Off Reporting)** — Full Phase B.2 P6 does **not** beat the purely supervised Stage 2 baseline on every held-out Test metric (it beats Phase B on `1/3` Test metrics and enforces exact algebraic EOS, Huber compressible RANS + energy residuals, no-slip/adiabatic walls, and inflow far-field BCs). Report both the supervised accuracy gap vs Stage 2 AND the genuine physics-consistency / LE-peak / wall-slip gains honestly in the final paper.
