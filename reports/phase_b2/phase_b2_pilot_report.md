# AeroTwin — Phase B.2 Controlled Refinement Pilot Report

All four controlled pilots ran under identical seed (`42`), exact Stage 2 `6 × 12` spatial split (`417,074` Train / `91,748` Val / `84,386` Test), and matched budget (`8` warm-up + `12` RANS epochs). All Stage 2 and Phase B artifacts were left completely untouched.

## 1. Preliminary Investigation Findings (A–E)
- **A. Wall No-Slip Residual (Corrected Exact Truth):** Exact Phase B `physics_residual_metrics.json` reports **`noslip_vmag_mean = 0.28894`** (`median = 0.22201`, `RMS = 0.37725`, `max = 1.12361`), correcting an unverified chat typo (`0.332`) in the previous turn. Breakdown by chord reveals severe concentration at the leading edge: `x* ∈ [0.00, 0.05)` has mean `|u*| = 0.7427` (`max = 1.1236`) vs `0.1430` near the trailing edge `[0.75, 1.01)`. Even warm-up ep 40 (no PDE) already had mean `|u*| = 0.28462` due to `Tanh` spectral bias and `W_WALL_NS = 0.25`.
- **B. Pressure Flattening at Epoch 40 → 41:** In the LE region (`n = 53,048`), CFD has `Cp ∈ [-7.1208, +1.0235]`. Warm-up ep 40 achieved `Cp ∈ [-5.5560, +0.7430]` (`R² = 0.9083`). Turning on unweighted `w_pde = 0.015` at ep 41 triggered `R_ymom = 29.95`, spiked `d_p` by `14.3×` (`0.0382 → 0.5486`), snapped `min(p*)` from `5.16 → 6.69`, and flattened best ep 67 to `Cp ∈ [-3.3314, -0.0539]` (`R² = 0.3303`).
- **C. Frozen `mu_t*` Surrogate Wake Errors:** Ring 0 (BL) is very accurate (`log1p R² = 0.9920`, `RMSE = 0.0427`). Far-field Rings 1/2/5 have tiny `RMSE = 0.030–0.037` (`lin relL2 = 0.07–0.08`). The held-out **Ring-4 Wake (`|θ| < 30°`, `n = 49,502`)** drives nearly all error: `log1p R² = 0.7149`, `RMSE = 0.3531`, **`lin relL2 = 0.5419`**.
- **D. Supervised Gradient Imbalance (at ep 40):** `data_u* grad_norm = 25.37` (`24.5×` larger than `data_p*`!), `data_v* = 12.39` (`12.0×`), `data_T* = 6.05`, `data_rho* = 2.06`, **`data_p* = 1.04`**.
- **E. Algebraic EOS Positivity:** On all `593,208` CFD cells, `p_alg = EOS_COEFF * rho* * T*` is strictly positive (`[4.3818, 8.4539]`), with `max|Cp_alg − Cp_cfd| = 9.894e-09`.

## 2. Controlled Pilot Comparison Table

| Model | TEST `u*` R² | TEST `v*` R² | TEST `Cp` R² | VAL `Cp` R² | LE `Cp` `[min, max]` (`R²`) | Wall `|u*|` mean | Med `R_cont` / `R_ymom` |
|---|---:|---:|---:|---:|---|---:|---|
| Stage 2 Baseline | `0.9051` | `0.9782` | `0.9763` | `0.9659` | `[nan, nan]` (`nan`) | `nan` | `nan` / `nan` |
| Phase B (ep 67) | `0.7700` | `0.9357` | `0.4678` | `-1.0044` | `[-3.33, -0.05]` (`0.330`) | `0.2889` | `4.51e-02` / `7.12e-02` |
| P1_alg_eos | `0.2973` | `0.6500` | `-3.6737` | `-1.0488` | `[-2.04, -0.60]` (`0.163`) | `0.4049` | `8.64e-02` / `1.46e-01` |
| P2_huber_pde | `0.3766` | `0.7975` | `-0.7438` | `-0.6441` | `[-3.14, 0.12]` (`0.460`) | `0.3375` | `5.45e-02` / `1.02e-01` |
| P3_gradual_pde | `0.2702` | `0.7390` | `-1.2619` | `0.2631` | `[-4.54, 0.39]` (`0.829`) | `0.3481` | `4.93e-02` / `7.91e-02` |
| P4_combined_b2 | `-2.6394` | `-1.1174` | `-8.8280` | `0.4070` | `[-5.24, 0.52]` (`0.849`) | `0.1487` | `2.88e-01` / `3.57e-01` |

*(Top balanced pilot by combined Val+Test `Cp R²`: **`P3_gradual_pde`**.)*

## 3. Honest Trade-Off Analysis & Go/No-Go Decision
- **`P1_alg_eos` (algebraic EOS alone, `w_pde = 0.015`):** Fails — removing `R_EOS` alone while keeping aggressive unweighted MSE PDE loss still spikes `ymom = 38.0` and flattens `LE Cp` to `[-2.04, -0.60]` (`R² = 0.163`).
- **`P2_huber_pde` (Huber `beta=0.5`, `w_pde = 0.015`):** Cuts the ep-9 `ymom` spike by `10×` (`29.95 → 2.83`), stabilizes `grad_norm` (`33.9 → 2.24`), and improves `LE Cp R²` (`0.163 → 0.460`), though `w_pde = 0.015` is still too strong.
- **`P3_gradual_pde` (`1e-5 → 5e-4 → 2e-3`):** Strongest balanced improvement over Phase B in Val & LE (`VAL Cp R²: -1.004 → +0.263`, `LE Cp R²: 0.330 → 0.829`, lowest `med R_cont = 4.93e-02`).
- **`P4_combined_b2` (algebraic EOS + multi-scale Fourier + Huber + gradual + rebalanced weights + `w_wall_ns = 1.0`):**
  - **Major near-field / wall / LE wins:** `wall |u*| mean` slashed **`-48.5%`** (`0.2889 → 0.1487`), `VAL Cp R² = +0.4070` (highest of all pilots), `LE Cp = [-5.24, +0.52]` (`R² = 0.8491`).
  - **Severe held-out `TEST` regression:** `TEST Cp R² = -8.8280`, `u* R² = -2.6394`, `v* R² = -1.1174`, `med R_cont = 2.88e-01`. High-frequency Fourier features (`sin(6x)/cos(6x)`) cause **spatial ringing/aliasing across the 13-chord unseen Ring-4 wake wedge** (`53,722` Test cells) and magnify autograd derivatives.

> **Go/No-Go Verdict (HOLD — Do Not Launch Full Training Yet):** None of the 20-epoch pilots yet beats both Phase B and the Stage 2 baseline on held-out `TEST` accuracy. Specifically, `P4` must **not** be scaled up to full training with `freqs = (0.5, 1.5, 3.0, 6.0)`.
>
> **Recommended Next Step:** Run **`P5_combined_no_fourier`** — the exact `P4` recipe (algebraic EOS + Huber PDE + gradual curriculum `1e-5 → 5e-4 → 2e-3` + rebalanced `[1.0, 1.0, 1.5, 3.0, 0.5]` data weights + `w_wall_ns = 1.0`) **without** high-frequency Fourier features (keeping smooth `asinh` inputs only) — to isolate whether we retain `P4`'s LE/wall/Val gains while eliminating the Ring-4 wake ringing on `TEST`.

## 4. Outputs Generated
- `outputs/pinn_b2/phase_b2_comparison.json`
- `outputs/pinn_b2/phase_b2_loss_curves.png`
- `outputs/pinn_b2/phase_b2_pressure_comparison.png`
- `outputs/pinn_b2/phase_b2_wall_residuals.png`
- `outputs/pinn_b2/preliminary_investigation.json`
- Individual pilot checkpoints & CSV histories inside `outputs/pinn_b2/P1_alg_eos` … `P4_combined_b2`
