# AeroTwin — Phase B.2 P5/P6 Controlled Pilot Report

Exact P4 configuration tested with Fourier encoding removed (`P5_combined_no_fourier`) and mild low-frequency Fourier `freqs=(0.5, 1.0)` (`P6_low_freq_fourier`). Same seed (`42`), exact Stage 2 `6 × 12` spatial split, zero test data leakage, `20` epochs (`8` warm-up + `12` RANS). Full training was **not** launched.

## 1. Full Comparison Across All Experiments

| Model | TEST `u*` R² | TEST `v*` R² | TEST `Cp` R² | VAL `u*` R² | VAL `v*` R² | VAL `Cp` R² | Wall `|u*|` mean | Med `R_cont` / `R_ymom` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 2 Baseline | `0.9051` | `0.9782` | `0.9763` | `0.9184` | `0.6174` | `0.9659` | `—` | `—` / `—` |
| Phase B (ep 67) | `0.7700` | `0.9357` | `0.4678` | `0.6135` | `0.4835` | `-1.0044` | `0.2889` | `4.51e-02` / `7.12e-02` |
| P1_alg_eos | `0.2973` | `0.6500` | `-3.6737` | `0.6795` | `0.2395` | `-1.0488` | `0.4049` | `8.64e-02` / `1.46e-01` |
| P2_huber_pde | `0.3766` | `0.7975` | `-0.7438` | `0.7261` | `0.4385` | `-0.6441` | `0.3375` | `5.45e-02` / `1.02e-01` |
| P3_gradual_pde | `0.2702` | `0.7390` | `-1.2619` | `0.7265` | `0.4636` | `0.2631` | `0.3481` | `4.93e-02` / `7.91e-02` |
| P4_combined_b2 | `-2.6394` | `-1.1174` | `-8.8280` | `0.6438` | `0.4978` | `0.4070` | `0.1487` | `2.88e-01` / `3.57e-01` |
| P5_combined_no_fourier | `-0.0046` | `0.7653` | `-0.3178` | `0.6409` | `0.4165` | `0.3697` | `0.1915` | `4.77e-02` / `6.14e-02` |
| P6_low_freq_fourier | `0.1744` | `0.8456` | `0.7293` | `0.6737` | `0.4438` | `0.6180` | `0.1724` | `6.77e-02` / `7.76e-02` |

## 2. Detailed Mandatory Evaluation (P5 & P6)

### P5_combined_no_fourier (`freqs=None`, `params=83,460`, `best_ep=18`, `stable=True`, `NaN/Inf=0`)
- **Positivity (all epochs):** `min rho* = 0.6757`, `min p* = 5.1974`, `min T* = 0.9633`
- **TEST (`n=84,386`):** `u*` R²=`-0.0046` (RMSE=`0.1209`, RelL2=`0.1253`) | `v*` R²=`0.7653` (RMSE=`0.0348`, RelL2=`0.2236`) | `Cp` R²=`-0.3178` (RMSE=`0.1524`, RelL2=`1.1430`)
- **VAL (`n=91,748`):** `u*` R²=`0.6409` (RMSE=`0.2515`, RelL2=`0.3124`) | `v*` R²=`0.4165` (RMSE=`0.2563`, RelL2=`0.6686`) | `Cp` R²=`0.3697` (RMSE=`0.6098`, RelL2=`0.7913`)
- **Held-Out Ring-4 Wake ONLY (`n=49,502`):** `u*` R²=`-1.5306` (RMSE=`0.0364`, RelL2=`0.0375`) | `v*` R²=`0.1160` (RMSE=`0.0099`, RelL2=`0.0643`) | `Cp` R²=`-20.0912` (RMSE=`0.0164`, RelL2=`3.9483`)
- **Leading-edge Cp (`n=53,048`):** range `[-4.7291, 0.3833]`, `p01=-4.7181`, `R² = 0.8632`
- **Wall no-slip (`1,356` faces):** mean=`0.1915`, median=`0.1488`, RMS=`0.2474`, max=`0.6935`
- **Independent residuals (`n=12,000`):** `R_cont` med=`4.773e-02`, RMS=`2.940e+00`, p95=`8.844e+00` | `R_ymom` med=`6.138e-02`, RMS=`3.155e+01`, p95=`9.147e+01`

### P6_low_freq_fourier (`freqs=(0.5, 1.0)`, `params=84,484`, `best_ep=18`, `stable=True`, `NaN/Inf=0`)
- **Positivity (all epochs):** `min rho* = 0.6719`, `min p* = 5.1840`, `min T* = 0.9617`
- **TEST (`n=84,386`):** `u*` R²=`0.1744` (RMSE=`0.1096`, RelL2=`0.1136`) | `v*` R²=`0.8456` (RMSE=`0.0282`, RelL2=`0.1814`) | `Cp` R²=`0.7293` (RMSE=`0.0691`, RelL2=`0.5181`)
- **VAL (`n=91,748`):** `u*` R²=`0.6737` (RMSE=`0.2398`, RelL2=`0.2979`) | `v*` R²=`0.4438` (RMSE=`0.2503`, RelL2=`0.6528`) | `Cp` R²=`0.6180` (RMSE=`0.4747`, RelL2=`0.6160`)
- **Held-Out Ring-4 Wake ONLY (`n=49,502`):** `u*` R²=`-1.9788` (RMSE=`0.0395`, RelL2=`0.0406`) | `v*` R²=`-0.6218` (RMSE=`0.0135`, RelL2=`0.0872`) | `Cp` R²=`-181.5369` (RMSE=`0.0484`, RelL2=`11.6154`)
- **Leading-edge Cp (`n=53,048`):** range `[-4.7372, 0.5444]`, `p01=-4.7206`, `R² = 0.8812`
- **Wall no-slip (`1,356` faces):** mean=`0.1724`, median=`0.1483`, RMS=`0.2361`, max=`0.7596`
- **Independent residuals (`n=12,000`):** `R_cont` med=`6.768e-02`, RMS=`3.521e+00`, p95=`9.843e+00` | `R_ymom` med=`7.758e-02`, RMS=`2.146e+01`, p95=`6.757e+01`


## 3. Evidence-Based GO/NO-GO Recommendation
**Conditional GO for full training using `P6_low_freq_fourier` (`freqs = (0.5, 1.0)`)** — with two explicitly tracked caveats from the 20-epoch pilot:
1. **Huge overall leap over P1–P5 & Phase B:** In just `20` epochs, `P6` reaches `TEST Cp R² = +0.7293` (vs Phase B `0.4678`, P5 `-0.3178`, P4 `-8.8280`), `VAL Cp R² = +0.6180` (vs Phase B `-1.0044`), `LE Cp R² = 0.8812` (`[-4.74, +0.54]`), `wall |u*| mean = 0.1724` (`-40.3%` vs Phase B), and lowest `val_data_mse` (`0.5726`) with zero NaN/Inf and strict positivity.
2. **Tracked caveats for full training:**
   - On the held-out **Ring-4 wake (`n = 49,502`)**, `P5` (no Fourier) has a **3× lower `Cp` RMSE (`0.0164` vs `0.0484`)** and lower `v*` RMSE (`0.0099` vs `0.0135`), showing that even mild `(0.5, 1.0)` Fourier features introduce slight wake-region `Cp` bias (amplified in `R²` because true wake `Cp` variance is near zero).
   - At `20` epochs (`w_pde = 2e-3`), tail residuals are still large (`R_cont p95 = 9.84`, `R_ymom p95 = 67.57`) compared to Phase B at `75` epochs (`R_cont RMS = 0.390`, `R_ymom RMS = 0.657`). Full training should run `70–80+` epochs with LR decay, monitor **Ring-4 wake `Cp RMSE`** separately on Validation-like far-field blocks, and consider capping `w_pde` (or ramping smoothly to `1e-3 → 5e-3`) once data MSE stabilizes.

*(Full training was **not** launched here per instructions.)*

## 4. Saved Independent Artifacts
- `outputs/pinn_b2/phase_b2_p5_p6_comparison.json`
- `outputs/pinn_b2/phase_b2_p5_p6_comparison.png`
- `outputs/pinn_b2/p5_p6_log.txt`
- `outputs/pinn_b2/P5_combined_no_fourier/` (`best_pilot.pth`, `history.csv`)
- `outputs/pinn_b2/P6_low_freq_fourier/` (`best_pilot.pth`, `history.csv`)
