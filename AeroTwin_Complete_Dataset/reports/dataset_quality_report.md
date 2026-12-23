# AeroTwin CFD Dataset Quality Verification Report

## 1. Automated Schema & Integrity Checks

| Check | Requirement | Observed Result | Status |
|---|---|---|---|
| Cell record count | Exactly `593,208` rows | CSV `593,208`, Parquet `593,208` | **PASS** |
| Column count & order | Exact 10 SI columns | `['x', 'y', 'p', 'u', 'v', 'T', 'rho', 'mu_lam', 'nut', 'mu_t']` | **PASS** |
| Missing / NaN values | `0` across all columns | Total NaNs = `0` | **PASS** |
| Infinite values | `0` across all columns | Total Infs = `0` | **PASS** |
| Duplicate `(x, y)` pairs | `0` duplicate cell centroids | `0` | **PASS** |
| Source hash match (`.cas`) | Documented SHA-256 | `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163` | **PASS** |
| Source hash match (`.dat`) | Documented SHA-256 | `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD` | **PASS** |
| Parquet bit-exact fidelity | `max_abs_diff == 0.0` vs raw float64 | Max diff across all 10 cols = `0.000e+00` | **PASS** |
| CSV round-trip fidelity | Float64 string round-trip vs raw float64 | Max diff across 10 cols: `1.455e-11` (in `p` ~`1e5 Pa`, `~1e-11` relative `< 2e-16`) | **PASS** |
| Ideal-gas ratio `p / (rho * T)` | Physically consistent dry air (~287.04 J/(kg·K)) | min `287.037903`, mean `287.037903`, max `287.037903` | **PASS** |
| Sutherland viscosity agreement | `mu_lam` consistent with `T` | Max relative diff `1.363e-04` | **PASS** |

## 2. Physical Range Inspection (Preserved Unmodified)

All `593,208` cells were retained without filtering or silent modification:

- **Static pressure `p`:** `[55902.16, 107853.87] Pa` (`0` non-positive cells). Peak compression near stagnation point (`Cp_max = 1.0235`), suction peak near upper leading edge (`Cp_min = -7.1208`).
- **Velocity components (`u`, `v`):** `u` spans `[-68.5175, 211.7101] m/s` (`9,954` reversed-flow cells with `u < 0`); `v` spans `[-11.8579, 265.9611] m/s` (`2,793` cells > `200 m/s` around upper leading-edge acceleration).
- **Local Mach number:** Peaks at `0.9696` (`2,028` cells `> 0.70`, physically expected local transonic acceleration at `M_inf = 0.3, AoA = 10 deg`, remaining subsonic).
- **Temperature & Density:** `T` spans `[246.9793, 293.3541] K`; `rho` spans `[0.6801, 1.2816] kg/m^3` (`0` non-positive values).
- **Turbulence viscosity (`nut`, `mu_t`):** `0` negative cells; `6,440` cells exhibit near-zero eddy viscosity (`mu_t < 1e-12 Pa*s`, down to `1.730e-27`), characteristic of laminar boundary-layer sublayer / far-field regions in Spalart-Allmaras RANS.
- **Domain extent:** Cell centroids span `x in [-62.07, 65.17] m`, `y in [-62.11, 62.60] m` (far-field max radius `90.37 m`).

## 3. Important Scientific Caveat

Passing automated schema, round-trip precision, and physical-bound checks verifies **extraction integrity** only. It does **not** prove ANSYS Fluent iterative residual convergence, mesh independence, turbulence model accuracy, or experimental wind-tunnel validation.
