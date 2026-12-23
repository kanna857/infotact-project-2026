# AeroTwin — Stage 3 Phase B: RANS-Informed PINN Training Report

> **Important Disclosure:** This model is a **data-assisted 2D steady compressible RANS + total-energy PINN** using a **Train-only frozen turbulent-viscosity surrogate** (`mu_t*`). It is **NOT** a complete Spalart–Allmaras PINN: the SA $\tilde{\nu}$ transport equation is not enforced, and Fluent's **Spalart–Shur curvature correction** (`curvature-correction? = #t` in CAS) is omitted.

## 1. Training Configuration & Stability
- **Architecture:** `2 → [128] × 6 → 5` (`Tanh`, Xavier init, `83,589` params), outputs $(\rho^*, u^*, v^*, p^*, T^*)$ with `softplus` positivity (`beta = 10`) centered on training mean/std.
- **Frozen `mu_t*` surrogate:** `3 → [96] × 4 → 1` (`Tanh`), trained strictly on the **48 Train blocks** predicting $\log_{10}(1 + \mu_t^*)$ using `[asinh x*, asinh y*, log10(d* + 1e-6)]`.
  - Train: `log1p R² = 0.9893`, `mu_eff* R² = 0.9774`
  - Val: `log1p R² = 0.9813`, `mu_eff* R² = 0.9074`
  - Test: `log1p R² = 0.8150`, `mu_eff* R² = 0.5699` *(includes 53.7k unseen Ring-4 wake cells)*
- **Two-stage curriculum:** `40` warm-up epochs (`lr=0.001`) + `35` RANS-informed epochs (`lr=0.0005`, `w_pde=0.015`, `w_eos=0.5`, `w_wall_ns=0.25`, `w_wall_ad=0.01`, `w_ff=0.25`).
- **Data partition:** Exact Stage 2 `6 × 12` polar block split (`417,074` Train / `91,748` Val / `84,386` Test, seed `42`).
- **Stability:** `NaN/Inf events = 0`, `min(rho*) = 0.6219`, `min(p*) = 5.0575`, `min(T*) = 0.9493` (strictly positive throughout all `75` epochs).
- **Best RANS checkpoint:** Epoch `67` (`val_data_mse_scaled = 0.827259`).
- **Total runtime:** `830.19 s` on CPU (`PyTorch 2.10.0+cpu`, 4 threads).

## 2. Supervised Prediction Errors (Separate from Physics Residuals)

### Held-Out Spatial Test Set (`n = 84,386`)

| Output | MAE | RMSE | Relative L2 | R² |
|---|---:|---:|---:|---:|
| `u_star` | `0.027492` | `0.057845` | `0.059965` | `0.769961` |
| `v_star` | `0.011776` | `0.018224` | `0.117073` | `0.935664` |
| `Cp` | `0.052384` | `0.096824` | `0.726397` | `0.467787` |
| `rho_star` | `0.003012` | `0.005676` | `0.005685` | `0.462042` |
| `p_star` | `0.026192` | `0.048412` | `0.006100` | `0.467790` |
| `T_star` | `0.001048` | `0.002180` | `0.002179` | `0.510870` |

### Validation Set (`n = 91,748`, harsher Ring 0–1 LE wedges)

| Output | MAE | RMSE | Relative L2 | R² |
|---|---:|---:|---:|---:|
| `u_star` | `0.165581` | `0.260977` | `0.324147` | `0.613492` |
| `v_star` | `0.111002` | `0.241185` | `0.629099` | `0.483472` |
| `Cp` | `0.580376` | `1.087426` | `1.411082` | `-1.004378` |
| `rho_star` | `0.013362` | `0.027614` | `0.027791` | `0.577176` |
| `p_star` | `0.290188` | `0.543713` | `0.068649` | `-1.004377` |
| `T_star` | `0.004518` | `0.008403` | `0.008376` | `0.410903` |

## 3. Physics Residuals on Independent Collocation Points (`n = 20,000`)
These residuals were evaluated on a **fresh, independent** bank of `20,000` collocation points strictly outside the airfoil polygon (never sampled during training):

| Residual | Median \|R\| | RMS | p95 \|R\| | p99 \|R\| | Max \|R\| |
|---|---:|---:|---:|---:|---:|
| `R_cont` | `4.507e-02` | `3.901e-01` | `9.220e-01` | `1.703e+00` | `3.190e+00` |
| `R_xmom` | `5.870e-02` | `7.201e-01` | `1.473e+00` | `3.759e+00` | `6.037e+00` |
| `R_ymom` | `7.121e-02` | `6.570e-01` | `1.542e+00` | `2.797e+00` | `5.728e+00` |
| `R_energy` | `4.753e-02` | `4.454e-01` | `1.113e+00` | `1.740e+00` | `3.225e+00` |
| `R_eos` | `2.564e-03` | `3.660e-02` | `1.037e-01` | `1.249e-01` | `1.300e-01` |

### Airfoil Wall Boundary-Condition Residual (`n = 1,356` CAS wall faces)
- **No-slip `|u*|`:** mean = `0.28894`, RMS = `0.37725`, max = `1.12361`
- **Adiabatic `|∂T*/∂n|`:** mean = `0.27887`, median = `0.22396`

> **Honest Limitations:** Low supervised error alone does not prove exact PDE satisfaction, and this single-condition model (`M = 0.3, AoA = 10°`) does not generalize to unseen Mach numbers or angles of attack. Furthermore, the original Fluent `.dat` snapshot carries non-zero embedded residual ratios (`~0.246` continuity, `~0.070` energy, `autosave/run-number 24`).
