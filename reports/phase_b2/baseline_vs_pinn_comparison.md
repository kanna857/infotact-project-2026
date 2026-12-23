# AeroTwin — Stage 2 Baseline vs Stage 3 Phase B RANS PINN Comparison

Both models were evaluated on the **exact same spatially separated `6 × 12` polar block split** (`417,074` Train / `91,748` Val / `84,386` Test, seed `42`) with identical `Tanh` `6 × 128` hidden-layer capacity and the same `asinh((coord - center)/0.25) + StandardScaler` input transform.

| Split & Output | Baseline RMSE | PINN RMSE | Baseline Rel L2 | PINN Rel L2 (Δ%) | Baseline R² | PINN R² (Δ) |
|---|---:|---:|---:|---:|---:|---:|
| TEST `u_star` | `0.03716` | `0.05784` | `0.03852` | `0.05997` (`+55.7%`) | `0.90508` | `0.76996` (`-0.13512`) |
| TEST `v_star` | `0.01060` | `0.01822` | `0.06811` | `0.11707` (`+71.9%`) | `0.97822` | `0.93566` (`-0.04256`) |
| TEST `Cp` | `0.02041` | `0.09682` | `0.15313` | `0.72640` (`+374.4%`) | `0.97635` | `0.46779` (`-0.50856`) |
| VAL `u_star` | `0.11990` | `0.26098` | `0.14893` | `0.32415` (`+117.7%`) | `0.91841` | `0.61349` (`-0.30492`) |
| VAL `v_star` | `0.20758` | `0.24119` | `0.54143` | `0.62910` (`+16.2%`) | `0.61740` | `0.48347` (`-0.13393`) |
| VAL `Cp` | `0.14184` | `1.08743` | `0.18405` | `1.41108` (`+666.7%`) | `0.96590` | `-1.00438` (`-1.97028`) |

## Key Engineering Takeaways & Root-Cause Diagnosis
1. **Supervised Accuracy vs PDE Regularization Trade-Off (Measured Result):** The initial Phase B RANS PINN (`w_pde = 0.015`, unweighted `L_y-mom` MSE) achieved lower PDE residuals on independent collocation points (`med |R_cont| = 0.045`, `|R_xmom| = 0.059`, `|R_ymom| = 0.071`, `|R_energy| = 0.048`, `|R_EOS| = 0.0026`), **but degraded supervised accuracy compared to the Stage 2 baseline**, especially on `Cp` (`TEST R²: 0.976 → 0.468`, `VAL R²: 0.966 → -1.004`).
2. **Exact Root Cause Observed in Logs (Epochs 40 → 41):**
   - At the end of Stage 1 warm-up (epoch 40, before PDE activation), `val_data_mse = 0.5142`, `eos = 2.61e-05`, and `min(p*) = 5.13` (resolving the leading-edge suction peak).
   - At epoch 41 (PDE activated), unweighted `R_ymom` spiked to `30.0` at the leading-edge suction singularity (`40%` of collocation points concentrated near the LE/wall). Multiplying by `w_pde = 0.015` gave `0.45` — overwhelming the pressure data term (`1/5` of `l_data`). The optimizer immediately flattened the suction peak (`min(p*)` jumped `5.13 → 6.69`), spiked `EOS` by `20×` (`2.61e-05 → 5.86e-04`), and degraded `va_data` (`0.514 → 1.219`).
   - Additionally, the Phase B `6 × 128` network predicts **5 coupled outputs** (`ρ*, u*, v*, p*, T*`) rather than 3, splitting network capacity, and the raw Fluent `.dat` file itself carries non-zero embedded residual-to-scale ratios (`~0.246` continuity, `~0.070` energy).
3. **Physics vs Pure Data:** The Stage 2 baseline only outputs `(u*, v*, Cp)` with zero PDE, EOS, wall no-slip, adiabatic, or far-field inflow constraints. Phase B additionally predicts full thermodynamic state `(rho*, p*, T*)`, enforces ideal-gas EOS, compressible continuity/momentum/total-energy residuals, no-slip/adiabatic walls, and inflow far-field BCs.
4. **Actionable Next Steps (Phase B.2 Refinement):**
   - Eliminate `R_EOS` conflict by computing `p* = EOS_COEFF * rho* * T*` algebraically (exact EOS everywhere, 4 outputs instead of 5).
   - Ramp `w_pde` gradually (`1e-5 → 5e-4 → 2e-3`) with Huber/Smooth-L1 loss on PDE residuals so single leading-edge singularity spikes cannot hijack the pressure field, or apply gradient-norm balancing (`GradNorm` / `NTK`).
   - Allocate higher data weight to `p*` / `Cp` and `v*`, or add Fourier/multi-scale features to overcome `Tanh` spectral bias in the ultra-thin boundary layer.
5. **Remaining Gaps:** Phase B uses a **frozen** Train-only `mu_t*` surrogate (not coupled SA $\tilde{\nu}$ transport; Test includes 53.7k unseen Ring-4 wake cells where surrogate `mu_eff* R² = 0.570`) and omits Fluent's Spalart–Shur curvature correction (`curvature-correction? = #t`). Single flow condition only (`M = 0.3, AoA = 10°`).
