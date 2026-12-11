# AeroTwin — Task 12: Baseline Physics Data Pipeline Verification

**Project Root:** `INFOTECH`  
**Milestone:** Pre-Model, Pre-Training Data + Physics Pipeline Integration  
**Date:** December 10, 2026  

> **Scope & Status Statement:**  
> - **No neural-network architecture was created** (`src/models/` remains empty).  
> - **No PINN training or optimization was performed** (`src/training/` and `results/checkpoints/` remain empty).  
> - **No CFD simulations were run.**  
> - **Full Spalart–Allmaras transport PDE remains blocked (`PROVISIONAL_INCONCLUSIVE`).**  
> - **Multi-condition generalization (`Tiers 2–4`) remains blocked pending additional CFD cases.**  
> - **CUDA / GPU execution remains `NOT VERIFIED`** (CPU `float64` reference & `float32` comparison only).

---

## 1. Pipeline Architecture & Data Flow

Implemented cleanly in [`src/data/baseline_pipeline.py`](../src/data/baseline_pipeline.py) and re-exported in [`src/data/__init__.py`](../src/data/__init__.py), reusing existing verified modules under `src/data/` and `src/physics/` without duplication:

```text
  [Raw .cas / .dat (read-only)] + [naca0012_cell_data.csv (read-only)]
           │                                   │
           ▼                                   ▼
  read_cas_mesh_connectivity()      load_and_validate_baseline_csv()
   • 1,184,309 zone 11 edges         • 593,208 rows × 10 SI columns
   • 1,356 wall segments (12, 13)    • 0 NaN/Inf, positivity, 0 dup coords
   • 2,858 far_field faces (14)                │
           │                                   │
           └──────────────┬────────────────────┘
                          ▼
        build_baseline_spatial_split() + leakage_checks
         • train (82.86%), val (6.62%), test (8.58%), 2-hop buffer (1.94%)
         • 0 shared interior faces across splits
                          │
            ┌─────────────┴─────────────────────────┐
            ▼                                       ▼
   Interior Pipeline (593,208 cells)     Boundary Face Pipeline (4,214 faces)
   • exact float64 wall_dist             • wall_extrados (678) & wall_intrados (678)
   • SI + nondim dimensionless vars      • far_field_inflow (1,776) & outflow (1,082)
   • train-only empirical scaler         • split aligned with adj_c0 (zero cross-leak)
   • sample_role="interior_cell"                    │
            └─────────────┬─────────────────────────┘
                          ▼
          BaselinePipelineBundle + evaluate_verified_physics_on_batch()
           • Strict split isolation accessors: get_interior_tensors() / get_boundary_tensors()
           • Verified continuity, momentum, provisional energy, EOS, Sutherland, SA closure
           • Explicitly blocks enable_sa_transport=True (PROVISIONAL_INCONCLUSIVE)
```

---

## 2. Input Dataset Details & Source Integrity

- **Interior CSV:** [`naca0012_cell_data.csv`](../datasets/processed/naca0012_cell_data.csv) (`593,208` rows × `10` columns: `x, y, p, u, v, T, rho, mu_lam, nut, mu_t`), `0` NaN/Inf, `0` duplicate `(x, y)` coordinates, all thermodynamic/viscosity positivity checks satisfied.
- **Mesh & Boundary Sources:** [`NACA_0012_M03_AoA10_static_C0435.cas`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas) (`fluent16.2.0`) and [`NACA_0012_M03_AoA10_static_C0435.dat`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat).

---

## 3. Tier 1 Split Metadata & Isolation Checks

- **Deterministic Partition (`seed = 42`, `buffer_hops = 2`):**
  - `train`: `491,506` interior cells (`82.86%`)
  - `val`: `39,290` interior cells (`6.62%`)
  - `test`: `50,905` interior cells (`8.58%`)
  - `buffer` (excluded isolation ring): `11,507` interior cells (`1.94%`)
  - **Deterministic Label SHA-256:** `B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B` (verified bit-identical across repeated runs of `build_baseline_pipeline()`).
- **Isolation Verification:**
  - `0` overlapping cell IDs across splits (`491,506 + 39,290 + 50,905 + 11,507 = 593,208`).
  - `0` shared interior mesh faces across `(train, val)`, `(train, test)`, and `(val, test)`.
  - Train-only statistical scaler (`fit_train_only_scaler`) validated with `assert_train_only_scaler_unleaked`.

---

## 4. Reference Scales & Nondimensionalization

Uses immutable `BASELINE_NACA0012` scales verified in Task 6 (`c = 0.435 m`, `U_inf = 102.0225 m/s`, `rho_inf = 1.22570 kg/m³`, `p_inf = 101,325 Pa`, `T_inf = 288.0 K`, `mu_ref = 1.7894e-5 Pa·s`, `cp = 1006.43 J/(kg·K)`, `k_lam = 0.0242 W/(m·K)`, `R = 287.0379 J/(kg·K)`, `gamma_thermo = 1.39900`, `M_inf = 0.300000`, `Re_c = 3.040e6`, `nut_ff_inflow = 4.7907e-4 m²/s`):
- Preserves raw SI arrays (`x, y, p, u, v, T, rho, mu_lam, nut, mu_t`, `wall_dist`) alongside dimensionless variables (`x_star, y_star, u_star, v_star, p_prime_star, p_abs_star, T_star, T_dev_star, rho_star, mu_lam_star, mu_t_star, nut_star, nut_ff_star, wall_dist_star`).
- **Exact `float64` Geometric Wall Distance:** Precomputed via `compute_exact_wall_distance_float64` over the `1,356` `.cas` airfoil wall segments, matching PyTorch `compute_point_to_segment_distance` (`rtol=1e-13`) and Fluent `.dat` `SV_WALL_DIST` (`median_abs = 4.393e-9 m`, `max_rel = 3.106e-3` for `d >= 1 um`).

---

## 5. Boundary-Condition Mapping & Explicit Limitations

1. **No Fabricated Boundary Labels on CSV Rows:** Because `naca0012_cell_data.csv` stores **interior cell-zone centroids** (`sample_role = "interior_cell"`), CSV rows are **not** relabeled as wall or far-field faces. Each CSV row records `adj_boundary_zone` (`"none"`, `"wall_extrados"`, `"wall_intrados"`, `"far_field"` — `4,212` boundary-adjacent cells total) strictly from `.cas` connectivity.
2. **Genuine Boundary Samples Extracted From `.cas`/`.dat` (`4,214` faces):**
   - `wall_extrados` (`678` faces) & `wall_intrados` (`678` faces): `u = v = 0`, `nut = 0`, adiabatic $q_n = 0$ (`wall_dist = 0.0 m`).
   - `far_field_inflow` (`1,776` faces, verified via `classify_far_field_faces`): Dirichlet freestream targets including `target_nut = 4.790704628770029e-4 m²/s` (matching `.dat` within `max_diff < 1e-7`).
   - `far_field_outflow` (`1,082` faces): weak $p_\infty$ target with `NaN` (zero-normal-gradient Neumann) velocity/temperature/turbulence targets so wake $\tilde{\nu}$ (`.dat` `ref_nut` up to `1.4834e-2 m²/s`) is **never** falsely clamped to freestream.
   - Boundary faces inherit their Tier 1 split (`train`, `val`, `test`, `buffer`) strictly from adjacent `.cas` cell `adj_c0` so held-out evaluation never mixes boundary faces across splits.

---

## 6. Physics Operators Integrated & Guarded Scope

`evaluate_verified_physics_on_batch()` integrates strictly the Task-11-approved continuum operators:
- Nondimensionalization & Ideal Gas EOS ($\rho = p/(RT)$, dimensionless $\rho^* = (1+\gamma M_\infty^2 p'^*)/T^*$)
- Sutherland laminar viscosity & effective conductivity $k_{\text{eff}} = k_{\text{lam}} + c_p \mu_t / \text{Pr}_t$
- SA algebraic closure ($\chi, f_{v1}, \mu_t$) **ONLY**
- Compressible continuity ($\mathcal{R}_{\text{cont}}^*$) and momentum ($\mathcal{R}_{\text{mom},x}^*, \mathcal{R}_{\text{mom},y}^*$) residuals
- Working conservative total-energy residual ($\mathcal{R}_{\text{energy}}^*$, preserving documented `.cas` UI toggle caveats)
- **Blocked/Disabled:** Passing `enable_sa_transport=True` explicitly raises `NotImplementedError` (`SA_TRANSPORT_STATUS = "PROVISIONAL_INCONCLUSIVE"`). Native Fluent solver residual equivalence remains marked `INCONCLUSIVE`.

---

## 7. Float32 vs. Float64 Comparison & Integration Test Results

Executed integration tests from `C:\Users\padma\OneDrive\Desktop\INFOTECH`:
```powershell
C:\Python314\python.exe -m pytest tests/test_baseline_pipeline_integration.py -v -s
```
Observed summary: **`4 passed in 132.50s`** (`0` failed, `0` skipped) across [`tests/test_baseline_pipeline_integration.py`](../tests/test_baseline_pipeline_integration.py):
- **Round-Trip SI Scaling (`float64` reference):** `u, v, p, T, rho` recovered within `rtol=1e-13..1e-14`.
- **`float32` vs. `float64` Round-Trip on Real `Train` Split (`491,506` cells):** `max_p_err = 8.154e-03 Pa`, `max_u_err = 2.268e-05 m/s`.
- **Real `Test` Split Physical Laws (`float64`, `50,905` cells):** EOS exact (`rtol=1e-12`), Sutherland (`< 1e-7` rel), SA closure (`rtol=1e-12`).
- **Integrated AD Physics (`512` smooth points, `float32` vs `float64`):** `r_cont_nd` `rel_l2 = 8.788e-08`, `r_momx_nd` `8.172e-08`, `r_momy_nd` `9.541e-08`, `r_energy_nd` `1.068e-07` (with finite backward coordinate gradients in both precisions).

---

## 8. Preservation Checksums (Unmodified Original Files)

| File | Verified SHA-256 |
|---|---|
| `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` | `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163` |
| `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` | `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD` |
| `datasets/processed/naca0012_cell_data.csv` | `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328` |
| `requirements.txt` | `6E4CFBDF22CE3141560B8D524760682618E65E6969EE1E938C4E96882D66AA4` |

---

## 9. Verdicts Summary

| Pipeline Component | Verdict | Notes |
|---|---|---|
| CSV Validation, Nondimensionalization & `float64` Round-Trip | **PASS** | `593,208 × 10` verified; `0` NaN/Inf/duplicates; `f32` vs `f64` audited. |
| Tier 1 Spatial Split, Boundary Mapping & Leakage Guards | **PASS** | `0` shared mesh edges; honest separation of interior CSV vs `.cas`/`.dat` boundary faces. |
| Verified Physics Operator Integration (Continuity, Momentum, Closure, BCs) | **PASS** | Integrated end-to-end with finite AD gradients and deterministic outputs. |
| Conservative Total-Energy Integration | **PARTIAL** | Operator passes AD/scaling checks; `.cas` UI toggles & `3302` residual non-equivalence preserved. |
| Full SA Transport PDE & Native Fluent Solver Equivalence | **INCONCLUSIVE** | Intentionally blocked (`PROVISIONAL_INCONCLUSIVE`); cannot run `enable_sa_transport=True`. |
| Multi-Condition Scaling (`Cases 2–6`) & CUDA GPU Execution | **NOT VERIFIED / BLOCKED** | Blocked pending missing CFD runs and CUDA GPU hardware. |
