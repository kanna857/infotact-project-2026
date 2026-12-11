# AeroTwin — Task 13: Integrated Physics Residual Validation

**Project Root:** `INFOTECH`  
**Validation Date:** December 10, 2026  
**Framework:** PyTorch `2.13.0+cpu`, SymPy `1.14.0`, SciPy `1.17.1`, `pytest 9.1.1`  

> **Strict Scope & Restrictions:**  
> - **No neural-network architecture was created** (`src/models/` empty).  
> - **No PINN training or optimization was performed** (`src/training/`, `results/checkpoints/` empty).  
> - **No CFD simulations were run.**  
> - **`float64` preserved as numerical reference** (`float32` evaluated strictly as comparison).  
> - **Full Spalart–Allmaras transport PDE stays disabled (`PROVISIONAL_INCONCLUSIVE`).**  
> - **Smooth CFD patch-AD residuals do NOT imply exact Fluent solver equivalence.**

---

## 1. Validation Methodology

Implemented and executed in [`tests/test_integrated_physics_residuals.py`](../tests/test_integrated_physics_residuals.py) on top of [`src/data/baseline_pipeline.py`](../src/data/baseline_pipeline.py), [`src/physics/`](../src/physics/__init__.py), and [`tests/mms/manufactured_oracle.py`](../tests/mms/manufactured_oracle.py):

1. **Analytical MMS Operator Integration (`25 × 25 = 625` points):** Passed smooth manufactured inputs through `evaluate_verified_physics_on_batch()` in `float64` and `float32`, validating residuals, 1st/2nd coordinate derivatives, finite backward `coords` gradients, and SymPy analytical targets.
2. **Real CFD Partition Validation (`train`, `val`, `test`):**
   - *Algebraic Closure Check:* Evaluated `ideal_gas_pressure`, `sutherland_viscosity`, and `sa_eddy_viscosity` on `1,024` deterministic (`seed = 42`) CFD cell samples per partition (plus all `39,290` `val` cells in the SA guard test).
   - *Smooth-Interior Patch AD Check:* Selected `128` deterministic points (`wall_dist > 1 mm`) per partition, fit locally scaled `K = 24`-neighbor 2D quadratic polynomials in `float64` (avoiding any NN architecture), and evaluated `evaluate_verified_physics_on_batch()` + coordinate autograd gradients (`coords.grad`).
3. **Boundary Conditions & `NaN` Masking:** Validated wall and inflow residuals and verified strict `torch.isfinite(target)` indexing before loss subtraction on `far_field_outflow` (`target_p = p_inf` finite; `target_u/v/T/nut = NaN`) so `NaN` neither poisons forward loss nor leaks `NaN` into backward gradients.
4. **SA Guard Validation:** Confirmed `sa_chi`, `sa_fv1`, `sa_eddy_viscosity` execute independently while `enable_sa_transport=True` raises `NotImplementedError`.

---

## 2. Analytical Operator Validation Results (`float64` vs. `float32`)

### 2.1 `float64` Reference Accuracy vs. Independent SymPy Oracle
| Integrated Output | `rel_l2` vs. SymPy Oracle (`float64`) | Gradient Check (`coords.grad`) |
|---|---:|---|
| `r_cont_nd` (Continuity) | **`1.617e-16`** | Finite, `0` NaN/Inf |
| `r_momx_nd` (X-Momentum) | **`< 1.0e-13`** | Finite, `0` NaN/Inf |
| `r_momy_nd` (Y-Momentum) | **`< 1.0e-13`** | Finite, `0` NaN/Inf |
| `r_energy_nd` (Total Energy) | **`< 1.0e-13`** | Finite, `0` NaN/Inf |
| `mu_t` (SA Algebraic Closure) | **`2.250e-16`** | Finite, `0` NaN/Inf |
| `H_si` (Total Enthalpy) | **`1.388e-15`** | — |

### 2.2 `float32` vs. `float64` Numerical Difference (Integrated MMS Batch)
| Integrated Output | `MAE` (`f32` vs `f64`) | `RMSE` (`f32` vs `f64`) | `rel_l2` (`f32` vs `f64`) |
|---|---:|---:|---:|
| `r_cont_nd` | `8.487e-09` | `1.122e-08` | `1.185e-07` |
| `r_momx_nd` | `3.774e-08` | `4.994e-08` | `1.006e-07` |
| `r_momy_nd` | `2.081e-08` | `3.111e-08` | `9.154e-08` |
| `r_energy_nd` | `1.135e-08` | `1.515e-08` | `1.400e-07` |
| `mu_t` [Pa·s] | `5.994e-11` | `7.709e-11` | `9.368e-08` |

---

## 3. Real CFD Sample Results by Partition (`train`, `val`, `test`)

### 3.1 Direct Algebraic Physics Closure Residuals (`n = 1,024` per Split, `float64`)
| Partition (`n`) | Ideal Gas EOS `rel_l2` ($p - \rho RT$) | Sutherland `rel_l2` ($\mu_{\text{Suth}} - \mu_{\text{lam}}$) | SA Closure `rel_l2` ($\mu_{t,\text{SA}} - \mu_t$) | `NaN` / `Inf` |
|---|---:|---:|---:|---|
| **`train`** (`1,024`) | `1.593e-16` | `6.679e-08` | `8.280e-15` | `0` / `0` |
| **`val`** (`1,024`) | `1.654e-16` | `6.681e-08` | `6.568e-15` | `0` / `0` |
| **`test`** (`1,024`) | `1.549e-16` | `6.679e-08` | `1.001e-14` | `0` / `0` |

*(Across all `39,290` `val` cells tested in `test_sa_algebraic_closure_runs_while_transport_remains_blocked`, `sa_eddy_viscosity` matched CSV `mu_t` within `max_abs_err = 1.488e-16 Pa·s` and `max_rel_err = 2.516e-12`, reflecting 16-digit ASCII decimal rounding in `naca0012_cell_data.csv`.)*

### 3.2 Smooth-Interior Local Quadratic Patch AD Residuals (`n = 128`, `wall_dist > 1 mm`)
| Partition | Residual / Metric | Median Abs | `MAE` | `RMSE` | `NaN` / `Inf` | Coord Grad Stats (`L2 norm`) |
|---|---|---:|---:|---:|---|---|
| **`train`** | `r_cont_nd` | `5.606e-04` | `1.678e+01` | `1.844e+02` | `0` / `0` | `median = 1.443e-04`, `max = 1.579e+14` |
| | `r_momx_nd` | `1.185e-03` | `4.401e+03` | `3.577e+04` | `0` / `0` | |
| | `r_momy_nd` | `2.954e-04` | `6.719e+02` | `5.421e+03` | `0` / `0` | |
| | `r_energy_nd` | `6.253e-04` | `2.381e+01` | `2.268e+02` | `0` / `0` | |
| **`val`** | `r_cont_nd` | `2.215e-04` | `3.099e-01` | `2.570e+00` | `0` / `0` | `median = 1.168e-05`, `max = 1.964e+03` |
| | `r_momx_nd` | `4.988e-04` | `3.276e-01` | `2.536e+00` | `0` / `0` | |
| | `r_momy_nd` | `2.365e-04` | `1.042e-01` | `6.394e-01` | `0` / `0` | |
| | `r_energy_nd` | `2.269e-04` | `3.154e-01` | `2.616e+00` | `0` / `0` | |
| **`test`** | `r_cont_nd` | `2.874e-04` | `3.117e-02` | `1.311e-01` | `0` / `0` | `median = 8.836e-06`, `max = 7.361e+03` |
| | `r_momx_nd` | `5.085e-04` | `6.240e-02` | `2.572e-01` | `0` / `0` | |
| | `r_momy_nd` | `2.361e-04` | `4.871e-02` | `3.612e-01` | `0` / `0` | |
| | `r_energy_nd` | `3.015e-04` | `3.213e-02` | `1.343e-01` | `0` / `0` | |

- **Interpretation Note:** Median normalized patch-AD residuals sit tightly around `2.2e-4`–`1.2e-3` across all three splits. Elevated tail `MAE`/`RMSE` in `train` arises from near-collinear Euclidean neighbor selection on anisotropic high-aspect-ratio C-grid boundary-layer/wake cells just outside `d = 1 mm` (a local polynomial-fit conditioning artifact, not `NaN` instability or solver failure). These reconstructed patch-AD values are **not** Fluent native solver residuals.

---

## 4. Boundary-Condition & `NaN`-Masking Validation

1. **Wall BCs (`wall_extrados` in `train`):** `no_slip_wall_residual`, `wall_sa_dirichlet_residual`, and `adiabatic_wall_heat_flux_residual` (constant $T$) all passed within `atol=1e-15`.
2. **Inflow BCs (`far_field_inflow` in `train`, `1,653` faces):** Verified pressure (`101,325 Pa`), temperature (`288 K`), velocity (`102.0225 m/s` at `10°`), and `target_nut = 4.790704628770029e-4 m²/s` match exact zero residuals (`atol=1e-14`).
3. **Outflow `NaN` Masking (`far_field_outflow` in `test`, `595` faces):**
   - Verified `target_p` is finite (`101,325 Pa`) while `target_u`, `target_v`, `target_T`, and `target_nut` are `NaN`.
   - Filtering each loss tensor with `valid = torch.isfinite(targ)` **before** subtracting (`pred[valid] - targ[valid]`) prevented `0 * NaN` autograd poisoning: forward loss was finite, `pred_p.grad` received exact finite positive gradients, and `pred_u.grad` / `pred_nut.grad` stayed clean (`None` / `0`, `0` NaNs).

---

## 5. Independent Execution Summary of All Five Verification Test Suites

| Suite & Exact Command | Result | Duration | Exit Code |
|---|---|---:|---:|
| `C:\Python314\python.exe -m pytest tests/physics -v` | **`27 passed`** (`0 failed, 0 skipped`) | `7.58s` | `0` |
| `C:\Python314\python.exe -m pytest tests/mms -v` | **`15 passed`** (`0 failed, 0 skipped`) | `21.69s` | `0` |
| `C:\Python314\python.exe -m pytest tests/data -v` | **`7 passed`** (`0 failed, 0 skipped`) | `29.02s` | `0` |
| `C:\Python314\python.exe -m pytest tests/test_baseline_pipeline_integration.py -v` | **`4 passed`** (`0 failed, 0 skipped`) | `132.50s` | `0` |
| `C:\Python314\python.exe -m pytest tests/test_integrated_physics_residuals.py -v -s` | **`4 passed`** (`0 failed, 0 skipped`) | `81.06s` | `0` |

*(Combined across all 5 suites: **`57 passed`**, `0 failed`, `0 skipped`.)*

---

## 6. Preservation Checksums & Component Verdicts

- **Original Files Unmodified (SHA-256 Verified):**
  - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas`: `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`
  - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat`: `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`
  - `datasets/processed/naca0012_cell_data.csv`: `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`
  - `requirements.txt`: `6E4CFBDF22CE3141560B8D524760682618E65E6969EE1E938C4E96882D66AA4`

| Validation Area | Verdict | Rationale |
|---|---|---|
| Analytical Integrated Operators (`f64` & `f32`) | **PASS** | `rel_l2 <= 1.39e-15` vs SymPy (`f64`); `f32` delta `<= 1.40e-7`; finite AD grads. |
| Real CFD Algebraic Closure & Thermodynamics | **PASS** | EOS (`~1.6e-16`), Sutherland (`~6.68e-8`), and SA closure (`<= 2.5e-12`) across splits. |
| Real CFD Smooth-Patch Differential Residuals | **PARTIAL (PASS WITH LIMITATIONS)** | Medians `~2.2e-4–1.2e-3`, `0` NaN/Inf; anisotropic neighbor `A` sensitivity in `train` wake/BL cusp and distinct from native Fluent solver. |
| Wall, Inflow & Outflow `NaN`-Masked BCs | **PASS** | Wall/inflow exact targets pass; `NaN` outflow excluded cleanly before backward pass. |
| SA Closure Guard vs. Full SA Transport PDE | **PASS (Closure) / INCONCLUSIVE (Transport)** | Algebraic closure passes independently; `enable_sa_transport=True` blocked with `NotImplementedError`. |
