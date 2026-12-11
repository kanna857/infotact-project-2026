# AeroTwin — Task 15: Stage 1 Baseline PINN Architecture Design

**Project Root:** `INFOTECH`  
**Design Date:** December 11, 2026  
**Approved Scope:** NACA 0012 baseline (`Mach = 0.3`, `AoA = 10°`, `c = 0.435 m`, steady compressible RANS, Tier 1 buffered spatial split, CPU-first `float64` physics reference).  

> **Strict Pre-Training Confirmation:**  
> - **No PINN training or optimization was performed** (`optimizer.step()` was never called).  
> - **`src/training/` and `results/checkpoints/` remain completely empty** (no checkpoints generated).  
> - **No CFD simulations were run**; all `.cas`, `.dat`, CSV, and historical verification files remain untouched.  
> - **Full SA transport PDE remains disabled (`PROVISIONAL_INCONCLUSIVE`)**; **CUDA GPU execution remains `NOT VERIFIED`**.

---

## 1. Implemented Architecture Modules (`src/models/`)

- [`src/models/__init__.py`](../src/models/__init__.py)
- [`src/models/pinn_baseline.py`](../src/models/pinn_baseline.py) — `Stage1PINNConfig`, `MultiScaleCoordinateEncoder`, `Stage1BaselinePINN`
- [`src/models/losses.py`](../src/models/losses.py) — `Stage1LossWeights`, `Stage1PINNLoss`, `masked_mse`

---

## 2. Architecture Diagram & Data Flow

```text
   coords_nd = (x*, y*) [N, 2] (requires_grad=True)        op_cond = [M_inf, cos(aoa), sin(aoa)] [N, 3]
                 │                                                           │
                 └──────────────────────────┬────────────────────────────────┘
                                            ▼
                 MultiScaleCoordinateEncoder (C^\infty, 9 output features)
                  [x*/150, y*/150, asinh(x*), asinh(y*), asinh(10x*), asinh(10y*), M_inf, cos a, sin a]
                                            │
                                            ▼
                 Fully Connected MLP Backbone (6 hidden layers × width 128, SiLU, Xavier init)
                                            │
                                            ▼
                 Linear Output Head (5 raw outputs, gain=0.1, zero bias): (eta_u, eta_v, eta_p, eta_T, eta_nut)
                                            │
       ┌────────────────────────────────────┴───────────────────────────────────┐
       ▼                                                                        ▼
  Physical Bounds & Wall Ansatz                                    In-Graph Physics Closure (float64)
  • u* = cos(a) + eta_u,  v* = sin(a) + eta_v                      • Ideal Gas EOS: rho* = gamma*M^2*p_abs* / T*
  • p_abs* = 0.1 + softplus(b_p + eta_p) (> 0.1)                   • Sutherland: mu_lam(T)
  • T* = 0.1 + softplus(b_T + M^2 * eta_T) (> 0.1)                 • Verified SA Closure: chi, fv1, mu_t = rho*nut*fv1
  • nut_ff* = [d*/(d* + 0.01)] * softplus(b_nu + eta_nut) (>= 0)   • k_eff = k_lam + c_p * mu_t / Pr_t,  H = c_p T + 0.5|u|^2
       │                                                                        │
       └────────────────────────────────────┬───────────────────────────────────┘
                                            ▼
                         Stage1PINNLoss (8 Separated Components; SA PDE BLOCKED)
              continuity | momentum_x | momentum_y | energy (provisional) | wall | inflow | outflow (NaN-masked) | data
```

---

## 3. Mathematical Formulation & Input / Output Definitions

### 3.1 Inputs (`in_dim = 2` Differential Coords $\to$ `9` Encoded Features)
- **Differential Spatial Inputs:** Dimensionless coordinates $\mathbf{x}^* = (x/c,\ y/c) \in [-142.8,\ +149.8]^2$ with `requires_grad=True`.
- **Operating-Condition Representation:** `[M_inf, cos(alpha), sin(alpha)]` defaulting to the immutable baseline `BASELINE_NACA0012` constants (`[0.3, cos(10°), sin(10°)]`). Including these as explicit network conditioning inputs defines a clean future interface while remaining strictly single-condition in Stage 1 (**no multi-condition generalization is claimed**).
- **Smooth Multi-Scale Encoding (`MultiScaleCoordinateEncoder`):** Concatenates $[x^*/150,\ y^*/150,\ \operatorname{asinh}(x^*),\ \operatorname{asinh}(y^*),\ \operatorname{asinh}(10x^*),\ \operatorname{asinh}(10y^*)]$. Because $\operatorname{asinh}(kz)$ is $C^\infty$ everywhere without origin singularities, behaves linearly inside the boundary layer, and grows logarithmically out to $150c$, hidden activations never saturate at $|x^*| \approx 150$ while exact coordinate derivatives $\nabla_{\mathbf{x}^*}$ propagate through autograd cleanly.

### 3.2 Outputs (`out_dim = 5` Independent State Predictions + Derived Closures)
The network outputs only the **5 independent primitive/turbulence scalars** $(\eta_u, \eta_v, \eta_p, \eta_T, \eta_\nu)$, mapped smoothly to dimensionless and SI quantities:
1. **Velocities:** $\hat{u}^* = \cos\alpha + \eta_u$, $\hat{v}^* = \sin\alpha + \eta_v$.
2. **Pressure:** $\hat{p}_{\mathrm{abs}}^* = 0.1 + \operatorname{softplus}(b_p + \eta_p) > 0.1$ and $\hat{p}'^* = \hat{p}_{\mathrm{abs}}^* - p_\infty^*$, with $b_p = \ln(e^{p_\infty^* - 0.1} - 1)$ so $\eta_p = 0 \implies \hat{p}_{\mathrm{abs}}^* = p_\infty^*$ exactly.
3. **Temperature:** $\hat{T}^* = 0.1 + \operatorname{softplus}(b_T + M_\infty^2 \eta_T) > 0.1$ and $\hat{T}'^* = (\hat{T}^* - 1)/M_\infty^2$, with $b_T = \ln(e^{0.9} - 1)$ so $\eta_T = 0 \implies \hat{T}^* = 1.0$ (`288 K`) exactly.
4. **SA Working Variable:** $\hat{\tilde{\nu}}_{\mathrm{ff}}^* = \phi(d^*)\operatorname{softplus}(\ln(e - 1) + \eta_\nu)$, where $\phi(d^*) = d^* / (d^* + 0.01)$ when geometric `wall_dist_nd` is provided, guaranteeing $\tilde{\nu} = 0$ identically at airfoil walls ($d = 0$) and $\tilde{\nu} \ge 0$ everywhere.
5. **Derived Variables (Not Independently Predicted):**
   - **Density ($\hat{\rho}, \hat{\rho}^*$):** Derived via exact Ideal Gas EOS (`ideal_gas_density_nondim`: $\hat{\rho}^* = \gamma_{\mathrm{thermo}} M_\infty^2 \hat{p}_{\mathrm{abs}}^* / \hat{T}^*$).
   - **Laminar Viscosity ($\hat{\mu}_{\mathrm{lam}}$):** Derived via Sutherland's law (`sutherland_viscosity`).
   - **Turbulent Eddy Viscosity ($\hat{\mu}_t$):** Derived via verified SA algebraic closure `sa_eddy_viscosity` ($\chi = \hat{\rho}\hat{\tilde{\nu}}/\hat{\mu}_{\mathrm{lam}}, f_{v1} = \chi^3/(\chi^3+7.1^3), \hat{\mu}_t = \hat{\rho}\hat{\tilde{\nu}}f_{v1}$).
   - **Effective Viscosity & Conductivity:** $\hat{\mu}_{\mathrm{eff}} = \hat{\mu}_{\mathrm{lam}} + \hat{\mu}_t$, $\hat{k}_{\mathrm{eff}} = 0.0242 + c_p \hat{\mu}_t / 0.85$.

---

## 4. Architecture Justification & Computational Footprint

| Design Property | Stage 1 Choice | Rationale (Design Choice — Not Claimed Optimal) |
|---|---|---|
| **Depth & Width** | `6` hidden layers × `128` width | Standard PINN capacity (`84,485` total trainable parameters); balances boundary-layer expressiveness against CPU evaluation cost prior to ablation studies. |
| **Activation** | `SiLU` (`tanh`/`GELU` supported) | Strictly $C^\infty$ with non-zero second derivatives (`ReLU` cannot be used for viscous/conductive stress divergence) and avoids hard flat `tanh` saturation. |
| **Initialization** | Xavier normal (`gain=0.1` output, `0` bias) + calibrated softplus offsets | Ensures initial predictions start close to freestream `(cos 10°, sin 10°, p_inf, T_inf, nut_ff_inflow)`, preventing early negative temperature/density failures or extreme initial PDE residuals (`continuity ~ 2.6e-6`, `mom ~ 1.2e-6–5.0e-6`, `energy ~ 2.7e-6`). |
| **Precision & Memory** | **`float64` default (`675,880` bytes weight footprint)** | Preserves IEEE double precision across second-order AD operators verified in Task 10 (`float32` also passes compatibility checks cleanly). |

---

## 5. Physics Integration & Modular Loss Formulation (`Stage1PINNLoss`)

Reuses verified operators from `src/physics/`:
- **`continuity`:** Mean squared dimensionless continuity residual $\nabla^* \cdot (\hat{\rho}^*\hat{\mathbf{u}}^*)$.
- **`momentum_x`, `momentum_y`:** Mean squared dimensionless conservative RANS X/Y momentum residuals with $\frac{1}{\mathrm{Re}_c}\nabla^*\cdot\hat{\boldsymbol{\tau}}^{\mathrm{eff}*}$.
- **`energy` (Provisional):** Mean squared dimensionless conservative Total Energy residual (retaining `.cas` UI flag caveats `(energy/kinetic? #f)`/`(energy/pressure-work? #f)` and `3302` non-equivalence).
- **`wall_bc`:** `no_slip_wall_residual`, `wall_sa_dirichlet_residual`, and adiabatic `adiabatic_wall_heat_flux_residual` ($\partial \hat{T}^*/\partial n^* = 0$).
- **`inflow_bc`:** `far_field_inflow_residual` enforcing verified Zone `14` inflow targets ($\tilde{\nu}_{\mathrm{in}} = 4.7907 \times 10^{-4}\ \mathrm{m}^2/\mathrm{s}$).
- **`outflow_bc`:** Strict `masked_mse` (`torch.isfinite(target)` boolean filter **before** subtraction) over far-field static pressure $p_\infty$ + `NaN` unprescribed `(u, v, T, nut)` targets, combined with dimensionless zero-normal-gradient Neumann terms ($\nabla^* \phi^* \cdot \mathbf{n} = 0$) to preserve wake advection.
- **`data` (Optional):** Normalized CFD training-split MSE on `(u_star, v_star, p_prime_star, T_dev_star, nut_ff_star)` strictly using Tier 1 `train` data.
- **Weighting (`Stage1LossWeights`):** All baseline weights default to nominal `1.0` as an un-tuned starting specification (**not** experimentally optimized hyperparameters).
- **SA Transport Guard:** `enable_sa_transport=True` strictly raises `NotImplementedError` (`PROVISIONAL_INCONCLUSIVE`).

---

## 6. Known Limitations

1. **No Training or Hyperparameter Tuning:** Neither architecture depth/width (`6 × 128`) nor nominal unit loss weights have been experimentally tuned or trained.
2. **Single-Condition Only (`M = 0.3, AoA = 10°`):** Cannot predict unseen Mach numbers, angles of attack, or Reynolds numbers.
3. **Full SA Transport PDE Disabled:** Stage 1 relies on data supervision + algebraic $\mu_t$ closure + wall damping rather than solving the unverified SA transport PDE.
4. **CPU-Only Execution (`torch 2.13.0+cpu`):** CUDA performance and GPU memory scaling remain `NOT VERIFIED`.

---

## 7. Unit-Test Command & Results (`tests/models/`)

Executed from `C:\Users\padma\OneDrive\Desktop\INFOTECH`:
```powershell
C:\Python314\python.exe -m pytest tests/models -v -s
```
Observed result: **`7 passed in 8.27s`** (`0` failed, `0` skipped, `0` optimizer steps):
- [`test_stage1_pinn_architecture.py`](../tests/models/test_stage1_pinn_architecture.py) (`4` tests): Forward output keys/shapes, strict positivity, wall-vanishing $\tilde{\nu}=0$, EOS/Sutherland/SA closure consistency, freestream zero-head anchor accuracy, 1st/2nd spatial coordinate derivatives (`SiLU` & `Tanh`), finite derived-closure parameter gradients via `autograd.grad`, `float32` vs `float64` agreement (`< 1e-6`), model parameter summary (`84,485` params, `675,880` bytes in `float64`).
- [`test_stage1_pinn_losses.py`](../tests/models/test_stage1_pinn_losses.py) (`3` tests): Blocked `enable_sa_transport=True` guard, finite evaluation & finite parameter gradients across all 8 separated loss terms (`continuity = 2.58e-6`, `mom_x = 4.96e-6`, `mom_y = 1.21e-6`, `energy = 2.75e-6`, `wall_bc = 1.00`, `inflow_bc = 9.58e-6`, `outflow_bc = 5.47e-6`, `data = 3.24e-2`, `total = 1.03`), and zero-`NaN` backward safety of `masked_mse`.
