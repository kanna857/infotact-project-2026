# AeroTwin – Physics Loss Design & Pre-Training Verification Plan

> **Status:** Design specification only. No training code or optimization has been executed.

---

## 1. Composite Objective Function

The hybrid CFD-PINN training objective combines supervised CFD cell/boundary data with dimensionless PDE and boundary-condition residuals:

$$\mathcal{L}_{\text{total}}(\theta) = w_{\text{data}} \mathcal{L}_{\text{data}}(\theta) + w_{\text{BC}} \mathcal{L}_{\text{BC}}(\theta) + w_{\text{PDE}} \mathcal{L}_{\text{PDE}}(\theta)$$

where:
- $\mathcal{L}_{\text{PDE}} = \lambda_{\text{cont}} \mathcal{L}_{\text{cont}} + \lambda_{\text{mom},x} \mathcal{L}_{\text{mom},x} + \lambda_{\text{mom},y} \mathcal{L}_{\text{mom},y} + \lambda_{\text{energy}} \mathcal{L}_{\text{energy}} + \lambda_{\text{SA}} \mathcal{L}_{\text{SA}}$
- $\mathcal{L}_{\text{BC}} = \lambda_{\text{wall}} \mathcal{L}_{\text{wall}} + \lambda_{\text{far}} \mathcal{L}_{\text{far}}$

Each residual loss uses mean squared error (or Huber / Charbonnier smooth loss near extreme leading-edge gradients, see Section 3):
$$\mathcal{L}_k = \frac{1}{N_c} \sum_{j=1}^{N_c} \left| \mathcal{R}_k(\mathbf{x}_j^*; \theta) \right|^2$$

---

## 2. Why Residual Scaling & Balancing Are Essential

Inspection of `naca0012_cell_data.csv` reveals severe multi-scale disparities:

| Quantity / Term | Observed Span in Dataset | Challenge Without Scaling |
|---|---|---|
| Spatial coordinates $(x, y)$ | `[-65.25, +65.25] m` vs `c = 0.435 m` | Near-wall distance $d \in [1.78\times 10^{-10}, 90.06]\ \text{m}$ spans **11 orders of magnitude** |
| Pressure vs. velocity | $p \sim 10^5\ \text{Pa}$, $|V| \sim 10^2\ \text{m/s}$ | Unscaled energy flux ($\sim 10^7$) dominates continuity ($\sim 10^2$) and SA ($\sim 10^{-2}$) |
| Turbulent viscosity $\mu_t$ | `1.73e-27` to `1.85e-2 Pa·s` | Linear MSE on $\tilde{\nu}$/$\mu_t$ under-weights boundary-layer transition |
| SA destruction $(\tilde{\nu}/d)^2$ | $d \to 10^{-10}\ \text{m}$ at wall | Although $\tilde{\nu} \propto d^n$ ($n \ge 1$) near wall, small early-epoch $\tilde{\nu}$ errors create huge $(\tilde{\nu}/d)^2$ spikes |

### Mitigation Design
1. **Strict Non-Dimensionalization:** Use the scales in [pinn_mathematical_formulation.md](pinn_mathematical_formulation.md) so $\mathcal{R}_{\text{cont}}, \mathcal{R}_{\text{mom},x}, \mathcal{R}_{\text{mom},y}, \mathcal{R}_{\text{energy}}$ are $O(1)$.
2. **Near-Wall SA Guard:** Enforce hard or soft wall damping $\tilde{\nu} = 0$ on $\Gamma_{\text{wall}}$ (e.g., distance-function ansatz $\hat{\tilde{\nu}}(x, y) = \phi(d) \cdot \text{softplus}(\eta_\nu)$ where $\phi(d) = \frac{d}{d + d_0}$ vanishes smoothly as $d \to 0$) and exclude sub-viscous collocation points $d < d_{\min}$ from singular $(\tilde{\nu}/d)^2$ spikes if needed while monitoring wall $\tilde{\nu}=0$.
3. **Gradient-Magnitude / Adaptive Weighting:** Track per-term gradient norms $\|\nabla_\theta \mathcal{L}_k\|_2$ during training (e.g., learning-rate annealing / GradNorm / residual-based attention) rather than relying solely on arbitrary static weights.
4. **Data Scaling in $\mathcal{L}_{\text{data}}$:** Normalize pressure deviations by dynamic pressure $q_{\text{ref}} = 6,378.92\ \text{Pa}$ (since $\Delta p$ across the airfoil is $\sim 52\ \text{kPa}$, whereas $p$ itself is $\sim 100\ \text{kPa}$), and temperature deviations by $\Delta T_{\text{scale}} \approx T_{\text{ref}} M_\infty^2 \approx 26\ \text{K}$.

---

## 3. Domain & Collocation Sampling Strategy

Uniform sampling across $[-65.25, +65.25]^2\ \text{m}^2$ would place $>99.9\%$ of collocation points in the nearly uniform far field and starve the airfoil boundary layer. Instead, adopt a **stratified multi-zone sampling scheme**:

1. **Boundary Layer & Leading-Edge Suction Peak ($d \le 0.1c$):** Dense sampling (e.g., `40%` of collocation points), capturing steep normal gradients, stagnation ($x/c \approx 0.0225$), and near-sonic expansion ($x/c \approx 0.0025$, $\text{Ma} = 0.9696$).
2. **Near-Field & Wake ($x \in [-0.5c, 4c],\ y \in [-1c, 1.5c]$):** Medium-high sampling (`35%` of collocation points), capturing pressure recovery and turbulent wake growth ($\mu_t$ peak at $x \approx 6c$).
3. **Outer Far-Field ($r > 4c$ up to $150c$):** Coarse sampling (`15%` of collocation points) to keep freestream propagation consistent.
4. **Boundary Points ($\Gamma_{\text{extrados}}, \Gamma_{\text{intrados}}, \Gamma_{\text{far\_field}}$):** Sampled along exact `.cas` wall and far-field faces (`10%` of batch budget).
5. **Residual-Based Adaptive Refinement (RAR):** Periodically add collocation points where $|\mathcal{R}_{\text{PDE}}|$ is largest after initial convergence.

---

## 4. Pre-Training Verification Checklist (Tasks 1–14 Audited; See [physics_implementation_readiness_review.md](physics_implementation_readiness_review.md) & [final_physics_formulation_and_stability_audit.md](final_physics_formulation_and_stability_audit.md))

No component may be marked verified without supporting evidence; **Tasks 1–14 have now been audited** (Task 14 clears the **Stage 1 Baseline Single-Condition Mean-Flow + Closure Prototype** while keeping full SA transport PDE, Tiers `2–4`, and CUDA GPU runs explicitly **`BLOCKED` / `NOT VERIFIED`**):

1. **[Verified — see [far_field_turbulence_verification.md](far_field_turbulence_verification.md)] Far-field inflow/outflow classification and Spalart–Allmaras boundary-condition verification:** Zone `14` (`2,858` faces) verified with `0` mismatches between $\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}}$ and `SV_FLUX` (`1,776` inflow faces at `SV_NUT ≈ 4.7907e-4 m²/s` matching `.cas` `nut/default`; `1,082` outflow faces confirmed as interior wake extrapolation up to `1.4834e-2 m²/s`). Upstream Fluent derivation of `nut/default` vs. `turb-viscosity-ratio = 10` remains noted as an `.cas` origin uncertainty.
2. **[Partially Verified — Residual Consistency Inconclusive; see [energy_equation_verification.md](energy_equation_verification.md)] Exact compressible energy equation verification:** Confirmed Total Energy formulation ($\nabla\cdot(\rho\mathbf{u}H) = \nabla\cdot(k_{\text{eff}}\nabla T) + \nabla\cdot(\boldsymbol{\tau}_{\text{eff}}\cdot\mathbf{u})$), `SV_H = c_p*T` (`6.60e-16` rel err), Sutherland viscosity (`6.75e-8` max rel err), and adiabatic walls ($q_n = 0$, $T_{\text{wall}} \in [286.12, 293.35]\ \text{K}$). However, exact native discrete residual reconstruction is limited by missing `.dat` face gradients/limiters, and `.dat` `3302` energy scaled residual ratio ended at `6.98e-02`.
3. **[Partially Verified — Transport Curvature Term & Residual Consistency Inconclusive; see [spalart_allmaras_verification.md](spalart_allmaras_verification.md)] Spalart–Allmaras transport equation and closure verification:** Verified all SA constants ($C_{b1}=0.1355, C_{b2}=0.622, \sigma_{\tilde{\nu}}=0.667, \kappa=0.41, C_{v1}=7.1, C_{w2}=0.3, C_{w3}=2.0, C_{w1}=3.237852$) and $\mu_t = \rho\tilde{\nu}f_{v1}$ closure to `4.84e-16` max relative error (`0` outliers). Confirmed `nut-prod-modify? = #f` (vorticity production), `turb-compress-mod? = #f`, `curvature-correction? = #t` ($C_{\text{curv}}=1.0$), and `2,348` interior cells with raw $\tilde{S} \le 0$ requiring a positivity limiter. Exact $f_{r1}$ curvature-correction transport match, $f_{t2}$ status, and wall-distance Task #4 remain pending.
4. **[PASS — see [wall_distance_verification.md](wall_distance_verification.md)] Geometric wall-distance verification against Fluent wall-distance data:** Exact `cKDTree` point-to-segment distance over the `1,356` reconstructed `.cas` airfoil wall segments (`extrados` + `intrados`, no other walls exist) verified across all `593,208` cells against `SV_WALL_DIST` (`r = 1.000000000000`, median `e_abs = 4.393e-09 m`, median `e_rel = 5.858e-08`, max `e_rel = 0.31%` for $d \ge 1\,\mu\text{m}$; sub-micron relative spikes at $d \sim 10^{-10}\ \text{m}$ are `~0.56 nm` `float32` rounding).
5. **[Partially Verified — Global Conservation & Native Mass Balance PASS; 3302 Continuity/Energy Convergence & Exact SA/Interior FV Reconstruction Inconclusive; see [discrete_residual_verification.md](discrete_residual_verification.md)] Discrete residual verification and interpretation:** Global conservation verified (`2.80e-08` rel mass imbalance, `0.054%` X / `0.0066%` Y momentum balance with $C_L=1.1057, C_D=0.0154$, and `< 1e-15` rel energy balance including `SV_HEAT_FLUX`; native `SV_FLUX` smooth-interior mass median `8.76e-08`). Fluent `3302` `continuity` (`0.246`) and `energy` (`0.0698`) ratios remained above `1e-3`, and exact interior FV/SA reconstruction is limited by missing `.dat` interior face gradients/limiters and unverified `curvature-correction? = #t` ($f_{r1}$).
6. **[Verified (Baseline Single-Condition) — Multi-Condition Strategy Untested Design; see [normalization_and_nondimensionalization_verification.md](normalization_and_nondimensionalization_verification.md)] Dataset normalization and non-dimensionalization checks:** Verified `.cas` reference quantities ($\text{Re}_c = 3.040\times 10^6$, $M_\infty = 0.3$, $\gamma_{\text{thermo}} = 1.39900$, $R = 287.0379\ \mathrm{J/(kg\,K)}$), dimensional consistency (`[1]`), dimensionless PDE scalings ($\text{Ec} = 0.03591$, constant $k_{\text{lam}}$ $\text{Pr}_{\text{ref}} = 0.74418$), `0` NaN/Inf across `593,208` cells, and inverse SI roundtrip errors (`float64` `< 1.5e-11`, `float32` `< 6e-8` rel; shifted $p'^*$ & $T'^*$ cut `f32` error `4×`/`11×`). Smooth positivity guards and train-only anti-leakage rules are defined; multi-condition scaling across Cases 2–6 remains untested until additional CFD data exists.
7. **[PASS (Verified Operators) — Full SA Transport Remains Provisional; see [physics_unit_test_verification.md](physics_unit_test_verification.md)] Unit tests for physics residual implementations:** Implemented modular PyTorch physics operators under `src/physics/` (`nondimensionalization`, `thermodynamics`, `transport_properties`, `compressible_rans`, `energy_equation`, `spalart_allmaras` verified closure, `boundary_conditions`) and passed all `27/27` deterministic `pytest` unit tests under `tests/physics/` (`C:\Python314\python.exe -m pytest tests/physics -v`). SA full transport curvature correction ($f_{r1}$) and production limiter remain flagged `PROVISIONAL_INCONCLUSIVE`.
8. **[PASS (Verified Operators) — Full SA Transport Deferred; see [mms_verification_report.md](mms_verification_report.md)] Method of Manufactured Solutions (MMS) testing:** Verified `src/physics/` AD first/second/mixed derivatives, continuity, decomposed momentum (convective, pressure, viscous Stokes stresses), decomposed total energy, SA closure ($\chi, f_{v1}, \mu_t$) gradients, and manufactured BCs against an independent SymPy `1.14.0` `float64` oracle across `tests/mms/` (`15/15` passed in `25.67s`; pointwise AD `rel_l2` `1.36e-16`–`1.42e-15` across `17×17`–`129×129`, discrete FD & Gauss integral comparators converging at observed rate `1.992`–`2.000`). Full SA transport MMS remains `INCONCLUSIVE`.
9. **[PASS (Tier 1 Spatial Split) — Tiers 2–4 Blocked Pending Future CFD Data; see [data_splitting_and_leakage_verification.md](data_splitting_and_leakage_verification.md)] Data-splitting and leakage checks:** Implemented modular splitting/guard suite in `src/data/` (`spatial_split`, `condition_split`, `leakage_checks`, `split_metadata`) partitioning all `593,208` cells with `0` duplicates (`train`: `491,506` / `82.86%`, `val`: `39,290` / `6.62%`, `test`: `50,905` / `8.58%`, `2`-hop `buffer`: `11,507` / `1.94%`), `0` shared `.cas` zone `11` interior edges across splits (`min centroid gap >= 1.084 mm`), train-only scaler enforcement, and `7/7` passing `pytest` tests (`tests/data/`, `27.21s`). Multi-condition Tiers 2–4 remain disabled until `Cases 2–6` exist.
10. **[PASS (CPU Environment & Determinism) — CUDA/GPU Hardware Unavailable (`NOT VERIFIED`); see [gpu_environment_and_reproducibility_verification.md](gpu_environment_and_reproducibility_verification.md)] GPU environment and reproducibility checks:** Audited Windows 11 (`12` CPUs, `15.72 GiB` RAM, Python `3.14.0`), `torch==2.13.0+cpu`, integrated Intel Iris Xe graphics (`torch.cuda.is_available() == False`, no NVIDIA GPU/driver; CUDA tests `NOT VERIFIED`). Confirmed bitwise CPU determinism (`torch.use_deterministic_algorithms(True)`, fixed seeds), `float32` vs `float64` smooth AD sensitivity (`rel_l2` `7.41e-8`–`1.05e-7`), `<= 1.344 s` / `339 MB` RSS smoke runs (`N=65,536`), and independent passes on `tests/physics` (`27/27`), `tests/mms` (`15/15`), and `tests/data` (`7/7`). Missing optional deps: `pyvista`, `vtk`, `plotly`, `meshio`, `mlflow`.
