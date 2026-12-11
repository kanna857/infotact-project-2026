# Task 19 — Initial Diagnostic Report (Train & Validation Data Only)

**Project:** AeroTwin  
**Scope:** Root-cause investigation of Task 17/18 aerodynamic under-prediction before running Task 19 experiments.  
**Data Protection Compliance:** Tier 1 **`test` partition (`50,905` cells) is strictly SEALED** and was NOT accessed for any diagnostic below. All loss-scale and gradient-norm measurements come strictly from `train` (`491,506` cells), `val` (`39,290` cells), and Task 17/18 reports.

---

## 1. Summary of Observed Task 17/18 Symptoms

Task 18's one-time evaluation of the 5-epoch (`100`-step) Task 17 checkpoint (`best_val_model.pt`) revealed severe under-prediction of flow velocity and aerodynamic pressure gradients despite monotonic total-loss decay (`val_total_loss: 3.4688 -> 1.0809`):
- X-velocity ($u$) test MAE = `65.72 m/s`, Relative $L_2$ = `0.8619` (`pred_mean = 21.50` vs. `ref_mean = 87.14 m/s`; `1.08` vs. `78.33 m/s` in `upper_lower_bl_near`).
- Y-velocity ($v$) test MAE = `6.47 m/s`, Relative $L_2$ = `0.7112`.
- Static pressure ($p$) test MAE = `1,032.04 Pa`, gauge-pressure ($p - p_\infty$) Relative $L_2$ = `0.9575`.
- $C_p$ MAE = `0.1618`, RMSE = `0.2000`; predicted $C_p$ remained nearly flat (`[-0.079, +0.016]`).
- Wake velocity was strongly over-damped (`wake_region` `u` mean `-7.76` vs. `98.97 m/s`; ROI trailing-edge `V_mag` mean `7.87` vs. `56.21 m/s`).

---

## 2. Quantitative Root-Cause Analysis (Measured on `train` & `val`)

Inspecting [pinn_baseline.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/src/models/pinn_baseline.py) and [losses.py](file:///C:/Users/padma/OneDrive/Desktop/INFOTECH/src/models/losses.py) alongside full-partition measurements on `train` (`491,506` cells) and `val` (`39,290` cells) reveals **five interacting mathematical causes**, not just `data_weight = 0.1` alone:

### Cause 1 — Extreme Internal Scale Dominance of `nut_ff_star` Inside `data_loss`
`Stage1PINNLoss.data_loss` averages 5 unweighted normalized MSE terms: `("u_star", "v_star", "p_prime_star", "T_dev_star", "nut_ff_star")` divided by `5`. On the actual `train` and `val` partitions at Epoch 0 (`Stage1BaselinePINN` initialized near freestream):

| Field | `train` Range (`N = 491,506`) | `train` Std | `train` Init MSE | `val` Init MSE (`N = 39,290`) | Unweighted `grad_norm` (1024-pt train batch) |
|---|---|---:|---:|---:|---:|
| `u_star` | `[-0.672, +2.075]` | `0.3464` | `0.1656` | `0.0488` | `0.4087` |
| `v_star` | `[-0.116, +2.607]` | `0.2527` | `0.0648` | `0.0116` | `0.0639` |
| `p_prime_star` | `[-3.560, +0.512]` | `0.4278` | `0.1889` | `0.0616` | `0.1204` |
| `T_dev_star` | `[-1.583, +0.207]` | `0.1286` | `0.0176` | `0.0056` | `0.0395` |
| **`nut_ff_star`** | **`[4.02e-7, +31.61]`** | **`8.0492`** | **`79.1038`** | **`126.9008`** | **`4.5551`** |

- **`nut_ff_star` accounts for `99.45%` of `train` `data_loss` (`79.10 / 79.54`) and `99.90%` of `val` `data_loss` (`126.90 / 127.03`)!**
- Its unweighted parameter gradient norm (`4.555`) is **`11.1x` larger than `u_star`**, **`37.8x` larger than `p_prime_star`**, and **`71.3x` larger than `v_star`**. Consequently, nearly all supervised `data_loss` capacity in Task 17 went into fitting wake eddy-viscosity `nut_ff_star` while $u$, $v$, and $p'$ received negligible training signal.

### Cause 2 — Strong `wall_bc` Gradient Dominance Collapses Velocity Globally in Early Steps
At Epoch 0 on a 128-face wall batch & 1024-pt interior train batch:
- `wall_bc`: loss = `0.9993`, `weight = 1.0`, **effective gradient norm = `2.0077`**.
- Effective `data_u_star` gradient (with `data_weight = 0.1`, `/ 5` averaging = `0.02`): `0.02 * 0.4087 = 0.0082` (**`245x` weaker than `wall_bc`**).
- Effective `data_p_prime_star` gradient: `0.02 * 0.1204 = 0.0024` (**`830x` weaker than `wall_bc`**).
- Because `Stage1BaselinePINN` predicts `u_star = cos(10°) + eta_u` globally without a hard wall-distance multiplicative damping on velocity (only `nut_ff_star` has `d / (d + d0)` damping), minimizing `wall_bc` (`u=0, v=0` on wall) via smooth `SiLU` + `asinh` features pulls shared network activations downward across the entire boundary layer and wake within the first 20–100 steps, while the tiny `data_u_star` gradient cannot restore freestream/wake velocities in 100 steps.

### Cause 3 — Weak Initial Physics PDE Gradients Near Trivial Uniform State
At Epoch 0, `continuity` (`5.37e-6`, `grad_norm = 5.04e-4`), `momentum_x` (`8.68e-6`, `6.40e-4`), `momentum_y` (`7.70e-7`, `1.40e-4`), and provisional `energy` (`5.61e-6`, `5.20e-4`) have **`~3,000x` smaller gradient norms** than `wall_bc` (`2.008`) because constant freestream satisfies homogeneous derivatives trivially. Once `wall_bc` bends the velocity field downward in Epoch 1, PDE residuals spike (`continuity = 0.0179`) and only begin recovering slowly.

### Cause 4 — Pressure Perturbation & $C_p$ Flatness
Nondimensional gauge pressure is $p'^* = (p - p_\infty)/(\rho_\infty U_\infty^2) = 0.5\,C_p \in [-3.56, +0.51]$ on `train` (and `O(0.05)` away from stagnation/suction peaks). Combined with `0.02` effective weighting and `nut_ff_star` scale dominance, `p_prime_star` updates received $<0.1\%$ of total gradient energy, keeping $C_p$ almost flat.

### Cause 5 — Insufficient Targeted Near-Wall, Trailing-Edge, and Wake Representation
- Existing `CollocationSampler` assigns `50%` to a broad box `x* in [-0.15, 1.25], y* in [-0.25, 0.25]` and `30%` to `x* in [0.95, 4.0], y* in [-0.50, 0.50]`, without explicit concentration on the **leading-edge suction peak** (`r_le < 0.22c`), **boundary layer** (`wall_dist* < 0.05`), or **trailing-edge shear seam** (`x* in [0.92, 1.35], |y*| < 0.10`).
- Supervised `train` minibatches sample uniformly from `491,506` cells (`train`), where outer/far-field cells dilute strong near-wall, suction-peak, trailing-edge, and wake gradients.

---

## 3. Controlled Experiment Roadmap (Train & Validation Only)

1. **Experiment 19A — Baseline Reproduction (20 epochs):** Exact Task 17 weights (`data = 0.1`, uniform sampling) run for `20` epochs to decouple training duration from weighting/sampling.
2. **Experiment 19B — Data-Loss Weight Screening (`0.5`, `1.0`, `2.0`, 20 epochs each):** Vary `data_weight` while holding architecture, sampling, optimizer, and `Stage1PINNLoss` fixed (`0.1` already measured in `19A`).
3. **Experiment 19C — Stratified Multi-Region Sampling (20 epochs):** Fix best validation `data_weight` from `19B` and introduce deterministic stratified collocation + supervised sampling over: `general_flow`, `near_wall`, `leading_edge`, `trailing_edge`, and `wake`.
4. **Experiment 19D — Combined Best + Balanced Field Normalization (up to 40–50 epochs):** Combine winning `data_weight` + multi-region sampling + `train`-only std-scaled `data_loss` (removing `nut_ff_star`'s `99.4%` scale monopoly via train-fitted normalization, with early stopping and ReduceLROnPlateau/Cosine LR), evaluating all models under one unified physical SI + $C_p$ validation protocol.
