# AeroTwin – Generalization Evaluation Strategy

> **Status:** Evaluation protocol specification (future work). No training or generalization experiments have been executed yet.

---

## 1. Core Anti-Leakage Principle

When evaluating parametric generalization across operating conditions $(M_\infty, \alpha, \text{Re}_c)$, **complete operating conditions must remain strictly separated** between training, validation, and testing splits:

- **Forbidden (causes spatial/condition leakage):** Mixing cells from a held-out test operating condition (e.g., `Case 3: M = 0.3, AoA = 5°`) into the training or validation sets and claiming "unseen operating condition" generalization.
- **Required:** Every held-out test operating condition must have **0% of its CFD cells or boundary faces** used during model training, validation, or hyperparameter selection.
- **Valid Split Rule for Mach / AoA Holdouts:** An operating condition (such as `Baseline: M = 0.3, AoA = 10°`) **cannot** be described as an unseen test condition if it is included in training. Valid unseen-condition splits can only be formed once the corresponding proposed CFD cases are completed and verified.

---

## 2. Four-Tier Evaluation Protocol

### Tier 1 — Same-Condition Spatial Evaluation (`Baseline` Only)
- **Required CFD Cases:** `Baseline` (`M = 0.3, AoA = 10°`) only.
- **Training Conditions:** Spatially separated training subset of `Baseline` cells/boundaries.
- **Validation Conditions:** Spatially separated validation subset of `Baseline` cells/boundaries.
- **Test Conditions:** Spatially separated holdout region/cells from `Baseline` (`M = 0.3, AoA = 10°`).
- **Executable with Currently Available Data?** **Yes** (once pre-training verification tasks are completed).
- **Can Claim:** In-distribution spatial reconstruction accuracy on `M = 0.3, AoA = 10°`, comparison between data-only NN and hybrid compressible-RANS PINN, and governing-equation residual consistency at test locations.
- **Cannot Claim:** Generalization to unseen angles of attack, unseen Mach numbers, or unseen Reynolds numbers. Neighboring CFD cells in a single continuous flow field are strongly spatially correlated, so Tier 1 spatial holdout performance is **not** evidence of operating-condition generalization.

### Tier 2 — Unseen Angle of Attack ($\alpha$)
- **Required CFD Cases:** `Baseline` (`0.3, 10°`) plus proposed `Case 2` (`0.3, 0°`), `Case 3` (`0.3, 5°`), and `Case 4` (`0.3, 15°`).
- **Training Conditions:** Complete CFD datasets for selected $\alpha$ values at $M_\infty = 0.3$ (e.g., `{0°, 10°, 15°}` for interpolation, or `{0°, 5°, 10°}` for extrapolation).
- **Validation Conditions:** Either a distinct $\alpha$ condition not used in testing (when 4+ angles are available) or spatial validation split strictly within the training $\alpha$ cases (never from the test $\alpha$ case).
- **Test Conditions:** Entire held-out $\alpha$ simulation (e.g., `Case 3: 5°` for interpolation or `Case 4: 15°` for extrapolation), with **0% of test-case cells** in training or validation.
- **Executable with Currently Available Data?** **No** (blocked until proposed Cases 2–4 are generated and verified).
- **Can Claim (once executed):** Interpolation or extrapolation accuracy across $\alpha$ at fixed $M_\infty = 0.3$ within the tested range.
- **Cannot Claim:** Generalization across Mach numbers or unverified flow regimes beyond tested $\alpha$ limits.

### Tier 3 — Unseen Mach Number ($M_\infty$)
- **Required CFD Cases:** `Baseline` (`0.3, 10°`) plus proposed `Case 5` (`0.2, 10°`) and `Case 6` (`0.4, 10°`).
- **Training Conditions:** Complete CFD datasets at multiple training Mach numbers (e.g., `{Case 5 (M=0.2), Case 6 (M=0.4)}` to test `Baseline (M=0.3)`, or `{Case 5 (M=0.2), Baseline (M=0.3)}` to test `Case 6 (M=0.4)`). *Note: `Baseline (M=0.3)` cannot be treated as unseen if included in training.*
- **Validation Conditions:** Spatial validation split strictly within the training Mach cases (never from the held-out test Mach case), or a separate held-out Mach case if additional Mach points are added.
- **Test Conditions:** Entire held-out Mach-number simulation at $\alpha = 10^\circ$.
- **Executable with Currently Available Data?** **No** (valid splits cannot be formed until Cases 5 and 6 become available).
- **Can Claim (once executed):** Compressibility-regime generalization across subsonic Mach numbers at $\alpha = 10^\circ$.
- **Cannot Claim:** Generalization to unseen angles of attack or transonic shock regimes if not explicitly tested.

### Tier 4 — Jointly Unseen Operating Conditions $(M_\infty, \alpha)$
- **Required CFD Cases:** `Baseline`, `Cases 2–6`, **plus additional cross-combination CFD cases** (e.g., `(M=0.2, AoA=5°)` or `(M=0.4, AoA=5°)`), because the initial 6-case matrix forms a cross-axis around `(0.3, 10°)` with only one Mach or AoA varied at a time.
- **Training Conditions:** Selected $(M_\infty, \alpha)$ simulations excluding the joint test condition(s).
- **Validation Conditions:** Distinct operating point(s) or within-training-condition spatial splits strictly excluding the joint test condition.
- **Test Conditions:** Entire held-out joint $(M_\infty, \alpha)$ simulation(s) absent from both training and validation.
- **Executable with Currently Available Data?** **No** (requires Cases 2–6 plus additional cross-combination CFD cases).
- **Can Claim (once executed):** Multi-parameter surrogate generalization across unseen $(M_\infty, \alpha)$ pairs within the convex hull / neighborhood of trained conditions.
- **Cannot Claim:** Universal 2D/3D aerodynamic generalization outside tested Mach/AoA/Reynolds ranges or geometries.

| Tier | Required CFD Cases | Train / Val / Test Separation | Executable Now? | Main Conclusion Scope |
|---|---|---|---|---|
| **Tier 1** | `Baseline` | Spatial regions within `Baseline` | **Yes** (after pre-training audit) | Same-condition spatial accuracy only (correlated cells; not unseen-condition generalization) |
| **Tier 2** | `Baseline` + `Cases 2–4` | Complete $\alpha$ held out from train/val | **No** | Unseen $\alpha$ interpolation/extrapolation at $M_\infty = 0.3$ |
| **Tier 3** | `Baseline` + `Cases 5–6` | Complete $M_\infty$ held out from train/val | **No** | Unseen $M_\infty$ scaling at $\alpha = 10^\circ$ (`M=0.3` not unseen if trained on) |
| **Tier 4** | `Baseline` + `Cases 2–6` + cross-combinations | Complete joint $(M_\infty, \alpha)$ held out | **No** | Jointly unseen $(M_\infty, \alpha)$ generalization |

---

## 3. Metric Categories & Anti-Conflation Rule

All evaluation reports must keep three metric categories strictly separate and never treat them as interchangeable:

1. **Prediction Errors Against Reference CFD Data:**
   - `MAE`, `RMSE`, `Relative L2 error` across predicted variables, plus isolated **pressure prediction error** ($p$, surface $C_p$) and **velocity prediction error** ($u, v, |V|$).
2. **Physics Residuals Evaluated from Governing Equations:**
   - **Mass conservation residual** ($\mathcal{R}_{\text{cont}}$), **momentum residuals** ($\mathcal{R}_{\text{mom},x}, \mathcal{R}_{\text{mom},y}$), **energy residual** ($\mathcal{R}_{\text{energy}}$), and SA transport residual ($\mathcal{R}_{\text{SA}}$) evaluated via automatic differentiation on PINN predictions.
3. **Solver Convergence Residuals from Reference CFD Solver:**
   - Iterative finite-volume algebraic residuals (e.g., ANSYS Fluent continuity/momentum/energy/nut convergence history) used solely to assess whether reference CFD simulations converged — **not** equivalent to PINN AD residuals or CFD prediction errors.

4. **Computational Performance:**
   - Measured wall-clock **inference time** compared against recorded CFD solver execution time under documented hardware.
