# AeroTwin – Far-Field Boundary Condition Verification (Zone 14)

**Verification Date:** 2026-12-10  
**Target Files (Read-Only, Unmodified):**
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`fluent16.2.0 build-id: 10212`)
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat`

**Scope:** Phase 2 Pre-Training Verification Item #1 — Far-field inflow/outflow classification and Spalart–Allmaras ($\tilde{\nu}$ / `SV_NUT`) boundary-condition verification. No CSV files were modified, no simulations were run, and no PINN training was started.

---

## 1. Methodology

1. **Boundary Zone Identification & Connectivity (`.cas` Sections `3010`, `3013`, `39`):**
   - Located Zone `14` (`pressure-far-field`, name `far_field`, `bc_type = 9`, `face_type = 2`), spanning face indices `1,185,666`–`1,188,523` (**`2,858` faces**, **`2,858` unique nodes**).
   - Extracted 2-node edge connectivity `(n0, n1, c0, c1)` for all `2,858` faces. Every face has an interior adjacent cell `c0 ∈ [1, 592957]` and `c1 = 0`.
2. **Face Coordinates & Outward Unit Normals:**
   - Computed face midpoints $\mathbf{x}_f = \frac{1}{2}(\mathbf{p}_0 + \mathbf{p}_1)$ from `.cas` nodes and cross-checked against `.dat` Zone `14` `SV_CENTROID_SLIDE` (`max diff = 0.000000e+00 m`).
   - Computed unit normal $\mathbf{n} = (\Delta y, -\Delta x) / \Delta s$ and verified outward orientation against adjacent interior cell centroids $\mathbf{x}_{\text{cell}}$ from `.dat`:
     $$\mathbf{n} \cdot (\mathbf{x}_f - \mathbf{x}_{\text{cell}}) \in [+0.0796,\ +3.8247]\ \text{m} \quad (\text{negative count} = 0\text{ of }2,858)$$
     Thus $\mathbf{n}_{\text{out}} = (\Delta y, -\Delta x)/\Delta s$ points strictly **outward** on all `2,858` faces.
3. **Inflow / Outflow Classification:**
   - Using `.cas` freestream direction $\hat{\mathbf{d}}_\infty = (n_i, n_j) = (0.984807753,\ 0.173648178)$ ($\alpha = 10^\circ$), each face was classified via:
     $$\mathbf{u}_\infty \cdot \mathbf{n}_{\text{out}} = V_\infty \big(n_i n_x + n_j n_y\big) \begin{cases} < 0 & \text{Inflow} \\ \ge 0 & \text{Outflow} \end{cases}$$
   - Cross-validated independently against `.dat` face mass flux `SV_FLUX`.
4. **Solution & Adjacent-Cell Comparison:**
   - Extracted Zone `14` `SV_NUT`, `SV_P`, `SV_U`, `SV_V`, `SV_T`, and `SV_FLUX` from `.dat`, plus adjacent cell `c0` values (`SV_NUT`, `SV_MU_LAM`, `SV_DENSITY`) in cell zone `10`.

---

## 2. Original `.cas` Boundary-Condition Settings (Zone `14`)

From `.cas` section `39` `(39 (14 pressure-far-field far_field 1)( ... ))` and section `37`:

| Setting Key | Section | Recorded Value | Units / Meaning |
|---|---|---|---|
| `p` | `39` (zone 14) | `101325.` | $\text{Pa}$ (absolute static pressure; `operating-pressure = 0.`) |
| `m` | `39` (zone 14) | `0.3` | Freestream Mach number $M_\infty$ |
| `t` | `39` (zone 14) | `288.` | $\text{K}$ (static temperature $T_\infty$) |
| `(ni, nj, nk)` | `39` (zone 14) | `(0.984807753, 0.173648178, 0)` | Unit flow direction ($\cos 10^\circ, \sin 10^\circ, 0$) |
| `ke-spec` | `39` (zone 14) | `3` | Turbulence specification mode (`Intensity and Viscosity Ratio`) |
| `nut` | `39` (zone 14) | `0.0001` | $\text{m}^2/\text{s}$ (stored constant field, inactive under `ke-spec = 3`) |
| `turb-intensity` | `39` (zone 14) | `0.0009999999776482583` | `0.1%` turbulence intensity |
| `turb-viscosity-ratio` | `39` (zone 14) | `10` | Turbulent viscosity ratio $\mu_t / \mu$ |
| `turb-length-scale` | `39` (zone 14) | `1.` | $\text{m}$ (unused under `ke-spec = 3`) |
| `nut/default` | `37` (global) | `0.0004790715339902641` | $\text{m}^2/\text{s}$ (global SA default / imported case value) |

---

## 3. Inflow vs. Outflow Classification Results

Geometric classification ($\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}}$) and `.dat` mass flux (`SV_FLUX`) agree on **100% (`2,858 / 2,858`)** of faces (`0` sign mismatches):

| Partition | Criterion | Face Count | `SV_FLUX` Min [kg/s·m] | `SV_FLUX` Max [kg/s·m] | `SV_FLUX` Mean |
|---|---|---:|---:|---:|---:|
| **Inflow** | $\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}} < 0$ (`SV_FLUX < 0`) | **`1,776`** | `-19.456723` | `-0.078922` | `-9.915437` |
| **Outflow** | $\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}} \ge 0$ (`SV_FLUX >= 0`) | **`1,082`** | `+0.275177` | `+967.32835` | `+16.275247` |

- **Inflow spatial extent:** `x ∈ [-65.2483, 65.1846] m`, `y ∈ [-65.2500, 64.1617] m` (upstream C-arc plus lower/upper inflow-angled boundaries at $\alpha = 10^\circ$).
- **Outflow spatial extent:** `x ∈ [-11.7102, 65.2500] m`, `y ∈ [-61.6305, 65.2500] m` (downstream exit plane at `x = +65.25 m` plus top boundary where upward $10^\circ$ flow exits).

---

## 4. Zone `14` `.dat` Variable & `SV_NUT` Statistics

### 4.1 `SV_NUT` Distribution ($\tilde{\nu}$, $\text{m}^2/\text{s}$)

| Subset | Faces | Min | Median (`p50`) | Mean | `p95` | Max | Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Zone `14`** | `2,858` | `4.790096e-04` | `4.790958e-04` | `7.683036e-04` | `4.792570e-04` | `1.483378e-02` | `1.823763e-03` |
| **Inflow** | `1,776` | `4.790096e-04` | `4.790524e-04` | `4.790664e-04` | `4.791313e-04` | `4.791347e-04` | `3.891728e-08` |
| **Outflow (all)** | `1,082` | `4.790151e-04` | `4.791586e-04` | `1.243059e-03` | `9.164618e-03` | `1.483378e-02` | `2.902223e-03` |
| Outflow non-wake ($\le 5\times 10^{-4}$) | `995` | `4.790151e-04` | — | — | — | `4.914450e-04` | — |
| Outflow wake exit ($> 5\times 10^{-4}$) | `87` | `5.254873e-04` | — | — | — | `1.483378e-02` | — |

### 4.2 Mean-Flow Variables on Zone `14` (Inflow vs. Outflow)

| Variable [Unit] | Inflow Min / Max / Mean | Outflow Min / Max / Mean |
|---|---|---|
| `SV_P` [Pa] | `101,311.94` / `101,337.58` / `101,327.49` | `101,207.25` / `101,333.18` / `101,315.65` |
| `SV_U` [m/s] | `100.4619` / `100.4887` / `100.4744` | `100.2526` / `100.5011` / `100.4751` |
| `SV_V` [m/s] | `17.6854` / `17.7162` / `17.6994` | `17.5499` / `17.7195` / `17.6709` |
| `SV_T` [K] | `287.9894` / `288.0102` / `288.0020` | `287.9892` / `288.0192` / `287.9965` |

---

## 5. Investigation of the `0.0001` vs. `4.7907e-4 m²/s` Discrepancy

### 5.1 Why `0.0001 m²/s` Is Not Used
- In `.cas` section `39`, Zone `14` specifies `(ke-spec . 3)` (**Intensity and Viscosity Ratio**), not the direct modified-viscosity input mode. The recorded `(nut (constant . 0.0001))` is Fluent's inactive default placeholder for the unused direct-`nut` field.

### 5.2 Quantitative Checks Against `.cas` Turbulence Settings
- Using SA's exact viscosity ratio closure $\mu_t / \mu = \chi f_{v1}(\chi) = \frac{\chi^4}{\chi^3 + C_{v1}^3}$ ($C_{v1} = 7.1$, $\nu_\infty \approx \frac{1.7894\times 10^{-5}}{1.225} = 1.4607 \times 10^{-5}\ \text{m}^2/\text{s}$):
  - Solving $\mu_t/\mu = 10$ gives $\chi \approx 12.047 \implies \tilde{\nu} = \chi \nu_\infty \approx \mathbf{1.7598 \times 10^{-4}\ \text{m}^2/\text{s}}$ (or $\nu_t / C_\mu^{1/4} \approx 2.665 \times 10^{-4}\ \text{m}^2/\text{s}$). Neither matches `4.7907e-4 m²/s`.
- Instead, `.cas` section `37` explicitly stores:
  ```scheme
  (nut/default 0.0004790715339902641)
  ```
  Comparing all `1,776` inflow faces in `.dat` directly against `nut/default = 0.0004790715339902641`:
  - `|SV_NUT_inflow - 0.0004790715339902641|` has `min = 6.34e-11`, `mean = 3.51e-08`, `max = 6.32e-08 m²/s`.
  - `SV_NUT_inflow / nu_lam` (at adjacent inflow cells) is `32.823–32.829` (mean `32.826`), yielding $\mu_t / \mu_{\text{lam}} \approx 32.47$.
  - `|SV_NUT_inflow - SV_NUT_adj_cell|` has `mean = 7.70e-11`, `max = 4.66e-08 m²/s`.
- **Origin Uncertainty (Explicitly Noted):** Because `.cas` also notes `(case-imported? . #t)` from `NACA_0012_M03_AoA10_medium_mesh-24-00400.dat` and we do not have the upstream Fluent GUI/journal log, we cannot confirm algebraically *how* `nut/default = 0.0004790715339902641` was originally computed during case initialization/import (versus `(turb-viscosity-ratio . 10)`). What is **conclusively verified** is that the actual converged `.dat` solution on all `1,776` inflow faces and outer inflow cells uses **`~4.7907e-4 m²/s` (`nut/default`)**, **not** `0.0001 m²/s`.

---

## 6. Outflow Boundary Interpretation: Prescribed vs. Extrapolated

Evidence proves that **outflow `SV_NUT` values are extrapolated/advected interior solution values, NOT prescribed Dirichlet boundary values**:

1. **Wake Exit Concentration:** Exactly `87` outflow faces located on the downstream exit boundary `x = +65.2500 m`, `y ∈ [10.9017, 11.5632] m` (matching the $10^\circ$ wake trajectory $x \tan 10^\circ = 65.25 \tan 10^\circ = 11.505\ \text{m}$) exhibit `SV_NUT ∈ [5.255e-4, 1.4834e-2] m²/s` (up to `31×` the inflow value), paired with lower `SV_U` (`100.25 m/s` vs `100.47 m/s` freestream) and slight pressure deficit (`101,207 Pa`).
2. **Interior Cell Continuity:** Across outflow faces, `|SV_NUT_face - SV_NUT_adj_cell|` has mean `4.99e-8 m²/s` (and max `8.21e-6 m²/s` inside the steep wake core), confirming zero-gradient / interior-extrapolated advection of wake turbulence out of the domain.
3. **Hyperbolic Transport Physics:** For high-Péclet-number steady advection–diffusion of $\tilde{\nu}$ at $150c$, inflow faces accept a Dirichlet value ($\tilde{\nu}_{\text{in}}$), whereas outflow faces must allow wake $\tilde{\nu}$ to exit cleanly without artificial Dirichlet clamping.

---

## 7. Verification Verdict

| Check Item | Verdict | Summary |
|---|---|---|
| Zone `14` identification, geometry, outward normals | **PASS** | `2,858` faces, `0` inverted normals, `0.000000e+00 m` face-centroid match |
| Inflow / outflow classification ($\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}}$ vs. `SV_FLUX`) | **PASS** | `1,776` inflow, `1,082` outflow, `0` sign mismatches |
| Actual `.dat` inflow `SV_NUT` identification | **PASS** | Tightly constant at `4.7907e-4 m²/s` (`std = 3.89e-8`), matching `.cas` `nut/default` |
| Outflow `SV_NUT` physical interpretation | **PASS** | Confirmed interior wake extrapolation (`87` wake-exit faces at `x=65.25 m, y≈11.5 m`) |
| Derivation of `nut/default` from `turb-viscosity-ratio = 10` | **INCONCLUSIVE** | `ke-spec = 3` (`ratio = 10` → `1.76e-4`) and `(nut 0.0001)` do not explain `4.7907e-4`; upstream Fluent initialization/journal unavailable |

**Overall Verification Result:** **PASS (with documented `.cas` setting discrepancy)** — The empirical boundary behaviour in `.dat` is completely verified and unambiguous, while the upstream origin of `.cas` `nut/default` vs. `turb-viscosity-ratio = 10` is documented as an explicit uncertainty.

---

## 8. Recommended Far-Field Boundary Condition for Future PINN

Supported directly by the verified `.cas` and `.dat` evidence:

1. **Inflow Faces ($\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}} < 0$, `1,776` faces):**
   - Impose Dirichlet/characteristic target values matching the verified CFD solution:
     - $u_\infty = 100.474\ \text{m/s}$, $v_\infty = 17.699\ \text{m/s}$ (from $V_{\text{ref}} = 102.0225\ \text{m/s}$, $\alpha = 10^\circ$)
     - $p_\infty = 101,325\ \text{Pa}$, $T_\infty = 288.0\ \text{K}$ (with $\rho_\infty = p_\infty / (R T_\infty) \approx 1.2257\ \text{kg/m}^3$)
     - **$\tilde{\nu}_{\text{in}} = 4.7907 \times 10^{-4}\ \text{m}^2/\text{s}$** (do **not** use `0.0001 m²/s` or `1.76e-4 m²/s` when matching this dataset!).
2. **Outflow Faces ($\hat{\mathbf{d}}_\infty \cdot \mathbf{n}_{\text{out}} \ge 0$, `1,082` faces):**
   - Do **not** clamp $\tilde{\nu}$ (or wake velocity) to freestream constants on outflow faces, as that conflicts with the wake exiting at `(x = 65.25 m, y ≈ 10.9–11.6 m)`.
   - Instead, apply **zero normal gradient** ($\nabla \tilde{\nu} \cdot \mathbf{n}_{\text{out}} = 0$, $\nabla \mathbf{u} \cdot \mathbf{n}_{\text{out}} = 0$, $\nabla T \cdot \mathbf{n}_{\text{out}} = 0$) plus static pressure anchor $p = p_\infty = 101,325\ \text{Pa}$ (or supervise outflow faces directly with Zone `14` `.dat` values during hybrid training while keeping outflow PDE-consistent).
