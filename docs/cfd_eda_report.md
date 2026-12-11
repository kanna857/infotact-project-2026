# AeroTwin – Phase 2: CFD Exploratory Data Analysis Report

**Dataset:** `datasets/processed/naca0012_cell_data.csv` (`593,208` rows × `10` columns, SI units)  
**Configuration:** NACA 0012 (`c = 0.435 m`), $M_\infty = 0.3$, $\alpha = 10^\circ$, Steady Compressible RANS, Spalart–Allmaras Turbulence Model  
**Artifacts:** [notebooks/03_exploratory_data_analysis.ipynb](../notebooks/03_exploratory_data_analysis.ipynb), [src/visualization/eda_naca0012.py](../src/visualization/eda_naca0012.py), [results/metrics/eda_summary.json](../results/metrics/eda_summary.json), `results/figures/*.png`

---

## 1. Dataset Overview & Descriptive Statistics (Original SI Units)

All `593,208` cell-centroid samples (`SV_CENTROID_SLIDE`) have zero NaN, zero Inf, and zero duplicate `(x, y)` coordinates.

| Variable | Unit | Min | Q25 | Median | Mean | Q75 | Max | Std | Skewness |
|---|---|---|---|---|---|---|---|---|---|
| `x` | `m` | `-62.0720` | `0.1085` | `0.4135` | `3.1368` | `0.8939` | `65.1704` | `11.4371` | `+2.19` |
| `y` | `m` | `-62.1096` | `-0.0133` | `0.0114` | `0.5957` | `0.2395` | `62.6046` | `6.9260` | `+0.18` |
| `p` | `Pa` | `55,902.16` | `101,280.61` | `101,364.35` | `100,351.02` | `102,066.05` | `107,853.87` | `5,044.38` | `-4.20` |
| `u` | `m/s` | `-68.5175` | `62.6070` | `95.7486` | `81.0987` | `100.5092` | `211.7101` | `34.2117` | `-0.83` |
| `v` | `m/s` | `-11.8579` | `3.7538` | `11.3119` | `13.8629` | `17.5088` | `265.9611` | `23.9421` | `+5.58` |
| `T` | `K` | `246.9793` | `287.9995` | `288.4349` | `288.7816` | `290.6445` | `293.3541` | `3.1376` | `-3.83` |
| `rho` | `kg/m³` | `0.68007` | `1.21864` | `1.22518` | `1.21040` | `1.22643` | `1.28161` | `0.05546` | `-4.52` |
| `mu_lam` | `Pa·s` | `1.5836e-05` | `1.7888e-05` | `1.7909e-05` | `1.7925e-05` | `1.8015e-05` | `1.8145e-05` | `1.529e-07` | `~0.0` |
| `nut` | `m²/s` | `1.926e-10` | `4.759e-04` | `4.791e-04` | `2.240e-03` | `1.258e-03` | `1.514e-02` | `3.890e-03` | `+2.12` |
| `mu_t` | `Pa·s` | `1.730e-27` | `5.687e-04` | `5.813e-04` | `2.727e-03` | `1.523e-03` | `1.853e-02` | `4.762e-03` | `+2.12` |

### Distribution & Outlier Insights
- **Strong Mesh Clustering:** Because the C-grid packs cells tightly into the boundary layer and wake (`58.13%` of all cells lie within `x ∈ [-0.2c, 1.5c]`, `|y| ≤ 0.6c`), interquartile ranges (`Q25`–`Q75`) are narrow around freestream/near-wake values (`p`: `101.28–102.07 kPa`, `rho`: `1.219–1.226 kg/m³`).
- **Physical Outliers (Not Errors):** Standard `1.5 × IQR` / `|z| > 3` flags identify `2.88%` (`17,113` cells) for `p`, `2.84%` (`16,826`) for `rho`, `1.91%` (`11,350`) for `v`, and `3.27%` (`19,409`) for `mu_t`. Rather than corrupt data, these correspond directly to physical aerodynamic extremes:
  - Upper-leading-edge suction expansion (`p` down to `55.90 kPa`, `rho` down to `0.6801 kg/m³`, `T` down to `246.98 K`, `|V|` up to `305.47 m/s`, `Mach` up to `0.9696`).
  - Lower-leading-edge stagnation & upstream turning (`p` up to `107.85 kPa`, `u` down to `-68.52 m/s`, `v` up to `+265.96 m/s`).
  - Shear-layer/wake eddy-viscosity growth (`mu_t` up to `0.01853 Pa·s`, `~1,035×` laminar viscosity).

---

## 2. Aerodynamic Calculations

Using exact reference values from `.cas`: $c = 0.435\ \text{m}$, $p_{\text{ref}} = 101,325\ \text{Pa}$, $T_{\text{ref}} = 288\ \text{K}$, $\rho_{\text{ref}} = 1.22570\ \text{kg/m}^3$, $V_{\text{ref}} = 102.0225\ \text{m/s}$, $q_{\text{ref}} = \frac{1}{2}\rho_{\text{ref}} V_{\text{ref}}^2 = 6,378.92\ \text{Pa}$, $\gamma = 1.4$:

- **Velocity Magnitude:** $|V| = \sqrt{u^2 + v^2} \in [0.00050, 305.47]\ \text{m/s}$ (mean `85.10 m/s`, median `97.30 m/s`).
- **Local Speed of Sound & Local Mach Number:** $a = \sqrt{\gamma p / \rho}$ (identical to $\sqrt{\gamma R T}$ with $R = 287.0379\ \text{J/(kg}\cdot\text{K)}$); $\text{Ma} = |V| / a \in [1.46 \times 10^{-6}, 0.9696]$ (mean `0.2503`, median `0.2858`).
  - Even at $M_\infty = 0.3$, suction-peak expansion accelerates local flow to **nearly sonic speed ($\text{Ma}_{\max} = 0.9696$)** at `(x = 0.000979 m, y = 0.003806 m)`.
  - `38,488` cells (`6.49%`) exceed $\text{Ma} = 0.35$.
- **Pressure Coefficient:** $C_p = (p - p_{\text{ref}}) / q_{\text{ref}} \in [-7.1208, +1.0235]$ across cells.
  - Note: $C_{p,\text{stag}} = +1.0235 > 1.0$ matches the compressible isentropic stagnation value $1 + \frac{1}{4}M_\infty^2 + \frac{1}{40}M_\infty^4 \approx 1.0227$ for $M_\infty = 0.3$.
- **Density & Temperature Fields:** $\rho$ drops to `0.6801 kg/m³` (`-44.5%` below $\rho_\infty$) and $T$ drops to `246.98 K` (`-41.0 K` below $T_\infty$) in the suction peak, while rising to `1.2816 kg/m³` and `293.2–293.4 K` near stagnation/wall thermal recovery (`T_wall = 300 K` BC).

---

## 3. Aerodynamic Analysis (Upper vs. Lower Surface, Stagnation, Leading & Trailing Edges)

### Surface Pressure Comparison (`extrados` Zone 12 vs. `intrados` Zone 13)
- **Lower Surface (`intrados`, `678` faces):** Static pressure ranges from `77,949.67 Pa` (`Cp = -3.664`) near the nose curvature to **`107,853.91 Pa` (`Cp = +1.0235`)** at the stagnation point, remaining positive (`Cp > 0`) over most of the lower chord before approaching `Cp ≈ +0.151` at the trailing edge.
- **Upper Surface (`extrados`, `678` faces):** Experiences rapid acceleration around the nose to a sharp suction peak of **`55,953.84 Pa` (`Cp = -7.1127`)** at `x/c = 0.00253` (`x = 0.00110 m`, `y = 0.00377 m`), followed by adverse-pressure-gradient recovery toward `Cp ≈ +0.152` at the trailing edge.
- **Pressure-Only Normal Force Coefficient:** Trapezoidal integration of $(C_{p,\text{lower}} - C_{p,\text{upper}})$ yields $C_{n,p} \approx 1.0905$ (consistent with NACA 0012 at $\alpha = 10^\circ$ before Reynolds/Mach and viscous corrections).

### Flow Regions & Physical Mechanisms
1. **Stagnation Region:** Located on the **lower leading edge** at `x/c = 0.0225` (`x = 0.00978 m`, `y = -0.01075 m`, wall `p = 107,853.91 Pa`, nearest cell `V_mag = 0.428 m/s`, `Ma = 0.00125`, `T = 293.22 K`, `rho = 1.2815 kg/m³`).
2. **Leading-Edge Flow Turning & Acceleration:** Fluid upstream of the stagnation line turns sharply around the rounded leading edge (`x = 0`), producing **`9,954` cells (`1.68%`) with negative horizontal velocity (`u < 0`, down to `-68.52 m/s`)** and intense upward velocity (**`v` up to `+265.96 m/s`**) before accelerating along the upper surface to `|V| = 305.47 m/s` (`Ma = 0.9696`).
3. **Boundary Layer & Trailing Edge:** Along the aft upper surface, adverse pressure gradient thickens the turbulent boundary layer and drives upper-wall shear stress $|\tau_w|$ close to zero near `x/c → 1.0`, while upper and lower pressures satisfy the Kutta condition (`p_TE,upper = 102,296.17 Pa`, `p_TE,lower = 102,290.14 Pa`).
4. **Wake Region:** Downstream (`x > c`), an inclined momentum-deficit wake (`80,147` cells with $|V| < 0.95 V_{\text{ref}}$) trails upward along the `10°` freestream angle, where turbulent eddy viscosity grows to its domain maximum (`mu_t = 0.01853 Pa·s` at `x = 2.60 m`, `y = 0.32 m`).

---

## 4. Generated Visualizations (`results/figures/`)

1. `01_pressure_contour.png` — Unstructured `tricontourf` of static pressure $p$ [Pa] (near field + leading-edge zoom).
2. `02_velocity_magnitude_contour.png` — Unstructured `tricontourf` of $|V|$ [m/s].
3. `03_u_velocity_contour.png` — Unstructured `tricontourf` of $u$ [m/s] highlighting negative-$u$ nose turning and wake deficit.
4. `04_v_velocity_contour.png` — Unstructured `tricontourf` of $v$ [m/s] highlighting leading-edge upwash peak.
5. `05_temperature_contour.png` — Unstructured `tricontourf` of static temperature $T$ [K] showing expansion cooling and wall heating.
6. `06_density_contour.png` — Unstructured `tricontourf` of air density $\rho$ [kg/m³] confirming strong compressibility.
7. `07_turbulent_viscosity_contour.png` — Unstructured `tricontourf` of $\mu_t$ [Pa·s] showing boundary-layer and wake turbulence.
8. `08_airfoil_geometry_and_mesh.png` — Exact C-grid computational mesh edges from `.cas` across full domain (`150c`), near field, leading edge, and trailing edge.
9. `09_variable_distributions.png` — Log-count histograms of `p`, `V_mag`, `Mach`, `T`, `rho`, and `mu_t`.
10. `10_surface_cp_and_stagnation.png` — Upper (`extrados`) vs. lower (`intrados`) surface $C_p(x/c)$ and wall shear $|\tau_w|(x/c)$.

---

## 5. Visualization Methodology, Artifact Distinction & Limitations

For complete details, see [eda_visualization_methodology.md](eda_visualization_methodology.md). All EDA artifacts are strictly classified into four distinct categories:

1. **Original CFD Numerical Data:** `datasets/raw/*.cas`, `*.dat`, and [naca0012_cell_data.csv](../datasets/processed/naca0012_cell_data.csv) (`593,208` unmodified cell-centroid values in SI units) plus [boundary_zone_summary.json](../datasets/processed/boundary_zone_summary.json).
2. **Derived Aerodynamic Quantities:** Pointwise arithmetic quantities (`V_mag`, `a_local`, `Mach`, `Cp`, `C_{n,p}`) computed directly from original SI fields using `.cas` reference constants ([eda_summary.json](../results/metrics/eda_summary.json), Figure `10`).
3. **Interpolated Contour Visualizations (`01`–`07`):** Generated from scattered cell-centroid numerical values (`SV_CENTROID_SLIDE`) using `matplotlib.tri.Triangulation` (**unstructured Delaunay triangulation**) across **`372,070` ROI cells**, producing **`735,926` triangles** with **`2,433` airfoil-interior/long-edge triangles masked**. Figures 01–07 are interpolated visualizations of cell-centroid CFD values. They are not exact cell-wise Fluent contour renderings.
4. **Actual Computational Mesh Visualization (`08`):** Rendered directly from actual computational mesh nodes (`3010`) and face edge connectivity (`3013`) extracted from `NACA_0012_M03_AoA10_static_C0435.cas` (with stride decimation in the outer `150c` overview and full-resolution edges in the leading-edge and trailing-edge panels); this is not an interpolated contour.

### Limitations
1. **Interpolated Centroid Triangulation vs. Fluent Cell Rendering:** `tricontourf` interpolates across Delaunay triangles connecting cell centroids rather than rendering exact cell-constant finite-volume polygons.
2. **Surface Shear Oscillations:** The upper-surface wall shear curve (`10_surface_cp_and_stagnation.png`) exhibits mild cell-to-cell oscillations on the forward curved surface (`x/c < 0.3`) inherited directly from Fluent's `SV_WALL_SHEAR` face values.
3. **Single Operating Condition (Baseline Only):** Only $M_\infty = 0.3, \alpha = 10^\circ$ is currently available; planned additional operating conditions and generalization experiments are documented in [experimental_design.md](../research/experimental_design.md) and [future_cfd_simulation_plan.md](future_cfd_simulation_plan.md).
4. **Compressibility & Turbulence Requirement:** With $\text{Ma}_{\max} = 0.9696$, $\Delta\rho/\rho_\infty \approx 44.5\%$, and $\mu_t/\mu_{\text{lam}} > 10^3$, PINN physics losses trained on this data must model compressible turbulent RANS rather than constant-density laminar flow.
