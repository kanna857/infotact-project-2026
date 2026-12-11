# AeroTwin – Dataset Documentation & Processing Plan

## 1. Dataset Overview

- **Case Name:** `NACA_0012_M03_AoA10_static_C0435`
- **Raw Location:** `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`31,098,827` bytes) and `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` (`100,231,100` bytes)
- **Format:** ANSYS Fluent `16.2.0` (`build-id: 10212`) legacy Scheme/binary case and data files (double precision, little-endian IEEE 754 `float64` and `int32`).
- **Full Verified Metadata:** See [naca0012_m03_aoa10_metadata.md](../datasets/metadata/naca0012_m03_aoa10_metadata.md) and [naca0012_m03_aoa10_metadata.json](../datasets/metadata/naca0012_m03_aoa10_metadata.json).

## 2. Reading Fluent `.cas` and `.dat` Without ANSYS Fluent Installed

Because ANSYS Fluent is not installed on the workstation, two Python-compatible, Fluent-free pathways were evaluated:

1. **Direct Python Binary/Scheme Parser (`numpy` + `re`):**
   - Verified directly against the actual `.cas` and `.dat` files.
   - Reads Scheme S-expression headers (`37`, `39`, `3010`, `3012`, `3013`, `3300`) and slices exact little-endian `<f8` / `<i4` payloads directly into NumPy arrays in ~1–2 seconds with zero external solver dependencies.
2. **VTK / PyVista Reader (`vtkFLUENTReader` via `vtk` + `pyvista`):**
   - Compatible with Python 3.14 (`vtk-9.7.2`, `pyvista-0.49.3` confirmed available via `pip install --dry-run`; not yet installed).
   - Useful for loading the unstructured cell/face geometry directly into `pyvista.MultiBlock` / `UnstructuredGrid` objects for 2D/3D mesh visualization and cross-checking extracted fields.

## 3. Verified Inspection Summary (Read-Only)

- **Mesh:** 2D (`Dimensions: 2`), `595,315` nodes, `593,208` quadrilateral cells (all cells verified to have 4 faces), `1,188,523` faces.
- **Zones:** `10` (`fluid`, `593,208` cells), `11` (`int_fluid` interior, `1,184,309` faces), `12` (`extrados` upper wall, `678` faces), `13` (`intrados` lower wall, `678` faces), `14` (`far_field` pressure-far-field, `2,858` faces).
- **Flow Regime:** Compressible (`SV_DENSITY ∈ [0.6801, 1.2816] kg/m³`), viscous, steady RANS, energy equation active (`SV_T ∈ [246.98, 293.35] K`), Spalart–Allmaras turbulence model (`SV_NUT`, `SV_MU_T`, `SV_WALL_DIST`).
- **Velocity & Pressure:** `SV_P ∈ [55,902.16, 107,853.87] Pa` (absolute, `operating-pressure = 0 Pa`), `SV_U ∈ [-68.52, 211.71] m/s`, `SV_V ∈ [-11.86, 265.96] m/s`. Zero NaNs and zero Infs across all cell arrays.

## 4. Dataset Processing Plan (8-Step Workflow)

> **Status:** Documented and ready for execution in `notebooks/02_data_extraction.ipynb` and `notebooks/03_exploratory_data_analysis.ipynb`. Extraction has **not** been executed yet.

### Step 1: Read Fluent Case and Solution
- Open `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` and `.dat` in read-only binary mode (`"rb"`).
- Verify version header (`fluent16.2.0`), Machine Config (`(4 (60 0 0 1 2 4 4 4 8 8 8 4))` indicating little-endian `float64`), grid counts `(593208 1188523 595315)`, and SI unit setting (`case-file-units "si"`).

### Step 2: Extract Mesh Coordinates
- Extract node coordinates `(x, y)` from `.cas` section `3010` (`595,315 × 2`).
- Extract cell centroid coordinates `(x_c, y_c)` from `.dat` section `3300` (`SV_CENTROID_SLIDE`, `593,208 × 2`).
- Extract airfoil wall boundary node/face coordinates for `extrados` (zone `12`) and `intrados` (zone `13`) from `.cas` section `3013` to enable surface $C_p$ extraction and exact airfoil masking.
- Cross-check `SV_CENTROID_SLIDE` against exact polygon area-weighted centroids computed from `.cas` faces/nodes (note: simple edge-midpoint averages differ slightly on skewed far-field cells, so polygon area centroids or `SV_CENTROID_SLIDE` must be used).

### Step 3: Extract Pressure and Velocity Fields
- From `.dat` section `3300` (`cell zone 10`, `593,208` cells), extract:
  - Primary flow fields: `SV_P` ($p$), `SV_U` ($u$), `SV_V` ($v$)
  - Thermodynamic & transport fields: `SV_T` ($T$), `SV_H` ($h$), `SV_DENSITY` ($\rho$), `SV_MU_LAM` ($\mu_{\text{lam}}$)
  - Turbulence & geometry fields: `SV_NUT` ($\tilde{\nu}$), `SV_MU_T` ($\mu_t$), `SV_WALL_DIST` ($d$)
- Optionally extract boundary-face pressure (`SV_P`) and wall shear (`SV_WALL_SHEAR`) on zones `12` (`extrados`) and `13` (`intrados`) into a separate boundary CSV.

### Step 4: Check Missing and Invalid Values
- Assert array lengths equal `593,208` for every cell-zone field.
- Verify `np.isnan(arr).sum() == 0` and `np.isinf(arr).sum() == 0`.
- Verify physical bounds: $\rho > 0$, $T > 0$, $p > 0$, $\mu_{\text{lam}} > 0$, $\mu_t \ge 0$, $d > 0$.
- Cross-check thermodynamic consistency: compute $R_{\text{eff}} = p / (\rho T)$ across cells and verify agreement with ideal-gas air ($R \approx 287\ \text{J/(kg}\cdot\text{K)}$).

### Step 5: Understand Units and Reference Values
- All extracted values are in **SI units** (`case-file-units "si"`):
  - Length: $\text{m}$ (chord $c = 0.435\ \text{m}$)
  - Velocity: $\text{m/s}$ ($V_{\text{ref}} = 102.0225\ \text{m/s}$)
  - Pressure: $\text{Pa}$ absolute ($p_{\text{ref}} = 101,325\ \text{Pa}$, `operating-pressure = 0 Pa`)
  - Temperature: $\text{K}$ ($T_{\text{ref}} = 288.0\ \text{K}$)
  - Density: $\text{kg/m}^3$ ($\rho_{\text{ref}} = 1.2257\ \text{kg/m}^3$)
  - Viscosity: $\text{Pa}\cdot\text{s}$ ($\mu_{\text{ref}} = 1.7894 \times 10^{-5}\ \text{Pa}\cdot\text{s}$)
- Document non-dimensionalization equations (e.g., $x/c, y/c, u/V_\infty, v/V_\infty, C_p = \frac{p - p_\infty}{\frac{1}{2}\rho_\infty V_\infty^2}$) before PINN preprocessing.

### Step 6: Export Numerical Data to CSV
- Assemble a `pandas.DataFrame` with original SI columns:
  `x, y, p, u, v, T, rho, mu_lam, nut, mu_t`
- Exported verified dataset in `datasets/processed/`:
  - `datasets/processed/naca0012_cell_data.csv` (`593,208` rows × `10` columns)
  - `datasets/processed/dataset_summary.json` and `datasets/processed/boundary_zone_summary.json`
- Re-load exported CSV and verify row counts, column names, dtypes, and checksums/summary statistics match the raw `.dat` arrays.

### Step 7: Create Pressure and Velocity Visualizations
- Plot near-field contours of static pressure $p$, velocity magnitude $\sqrt{u^2+v^2}$, $u$, $v$, temperature $T$, density $\rho$, and $\mu_t$ using unstructured Delaunay triangulation (`matplotlib.tri.Triangulation` over `372,070` ROI cell centroids, `735,926` triangles, `2,433` masked airfoil-interior/long-edge triangles), and plot actual `.cas` computational mesh edges in `08_airfoil_geometry_and_mesh.png` (not an interpolated contour).
- Clearly distinguish in all documentation between: (1) original CFD numerical data, (2) derived aerodynamic quantities (`V_mag`, `Mach`, `Cp`), (3) interpolated contour visualizations (`01`–`07`), and (4) actual computational mesh edge visualizations (`08`). **Figures 01–07 are interpolated visualizations of cell-centroid CFD values. They are not exact cell-wise Fluent contour renderings.** See [eda_visualization_methodology.md](eda_visualization_methodology.md).
- Plot surface pressure coefficient $C_p(x/c)$ along `extrados` (upper) and `intrados` (lower) surfaces.
- Save figures to `results/figures/`.

### Step 8: Save Processed Data in `datasets/processed/`
- Store verified processed CSV/Parquet files (`naca0012_cell_data.csv`, `dataset_summary.json`, `boundary_zone_summary.json`) in `datasets/processed/`.
- Do not modify or delete raw files in `datasets/raw/`.

## 5. Multi-Condition Dataset Expansion (Planned Future Work)

- The current dataset (`NACA_0012_M03_AoA10_static_C0435`, $M_\infty = 0.3, \alpha = 10^\circ$) serves as the **Baseline** operating condition.
- Planned future CFD simulations (`Cases 2–6` varying $\alpha \in \{0^\circ, 5^\circ, 10^\circ, 15^\circ\}$ and $M_\infty \in \{0.2, 0.3, 0.4\}$, plus Reynolds extensions where suitable) are specified in [future_cfd_simulation_plan.md](future_cfd_simulation_plan.md) and [experimental_design.md](../research/experimental_design.md). None of those proposed datasets exist yet.
