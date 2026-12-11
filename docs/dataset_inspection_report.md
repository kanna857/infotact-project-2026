# AeroTwin – Initial CFD Dataset Inspection Report

**Inspection Date:** 2026-12-10  
**Dataset Location:** `datasets/raw/`  
**Environment:** Python `3.14.0` (`C:\Python314\python.exe`, Windows x64), **without** ANSYS Fluent installed.  
**Restrictions Observed:** Read-only inspection only; original `.cas` and `.dat` files were not modified, no synthetic values were generated, no CSV files were exported, and no PINN training was started.

---

## 1. Exact Filenames and File Sizes

| File Path | Size (Bytes) | Size (MB, MiB) | SHA-256 |
|---|---|---|---|
| `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` | `31,098,827` | `31.10 MB` (`29.66 MiB`) | `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163` |
| `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` | `100,231,100` | `100.23 MB` (`95.59 MiB`) | `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD` |

---

## 2. File Readability & Open-Source Reader Verification

**Result:** **Both files are readable** using open-source Python (`numpy` + `re`) without ANSYS Fluent installed.

### Format Details Verified from Headers
- **Solver header (`.cas` and `.dat`):** `(0 "fluent16.2.0  build-id: 10212")`
- **File encoding:** ANSYS Fluent legacy Scheme ASCII S-expressions combined with little-endian IEEE 754 binary payloads (`Machine Config: (4 (60 0 0 1 2 4 4 4 8 8 8 4))`, `rp-double? . #t`):
  - Binary mesh nodes: section `3010` (`float64`, `<f8`)
  - Binary cell declaration: section `3012` (`(3012 (a 1 90d38 1 3)` — uniform quadrilateral cells, no per-cell payload needed)
  - Binary face connectivity: section `3013` (`int32`, `<i4`)
  - Binary field variables: section `3300` (`float64`, `<f8`), plus wall heat-transfer coefficient in section `3314` and residuals in section `3302`

### Open-Source Reader Availability in Current Python Environment
| Library | Status | Role / Compatibility Notes |
|---|---|---|
| `numpy` (`2.4.4`) | **Installed** | Used directly to parse and verify all `.cas` and `.dat` binary sections |
| `pandas` (`2.3.3`) | **Installed** | Ready for tabular validation & later CSV/Parquet export |
| `scipy` (`1.17.1`) | **Installed** | Ready for interpolation / gradient checks |
| `matplotlib` (`3.11.0`) | **Installed** | Ready for 2D field & surface plotting |
| `vtk` | **Not installed** | `vtk-9.7.2` (`cp314`) verified compatible via `pip install --dry-run`; provides `vtkFLUENTReader` |
| `pyvista` | **Not installed** | `pyvista-0.49.3` verified compatible via `pip install --dry-run`; wraps VTK for 2D/3D mesh visualization |
| `meshio` | **Not installed** | `meshio-5.3.5` verified compatible via `pip install --dry-run` |
| `h5py` | **Not installed** | Not needed for these files (they are legacy `.cas`/`.dat`, **not** HDF5 `.cas.h5`/`.dat.h5`) |
| `ansys.fluent.core` | **Not installed** | Not usable standalone (gRPC client requires local or Dockerized ANSYS Fluent runtime) |

---

## 3. Mesh and Cell Information

Verified from `.cas` (`Dimensions`, `3010`, `3012`, `3013`) and `.dat` (`Grid size: (33 (593208 1188523 595315))`):

- **Spatial Dimensions:** `2` (`2D`, `(rp-3d? . #f)`)
- **Total Nodes:** `595,315` (`0x91573`), `float64` `(x, y)` coordinates
- **Total Cells:** `593,208` (`0x90d38`), single fluid cell zone (`zone 10`), uniform quadrilateral element type (`3`), verified `4` faces per cell across all `593,208` cells
- **Total Faces:** `1,188,523` (`0x1222ab`), uniform 2-node linear edges (`face_type = 2`)
- **Domain Spatial Extent:**
  - `X ∈ [-65.249147, 65.250000] m`
  - `Y ∈ [-65.250000, 65.250000] m`
- **Airfoil Geometry Bounds (Wall Zones `12` & `13`):**
  - Chord: `X ∈ [0.000000, 0.435000] m` (matches `reference-length = 0.4350000023841858 m` and `C0435` in filename)
  - Upper surface (`extrados`): `Y ∈ [0.000000, 0.025875] m`
  - Lower surface (`intrados`): `Y ∈ [-0.025876, 0.000000] m`
  - Far-field radius corresponds to `150 × c = 65.25 m`

---

## 4. Available Solution Variables (`.dat`)

The `.dat` file contains **51** field sections (`[3300]` and `[3314]`) across cell zone `10` and face zones `11`, `12`, `13`, and `14`, plus 5 residual sections (`[3302]`).

### Cell-Zone Variables (`domain 1, cell zone 10, 593,208 cells`)

All cell-zone arrays were verified to contain `593,208` finite entries (`0` NaNs, `0` Infs):

| Fluent Variable | Description | Dim | Min | Max | Mean |
|---|---|---|---|---|---|
| `SV_CENTROID_SLIDE` | Cell centroid `(x, y)` [m] | 2 | `[-62.072023, -62.109599]` | `[65.170408, 62.604636]` | — |
| `SV_P` | Static pressure [Pa] | 1 | `55,902.163` | `107,853.87` | `100,351.02` |
| `SV_U` | X-velocity [m/s] | 1 | `-68.517461` | `211.71013` | `81.098741` |
| `SV_V` | Y-velocity [m/s] | 1 | `-11.857915` | `265.96107` | `13.862898` |
| `SV_T` | Static temperature [K] | 1 | `246.97935` | `293.35412` | `288.78162` |
| `SV_H` | Enthalpy [J/kg] | 1 | `248,567.42` | `295,240.38` | `290,638.49` |
| `SV_DENSITY` | Density [kg/m³] | 1 | `0.68007218` | `1.2816128` | `1.2103961` |
| `SV_MU_LAM` | Laminar viscosity [Pa·s] | 1 | `1.5835649e-05` | `1.8145461e-05` | `1.7925396e-05` |
| `SV_NUT` | Spalart–Allmaras modified viscosity $\tilde{\nu}$ [m²/s] | 1 | `1.9256047e-10` | `0.015142135` | `0.0022402651` |
| `SV_MU_T` | Turbulent eddy viscosity $\mu_t$ [Pa·s] | 1 | `1.7304746e-27` | `0.018526573` | `0.0027267141` |
| `SV_WALL_DIST` | Wall distance [m] | 1 | `1.7762876e-10` | `90.055072` | `5.1905953` |
| `SV_BF_V` | Body-force velocity | 2 | `[0, 0]` | `[0, 0]` | `[0, 0]` |
| `SV_DPM_PARTITION` | DPM partition ID | 1 | `0` | `0` | `0` |

### Face-Zone Variables Present in `.dat`
- **Interior (`zone 11`, `1,184,309` faces):** `SV_FLUX`, `SV_CENTROID_SLIDE`
- **Airfoil Walls (`zone 12 extrados` & `zone 13 intrados`, `678` faces each):** `SV_P`, `SV_FLUX`, `SV_WALL_V`, `SV_WALL_VV`, `SV_WALL_SHEAR`, `SV_T`, `SV_WALL_T_INNER`, `SV_HEAT_FLUX`, `SV_RAD_HEAT_FLUX`, `SV_NUT`, `SV_DT_BC_SOURCE`, `SV_CENTROID_SLIDE`, `heat-transfer-coef-wall`
- **Far Field (`zone 14`, `2,858` faces):** `SV_P`, `SV_U`, `SV_V`, `SV_FLUX`, `SV_T`, `SV_HEAT_FLUX`, `SV_RAD_HEAT_FLUX`, `SV_NUT`, `SV_DT_BC_SOURCE`, `SV_CENTROID_SLIDE`

### Variables Confirmed Absent
- `SV_W` (Z-velocity): Not present (2D simulation).
- `SV_K`, `SV_EPSILON`, `SV_OMEGA`: Not present (Spalart–Allmaras one-equation model used rather than $k$-$\varepsilon$ or $k$-$\omega$).

---

## 5. Verification of Pressure, X-Velocity, and Y-Velocity

All three core aerodynamic target variables are present, readable, and complete in `.dat`:

1. **Pressure (`SV_P`):** Present on cell zone `10` (`593,208` cells) and boundary face zones `12`, `13`, `14`. Cell values range from `55,902.163 Pa` to `107,853.87 Pa` (mean `100,351.02 Pa`). Because `operating-pressure = 0.`, `SV_P` represents **absolute static pressure** in Pascals.
2. **X-Velocity (`SV_U`):** Present on cell zone `10` (`593,208` cells) and far-field zone `14` (`2,858` faces). Cell values range from `-68.517461 m/s` to `211.71013 m/s` (mean `81.098741 m/s`).
3. **Y-Velocity (`SV_V`):** Present on cell zone `10` (`593,208` cells) and far-field zone `14` (`2,858` faces). Cell values range from `-11.857915 m/s` to `265.96107 m/s` (mean `13.862898 m/s`).

---

## 6. Units, Reference Values, and Boundary Zones

### Units & Reference Values (`.cas`)
- **Unit System:** `(case-file-units "si")` — SI (`m`, `kg`, `s`, `K`, `Pa`)
- **Operating Pressure:** `0 Pa`
- **Reference Pressure:** `101,325.0000000004 Pa`
- **Reference Density:** `1.225701948054398 kg/m³`
- **Reference Velocity:** `102.0225276220302 m/s`
- **Reference Viscosity:** `1.7894e-05 Pa·s`
- **Reference Length / Area:** `0.4350000023841858 m` / `0.4350000023841858 m²`
- **Reference Depth:** `1 m`
- **Reference $\gamma$:** `1.4`

### Zones & Boundary Conditions (`.cas` Section 39)
| Zone ID | Type | Name | Entity Count | Verified Conditions |
|---|---|---|---|---|
| `10` | `fluid` | `fluid` | `593,208` cells | Material: `air`; steady RANS (`rp-unsteady? . #f`), energy ON (`rf-energy? . #t`), Spalart–Allmaras (`rp-sa? . 1`) |
| `11` | `interior` | `int_fluid` | `1,184,309` faces | Interior mesh faces (`bc_type = 2`) |
| `12` | `wall` | `extrados` | `678` faces | Upper airfoil wall (`bc_type = 3`); stationary no-slip (`u=v=0`), material `aluminum`, `thermal-bc = 1`, `T = 300 K` |
| `13` | `wall` | `intrados` | `678` faces | Lower airfoil wall (`bc_type = 3`); stationary no-slip (`u=v=0`), material `aluminum`, `thermal-bc = 1`, `T = 300 K` |
| `14` | `pressure-far-field` | `far_field` | `2,858` faces | `bc_type = 9`; `p = 101,325 Pa`, `M = 0.3`, `T = 288 K`, inflow vector `(0.984807753, 0.173648178, 0)` (`10°` AoA), `nut = 0.0001`, `turb-intensity = 0.001`, `turb-viscosity-ratio = 10` |

---

## 7. Compatibility Problems & Technical Caveats

1. **Missing Visualization & VTK/Mesh Libraries (`vtk`, `pyvista`, `meshio`):**
   - None of `vtk`, `pyvista`, or `meshio` are currently installed in `C:\Python314\python.exe`. (`pip install --dry-run` confirmed `vtk-9.7.2`, `pyvista-0.49.3`, and `meshio-5.3.5` have compatible wheels for Python `3.14` and can be installed via `pip install -r requirements.txt`.)
   - **Mitigation:** Direct Python parsing with already-installed `numpy` successfully reads every mesh and solution array without requiring VTK or ANSYS Fluent.
2. **No Standalone Support from `ansys-fluent-core`:**
   - Because ANSYS Fluent is not installed locally, `ansys-fluent-core` cannot be used to open `.cas`/`.dat` files.
3. **Legacy Fluent Format vs. Modern HDF5 Readers:**
   - These files are Fluent `16.2.0` legacy Scheme/binary `.cas`/`.dat` files, **not** HDF5 `.cas.h5`/`.dat.h5` files. Any HDF5-only Fluent reader (`h5py`) will fail on them.
4. **Python Version Difference vs. `project_scope.md`:**
   - The workstation runs Python `3.14.0`, whereas `project_scope.md` lists Python `3.11`. Core libraries (`torch 2.13.0`, `numpy 2.4.4`, `pandas 2.3.3`, `scipy 1.17.1`, `matplotlib 3.11.0`, `jupyterlab 4.5.5`) are already installed on `3.14.0`, and `vtk`/`pyvista`/`meshio` support `3.14`.
5. **Compressibility & Turbulence Physics Mismatch with Initial Scope:**
   - The `.dat` fields show non-constant density (`SV_DENSITY ∈ [0.6801, 1.2816] kg/m³`), non-constant temperature (`SV_T ∈ [246.98, 293.35] K`), and significant turbulent eddy viscosity (`SV_MU_T` up to `0.0185 Pa·s`). Do **not** treat this dataset as constant-density incompressible laminar flow during PINN residual design.
6. **Cell Centroid Calculation Caveat:**
   - Unweighted averages of edge midpoints around each quad cell differ from Fluent's `SV_CENTROID_SLIDE` by up to `0.206 m` on stretched far-field cells. Use `SV_CENTROID_SLIDE` (or exact polygon area-weighted centroids) when mapping cell-center solution variables to `(x, y)`.
7. **GitHub File Size Limit (`>100 MB`):**
   - `NACA_0012_M03_AoA10_static_C0435.dat` is `100,231,100` bytes (`100.23 MB`), exceeding GitHub's 100 MB single-file push limit; keep raw binaries out of regular Git commits.
8. **Minor Site-Packages Warning:**
   - `pip` reports two leftover invalid distribution directories (`~andas`, `~ympy`) in `C:\Users\padma\AppData\Roaming\Python\Python314\site-packages` (non-blocking during inspection).

---

## 8. Readiness Verdict

The `.cas` and `.dat` file-reading method is **verified via direct Python binary inspection** (`593,208` cells, `0` NaN/Inf, SI units and boundary zones confirmed). CSV extraction has **not** yet been executed; the project is ready for controlled CSV export into `datasets/processed/` in the next step.
