# NACA 0012 CFD Dataset Metadata

## 1. Source & File Inventory

- **Archive located:** `C:\Users\padma\Downloads\NACA 0012_M03_AoA10.zip` (`92,382,264` bytes)
- **Original extracted location:** `C:\Users\padma\Downloads\NACA 0012_M03_AoA10\`
- **Raw project copies:** `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` and `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat`
- **Case file internal path reference (from `.cas` autosave metadata):** `C:\Users\m.aguirre.ISAE.FR\Desktop\Fluent AoA 10\NACA_0012_M03_AoA10_static_C0435`
- **Solver software & version:** ANSYS Fluent `16.2.0` (`build-id: 10212`), legacy Scheme/binary `.cas` and `.dat` format (double precision, `rp-double? . #t`, little-endian IEEE 754 `float64` + `int32`)

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `NACA_0012_M03_AoA10_static_C0435.cas` | 31,098,827 | `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163` |
| `NACA_0012_M03_AoA10_static_C0435.dat` | 100,231,100 | `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD` |

## 2. Aerodynamic & Physical Configuration (Verified from `.cas`)

| Parameter | Verified Value | Source Section in `.cas` |
|---|---|---|
| Geometry | NACA 0012 airfoil (2D, `Dimensions: 2`) | `(2 2)`, `(rp-3d? . #f)` |
| Chord / Reference Length | `0.435 m` (`0.4350000023841858`) | `(reference-length 0.4350000023841858)` |
| Freestream Mach Number | `0.3` | Zone `14` (`pressure-far-field`): `(m (constant . 0.3))` |
| Angle of Attack ($\alpha$) | `10°` | Zone `14` direction cosines: `ni = 0.984807753` ($\cos 10^\circ$), `nj = 0.173648178` ($\sin 10^\circ$) |
| Flow Regime | Steady-state (`rp-unsteady? . #f`), pressure-based coupled (`rp-seg? . #f`), energy equation ON (`rf-energy? . #t`), viscous (`rp-visc? . #t`) | `(case-config ...)` |
| Turbulence Model | Spalart–Allmaras (`rp-sa? . 1`, `rp-turb? . #t`) | `(case-config ...)` |
| Working Fluid | `air` (Sutherland viscosity `1.716e-05`, `T_0 = 273.11 K`, `S = 110.56 K`; `c_p = 1006.43 J/(kg·K)`) | `(materials ...)` |
| Operating Pressure | `0 Pa` (`SV_P` is absolute static pressure) | `(operating-pressure 0.)` |
| Far-Field Static Pressure | `101,325 Pa` | Zone `14`: `(p (constant . 101325.))` |
| Far-Field Static Temperature | `288.0 K` | Zone `14`: `(t (constant . 288.))` |
| Reference Velocity | `102.0225 m/s` | `(reference-velocity 102.0225276220302)` |
| Reference Density | `1.2257 kg/m³` | `(reference-density 1.225701948054398)` |
| Reference Viscosity | `1.7894e-05 Pa·s` | `(reference-viscosity 1.7894e-05)` |
| Unit System | SI (`m`, `kg`, `s`, `K`, `Pa`) | `(case-file-units "si")` |

> **Important Physical Note:** Inspection of `.dat` confirms **density (`SV_DENSITY`) varies between `0.6801` and `1.2816 kg/m³`** and **temperature (`SV_T`) varies between `246.98` and `293.35 K`**. The dataset represents **compressible**, viscous, turbulent steady RANS flow at $M_\infty = 0.3$, NOT constant-density incompressible flow.

## 3. Mesh & Boundary Zones (Verified from `.cas`)

- **Nodes:** `595,315` (`0x91573`), `X ∈ [-65.249147, 65.250000] m`, `Y ∈ [-65.250000, 65.250000] m` (~150 chords far-field)
- **Cells:** `593,208` (`0x90d38`), uniform quadrilateral elements (Fluent element type `3`, 4 faces per cell verified across all cells)
- **Faces:** `1,188,523` (`0x1222ab`) total linear 2-node edges (Fluent face type `2`):
  - **Zone `10`** (`fluid`, name `fluid`): `593,208` cells (air)
  - **Zone `11`** (`interior`, name `int_fluid`): `1,184,309` faces
  - **Zone `12`** (`wall`, name `extrados`, upper airfoil surface): `678` faces, `X ∈ [0.000000, 0.435000] m`, `Y ∈ [0.000000, 0.025875] m`
  - **Zone `13`** (`wall`, name `intrados`, lower airfoil surface): `678` faces, `X ∈ [0.000000, 0.435000] m`, `Y ∈ [-0.025876, 0.000000] m`
  - **Zone `14`** (`pressure-far-field`, name `far_field`): `2,858` faces, `X ∈ [-65.249147, 65.250000] m`, `Y ∈ [-65.250000, 65.250000] m`

## 4. Available Cell-Zone Solution Fields (Verified from `.dat`)

All cell-zone (`zone 10`) arrays have `593,208` entries, `0` NaN values, and `0` Inf values:

| Fluent Variable | Description | Dim | Min | Max | Mean |
|---|---|---|---|---|---|
| `SV_CENTROID_SLIDE` | Cell centroid `(x, y)` [m] | 2 | `[-62.0720, -62.1096]` | `[65.1704, 62.6046]` | — |
| `SV_P` | Static pressure [Pa] | 1 | `55902.163` | `107853.87` | `100351.02` |
| `SV_U` | X-velocity [m/s] | 1 | `-68.517461` | `211.71013` | `81.098741` |
| `SV_V` | Y-velocity [m/s] | 1 | `-11.857915` | `265.96107` | `13.862898` |
| `SV_T` | Static temperature [K] | 1 | `246.97935` | `293.35412` | `288.78162` |
| `SV_H` | Enthalpy [J/kg] | 1 | `248567.42` | `295240.38` | `290638.49` |
| `SV_DENSITY` | Density [kg/m³] | 1 | `0.68007218` | `1.2816128` | `1.2103961` |
| `SV_MU_LAM` | Laminar viscosity [Pa·s] | 1 | `1.5835649e-05` | `1.8145461e-05` | `1.7925396e-05` |
| `SV_NUT` | Spalart–Allmaras $\tilde{\nu}$ [m²/s] | 1 | `1.9256047e-10` | `0.015142135` | `0.0022402651` |
| `SV_MU_T` | Turbulent eddy viscosity [Pa·s] | 1 | `1.7304746e-27` | `0.018526573` | `0.0027267141` |
| `SV_WALL_DIST` | Wall distance [m] | 1 | `1.7762876e-10` | `90.055072` | `5.1905953` |
| `SV_BF_V` | Body-force velocity | 2 | `[0, 0]` | `[0, 0]` | `[0, 0]` |
| `SV_DPM_PARTITION` | DPM partition ID | 1 | `0` | `0` | `0` |

- **Absent variables:** `SV_W` (2D case), `SV_K` / `SV_EPSILON` / `SV_OMEGA` (Spalart–Allmaras one-equation model used instead of two-equation turbulence models).
- **Additional boundary-face fields present in `.dat`:** `SV_P`, `SV_U`, `SV_V`, `SV_T`, `SV_NUT`, `SV_FLUX`, `SV_WALL_V`, `SV_WALL_VV`, `SV_WALL_SHEAR`, `SV_WALL_T_INNER`, `SV_HEAT_FLUX`, `SV_RAD_HEAT_FLUX`, `SV_DT_BC_SOURCE`, `SV_CENTROID_SLIDE`, and `heat-transfer-coef-wall` on zones `11`/`12`/`13`/`14` as applicable.
