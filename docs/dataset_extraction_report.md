# AeroTwin – CFD Numerical Data Extraction Report

**Extraction Date:** 2026-12-10  
**Source Files (Read-Only, Unmodified):**
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`31,098,827` bytes, SHA-256 `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`)
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` (`100,231,100` bytes, SHA-256 `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`)

**Outputs Generated:**
- Main cell dataset: `datasets/processed/naca0012_cell_data.csv` (`118,683,398` bytes / `113.19 MiB`, `593,208` rows × `10` columns)
- Dataset summary JSON: `datasets/processed/dataset_summary.json` (mirrored at `dataset_summary.json`)
- Boundary-zone summary JSON: `datasets/processed/boundary_zone_summary.json`

---

## 1. Extraction Method & Reusable Reader

1. **Reusable Reader Module:** Implemented in [src/data/fluent_reader.py](file:///c:/Users/padma/OneDrive/Desktop/INFOTECH/src/data/fluent_reader.py) (`read_fluent_header`, `read_case_nodes_and_faces`, `read_cell_zone_fields`, `read_face_zone_fields`) and verified via [tests/test_fluent_reader.py](file:///c:/Users/padma/OneDrive/Desktop/INFOTECH/tests/test_fluent_reader.py) (`3 passed`).
2. **Binary Parsing:** Opens `.cas` and `.dat` in binary read-only mode (`"rb"`), parses ANSYS Fluent `16.2.0` Scheme headers, and reads IEEE 754 little-endian double-precision (`<f8`) arrays from binary sections `3010` (nodes), `3013` (face zones, `<i4`), and `3300`/`3314` (solution fields).
3. **Extraction Pipeline:** Executed via [src/data/extract_naca0012.py](file:///c:/Users/padma/OneDrive/Desktop/INFOTECH/src/data/extract_naca0012.py) (also reflected in [02_data_extraction.ipynb](file:///c:/Users/padma/OneDrive/Desktop/INFOTECH/notebooks/02_data_extraction.ipynb)). Cell centroids `(x, y)` are extracted directly from Fluent's `SV_CENTROID_SLIDE` cell-zone array (`zone 10`), and solution variables are mapped without normalization or synthetic modification in original SI units:
   - `x`, `y` ← `SV_CENTROID_SLIDE` (`m`)
   - `p` ← `SV_P` (`Pa`)
   - `u` ← `SV_U` (`m/s`)
   - `v` ← `SV_V` (`m/s`)
   - `T` ← `SV_T` (`K`)
   - `rho` ← `SV_DENSITY` (`kg/m³`)
   - `mu_lam` ← `SV_MU_LAM` (`Pa·s`)
   - `nut` ← `SV_NUT` (`m²/s`)
   - `mu_t` ← `SV_MU_T` (`Pa·s`)

---

## 2. Data Quality & Integrity Checks

- **Exact Array & Row Count:** Every extracted array and the reloaded CSV contain exactly **`593,208`** rows (`expected_length = 593,208`).
- **Missing / NaN / Inf Counts:** `0` NaNs, `0` missing values, `0` Infs across all `10` columns.
- **Duplicate Check:** `0` duplicate `(x, y)` coordinate pairs and `0` duplicate full rows.
- **Physical & SI Unit Verification:**
  - Thermodynamic ideal-gas check across all `593,208` cells yields $R_{\text{eff}} = p / (\rho T) = 287.0379\ \text{J/(kg}\cdot\text{K)}$ (`min = 287.0379`, `max = 287.0379`), confirming `p` is in Pascals, `rho` in $\text{kg/m}^3$, and `T` in Kelvin.
  - Far-field cells match $p_\infty = 101,325\ \text{Pa}$, $T_\infty = 288\ \text{K}$, $\rho_\infty \approx 1.2257\ \text{kg/m}^3$, and $(u_\infty, v_\infty) \approx (102.02 \cos 10^\circ, 102.02 \sin 10^\circ) = (100.47, 17.72)\ \text{m/s}$.
  - Compressible steady RANS regime confirmed (`rho ∈ [0.6801, 1.2816] kg/m³`, Spalart–Allmaras `nut` / `mu_t`).

---

## 3. Comparison Against Inspection Report (Reloaded CSV vs. Raw `.dat`)

| Column | Fluent Var | Unit | CSV Min | CSV Max | CSV Mean | Inspection Match (`max |CSV - raw|`) |
|---|---|---|---|---|---|---|
| `x` | `SV_CENTROID_SLIDE[:,0]` | `m` | `-62.072023` | `65.170408` | `3.136764` | Exact (`7.11e-15`) |
| `y` | `SV_CENTROID_SLIDE[:,1]` | `m` | `-62.109599` | `62.604635` | `0.595692` | Exact (`7.11e-15`) |
| `p` | `SV_P` | `Pa` | `55902.163` | `107853.87` | `100351.02` | Exact (`1.46e-11`) |
| `u` | `SV_U` | `m/s` | `-68.517461` | `211.71013` | `81.098741` | Exact (`5.68e-14`) |
| `v` | `SV_V` | `m/s` | `-11.857915` | `265.96107` | `13.862898` | Exact (`5.68e-14`) |
| `T` | `SV_T` | `K` | `246.97935` | `293.35412` | `288.78162` | Exact (`5.68e-14`) |
| `rho` | `SV_DENSITY` | `kg/m³` | `0.68007218` | `1.2816128` | `1.2103961` | Exact (`2.22e-16`) |
| `mu_lam` | `SV_MU_LAM` | `Pa·s` | `1.5835649e-05` | `1.8145461e-05` | `1.7925396e-05` | Exact (`3.39e-21`) |
| `nut` | `SV_NUT` | `m²/s` | `1.9256047e-10` | `0.015142135` | `0.0022402651` | Exact (`1.00e-16`) |
| `mu_t` | `SV_MU_T` | `Pa·s` | `1.7304746e-27` | `0.018526573` | `0.0027267141` | Exact (`1.00e-16`) |

---

## 4. First Five and Last Five Rows (Verified from Reloaded CSV)

### First 5 Rows (Far-Field Cells)
| `x` [m] | `y` [m] | `p` [Pa] | `u` [m/s] | `v` [m/s] | `T` [K] | `rho` [kg/m³] | `mu_lam` [Pa·s] | `nut` [m²/s] | `mu_t` [Pa·s] |
|---|---|---|---|---|---|---|---|---|---|
| `65.170408` | `-61.425301` | `101332.76` | `100.49170` | `17.695552` | `288.00648` | `1.225768` | `1.788839e-05` | `0.00047905` | `0.00058132` |
| `65.142776` | `-53.989138` | `101333.17` | `100.49210` | `17.693462` | `288.00658` | `1.225773` | `1.788840e-05` | `0.00047904` | `0.00058131` |
| `65.011354` | `-61.427982` | `101332.78` | `100.49163` | `17.695549` | `288.00650` | `1.225768` | `1.788840e-05` | `0.00047905` | `0.00058132` |
| `65.114003` | `-46.244954` | `101332.21` | `100.48984` | `17.693565` | `288.00584` | `1.225764` | `1.788836e-05` | `0.00047902` | `0.00058129` |
| `64.928690` | `-53.994787` | `101333.17` | `100.49215` | `17.693400` | `288.00658` | `1.225773` | `1.788840e-05` | `0.00047904` | `0.00058131` |

### Last 5 Rows (Near-Wall Leading-Edge Cells)
| `x` [m] | `y` [m] | `p` [Pa] | `u` [m/s] | `v` [m/s] | `T` [K] | `rho` [kg/m³] | `mu_lam` [Pa·s] | `nut` [m²/s] | `mu_t` [Pa·s] |
|---|---|---|---|---|---|---|---|---|---|
| `4.51254e-06` | `1.06208e-04` | `77818.25` | `0.003755` | `0.086769` | `289.52747` | `0.936381` | `1.796174e-05` | `5.0226e-08` | `2.3589e-18` |
| `3.42994e-06` | `8.07236e-05` | `77756.24` | `0.002962` | `0.068905` | `289.51823` | `0.935664` | `1.796130e-05` | `3.7959e-08` | `7.6729e-19` |
| `2.39534e-06` | `5.63713e-05` | `77687.82` | `0.002290` | `0.052655` | `289.50713` | `0.934877` | `1.796076e-05` | `2.6676e-08` | `1.8653e-19` |
| `1.40662e-06` | `3.31014e-05` | `77612.47` | `0.001693` | `0.036033` | `289.49388` | `0.934013` | `1.796012e-05` | `1.6053e-08` | `2.4375e-20` |
| `4.61749e-07` | `1.08658e-05` | `77371.11` | `0.000407` | `0.017088` | `289.48648` | `0.931132` | `1.795977e-05` | `5.5388e-09` | `3.4122e-22` |

---

## 5. Boundary-Zone Summary

Full zone-level JSON statistics are stored in [datasets/processed/boundary_zone_summary.json](file:///c:/Users/padma/OneDrive/Desktop/INFOTECH/datasets/processed/boundary_zone_summary.json):

| Zone ID | Type | Name | Faces | Nodes | X Bounds [m] | Y Bounds [m] | Key Solution Observations |
|---|---|---|---|---|---|---|---|
| `11` | `interior` | `int_fluid` | `1,184,309` | `595,313` | `[-65.2491, 65.2500]` | `[-65.2500, 65.2500]` | `SV_FLUX ∈ [-3.934, 980.733]` |
| `12` | `wall` | `extrados` (upper) | `678` | `679` | `[0.0000, 0.4350]` | `[0.0000, 0.025875]` | `SV_P ∈ [55,953.84, 102,297.20] Pa`, `SV_T ∈ [286.12, 292.78] K`, `SV_WALL_V = 0`, `SV_NUT = 0` |
| `13` | `wall` | `intrados` (lower) | `678` | `679` | `[0.0000, 0.4350]` | `[-0.025876, 0.0000]` | `SV_P ∈ [77,949.67, 107,853.91] Pa`, `SV_T ∈ [289.53, 293.35] K`, `SV_WALL_V = 0`, `SV_NUT = 0` |
| `14` | `pressure-far-field` | `far_field` | `2,858` | `2,858` | `[-65.2491, 65.2500]` | `[-65.2500, 65.2500]` | `SV_P ∈ [101,207.25, 101,337.58] Pa`, `SV_U ∈ [100.25, 100.50] m/s`, `SV_V ∈ [17.55, 17.72] m/s`, `SV_T ∈ [287.99, 288.02] K` |
