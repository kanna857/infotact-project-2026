# AeroTwin M6 — Original CFD Dataset Recovery Audit

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Active Workspace:** `c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main`  
**Audit Date:** `2026-12-14`  
**Mode:** Strictly read-only search (`NO TRAINING`, `NO EXTRACTION`, `NO CODE/CONFIG/CHECKPOINT EDITS`, `NO TEST-PARTITION ACCESS`, `NO GIT PUSH/COMMIT`)  
**Final Result:** **`DATASET_NOT_FOUND`**

---

## 1. Search Scope & Methodology

A non-destructive, read-only filesystem search was performed across all accessible filesystem drives (`C:\`) and user directories:
- Current workspace: `c:\Users\dhanu\Downloads\infotact-project-2026-main`
- `C:\Users\dhanu\Downloads`
- `C:\Users\dhanu\Desktop`
- `C:\Users\dhanu\Documents`
- `C:\Users\dhanu\OneDrive` (including `OneDrive\Desktop`, `OneDrive\Documents`)
- Full `C:\Users\dhanu` recursive scan + read-only `zipfile` namelist inspection of candidate `.zip` archives (`infotact-project-2026-main.zip`, `archive.zip`, `1.zip`, `BATCH-01_DATASET.zip`, `compressed.zip`)

### Target Filenames Searched
1. `NACA 0012_M03_AoA10.zip`
2. `NACA_0012_M03_AoA10.zip`
3. `NACA_0012_M03_AoA10_static_C0435.cas`
4. `NACA_0012_M03_AoA10_static_C0435.dat`
5. `naca0012_cell_data.csv`

*(Plus broader wildcard search `*NACA*0012*`, `*C0435*`, `*.cas`, `*.dat`.)*

---

## 2. Observed Search Findings

| Target File / Archive | Workspace Status | User Profile (`Downloads`, `Desktop`, `Documents`, `OneDrive`) | Notes |
|---|---|---|---|
| `NACA 0012_M03_AoA10.zip` | Absent | **Not Found** | Original path recorded in metadata: `C:\Users\padma\Downloads\NACA 0012_M03_AoA10.zip` (`92,382,264` bytes) |
| `NACA_0012_M03_AoA10.zip` | Absent | **Not Found** | No underscore variant present |
| `NACA_0012_M03_AoA10_static_C0435.cas` | Absent | **Not Found** | Excluded from Git tracking by `.gitignore` (`*.cas`, `datasets/raw/`) |
| `NACA_0012_M03_AoA10_static_C0435.dat` | Absent | **Not Found** | Excluded from Git tracking by `.gitignore` (`*.dat`, `datasets/raw/`) |
| `naca0012_cell_data.csv` | Absent | **Not Found** | Excluded from Git tracking by `.gitignore` (`datasets/processed/naca0012_cell_data.csv`) |

- **What *Is* Present:**
  - Only tracked metadata and summary files exist under `datasets/`:
    - [naca0012_m03_aoa10_metadata.json](../../datasets/metadata/naca0012_m03_aoa10_metadata.json)
    - [naca0012_m03_aoa10_metadata.md](../../datasets/metadata/naca0012_m03_aoa10_metadata.md)
    - [boundary_zone_summary.json](../../datasets/processed/boundary_zone_summary.json)
    - [dataset_summary.json](../../datasets/processed/dataset_summary.json)
  - Read-only inspection of `C:\Users\dhanu\Downloads\infotact-project-2026-main.zip` (`432` entries) confirmed it is the GitHub source archive and contains zero `.cas`, `.dat`, or `.csv` CFD payload files.

---

## 3. Missing Inputs & Expected Provenance Checksums

To restore the baseline dataset and unblock M6 data preparation on a compatible machine, the following missing inputs must be supplied externally (e.g., from the original `NACA 0012_M03_AoA10.zip` archive on `C:\Users\padma\...`):

1. **Raw Archive / Fluent Case & Data Files (Missing):**
   - `NACA 0012_M03_AoA10.zip` (`92,382,264` bytes), OR its extracted contents placed under `datasets/raw/`:
   - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` — expected size `31,098,827` bytes, expected SHA-256 `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`
   - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` — expected size `100,231,100` bytes, expected SHA-256 `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`
2. **Processed CSV (Regenerable via `python -m src.data.extract_naca0012` once `.cas`/`.dat` exist):**
   - `datasets/processed/naca0012_cell_data.csv` — expected `593,208` rows × `10` columns (`x, y, p, u, v, T, rho, mu_lam, nut, mu_t`), expected size `118,683,398` bytes, expected SHA-256 `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`

---

## 4. Final Status

**`DATASET_NOT_FOUND`**
