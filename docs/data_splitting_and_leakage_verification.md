# AeroTwin — Verification Task 9: Data Splitting and Leakage Prevention Audit

**Project Root:** `INFOTECH`  
**Audit Date:** December 10, 2026  
**Framework:** `pytest 9.1.1`, NumPy `2.4.4`, Pandas `2.3.3`, SciPy `1.17.1`  
**Scope:** Deterministic spatial splitting, topological mesh-edge isolation, train-only normalization guards, and multi-condition split architecture. **Important Limitation:** Only one operating condition (`Baseline: Mach = 0.3, AoA = 10°`) exists today; unseen-condition generalization cannot be tested or claimed until additional CFD simulations exist.

---

## 1. Dataset Inventory & Source Integrity

Verified read-only across [`naca0012_cell_data.csv`](../datasets/processed/naca0012_cell_data.csv), [`NACA_0012_M03_AoA10_static_C0435.cas`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas), and [`NACA_0012_M03_AoA10_static_C0435.dat`](../datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat):

- **CSV Shape & Schema:** `593,208` cell-centroid rows × `10` columns (`x, y, p, u, v, T, rho, mu_lam, nut, mu_t`), `0` `NaN`/`Inf` values, and **`0` duplicate `(x, y)` coordinates** (`593,208` unique cell centroids).
- **Interior Mesh Connectivity:** `.cas` section `3013` zone `11` supplies `1,184,309` interior `(c0, c1)` face-adjacency pairs across the `593,208` cells; zones `12`, `13`, `14` provide `4,214` boundary faces.
- **Recorded Source Checksums (SHA-256):**
  - `.cas`: `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`
  - `.dat`: `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`
  - `.csv`: `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`

---

## 2. Implemented Splitting Architecture (`src/data/`)

| Module | Responsibilities |
|---|---|
| [`spatial_split.py`](../src/data/spatial_split.py) | Parses `.cas` zone `11` interior edges; classifies 100% of cells into 4 physical regimes; constructs 2-hop mesh-buffered `Train`/`Val`/`Test`/`Buffer` splits; deterministic within-split sampler; train-only scaler fitting. |
| [`condition_split.py`](../src/data/condition_split.py) | Encodes `AEROTWIN_CASE_MATRIX` (`Baseline` `available=True`; `Case_2..Case_6` `available=False`) and `design_condition_split` enforcing indivisible condition groups across Tiers 2–4. |
| [`leakage_checks.py`](../src/data/leakage_checks.py) | Assertions verifying `0` cell overlap, `0` duplicate coordinates, `0` shared interior mesh faces, positive `cKDTree` centroid & boundary gaps, train-only scaler purity, and condition-key disjointness. |
| [`split_metadata.py`](../src/data/split_metadata.py) | Generates reproducible JSON manifests with file SHA-256 checksums, split label hashes, counts, regime breakdowns, and frozen scaler stats. |

---

## 3. Baseline Tier 1 Spatial Split Methodology, Cell Counts & Percentages

Because neighboring CFD cells on a structured/C-grid mesh share face fluxes and strong spatial correlation, naive random cell-level splitting leaks local flowfields into validation/test evaluation. Instead, [`build_baseline_spatial_split`](../src/data/spatial_split.py) holds out **contiguous multi-regime geometric blocks** isolated by a **2-hop `.cas` interior mesh-edge buffer (`buffer_hops = 2`)** (`seed = 42` for within-split deterministic subsampling):

- **Preserved in `Train` (`491,506` cells, `82.86%`):** Stagnation region, primary `Ma = 0.9696` leading-edge suction peak, lower/upper boundary-layer segments, early & far wake (`x/c in [1.05, 2.0]` and `[5.0, 150]`), and most of the outer far field (`>84%`).
- **Held Out in `Val` (`39,290` cells, `6.62%`):** Contiguous blocks covering an upper leading-edge off-peak wedge (`0.08 <= r_LE/c <= 0.21, theta in [110°, 145°]`), mid-chord upper boundary layer (`x/c in [0.24, 0.39], y/c in (0, 0.38]`), near-wake (`x/c in [2.0, 3.0]`), and outer far-field sectors (`[35°, 75°]`, `[-150°, -120°]`).
- **Held Out in `Test` (`50,905` cells, `8.58%`):** Contiguous blocks covering a lower leading-edge wedge (`theta in [-145°, -110°]`), aft upper (`x/c in [0.55, 0.75]`) and lower mid-chord (`x/c in [0.36, 0.54]`) boundary-layer blocks, mid-wake (`x/c in [3.5, 5.0]`), and outer far-field sectors (`[-75°, -35°]`, `[120°, 150°]`).
- **Excluded Spatial Buffer (`11,507` cells, `1.94%`):** All cells within `2` `.cas` interior mesh-edge hops around `Val` and `Test` are quarantined so no two active splits share an edge or 1st/2nd-ring neighbor.

### 3.1 Overall & Regime-Stratified Cell Distribution (`593,208` Total Cells)

| Split / Region | Total Cells | Share (%) | `leading_edge_suction` | `upper_lower_bl_near` | `wake_region` | `far_field_outer` |
|---|---:|---:|---:|---:|---:|---:|
| **`train`** | `491,506` | `82.86%` | `70,245` | `180,574` | `80,332` | `160,355` |
| **`val`** | `39,290` | `6.62%` | `849` | `11,055` | `14,099` | `13,287` |
| **`test`** | `50,905` | `8.58%` | `805` | `28,939` | `9,612` | `11,549` |
| **`buffer` (excluded)** | `11,507` | `1.94%` | `552` | `3,949` | `3,606` | `3,400` |
| **Total** | **`593,208`** | **`100.00%`** | **`72,451`** | **`224,517`** | **`107,649`** | **`188,591`** |

- **Determinism Check:** Repeated split execution produces bit-identical `int8` label arrays with SHA-256 digest `B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B`.

---

## 4. Leakage Threat Analysis (Verified vs. Requires Additional Data)

| Leakage Threat | Mitigation & Audit Method | Observed Result | Provable From Existing `.cas`/`.dat`/CSV? |
|---|---|---|---|
| Neighboring-cell correlation & shared mesh edges | `2`-hop `.cas` zone `11` adjacency buffer (`_dilate_cell_mask`) + `count_shared_mesh_edges` | **`0` shared faces** across `(train, val)`, `(train, test)`, and `(val, test)` | **Yes** (exact `.cas` topology verified) |
| Overlapping spatial blocks | Mutually exclusive boolean masking + `assert_disjoint_and_complete_splits` + `cKDTree` gap check | Minimum centroid gaps: **`1.197 mm`** (`train–val`), **`1.084 mm`** (`train–test`), **`40.99 mm`** (`val–test`) | **Yes** |
| Duplicate coordinates / repeated CFD cells | Exact unique coordinate verification (`check_duplicate_coordinates`) | **`0` duplicate `(x, y)` centroids** out of `593,208` | **Yes** |
| Boundary face vs interior cell overlap | `assert_boundary_interior_disjoint` against all `4,214` boundary face midpoints (`zones 12, 13, 14`) | Minimum centroid-to-boundary separation **`8.561e-10 m`** (`> 0`) | **Yes** |
| Statistical scaler / normalization leakage | `fit_train_only_scaler` fits exclusively on `train` indices; `assert_train_only_scaler_unleaked` detects full-CSV/spoofed statistics | Passed on `train`, and raised `AssertionError` on injected full-CSV leak | **Yes** |
| Operating-condition leakage (Tiers 2–4) | `design_condition_split` treats whole cases as indivisible units and blocks missing runs (`require_available=True`) | Raises `RuntimeError` for `Cases 2–6` (`available=False`); dry-run enforces isolation | **Blueprint only** — empirical verification requires future CFD runs |

---

## 5. Normalization & Preprocessing Protection Rules

1. **Fixed Physical Scales:** Nondimensional scales ($c, U_\infty, \rho_\infty, p_\infty, T_\infty, \mu_{\text{ref}}, \tilde{\nu}_\infty$) from Task 6 are predefined geometric/BC constants and do not inspect interior test targets.
2. **Train-Only Empirical Scalers:** Any statistical transform (`fit_train_only_scaler`) computes mean/std strictly on `train` cell indices (`491,506` rows), never inspecting `val`, `test`, or `buffer`.
3. **No Test-Informed Tuning:** Validation/test residuals and accuracies must never guide loss-weight initialization, feature selection, or scaler updates.
4. **Traceability:** All scaling parameters, cell counts, checksums, and `labels_sha256` are serialized via [`split_metadata.py`](../src/data/split_metadata.py).

---

## 6. Future Multi-Condition Split Design (Tiers 2–4 — Not Currently Executable)

Aligned with [`generalization_strategy.md`](../research/generalization_strategy.md) and [`experimental_design.md`](../research/experimental_design.md):
- **Indivisible Condition Groups:** Each CFD simulation (`mach, aoa_deg, reynolds`) is an atomic unit in `condition_split.py`; `0%` of cells from held-out `test` or `val` conditions may enter `train`.
- **Supported Blueprints:**
  - *Tier 2 (Unseen $\alpha$):* Hold out e.g. `Case_3 (0.3, 5°)` for test and `Case_2 (0.3, 0°)` for validation (`executable_now = False`).
  - *Tier 3 (Unseen $M_\infty$):* Hold out e.g. `Case_6 (0.4, 10°)` while training on `Baseline (0.3, 10°)` + `Case_5 (0.2, 10°)` (`executable_now = False`).
  - *Tier 4 (Joint $(M_\infty, \alpha)$ & Future $\text{Re}_c$):* Requires `Cases 2–6` plus additional cross-combination / $\text{Re}_c$-varied runs (`executable_now = False`).
- Executing any Tier 2–4 split with `require_available=True` fails loudly until those CFD datasets are actually generated and verified.

---

## 7. Automated Integrity & Pytest Execution Results (`tests/data/`)

Command executed from `C:\Users\padma\OneDrive\Desktop\INFOTECH`:
```powershell
C:\Python314\python.exe -m pytest tests/data -v -s
```
Observed result: **`7 passed in 27.21s`** (`0` failed, `0` skipped) across:
- [`test_spatial_split.py`](../tests/data/test_spatial_split.py) (`1` test): CSV integrity, `0` duplicates, SHA-256 repeatability, regime counts, deterministic subsampling.
- [`test_leakage_checks.py`](../tests/data/test_leakage_checks.py) (`2` tests): `0` shared interior edges, positive Euclidean centroid gaps, boundary-interior disjointness, negative tests for unbuffered adjacency & bad labels.
- [`test_normalization_protection.py`](../tests/data/test_normalization_protection.py) (`1` test): train-only scaler fit, frozen transform evaluation, injected full-dataset contamination & spoofed-count detection.
- [`test_condition_split_and_metadata.py`](../tests/data/test_condition_split_and_metadata.py) (`3` tests): `Baseline`-only availability guard, Tier 2–4 & $\text{Re}_c$ indivisible blueprint checks, condition-duplication rejection, SHA-256 manifest verification.

---

## 8. Limitations & Category Verdicts

- **Single-Condition Limitation:** With only `NACA_0012_M03_AoA10_static_C0435` available, **Tier 1** evaluates spatial reconstruction within one `M=0.3, AoA=10°` flowfield only and **cannot demonstrate unseen-Mach, unseen-AoA, or unseen-Reynolds generalization**.

| Category | Verdict | Rationale |
|---|---|---|
| Dataset Inventory & Duplicate Checks | **PASS** | `593,208 × 10` verified; `0` NaN/Inf; `0` duplicate coordinates; SHA-256 hashes verified. |
| Baseline Tier 1 Spatial Split & Mesh Buffer | **PASS** | Contiguous regime-balanced blocks isolated by `2`-hop `.cas` buffer (`0` shared edges, `min gap >= 1.08 mm`). |
| Spatial, Boundary & Overlap Leakage Checks | **PASS** | Automated `tests/data/` checks verify `0` overlap and catch injected unbuffered/label errors. |
| Normalization & Scaler Protection | **PASS** | Verified train-only scaler fitting and automated rejection of test/full-CSV contamination. |
| Multi-Condition Generalization Splits (Tiers 2–4) | **INCONCLUSIVE (BLUEPRINT ONLY)** | Grouping & anti-leakage code verified on dry-run blueprints; blocked by unavailable `Cases 2–6`. |
