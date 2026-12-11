# AeroTwin – Geometric Wall-Distance Verification (`SV_WALL_DIST`)

**Verification Date:** 2026-12-10  
**Project Root:** `INFOTECH`  
**Scope:** Phase 2 Pre-Training Verification Item #4 — Read-only geometric comparison of Fluent's `SV_WALL_DIST` against exact Euclidean distance to the reconstructed computational airfoil wall segments. No files were modified, no simulations were run, no discrete PDE residual verification (Task #5) or PINN training was started.

---

## 1. Source Files Inspected

- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`31,098,827` bytes, `fluent16.2.0 build-id: 10212`)
- `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` (`100,231,100` bytes, `fluent16.2.0 build-id: 10212`)
- Metrics summary archived at [results/verification/wall_distance/wall_distance_metrics.json](../results/verification/wall_distance/wall_distance_metrics.json)

---

## 2. Fluent Wall-Distance Configuration & Boundary Zone Audit

### `.cas` Wall-Distance Settings (Section `37`)
- `(wall-distance/method 2)` (modern Fluent wall-distance computation)
- `(wall-distance-legacy? #f)`
- `(wall-distance/quad-correction? #f)`
- `(wall-distance/quad-correction-aspect-ratio 100)`
- `(wall-distance/multi-threaded 1)`

### Boundary Zone Audit (All Zones in `.cas` Section `39`)
Inspection of all zones in `.cas` confirms **only two wall zones exist**:
- `10` (`fluid`, `fluid`) — interior fluid cells (`593,208`)
- `11` (`interior`, `int_fluid`) — interior faces (`1,184,309`)
- **`12` (`wall`, `extrados`)** — upper airfoil wall (`678` faces, `679` nodes)
- **`13` (`wall`, `intrados`)** — lower airfoil wall (`678` faces, `679` nodes)
- `14` (`pressure-far-field`, `far_field`) — outer C-grid boundary (`2,858` faces, not a wall)

Therefore, `SV_WALL_DIST` measures distance strictly to the NACA 0012 airfoil walls (`extrados` + `intrados`); **no other walls exist** in the domain.

### Recalculated `SV_WALL_DIST` Summary (`593,208` Cells)
- **Count:** `593,208` (`float64`, `0` NaN, `0` Inf, `0` non-positive)
- **Minimum:** `1.776288e-10 m`
- **Median:** `6.873683e-02 m`
- **Mean:** `5.190595 m`
- **Maximum:** `90.055072 m`
*(Matches previously reported baseline statistics.)*

---

## 3. Airfoil Wall Geometry Reconstruction

All **`1,356` linear wall segments** (`678` from `extrados` + `678` from `intrados`) were reconstructed directly from `.cas` node coordinates (`section 3010`) and face connectivity (`section 3013`) without substituting an idealized analytical NACA 0012 formula:

- **`extrados` (Zone `12`):** `678` faces, `679` nodes, segment lengths `[2.175e-05, 1.406e-03] m`, `X ∈ [0.0, 0.4349999955] m`, `Y ∈ [0.0, 0.02587549] m`.
- **`intrados` (Zone `13`):** `678` faces, `679` nodes, segment lengths `[2.175e-05, 1.412e-03] m`, `X ∈ [0.0, 0.4349999955] m`, `Y ∈ [-0.02587557, 6.367e-10] m`.
- **Leading & Trailing Edge Representation:** Both zones meet cleanly at leading edge `(0.0, 0.0) m` and share a closed/sharp trailing edge at `(0.4349999955195, 6.3666992283e-10) m` (zero blunt trailing-edge thickness).

---

## 4. Geometric Distance Calculation & Algorithm Verification

For each cell centroid $P \in \mathbb{R}^2$ (`SV_CENTROID_SLIDE`), exact point-to-segment distance was evaluated over $\mathcal{W} = \mathcal{W}_{\text{extrados}} \cup \mathcal{W}_{\text{intrados}}$:
$$d_{\text{geom}}(P) = \min_{S \in \mathcal{W}} \operatorname{dist}(P, S), \qquad t = \operatorname{clip}\left(\frac{(P - A)\cdot(B - A)}{\|B - A\|^2},\ 0,\ 1\right)$$

- **Spatial-Search Method:** Built a `scipy.spatial.cKDTree` over all `1,356` segment midpoints $\mathbf{m}_k$, queried $K = 16$ nearest midpoints for a tight upper bound $d_{\text{ub}}(P)$, and enforced the triangle-inequality exactness certificate $\|\mathbf{m}_j - P\| \le d_{\text{ub}}(P) + h_{\max}$ via `query_ball_point` (plus vectorized exact refinement for outer cells where the search ball spans the chord).
- **Implementation Unit Tests:**
  - Analytical test geometries (horizontal, vertical, diagonal, endpoint, on-segment): **`max_err = 1.11e-16 m`**.
  - Brute-force exact comparison across `2,000` stratified real CFD cells (`1,000` nearest-wall + `1,000` random): **`max |d_kdtree - d_bruteforce| = 0.0 m`** (exact).

---

## 5. Global Comparison Statistics (`593,208` Cells)

Defining $e_{\text{abs}} = |d_{\text{Fluent}} - d_{\text{geom}}|$ and $e_{\text{rel}} = |d_{\text{Fluent}} - d_{\text{geom}}| / \max(d_{\text{Fluent}}, 10^{-12}\ \text{m})$:

| Metric | All Cells (`593,208`) | Safe Nonzero $d_{\text{Fluent}} \ge 1\,\mu\text{m}$ (`584,436`) | Sub-Micron $d_{\text{Fluent}} < 1\,\mu\text{m}$ (`8,772`) |
|---|---:|---:|---:|
| $d_{\text{Fluent}}$ range [m] | `[1.776e-10, 90.0551]` | `[1.000e-06, 90.0551]` | `[1.776e-10, 9.999e-07]` |
| $d_{\text{geom}}$ range [m] | `[6.817e-10, 90.0551]` | `[9.988e-07, 90.0551]` | `[6.817e-10, 1.002e-06]` |
| **Mean abs error** [m] | `1.592e-07` | `1.615e-07` | `1.489e-10` |
| **Median abs error** [m] | `4.393e-09` | `4.773e-09` | `3.477e-11` |
| **95th pct abs error** [m] | `9.856e-07` | `9.984e-07` | `6.749e-10` |
| **99th pct abs error** [m] | `2.573e-06` | `2.588e-06` | `1.299e-09` |
| **Max abs error** [m] | `8.460e-06` | `8.460e-06` | `2.859e-09` |
| **Mean rel error** [-] | `6.381e-05` | `5.446e-06` | `3.952e-03` |
| **Median rel error** [-] | `5.858e-08` | `5.710e-08` | `2.470e-04` |
| **95th pct rel error** [-] | `2.101e-05` | `1.458e-05` | `1.119e-02` |
| **99th pct rel error** [-] | `3.070e-04` | `1.119e-04` | `6.605e-02` |
| **Max rel error** [-] | `3.160` | `3.106e-03` (`0.31%`) | `3.160` |
| **Pearson correlation $r$** | `0.999999999999999` | `0.999999999999995` | `0.999999432115403` |

---

## 6. Region-Wise Error Analysis

Clear geometric/physical thresholds ($c = 0.435\ \text{m}$, $V_{\text{ref}} = 102.0225\ \text{m/s}$):

| Region & Explicit Threshold | Cell Count | Median $e_{\text{abs}}$ [m] | P95 $e_{\text{abs}}$ [m] | Max $e_{\text{abs}}$ [m] | Median $e_{\text{rel}}$ | Max $e_{\text{rel}}$ | Pearson $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Near-wall** ($d < 1\ \text{mm}$) | `120,013` | `5.501e-10` | `2.486e-09` | `2.171e-08` | `4.651e-06` | `3.160` | `0.999999999981` |
| **Boundary layer** ($1\ \text{mm} \le d < 0.1c = 43.5\ \text{mm}$) | `154,689` | `1.180e-09` | `1.363e-08` | `2.292e-08` | `1.351e-07` | `2.012e-05` | `1.000000000000` |
| **Outer flow** ($d \ge 0.1c$) | `318,506` | `4.062e-08` | `1.580e-06` | `8.460e-06` | `3.121e-08` | `5.703e-07` | `1.000000000000` |
| **Wake** ($c < x \le 5c$, $y \in [-0.25c, 0.8c]$, $\|V\| < 0.95V_{\text{ref}}$) | `80,147` | `8.911e-09` | `3.407e-08` | `2.284e-07` | `1.641e-07` | `9.041e-04` | `0.999999999998` |
| **Trailing edge** ($\sqrt{(x-c)^2 + y^2} < 0.05c$) | `69,894` | `1.791e-09` | `1.629e-08` | `2.209e-08` | `1.037e-06` | `3.106e-03` | `1.000000000000` |

### Explanation of Systematic Discrepancies
All observed differences are explained by **single-precision (`float32`) coordinate/distance rounding (`~1e-7`) inside Fluent's `wall-distance/method 2` computation** (combined with `SV_CENTROID_SLIDE` vs. internal cell-center representation):
1. **Far-field absolute peak (`8.460e-06 m`):** Occurs at `(x = 64.64 m, y = 11.50 m)` where $d = 65.23\ \text{m}$, giving $e_{\text{rel}} = 1.297 \times 10^{-7}$ — matching single-precision `float32` machine epsilon (`~1.19e-7`).
2. **Sub-micron relative peak (`3.160` at cell `557,928`):** Located on the lower surface first cell layer `(x = 0.00507 m, y = -0.00788 m)` where $d_{\text{Fluent}} = 1.776 \times 10^{-10}\ \text{m}$ (`0.18 nm`) and $d_{\text{geom}} = 7.389 \times 10^{-10}\ \text{m}$ (`0.74 nm`), giving $e_{\text{abs}} = 5.612 \times 10^{-10}\ \text{m}$ (`0.56 nm`). Because $|y| \approx 0.0079\ \text{m}$, single-precision coordinate rounding ($\sim 10^{-7} \times |y| \approx 8\times 10^{-10}\ \text{m}$) is comparable to the sub-nanometer first-cell height, inflating $e_{\text{abs}} / d_{\text{Fluent}}$ without indicating a geometric defect.

---

## 7. Verification Plots & Limitations

Saved in `results/verification/wall_distance/` (explicitly labeled as wall-distance verification plots, not original Fluent contours; existing EDA figures were not modified):

1. [01_fluent_vs_geom_wall_distance.png](../results/verification/wall_distance/01_fluent_vs_geom_wall_distance.png) — Log-log scatter of `SV_WALL_DIST` vs. $d_{\text{geom}}$ (`65,000` stratified cells).
2. [02_absolute_error_distribution.png](../results/verification/wall_distance/02_absolute_error_distribution.png) — Log-count histogram of $\log_{10}(e_{\text{abs}})$ across all `593,208` cells.
3. [03_relative_error_distribution.png](../results/verification/wall_distance/03_relative_error_distribution.png) — Relative error histogram separating $d \ge 1\,\mu\text{m}$ vs. $d < 1\,\mu\text{m}$.
4. [04_spatial_error_map.png](../results/verification/wall_distance/04_spatial_error_map.png) — Cell-centroid scatter maps of $\log_{10}(e_{\text{abs}})$ and $\log_{10}(e_{\text{rel}})$ around the airfoil.
5. [05_near_wall_error_distribution.png](../results/verification/wall_distance/05_near_wall_error_distribution.png) — Error scaling vs. distance inside $d < 1\ \text{mm}$.
6. [06_trailing_edge_comparison.png](../results/verification/wall_distance/06_trailing_edge_comparison.png) — Actual trailing-edge wall segments and error map for $r < 0.05c$.

**Visualization Limitations:** Plots `01` and `05` subsample `65,000` / `40,000` points for readable scatter rendering while all reported metrics use 100% (`593,208`) of cells; spatial maps (`04`, `06`) show cell-centroid point scatter rather than Fluent cell polygons.

---

## 8. Overall Verdict

**VERDICT: PASS**

`SV_WALL_DIST` matches exact 2D Euclidean distance to the reconstructed NACA 0012 computational wall (`extrados` + `intrados`) across all `593,208` cells with Pearson $r = 0.999999999999999$, median absolute error `4.393e-09 m` (`4.39 nm`), and median relative error `5.858e-08` (`max rel err = 0.31%` across all `584,436` cells with $d \ge 1\,\mu\text{m}$).

---

## 9. Recommended Wall-Distance Implementation for Future PINN

1. **Precompute Exact Segment Distance at Collocation Points (in `float64`):** Use the verified `cKDTree` + exact point-to-segment distance function over the `1,356` `.cas` wall segments (or exported wall segment coordinates) when generating collocation batches, then pass $d(x, y)$ as an exact precomputed tensor alongside $(x, y)$.
2. **Preserve `float64` Precision for Coordinates & Distance:** Because near-wall cells sit down to $d \sim 10^{-10}\ \text{m}$, computing $d(x, y)$ in `float32` introduces $\sim 10^{-9}\ \text{m}$ cancellation noise (which matches the exact sub-micron `float32` rounding observed in `SV_WALL_DIST`). Always compute `d_geom` in `float64` before casting/normalizing.
3. **Near-Wall SA Guard:** Combine exact $d(x, y)$ with a wall-vanishing $\tilde{\nu}$ ansatz or minimum collocation wall offset if needed so $(\tilde{\nu}/d)^2$ remains well-conditioned near $d \sim 10^{-10}\ \text{m}$.

---

## 10. Unresolved Discrepancies

- None affecting modeling accuracy. The sub-micron relative spike (`3.160` at $d = 1.78 \times 10^{-10}\ \text{m}$) corresponds to only `0.56 nm` absolute difference consistent with `float32` coordinate rounding in Fluent's internal `wall-distance/method 2`, and is completely avoided in PyTorch by computing $d_{\text{geom}}$ in `float64`.
