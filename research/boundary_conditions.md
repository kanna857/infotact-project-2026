# AeroTwin – Boundary Conditions Analysis

> **Source Verification:** All boundary zones, parameter settings, and field statistics below are verified directly against `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (section `39`) and `datasets/processed/boundary_zone_summary.json` (extracted from `.dat`). No boundary values are invented.

---

## 1. Boundary Zone Inventory

The computational domain (`X, Y ∈ [-65.25, +65.25] m`, $150c$ far field around chord $c = 0.435\ \text{m}$) has one interior fluid cell zone (`10 fluid`, `593,208` cells), one interior face zone (`11 int_fluid`, `1,184,309` faces), and **three physical boundary zones**:

| Zone ID | Fluent Type | Name | Faces | Nodes | Geometric Role |
|---|---|---|---|---|---|
| `12` | `wall` | `extrados` | `678` | `679` | Upper NACA 0012 surface (`X ∈ [0, 0.435] m`, `Y ∈ [0, 0.02588] m`) |
| `13` | `wall` | `intrados` | `678` | `679` | Lower NACA 0012 surface (`X ∈ [0, 0.435] m`, `Y ∈ [-0.02588, 0] m`) |
| `14` | `pressure-far-field` | `far_field` | `2,858` | `2,858` | Outer C-grid boundary (`X, Y ∈ [-65.25, +65.25] m`) |

---

## 2. Far-Field Boundary (`zone 14: far_field`)

### 2.1 Fluent `.cas` Configuration & Physical Meaning
From section `39`:
- **Static pressure:** `(p (constant . 101325.))` $\implies p_\infty = 101,325\ \text{Pa}$ (`operating-pressure = 0 Pa`).
- **Mach number:** `(m (constant . 0.3))` $\implies M_\infty = 0.3$.
- **Static temperature:** `(t (constant . 288.))` $\implies T_\infty = 288.0\ \text{K}$.
- **Flow direction cosines:**
  - `ni = 0.984807753` ($= \cos 10^\circ$)
  - `nj = 0.173648178` ($= \sin 10^\circ$)
  - `nk = 0.0`
- **Corresponding freestream speed & velocity components:**
  $$a_\infty = \sqrt{\gamma R T_\infty} = \sqrt{1.4 \times 287.0379 \times 288.0} \approx 340.20\ \text{m/s}$$
  $$V_\infty = M_\infty a_\infty \approx 102.06\ \text{m/s} \quad (\text{.cas reference-velocity} = 102.0225\ \text{m/s})$$
  $$u_\infty = V_\infty \cos 10^\circ \approx 100.47\ \text{m/s}, \qquad v_\infty = V_\infty \sin 10^\circ \approx 17.72\ \text{m/s}$$
  *(Note: `.cas` lists `(far-field-sound-speed 340.)`, giving $0.3 \times 340 = 102.0\ \text{m/s}$, while `(reference-velocity 102.0225)` and `.dat` `far_field` faces show `SV_U` mean `100.4746 m/s`, `SV_V` mean `17.6886 m/s` $\implies |V| = 102.020\ \text{m/s}$.)*
- **Freestream density:** $\rho_\infty = p_\infty / (R T_\infty) \approx 1.2257\ \text{kg/m}^3$ (matches `.cas` `(reference-density 1.225701948)`).

### 2.2 Verification Against `.dat` `far_field` Face Values
`boundary_zone_summary.json` shows at zone `14` (`2,858` faces):
- `SV_P`: `101,207.25 – 101,337.58 Pa` (mean `101,323.01 Pa`)
- `SV_U`: `100.25 – 100.50 m/s` (mean `100.47 m/s`)
- `SV_V`: `17.55 – 17.72 m/s` (mean `17.69 m/s`)
- `SV_T`: `287.99 – 288.02 K` (mean `288.00 K`)

*Why are far-field face values slightly non-constant around $(p_\infty, u_\infty, v_\infty, T_\infty)$?* Because ANSYS Fluent's `pressure-far-field` BC is a **characteristic (Riemann invariant) non-reflecting boundary condition**: incoming Riemann invariants are fixed from freestream $(M_\infty, p_\infty, T_\infty, \alpha)$, while outgoing Riemann invariants are extrapolated from the interior! At $150c$, perturbations are tiny (`~0.01%–0.1%`).

---

## 3. Airfoil Wall Boundaries (`zone 12: extrados` & `zone 13: intrados`)

### 3.1 Velocity Boundary Condition (No-Slip Stationary Wall)
From `.cas` section `39`: `(motion-bc . 0)`, `(shear-bc . 0)`, `(moving? . #f)`, `(u (constant . 0))`, `(v (constant . 0))`.  
Verified in `.dat`: `SV_WALL_V = [0, 0, 0]` and `SV_FLUX = 0` on all `678 + 678 = 1,356` wall faces:
$$u(x, y) = 0, \qquad v(x, y) = 0 \qquad \forall (x, y) \in \Gamma_{\text{extrados}} \cup \Gamma_{\text{intrados}}$$

### 3.2 Thermal Boundary Condition (Adiabatic Wall — Important Verification!)
- `.cas` lists `(thermal-bc . 1)`, `(q (constant . 0))`, and `(t (constant . 300))`.
- In ANSYS Fluent Scheme, `thermal-bc = 1` specifies **Heat Flux ($q_w$)**, meaning `(q . 0)` is active (**adiabatic wall**) and `(t . 300)` is an inactive placeholder!
- **Confirmed directly in `.dat`:**
  - `SV_HEAT_FLUX` on `extrados` and `intrados` is $\in [-2.65\times 10^{-10}, +2.42\times 10^{-10}]\ \text{W/m}^2 \approx 0$.
  - Wall `SV_T` is **not** `300 K`; it varies naturally along the surface:
    - `extrados`: `286.12 – 292.78 K` (mean `291.90 K`)
    - `intrados`: `289.53 – 293.35 K` (mean `292.55 K`)
- **Mathematical form on $\Gamma_{\text{wall}}$:**
  $$q_w = -k_{\text{lam}} \frac{\partial T}{\partial n}\bigg|_{\text{wall}} = 0 \quad \Longleftrightarrow \quad \frac{\partial T}{\partial n}\bigg|_{\text{wall}} = 0$$
  *(Note: At the wall, $\mu_t = 0$ and $\tilde{\nu} = 0$, so $k_{\text{eff}} = k_{\text{lam}}$.)*

### 3.3 Wall Pressure Condition
Pressure is not prescribed via a Dirichlet BC on a solid wall in compressible viscous flow; rather, $\frac{\partial p}{\partial n}\big|_{\text{wall}}$ follows from the wall-normal momentum balance (nearly zero normal pressure gradient inside thin boundary layers, or balanced by surface curvature/centrifugal acceleration at the leading edge).

---

## 4. Spalart–Allmaras Turbulence Boundary Conditions

### 4.1 Airfoil Walls (`extrados` & `intrados`)
- **`.dat` verified:** `SV_NUT = 0.0` identically across all `678` `extrados` faces and `678` `intrados` faces.
- **Mathematical BC:**
  $$\tilde{\nu}(x, y) = 0 \qquad \forall (x, y) \in \Gamma_{\text{extrados}} \cup \Gamma_{\text{intrados}}$$
  (Consistent with `.cas`: `(nut/wall-value? #t)`, `(nut/damping? #t)`, `(nut/enh-wall-treatment? #t)`.)

### 4.2 Far-Field Boundary (`far_field`, zone `14`) — Item Requiring Verification!
- **Observed in `.cas`:**
  - Zone `14` records `(ke-spec . 3)`, `(nut (constant . 0.0001))`, `(turb-intensity . 0.0009999999776482583)`, `(turb-viscosity-ratio . 10)`.
  - Section `37` also records `(nut/default 0.0004790715339902641)`.
- **Observed in `.dat`:**
  - On `far_field` (`zone 14`), `SV_NUT` ranges from **`0.0004790096` to `0.01483378 m²/s`** (mean `0.0007683 m²/s`), and far-field fluid cells have `nut ≈ 0.00047905 m²/s`, giving $\mu_t \approx 0.0005813\ \text{Pa}\cdot\text{s}$ ($\mu_t / \mu_{\text{lam}} \approx 32.5$), **not** `0.0001 m²/s`!
- **Explanation & Verification Needed:**
  - In Fluent's `pressure-far-field` BC with `ke-spec = 3` (Turbulent Viscosity Ratio) or modified $\tilde{\nu}$ specification, `0.00047907 m²/s` matches `nut/default` (which corresponds to $\chi = \tilde{\nu}/\nu \approx 32.8$, well within the classic Spalart–Allmaras ambient range, or computed from a specific viscosity ratio / length-scale setting), while at **outflow** faces on `far_field` (where the airfoil wake exits at $x = +65.25\ \text{m}$), Fluent extrapolates `SV_NUT` from the interior wake (explaining `SV_NUT max = 0.01483 m²/s` on `far_field` faces!).
  - **Action Before PINN Implementation:** Do **not** blindly enforce $\tilde{\nu} = 0.0001$ on all `far_field` faces! Instead, partition `far_field` into **inflow** ($\mathbf{u}_\infty \cdot \mathbf{n}_{\text{out}} < 0$, where $\tilde{\nu} \approx 4.7907 \times 10^{-4}\ \text{m}^2/\text{s}$ is observed in `.dat`) and **outflow** ($\mathbf{u}_\infty \cdot \mathbf{n}_{\text{out}} > 0$, zero normal gradient / data-supervised from `.dat` boundary faces), and verify Fluent's exact inflow/outflow face split directly on zone `14`.
