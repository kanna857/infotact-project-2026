# AeroTwin – Governing Equations (2D Steady Compressible RANS + Spalart–Allmaras)

> **Scope & Consistency:** All equations, constants, and constitutive laws below are derived for **2D steady, compressible, viscous, turbulent Reynolds-Averaged Navier–Stokes (RANS)** flow with the **energy equation enabled**, **ideal-gas air**, and the **Spalart–Allmaras (SA)** turbulence model, verified directly against `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`fluent16.2.0`) and `datasets/processed/naca0012_cell_data.csv`.  
> Do **not** substitute incompressible ($\nabla \cdot \mathbf{u} = 0$) or constant-viscosity laminar equations for this dataset: inspection shows $\rho \in [0.6801, 1.2816]\ \text{kg/m}^3$, $T \in [246.98, 293.35]\ \text{K}$, $\text{Ma}_{\max} = 0.9696$, and $\mu_t / \mu_{\text{lam}} > 10^3$.

---

## 1. Nomenclature and SI Units

Here $(u, v)$, $p$, $T$, $\rho$ represent Favre-averaged (density-weighted) / Reynolds-averaged steady RANS mean-flow quantities:

| Symbol | Meaning | Units (SI) | Source / Notes |
|---|---|---|---|
| $x, y$ | Cartesian spatial coordinates | $\text{m}$ | Chord $c = 0.435\ \text{m}$ (`SV_CENTROID_SLIDE`) |
| $u, v$ | Mean velocity components in $x, y$ | $\text{m/s}$ | `SV_U`, `SV_V` |
| $\mathbf{u} = (u, v)^T$ | 2D velocity vector | $\text{m/s}$ | — |
| $p$ | Mean static pressure (absolute) | $\text{Pa} = \text{kg}/(\text{m}\cdot\text{s}^2)$ | `SV_P` (`operating-pressure = 0 Pa`) |
| $\rho$ | Mean fluid density | $\text{kg/m}^3$ | `SV_DENSITY` |
| $T$ | Mean static temperature | $\text{K}$ | `SV_T` |
| $h = c_p T$ | Static sensible enthalpy | $\text{J/kg} = \text{m}^2/\text{s}^2$ | `SV_H` (`c_p = 1006.43 J/(kg·K)`) |
| $e = c_v T$ | Specific internal energy | $\text{J/kg}$ | $c_v = c_p - R$ |
| $E = e + \frac{1}{2}(u^2 + v^2)$ | Specific total energy | $\text{J/kg}$ | — |
| $H = h + \frac{1}{2}(u^2 + v^2)$ | Specific total enthalpy | $\text{J/kg}$ | $H = E + p/\rho$ |
| $R$ | Specific gas constant for air | $\text{J/(kg}\cdot\text{K)}$ | `287.0379` verified across all cells (`MW = 28.966`) |
| $\gamma$ | Ratio of specific heats | dimensionless | `1.4` (`reference-gamma`) |
| $\mu_{\text{lam}}$ | Molecular (laminar) dynamic viscosity | $\text{Pa}\cdot\text{s}$ | `SV_MU_LAM` (Sutherland's law) |
| $\mu_t$ | Turbulent eddy dynamic viscosity | $\text{Pa}\cdot\text{s}$ | `SV_MU_T` (Spalart–Allmaras closure) |
| $\mu_{\text{eff}}$ | Effective dynamic viscosity | $\text{Pa}\cdot\text{s}$ | $\mu_{\text{eff}} = \mu_{\text{lam}} + \mu_t$ |
| $\nu = \mu_{\text{lam}}/\rho$ | Molecular kinematic viscosity | $\text{m}^2/\text{s}$ | — |
| $\tilde{\nu}$ | SA modified turbulent kinematic viscosity | $\text{m}^2/\text{s}$ | `SV_NUT` |
| $d$ | Minimum distance to nearest airfoil wall | $\text{m}$ | `SV_WALL_DIST` |
| $k_{\text{lam}}$ | Molecular thermal conductivity | $\text{W/(m}\cdot\text{K)}$ | `0.0242` (`materials -> air` in `.cas`) |
| $\text{Pr}_t$ | Turbulent Prandtl number | dimensionless | `0.85` (`keprt = 0.85`, `wallprt = 0.85` in `.cas`) |

---

## 2. Conservative vs. Primitive Formulations

For steady compressible RANS ($\partial / \partial t = 0$):
- **Conservative (divergence) form** expresses fluxes of conserved densities $\mathbf{U} = [\rho,\ \rho u,\ \rho v,\ \rho E]^T$ as $\nabla \cdot \mathbf{F}_{\text{inv}}(\mathbf{U}) = \nabla \cdot \mathbf{F}_{\text{visc}}(\mathbf{U}, \nabla \mathbf{U})$. This is the natural finite-volume form solved by ANSYS Fluent (`(energy/conservative-form? #t)`) and preserves conservation across steep gradients/compression.
- **Primitive (non-conservative) expanded form** applies the product rule using $\nabla \cdot (\rho \mathbf{u}) = 0$ so derivatives act directly on NN primitive outputs $(u, v, p, T)$. Both forms are mathematically equivalent for smooth steady solutions, though conservative residuals are preferred near steep gradients (leading-edge suction peak, $\text{Ma}_{\max} = 0.9696$).

---

## 3. Governing Conservation Equations (2D Steady)

### 3.1 Compressible Continuity Equation

**Conservative form:**
$$\frac{\partial (\rho u)}{\partial x} + \frac{\partial (\rho v)}{\partial y} = 0$$

**Primitive expansion:**
$$\rho \left( \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} \right) + u \frac{\partial \rho}{\partial x} + v \frac{\partial \rho}{\partial y} = 0$$

- **Assumptions:** Single-phase continuum, steady mean flow ($\partial \rho / \partial t = 0$), zero mass sources.

### 3.2 Compressible X-Momentum Equation

**Conservative form:**
$$\frac{\partial (\rho u^2 + p)}{\partial x} + \frac{\partial (\rho u v)}{\partial y} = \frac{\partial \tau_{xx}^{\text{eff}}}{\partial x} + \frac{\partial \tau_{xy}^{\text{eff}}}{\partial y}$$

**Primitive form (using continuity $\nabla \cdot (\rho \mathbf{u}) = 0$):**
$$\rho \left( u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y} \right) = -\frac{\partial p}{\partial x} + \frac{\partial \tau_{xx}^{\text{eff}}}{\partial x} + \frac{\partial \tau_{xy}^{\text{eff}}}{\partial y}$$

### 3.3 Compressible Y-Momentum Equation

**Conservative form:**
$$\frac{\partial (\rho u v)}{\partial x} + \frac{\partial (\rho v^2 + p)}{\partial y} = \frac{\partial \tau_{xy}^{\text{eff}}}{\partial x} + \frac{\partial \tau_{yy}^{\text{eff}}}{\partial y}$$

**Primitive form:**
$$\rho \left( u \frac{\partial v}{\partial x} + v \frac{\partial v}{\partial y} \right) = -\frac{\partial p}{\partial y} + \frac{\partial \tau_{xy}^{\text{eff}}}{\partial x} + \frac{\partial \tau_{yy}^{\text{eff}}}{\partial y}$$

- **Assumptions:** Zero body forces (`SV_BF_V = [0, 0]` verified in `.dat`), 2D planar flow ($w = 0, \partial/\partial z = 0$), Boussinesq eddy-viscosity hypothesis for Reynolds stresses.

### 3.4 Total Energy Equation

**Conservative total-energy / total-enthalpy form:**
$$\frac{\partial}{\partial x} \left[ \rho u H \right] + \frac{\partial}{\partial y} \left[ \rho v H \right] = \frac{\partial}{\partial x} \left( k_{\text{eff}} \frac{\partial T}{\partial x} + u \tau_{xx}^{\text{eff}} + v \tau_{xy}^{\text{eff}} \right) + \frac{\partial}{\partial y} \left( k_{\text{eff}} \frac{\partial T}{\partial y} + u \tau_{xy}^{\text{eff}} + v \tau_{yy}^{\text{eff}} \right)$$

where total enthalpy is $H = c_p T + \frac{1}{2}(u^2 + v^2)$ and effective thermal conductivity is:
$$k_{\text{eff}} = k_{\text{lam}} + k_t = k_{\text{lam}} + \frac{c_p \mu_t}{\text{Pr}_t}$$

**Primitive temperature/enthalpy form (subtracting mechanical kinetic energy equation):**
$$\rho c_p \left( u \frac{\partial T}{\partial x} + v \frac{\partial T}{\partial y} \right) = u \frac{\partial p}{\partial x} + v \frac{\partial p}{\partial y} + \frac{\partial}{\partial x}\left( k_{\text{eff}} \frac{\partial T}{\partial x} \right) + \frac{\partial}{\partial y}\left( k_{\text{eff}} \frac{\partial T}{\partial y} \right) + \Phi_{\text{eff}}$$

where $\Phi_{\text{eff}} = \tau_{xx}^{\text{eff}} \frac{\partial u}{\partial x} + \tau_{yy}^{\text{eff}} \frac{\partial v}{\partial y} + \tau_{xy}^{\text{eff}} \left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right)$ is viscous dissipation (`(viscous-energy-dissipation? #t)` in `.cas`).

- **Fluent Configuration Notes:**
  - `.cas` shows `(rf-energy? . #t)`, `(energy/conservative-form? #t)`, `(viscous-energy-dissipation? #t)`, `(keprt 0.85)`, `(wallprt 0.85)`, and air `c_p = 1006.43 J/(kg·K)`, `k_lam = 0.0242 W/(m·K)`.
  - Verification from `.dat`: `SV_H` matches $c_p T$ (static enthalpy), while $c_p T + \frac{1}{2}(u^2 + v^2) \approx 295,056\text{–}295,223\ \text{J/kg}$ closely matches `(reference-enthalpy 295056.1359618185)` even in the `Ma = 0.9696` suction peak.
  - **Item requiring verification:** `.cas` lists `(energy/kinetic? #f)` and `(energy/pressure-work? #f)` (pressure-based coupled solver defaults in Fluent 16.2; in Fluent's pressure-based compressible ideal-gas formulation, pressure work / kinetic terms may still be handled internally depending on compressible flag vs explicit toggles). Checking the exact PDE residual of the total energy equation vs static enthalpy equation directly on the CFD grid (via finite-difference/gradient check) is recommended before locking the PINN energy loss term.

---

## 4. Thermodynamic State & Constitutive Relations

### 4.1 Ideal Gas Equation of State

$$p = \rho R T \quad \Longleftrightarrow \quad \rho = \frac{p}{R T}$$

- **Verification:** Across all `593,208` cells in `naca0012_cell_data.csv`, $p / (\rho T) = 287.0379\ \text{J/(kg}\cdot\text{K)}$ (`min = 287.0379`, `max = 287.0379`), matching dry air ($M_w = 28.966\ \text{kg/kmol}$).

### 4.2 Effective Viscous Stress Tensor

Under the Boussinesq eddy-viscosity approximation and Stokes' hypothesis ($\lambda = -\frac{2}{3}\mu_{\text{eff}}$, zero bulk viscosity) for 2D compressible flow:

$$\tau_{xx}^{\text{eff}} = \mu_{\text{eff}} \left( 2 \frac{\partial u}{\partial x} - \frac{2}{3} \left( \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} \right) \right) = \frac{2}{3}\mu_{\text{eff}}\left( 2\frac{\partial u}{\partial x} - \frac{\partial v}{\partial y} \right)$$

$$\tau_{yy}^{\text{eff}} = \mu_{\text{eff}} \left( 2 \frac{\partial v}{\partial y} - \frac{2}{3} \left( \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} \right) \right) = \frac{2}{3}\mu_{\text{eff}}\left( 2\frac{\partial v}{\partial y} - \frac{\partial u}{\partial x} \right)$$

$$\tau_{xy}^{\text{eff}} = \tau_{yx}^{\text{eff}} = \mu_{\text{eff}} \left( \frac{\partial u}{\partial y} + \frac{\partial v}{\partial x} \right)$$

- **Compressibility Note:** Unlike incompressible Navier–Stokes, $\nabla \cdot \mathbf{u} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} \ne 0$, so the $-\frac{2}{3}\mu_{\text{eff}}(\nabla \cdot \mathbf{u})\mathbf{I}$ dilatation term is retained, and $\mu_{\text{eff}}(x, y)$ varies spatially so $\nabla \cdot \boldsymbol{\tau}^{\text{eff}}$ differentiates $\mu_{\text{eff}}$ as well as velocity gradients.
- *(Note: The $-\frac{2}{3}\rho k \mathbf{I}$ isotropic Reynolds stress term does not appear explicitly because Spalart–Allmaras is a one-equation $\tilde{\nu}$ model without turbulent kinetic energy $k$.)*

### 4.3 Effective Viscosity Formulation

$$\mu_{\text{eff}}(x, y) = \mu_{\text{lam}}(T) + \mu_t(\rho, \tilde{\nu}, \mu_{\text{lam}})$$

1. **Laminar Viscosity (Sutherland's Law, verified in `.cas` and `.dat`):**
   $$\mu_{\text{lam}}(T) = \mu_0 \left(\frac{T}{T_0}\right)^{3/2} \frac{T_0 + S}{T + S}$$
   with `.cas` constants $\mu_0 = 1.716 \times 10^{-5}\ \text{Pa}\cdot\text{s}$, $T_0 = 273.11\ \text{K}$, $S = 110.56\ \text{K}$.  
   *Verified against all `593,208` CSV cells: maximum relative difference $= 6.75 \times 10^{-8}$.*

2. **Turbulent Eddy Viscosity (Spalart–Allmaras Closure):**
   $$\mu_t = \rho \tilde{\nu} f_{v1}(\chi), \qquad \chi = \frac{\rho \tilde{\nu}}{\mu_{\text{lam}}} = \frac{\tilde{\nu}}{\nu}, \qquad f_{v1}(\chi) = \frac{\chi^3}{\chi^3 + C_{v1}^3}$$
   with `.cas` constant `nut-cv1 = 7.1`.  
   *Verified against all `593,208` CSV cells: maximum absolute difference $= 1.67 \times 10^{-16}\ \text{Pa}\cdot\text{s}$ (max relative error $3.15 \times 10^{-12}$ for $\mu_t > 10^{-10}$).*

---

## 5. Spalart–Allmaras Turbulence Transport Equation

The Spalart–Allmaras one-equation model transports the modified kinematic eddy viscosity $\tilde{\nu}$ (`SV_NUT`). In steady 2D form (neglecting trip term $f_{t2}$ as in standard fully turbulent Fluent SA):

### 5.1 Transport Equation

**Conservative / Fluent density-weighted form vs. standard kinematic form:**  
In compressible RANS solvers (such as Fluent's implementation of SA with variable $\rho$), the steady transport of $\tilde{\nu}$ takes the form:

$$\frac{\partial (\rho u \tilde{\nu})}{\partial x} + \frac{\partial (\rho v \tilde{\nu})}{\partial y} = G_{\nu} + \frac{1}{\sigma_{\tilde{\nu}}} \left[ \frac{\partial}{\partial x}\left( (\mu_{\text{lam}} + \rho \tilde{\nu}) \frac{\partial \tilde{\nu}}{\partial x} \right) + \frac{\partial}{\partial y}\left( (\mu_{\text{lam}} + \rho \tilde{\nu}) \frac{\partial \tilde{\nu}}{\partial y} \right) + C_{b2} \rho \left( \left(\frac{\partial \tilde{\nu}}{\partial x}\right)^2 + \left(\frac{\partial \tilde{\nu}}{\partial y}\right)^2 \right) \right] - Y_{\nu}$$

where:
- **Production term:** $G_{\nu} = C_{b1} \rho \tilde{S} \tilde{\nu}$
- **Destruction term:** $Y_{\nu} = C_{w1} \rho f_w \left(\frac{\tilde{\nu}}{d}\right)^2$

*(Note: In the original incompressible kinematic formulation by Spalart & Allmaras (1992/1994), $\rho$ cancels out, leaving $\mathbf{u} \cdot \nabla \tilde{\nu} = C_{b1}\tilde{S}\tilde{\nu} + \frac{1}{\sigma_{\tilde{\nu}}}[\nabla \cdot ((\nu + \tilde{\nu})\nabla\tilde{\nu}) + C_{b2}|\nabla\tilde{\nu}|^2] - C_{w1} f_w (\tilde{\nu}/d)^2$. Because `.cas` couples variable $\rho$, the density-weighted form is written above; see Verification Item 1 below.)*

### 5.2 Closure Functions & Verified `.cas` Constants

- **Modified vorticity / strain measure** (`.cas` has `(nut-prod-modify? #f)`, indicating Fluent's standard **vorticity-based** production rather than the strain/vorticity blend):
  $$\Omega = \left| \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y} \right|, \qquad \tilde{S} = \Omega + \frac{\tilde{\nu}}{\kappa^2 d^2} f_{v2}$$
  *(With numerical positivity limiter $\tilde{S} \ge 0.3\Omega$ or clipping in Fluent to prevent negative $\tilde{S}$ — see Verification Item 2.)*
- **Damping & wall functions:**
  $$f_{v2} = 1 - \frac{\chi}{1 + \chi f_{v1}}, \qquad r = \min\left(\frac{\tilde{\nu}}{\tilde{S} \kappa^2 d^2},\ 10\right), \qquad g = r + C_{w2}(r^6 - r), \qquad f_w = g \left( \frac{1 + C_{w3}^6}{g^6 + C_{w3}^6} \right)^{1/6}$$
- **Model Constants (verified directly in `.cas` section `37`):**
  - $C_{b1} = 0.1355$ (`nut-cb1`)
  - $C_{b2} = 0.622$ (`nut-cb2`)
  - $\sigma_{\tilde{\nu}} = 0.667$ (`nut-prt`)
  - $C_{v1} = 7.1$ (`nut-cv1`)
  - $C_{w2} = 0.3$ (`nut-cw2`)
  - $C_{w3} = 2.0$ (`nut-cw3`)
  - $\kappa = 0.41$ (`nut-kappa`)
  - $C_{w1} = \frac{C_{b1}}{\kappa^2} + \frac{1 + C_{b2}}{\sigma_{\tilde{\nu}}} \approx 3.237$ (derived from the constants above; note $C_{w1}$ is not printed separately in `.cas` section `37`).

---

## 6. Items Requiring Further Verification Before Coding Loss Residuals

1. **Exact Fluent 16.2.0 Compressible SA Transport Variant:** Whether Fluent 16.2.0 transports $\rho\tilde{\nu}$ with $\nabla \cdot ((\mu_{\text{lam}} + \rho\tilde{\nu})\nabla\tilde{\nu})$ vs. kinematic $\mathbf{u}\cdot\nabla\tilde{\nu}$ with $\rho$-scaled gradients; this can be tested quantitatively on the `593,208`-cell CFD solution itself by computing discrete residuals of both candidate PDEs.
2. **SA $\tilde{S}$ Positivity Limiter & $f_{t2}$ Status:** Whether Fluent 16.2.0 applies `S_tilde >= 0.3 * Omega` (Allmaras 2012 limiter) and whether $f_{t2}$ is disabled when `(nut/damping? #t)` is set.
3. **Energy Equation Form in `.dat`:** `.cas` has `(energy/conservative-form? #t)` and `(viscous-energy-dissipation? #t)`, yet `(energy/kinetic? #f)` and `(energy/pressure-work? #f)`. Checking the residual of total-energy vs. static-enthalpy forms on the CFD dataset will confirm which form yields near-zero discrete residual.

---

## 7. Technical References

1. P. R. Spalart and S. R. Allmaras, *"A one-equation turbulence model for aerodynamic flows,"* AIAA Paper 92-0439 (1992); also *La Recherche Aérospatiale*, No. 1, pp. 5–21 (1994).
2. S. R. Allmaras, F. T. Johnson, and P. R. Spalart, *"Modifications and clarifications for the implementation of the Spalart–Allmaras turbulence model,"* ICCFD7-1902 (2012).
3. NASA Langley Turbulence Modeling Resource (TMR), *"The Spalart–Allmaras Turbulence Model"* (`turbmodels.larc.nasa.gov/spalart.html`).
4. J. D. Anderson, *Modern Compressible Flow: With Historical Perspective*, 3rd/4th ed., McGraw-Hill.
5. D. C. Wilcox, *Turbulence Modeling for CFD*, 3rd ed., DCW Industries (2006).
6. F. M. White, *Viscous Fluid Flow*, 3rd ed., McGraw-Hill.
7. ANSYS, Inc., *ANSYS Fluent Theory Guide* (Release 16.x), Chapters 1, 4, and 5 (Compressible Flow, Turbulence / Spalart–Allmaras, Energy Equation).
