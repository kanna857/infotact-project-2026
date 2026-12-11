# AeroTwin – PINN Mathematical Formulation (2D Steady Compressible RANS + SA)

> **Status:** Mathematical design specification only. No PINN model or training has been implemented yet.  
> **Governing Reference:** [governing_equations.md](../research/governing_equations.md) and [boundary_conditions.md](../research/boundary_conditions.md).

---

## 1. Non-Dimensionalization Basis

To avoid severe numerical ill-conditioning across SI scales ($x \in [-65, +65]\ \text{m}$, $p \sim 10^5\ \text{Pa}$, $T \sim 288\ \text{K}$, $\tilde{\nu} \sim 10^{-4}\ \text{m}^2/\text{s}$), all coordinates and field variables are non-dimensionalized using verified `.cas` reference scales:

- Length scale: $L_{\text{ref}} = c = 0.435\ \text{m}$
- Velocity scale: $V_{\text{ref}} = 102.0225\ \text{m/s}$
- Density scale: $\rho_{\text{ref}} = 1.22570\ \text{kg/m}^3$
- Temperature scale: $T_{\text{ref}} = 288.0\ \text{K}$
- Dynamic pressure / momentum-flux scale: $p_{\text{scale}} = \rho_{\text{ref}} V_{\text{ref}}^2 \approx 12,757.8\ \text{Pa}$ (or $p_{\text{ref}} = 101,325\ \text{Pa}$ for EOS; notice $\frac{p_{\text{ref}}}{\rho_{\text{ref}} V_{\text{ref}}^2} = \frac{1}{\gamma M_\infty^2} \approx 7.94$)
- Viscosity scale: $\mu_{\text{ref}} = 1.7894 \times 10^{-5}\ \text{Pa}\cdot\text{s}$, giving chord Reynolds number:
  $$\text{Re}_c = \frac{\rho_{\text{ref}} V_{\text{ref}} c}{\mu_{\text{ref}}} \approx 3.04 \times 10^6$$
- Kinematic viscosity scale: $\nu_{\text{ref}} = \mu_{\text{ref}} / \rho_{\text{ref}} \approx 1.460 \times 10^{-5}\ \text{m}^2/\text{s}$

Dimensionless coordinates and variables (denoted with $*$):
$$x^* = \frac{x}{c}, \quad y^* = \frac{y}{c}, \quad u^* = \frac{u}{V_{\text{ref}}}, \quad v^* = \frac{v}{V_{\text{ref}}}, \quad \rho^* = \frac{\rho}{\rho_{\text{ref}}}, \quad p^* = \frac{p}{\rho_{\text{ref}} V_{\text{ref}}^2}, \quad T^* = \frac{T}{T_{\text{ref}}}, \quad \tilde{\nu}^* = \frac{\tilde{\nu}}{\nu_{\text{ref}}}$$

*(Note: Chain rule links spatial derivatives directly: $\frac{\partial}{\partial x} = \frac{1}{c}\frac{\partial}{\partial x^*}$, $\frac{\partial}{\partial y} = \frac{1}{c}\frac{\partial}{\partial y^*}$.)*

---

## 2. Neural Network Inputs and Outputs

### 2.1 Inputs
- **Baseline (single-condition $M_\infty = 0.3, \alpha = 10^\circ$):**
  $$\mathbf{z}_{\text{in}} = (x^*, y^*) \in \mathbb{R}^2$$
  *(Optional input encoding: Because the domain spans $x^*, y^* \in [-150, +150]$ while boundary layers sit at $d^* \sim 10^{-9}\text{–}10^{-2}$, an optional multi-scale coordinate transform or Fourier feature / log-polar radial feature embedding around the airfoil can be evaluated during architecture ablation, while keeping raw $(x^*, y^*)$ differentiable with respect to $(x, y)$.)*
- **Future Parameterized 2D / 3D Extension:**
  - Parameterized 2D: $(x^*, y^*, M_\infty, \alpha)$ (requires additional CFD runs beyond the single $M=0.3, \alpha=10^\circ$ dataset).
  - 3D finite-span wing: $(x^*, y^*, z^*, M_\infty, \alpha)$ with spanwise velocity $w^*$ added to outputs.

### 2.2 Outputs & Algebraic State Closure
The network $\mathcal{N}_\theta : \mathbb{R}^2 \to \mathbb{R}^5$ predicts the **5 independent primitive/turbulence fields**:
$$\hat{\mathbf{q}}(x^*, y^*) = \big(\hat{u}^*,\ \hat{v}^*,\ \hat{p}^*,\ \hat{T}^*,\ \hat{\tilde{\nu}}^*\big)$$

**Positivity & Physical Bounds Enforcement:**
- Pressure, temperature, and $\tilde{\nu}$ must remain strictly positive/non-negative so $\rho > 0$, $a = \sqrt{\gamma p / \rho} \in \mathbb{R}$, and $\mu_{\text{lam}}(T)$ / $f_{v1}(\chi)$ cannot blow up or produce `NaN`:
  - $\hat{p}^* = \text{softplus}(\eta_p) + \epsilon_p$ (or centered around $p_\infty^*$ with positive lower bound)
  - $\hat{T}^* = \text{softplus}(\eta_T) + \epsilon_T$
  - $\hat{\tilde{\nu}}^* = \text{softplus}(\eta_\nu)$ (or smooth non-negative mapping allowing $\tilde{\nu} \to 0$ cleanly at walls)

**Why $\rho$ is NOT predicted as a 6th independent output:**  
Instead of predicting $\hat{\rho}$ separately and adding an algebraic EOS penalty, we enforce the Ideal Gas Equation of State **exactly by construction**:
$$\hat{\rho} = \frac{\hat{p}}{R \hat{T}} \qquad \left(\text{dimensionless: } \hat{\rho}^* = \gamma M_\infty^2 \frac{\hat{p}^*}{\hat{T}^*}\right)$$
This eliminates EOS inconsistency and reduces the output dimension from 6 to 5.

**Derived Constitutive Fields (computed inside the PyTorch computation graph):**
1. **Laminar viscosity** (Sutherland's law):
   $$\hat{\mu}_{\text{lam}}(\hat{T}) = \mu_0 \left(\frac{\hat{T}}{T_0}\right)^{3/2} \frac{T_0 + S}{\hat{T} + S}$$
2. **Turbulent eddy viscosity** (Spalart–Allmaras):
   $$\hat{\chi} = \frac{\hat{\rho}\hat{\tilde{\nu}}}{\hat{\mu}_{\text{lam}}}, \qquad f_{v1}(\hat{\chi}) = \frac{\hat{\chi}^3}{\hat{\chi}^3 + C_{v1}^3}, \qquad \hat{\mu}_t = \hat{\rho}\hat{\tilde{\nu}} f_{v1}(\hat{\chi})$$
3. **Effective viscosity and conductivity:**
   $$\hat{\mu}_{\text{eff}} = \hat{\mu}_{\text{lam}} + \hat{\mu}_t, \qquad \hat{k}_{\text{eff}} = k_{\text{lam}} + \frac{c_p \hat{\mu}_t}{\text{Pr}_t}$$
4. **Wall distance $d(x, y)$:** Required by the SA production ($\tilde{S}$) and destruction ($Y_\nu$) terms. Computed geometrically as exact minimum Euclidean distance to the NACA 0012 surface segments (`extrados` + `intrados`, precomputed at collocation points and validated against `SV_WALL_DIST` in `.dat`).

---

## 3. Automatic Differentiation (AD) Requirements

1. **First-Order Spatial Derivatives** (via `torch.autograd.grad(..., create_graph=True)`):
   - Velocity gradients: $\frac{\partial \hat{u}}{\partial x}, \frac{\partial \hat{u}}{\partial y}, \frac{\partial \hat{v}}{\partial x}, \frac{\partial \hat{v}}{\partial y}$ (needed for continuity, vorticity $\Omega = |\partial_x v - \partial_y u|$, viscous stresses $\tau_{ij}^{\text{eff}}$, and dissipation $\Phi_{\text{eff}}$).
   - Thermodynamic & turbulence gradients: $\frac{\partial \hat{p}}{\partial x}, \frac{\partial \hat{p}}{\partial y}, \frac{\partial \hat{T}}{\partial x}, \frac{\partial \hat{T}}{\partial y}, \frac{\partial \hat{\tilde{\nu}}}{\partial x}, \frac{\partial \hat{\tilde{\nu}}}{\partial y}$ (and derived $\frac{\partial \hat{\rho}}{\partial x}, \frac{\partial \hat{\rho}}{\partial y}$).
   - Wall-normal derivatives on $\Gamma_{\text{wall}}$: $\nabla \hat{T} \cdot \mathbf{n}$ for the adiabatic thermal BC.
2. **Second-Order / Flux-Divergence Derivatives (Flux-First AD):**
   - Rather than computing full second-order Hessians of $(u, v, T, \tilde{\nu})$ separately and applying the product rule to $\nabla \mu_{\text{eff}}$ and $\nabla k_{\text{eff}}$ by hand, **flux-first AD** constructs the first-order flux vectors inside the autograd graph:
     - Continuity flux: $\mathbf{F}_c = (\hat{\rho}\hat{u},\ \hat{\rho}\hat{v})$
     - X-momentum total flux: $\mathbf{F}_{mx} = (\hat{\rho}\hat{u}^2 + \hat{p} - \hat{\tau}_{xx}^{\text{eff}},\ \hat{\rho}\hat{u}\hat{v} - \hat{\tau}_{xy}^{\text{eff}})$
     - Y-momentum total flux: $\mathbf{F}_{my} = (\hat{\rho}\hat{u}\hat{v} - \hat{\tau}_{xy}^{\text{eff}},\ \hat{\rho}\hat{v}^2 + \hat{p} - \hat{\tau}_{yy}^{\text{eff}})$
     - Energy total flux: $\mathbf{F}_e = \big(\hat{\rho}\hat{u}\hat{H} - \hat{k}_{\text{eff}}\partial_x\hat{T} - \hat{u}\hat{\tau}_{xx}^{\text{eff}} - \hat{v}\hat{\tau}_{xy}^{\text{eff}},\ \hat{\rho}\hat{v}\hat{H} - \hat{k}_{\text{eff}}\partial_y\hat{T} - \hat{u}\hat{\tau}_{xy}^{\text{eff}} - \hat{v}\hat{\tau}_{yy}^{\text{eff}}\big)$
     - SA convective-diffusive flux: $\mathbf{F}_{\nu} = \big(\hat{\rho}\hat{u}\hat{\tilde{\nu}} - \frac{\hat{\mu}_{\text{lam}} + \hat{\rho}\hat{\tilde{\nu}}}{\sigma_{\tilde{\nu}}}\partial_x\hat{\tilde{\nu}},\ \hat{\rho}\hat{v}\hat{\tilde{\nu}} - \frac{\hat{\mu}_{\text{lam}} + \hat{\rho}\hat{\tilde{\nu}}}{\sigma_{\tilde{\nu}}}\partial_y\hat{\tilde{\nu}}\big)$
   - Differentiating each flux vector once via `autograd.grad` automatically accounts for spatial derivatives of $\hat{\mu}_{\text{eff}}$, $\hat{k}_{\text{eff}}$, and $\hat{\rho}$ while keeping the AD graph cleaner and less error-prone.
   - **Activation Function Requirement:** Smooth activations (`tanh`, `SiLU`/`Swish`, `GELU`, or `sin`) with continuous second derivatives (`C²`) are required; `ReLU` cannot be used because its second derivative is identically zero.

---

## 4. Governing Equation Residuals (Dimensionless Form)

Using dimensionless flux divergence $\nabla^* \cdot = c \nabla \cdot$:

1. **Continuity Residual ($\mathcal{R}_{\text{cont}}$):**
   $$\mathcal{R}_{\text{cont}} = \frac{\partial (\hat{\rho}^* \hat{u}^*)}{\partial x^*} + \frac{\partial (\hat{\rho}^* \hat{v}^*)}{\partial y^*}$$

2. **X-Momentum Residual ($\mathcal{R}_{\text{mom},x}$):**
   $$\mathcal{R}_{\text{mom},x} = \frac{\partial}{\partial x^*}\left( \hat{\rho}^* \hat{u}^{*2} + \hat{p}^* - \hat{\tau}_{xx}^{\text{eff}*} \right) + \frac{\partial}{\partial y^*}\left( \hat{\rho}^* \hat{u}^* \hat{v}^* - \hat{\tau}_{xy}^{\text{eff}*} \right)$$
   where $\hat{\tau}_{ij}^{\text{eff}*} = \frac{\hat{\mu}_{\text{eff}}}{\rho_{\text{ref}} V_{\text{ref}} c} \left( \partial_{j^*} \hat{u}_i^* + \partial_{i^*} \hat{u}_j^* - \frac{2}{3}(\nabla^* \cdot \hat{\mathbf{u}}^*)\delta_{ij} \right)$.

3. **Y-Momentum Residual ($\mathcal{R}_{\text{mom},y}$):**
   $$\mathcal{R}_{\text{mom},y} = \frac{\partial}{\partial x^*}\left( \hat{\rho}^* \hat{u}^* \hat{v}^* - \hat{\tau}_{xy}^{\text{eff}*} \right) + \frac{\partial}{\partial y^*}\left( \hat{\rho}^* \hat{v}^{*2} + \hat{p}^* - \hat{\tau}_{yy}^{\text{eff}*} \right)$$

4. **Total Energy Residual ($\mathcal{R}_{\text{energy}}$):**
   Scaling total enthalpy by $H_{\text{ref}} = c_p T_{\text{ref}}$ (or $V_{\text{ref}}^2$), conservative dimensionless energy residual is:
   $$\mathcal{R}_{\text{energy}} = \nabla^* \cdot \left( \hat{\rho}^* \hat{\mathbf{u}}^* \hat{H}^* - \frac{c}{\rho_{\text{ref}} V_{\text{ref}} H_{\text{ref}}} \left[ \hat{k}_{\text{eff}} \nabla \hat{T} + \hat{\boldsymbol{\tau}}^{\text{eff}} \cdot \hat{\mathbf{u}} \right] \right)$$
   *(Subject to pre-implementation verification on `.dat` comparing total-energy vs static-enthalpy residuals noted in [governing_equations.md](../research/governing_equations.md).)*

5. **Spalart–Allmaras Turbulence Residual ($\mathcal{R}_{\text{SA}}$):**
   Scaling $\tilde{\nu}$ by $\nu_{\text{ref}}$ and transport by $\rho_{\text{ref}} V_{\text{ref}} \nu_{\text{ref}} / c$:
   $$\mathcal{R}_{\text{SA}} = \frac{c}{\rho_{\text{ref}} V_{\text{ref}} \nu_{\text{ref}}} \left[ \nabla \cdot \left( \hat{\rho}\hat{\mathbf{u}}\hat{\tilde{\nu}} - \frac{\hat{\mu}_{\text{lam}} + \hat{\rho}\hat{\tilde{\nu}}}{\sigma_{\tilde{\nu}}} \nabla \hat{\tilde{\nu}} \right) - \frac{C_{b2}\hat{\rho}}{\sigma_{\tilde{\nu}}} |\nabla \hat{\tilde{\nu}}|^2 - C_{b1}\hat{\rho}\hat{\tilde{S}}\hat{\tilde{\nu}} + C_{w1}\hat{\rho}f_w \left(\frac{\hat{\tilde{\nu}}}{d}\right)^2 \right]$$

---

## 5. Boundary Condition & CFD Data Losses

### 5.1 Airfoil Wall Loss ($\Gamma_{\text{wall}} = \Gamma_{\text{extrados}} \cup \Gamma_{\text{intrados}}$)
Enforces no-slip velocity, zero $\tilde{\nu}$, and adiabatic thermal wall condition ($\nabla \hat{T} \cdot \mathbf{n} = 0$, verified against `.dat` `SV_HEAT_FLUX ≈ 0`):
$$\mathcal{L}_{\text{wall}} = \frac{1}{N_w} \sum_{i=1}^{N_w} \left[ \hat{u}_i^{*2} + \hat{v}_i^{*2} + \hat{\tilde{\nu}}_i^{*2} + \left( c\,\nabla \hat{T}_i^* \cdot \mathbf{n}_i \right)^2 \right]$$

### 5.2 Far-Field Boundary Loss ($\Gamma_{\text{far}} = \Gamma_{\text{in}} \cup \Gamma_{\text{out}}$)
- **Inflow boundary ($\mathbf{u}_\infty \cdot \mathbf{n}_{\text{out}} < 0$):** Dirichlet enforcement of verified freestream $(u_\infty^*, v_\infty^*, p_\infty^*, T_\infty^*, \tilde{\nu}_{\text{in}}^*)$ (with $\tilde{\nu}_{\text{in}}$ verified from `.dat` zone `14` inflow faces, `~4.79e-4 m²/s`).
- **Outflow boundary ($\mathbf{u}_\infty \cdot \mathbf{n}_{\text{out}} > 0$):** Do **not** hard-clamp wake variables to freestream; supervise with `.dat` zone `14` face data or impose far-field static pressure $p_\infty^*$ and weak zero-normal-gradient conditions for advected wake variables.

### 5.3 Hybrid CFD Reference Data Loss
Supervised on a training split of the `593,208` verified cell centroids from `datasets/processed/naca0012_cell_data.csv` (reserving spatial/random holdout validation & test sets):
$$\mathcal{L}_{\text{data}} = \frac{1}{N_d} \sum_{i=1}^{N_d} \left[ (\hat{u}_i^* - u_i^*)^2 + (\hat{v}_i^* - v_i^*)^2 + \left(\frac{\hat{p}_i - p_i}{q_{\text{ref}}}\right)^2 + \left(\frac{\hat{T}_i - T_i}{\Delta T_{\text{ref}}}\right)^2 + \left(\frac{\hat{\tilde{\nu}}_i - \tilde{\nu}_i}{\tilde{\nu}_{\text{scale}}}\right)^2 \right]$$
*(Optionally including $\mathcal{L}_{\mu_t}$ or derived $\rho^*$ monitoring to verify thermodynamic/turbulent consistency.)*
