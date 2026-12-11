# AeroTwin M2 — 3D Transient Thermal Conduction Problem Formulation

**Module:** `src/thermal/` (Independent Standalone Foundation)  
**Scope:** Mathematically verified 3D transient solid heat-conduction PINN engine on synthetic rectangular domains. No real turbine blade geometry or superalloy properties are claimed or invented.

---

## 1. Governing Heat Conduction Equation

For a 3D solid continuum $\Omega \subset \mathbb{R}^3$ over time $t \in [t_{\min}, t_{\max}]$, energy conservation gives:

$$\rho_s c_{p,s} \frac{\partial T}{\partial t} = \nabla \cdot \big(k_s(\mathbf{x}, T)\,\nabla T\big) + Q(\mathbf{x}, t)$$

Expanded explicitly in Cartesian coordinates $(x, y, z, t)$:

$$\rho_s c_{p,s} \frac{\partial T}{\partial t} = \frac{\partial}{\partial x}\!\left(k_s \frac{\partial T}{\partial x}\right) + \frac{\partial}{\partial y}\!\left(k_s \frac{\partial T}{\partial y}\right) + \frac{\partial}{\partial z}\!\left(k_s \frac{\partial T}{\partial z}\right) + Q$$

where:
- $T(x, y, z, t)$: Solid temperature $[\mathrm{K}]$ ($T > 0$)
- $\rho_s$: Solid density $[\mathrm{kg/m^3}]$ ($\rho_s > 0$)
- $c_{p,s}$: Solid specific heat capacity $[\mathrm{J/(kg\,K)}]$ ($c_{p,s} > 0$)
- $k_s$: Solid thermal conductivity $[\mathrm{W/(m\,K)}]$ ($k_s > k_{\min} > 0$)
- $Q$: Volumetric heat generation $[\mathrm{W/m^3}]$

**Constant vs. Varying Conductivity:** When $k_s$ is spatially varying or temperature-dependent, `heat_flux_divergence_3d` differentiates $(k_s \frac{\partial T}{\partial x_i})$ via PyTorch autograd (`create_graph=True`) rather than simplifying to $k_s \nabla^2 T$. When $k_s$ is constant, this reduces identically to $\rho_s c_{p,s} \frac{\partial T}{\partial t} = k_s \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2}\right) + Q$.

---

## 2. Physical Assumptions & Coordinate System

- **Domain (`ThermalDomainConfig`):** Rectangular box $\Omega = [x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}] \times [z_{\min}, z_{\max}]$ with six planar faces (`x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`) and outward unit normals $\mathbf{n} \in \{(\pm 1,0,0), (0,\pm 1,0), (0,0,\pm 1)\}$.
- **Assumptions:** Rigid, non-deforming, isotropic solid heat conduction; no thermal radiation or phase change; Fourier heat flux $\mathbf{q}'' = -k_s \nabla T$.
- **Input Coordinates:** Raw physical $(x, y, z, t)$ in SI units $([\mathrm{m}], [\mathrm{m}], [\mathrm{m}], [\mathrm{s}])$, affinely mapped inside `ThermalConductionPINN` to $[-1, 1]^4$.

---

## 3. Initial and Boundary Conditions

1. **Initial Condition (`initial_conditions.py`):**
   $$T(\mathbf{x}, t_{\min}) = T_0(\mathbf{x}), \qquad \mathcal{L}_{\mathrm{initial}} = \mathrm{MSE}\!\left(\frac{T_{\mathrm{pred}} - T_0}{\Delta T_{\mathrm{ref}}}\right)$$
2. **Dirichlet Condition (`boundary_conditions.py`):**
   $$T(\mathbf{x}, t) = T_D(\mathbf{x}, t), \qquad \mathcal{L}_{\mathrm{dirichlet}} = \mathrm{MSE}\!\left(\frac{T_{\mathrm{pred}} - T_D}{\Delta T_{\mathrm{ref}}}\right)$$
3. **Neumann Flux Condition (`boundary_conditions.py`):** With outward normal $\mathbf{n}$ and prescribed outward flux $q''_{\mathrm{out}}$ $[\mathrm{W/m^2}]$ (zero for adiabatic wall):
   $$-k_s (\nabla T \cdot \mathbf{n}) = q''_{\mathrm{out}}, \qquad \mathcal{L}_{\mathrm{neumann}} = \mathrm{MSE}\!\left(\frac{-k_s \nabla T_{\mathrm{pred}} \cdot \mathbf{n} - q''_{\mathrm{out}}}{q_{\mathrm{scale}}}\right)$$
4. **Robin Convective Cooling Condition (`boundary_conditions.py`):** With $h \ge 0$ $[\mathrm{W/(m^2\,K)}]$ and ambient/coolant $T_\infty$ $[\mathrm{K}]$:
   $$-k_s (\nabla T \cdot \mathbf{n}) = h\,(T - T_\infty), \qquad \mathcal{L}_{\mathrm{robin}} = \mathrm{MSE}\!\left(\frac{-k_s \nabla T_{\mathrm{pred}} \cdot \mathbf{n} - h\,(T_{\mathrm{pred}} - T_\infty)}{q_{\mathrm{scale}}}\right)$$

---

## 4. Material Configuration & Safeguards (`material_properties.py`)

`ThermalMaterialConfig` enforces explicit non-empty `material_name`, `source`, `is_synthetic`, `validation_status`, finite strictly positive $\rho_s, c_{p,s}, k_s$, and finite $Q$, `k_temp_coeff`, `k_ref_T_K`. Missing, `None`, `NaN`, or non-positive values raise `ValueError` immediately—no guessed turbine superalloy properties exist. Mathematical benchmarks use explicitly flagged `synthetic_benchmark_material(...)` (`SYNTHETIC_MATHEMATICAL_BENCHMARK_ONLY`).

---

## 5. Architecture, Residual Derivation & Nondimensionalization

- **PINN (`ThermalConductionPINN`):** Standalone MLP mapping `(x, y, z, t) -> [-1, 1]^4 -> Linear/Tanh|SiLU|GELU -> 1` with Xavier initialization, reproducible seed (`set_thermal_seed`), `float64` reference mode (optional `float32`), and Softplus positivity floor anchored cleanly at `T_ref_K`.
- **PDE Residual (`heat_equation.py`):**
  $$R_T = \rho_s c_{p,s} \frac{\partial T}{\partial t} - \nabla \cdot (k_s \nabla T) - Q \quad [\mathrm{W/m^3}]$$
- **Consistent Normalization (Avoiding Mixed Units):**
  - **PDE residual scale:** $R_{\mathrm{scale}} = \max\!\big(k_s \Delta T_{\mathrm{ref}}/L_{\mathrm{ref}}^2,\ \rho_s c_{p,s} \Delta T_{\mathrm{ref}}/t_{\mathrm{ref}},\ |Q|,\ 10^{-12}\big)\ [\mathrm{W/m^3}]$; $\mathcal{L}_{\mathrm{pde}} = \mathrm{MSE}(R_T / R_{\mathrm{scale}})$.
  - **Boundary flux scale:** $q_{\mathrm{scale}} = \max\!\big(k_s \Delta T_{\mathrm{ref}}/L_{\mathrm{ref}},\ h \Delta T_{\mathrm{ref}},\ 10^{-12}\big)\ [\mathrm{W/m^2}]$.
  - **Temperature scale:** $\Delta T_{\mathrm{ref}}\ [\mathrm{K}]$.

---

## 6. Analytical Benchmark

Implemented in `SeparableTransientBenchmark` and `build_sympy_separable_oracle`:
$$T(x, y, z, t) = T_{\mathrm{ref}} + A \sin\!\left(\frac{\pi (x - x_{\min})}{L_x}\right)\sin\!\left(\frac{\pi (y - y_{\min})}{L_y}\right)\sin\!\left(\frac{\pi (z - z_{\min})}{L_z}\right)\exp\big(-\lambda (t - t_{\min})\big)$$
with $Q = 0$ and exact decay rate:
$$\lambda = \frac{k_s}{\rho_s c_{p,s}}\left(\frac{\pi^2}{L_x^2} + \frac{\pi^2}{L_y^2} + \frac{\pi^2}{L_z^2}\right)$$
Complemented by `build_sympy_varying_k_oracle` for spatially varying $k(x, y, z)$ with nonzero $Q(x, y, z, t)$.
