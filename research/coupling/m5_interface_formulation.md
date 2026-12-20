# AeroTwin M5 — Fluid–Solid Interface Formulation & Sign Convention

**Module:** `src/coupling/`  
**Scope:** Mathematical formulation and software contracts for fluid–solid interface $\Gamma$ temperature continuity, conductive/turbulent heat-flux continuity, and non-adiabatic fluid-wall boundary conditions. Verified on SymPy `float64` manufactured solutions; physical turbine CHT validation remains pending external geometry, alloy, and CFD/CHT datasets.

---

## 1. Domain & Interface Geometry

Let $\Omega_{\mathrm{solid}} \subset \mathbb{R}^d$ ($d \in \{2, 3\}$) and $\Omega_{\mathrm{fluid}} \subset \mathbb{R}^d$ denote the solid blade interior and surrounding fluid domain sharing the fluid–solid interface $\Gamma = \partial \Omega_{\mathrm{solid}} \cap \partial \Omega_{\mathrm{fluid}}$.

### Canonical Interface Normal Convention (`solid_to_fluid`)
At every point $\mathbf{x} \in \Gamma$, we define a single canonical unit normal $\mathbf{n}_\Gamma(\mathbf{x})$ ($\|\mathbf{n}_\Gamma\|_2 = 1$) pointing **out of the solid domain into the fluid domain** (`normal_convention = "solid_to_fluid"`):
- On M3 solid surface meshes (`src/geometry/`), outward triangle normals $\mathbf{n}_{s,\mathrm{out}}$ align with $+\mathbf{n}_\Gamma$.
- On fluid-domain boundary meshes where outward normals $\mathbf{n}_{f,\mathrm{out}}$ point from the fluid into the solid wall, $\mathbf{n}_{f,\mathrm{out}} = -\mathbf{n}_\Gamma$.
- `verify_opposing_normals` enforces $\mathbf{n}_{f,\mathrm{out}} \cdot \mathbf{n}_{s,\mathrm{out}} \le -0.95$ and unit norm tolerance $\|\mathbf{n}\|_2 - 1 \le 10^{-6}$ prior to residual evaluation.

---

## 2. Governing Interface Equations

### 2.1 Temperature Continuity (`src/coupling/temperature_continuity.py`)
$$T_f(\mathbf{x}, t)\big|_{\Gamma} = T_s(\mathbf{x}, t)\big|_{\Gamma}, \qquad T_f, T_s > 0\ [\mathrm{K}]$$
Dimensional and normalized residuals:
$$\mathcal{R}_T = T_f - T_s\ [\mathrm{K}], \qquad \mathcal{R}_{T,\mathrm{norm}} = \frac{T_f - T_s}{\Delta T_{\mathrm{ref}}}$$

### 2.2 Heat-Flux Continuity (`src/coupling/heat_flux.py`, `src/coupling/coupling_residuals.py`)
By Fourier's law, the heat-flux vector in each medium is $\mathbf{q}'' = -k \nabla T\ [\mathrm{W/m^2}]$. Projecting both sides onto the **common** `solid_to_fluid` unit normal $\mathbf{n}_\Gamma$:
- **Solid-side normal flux** (positive when heat leaves solid into fluid):
  $$q_{s,n} = \mathbf{q}''_s \cdot \mathbf{n}_\Gamma = -k_s(\mathbf{x}, T_s)\,\big(\nabla T_s \cdot \mathbf{n}_\Gamma\big)$$
- **Fluid-side normal flux** (positive when heat enters fluid from solid):
  $$q_{f,n} = \mathbf{q}''_f \cdot \mathbf{n}_\Gamma = -k_{\mathrm{eff}}(\mathbf{x})\,\big(\nabla T_f \cdot \mathbf{n}_\Gamma\big)$$
  where $k_{\mathrm{eff}} = k_{\mathrm{lam}} + \frac{c_p \mu_t}{\mathrm{Pr}_t}$ reuses `effective_thermal_conductivity` (`src/physics/transport_properties.py`) when $(\mu_t, k_{\mathrm{lam}}, c_p, \mathrm{Pr}_t)$ are explicitly supplied, or an explicit `k_fluid` field/constant.

Conservation of energy across $\Gamma$ requires:
$$q_{f,n} = q_{s,n} \iff \mathbf{q}''_f \cdot \mathbf{n}_\Gamma = \mathbf{q}''_s \cdot \mathbf{n}_\Gamma$$
*(Equivalently, using domain-outward normals $\mathbf{n}_{s,\mathrm{out}} = +\mathbf{n}_\Gamma$ and $\mathbf{n}_{f,\mathrm{out}} = -\mathbf{n}_\Gamma$, $q_{\mathrm{out},s} + q_{\mathrm{out},f} = 0$.)*

Dimensional and normalized residuals:
$$\mathcal{R}_q = q_{f,n} - q_{s,n}\ [\mathrm{W/m^2}], \qquad \mathcal{R}_{q,\mathrm{norm}} = \frac{q_{f,n} - q_{s,n}}{q''_{\mathrm{ref}}}$$

### 2.3 Non-Adiabatic Fluid-Wall Heat-Transfer Interface (`non_adiabatic_fluid_wall_residual`)
Replaces the Stage 1 adiabatic assumption ($q_n = 0$) **only when required physical quantities are explicitly supplied**:
1. **Prescribed / Coupled Heat-Flux Mode (`q_target_W_m2`):**
   $$\mathcal{R}_{w,\mathrm{flux}} = -k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma) - q_{\mathrm{target},n} = 0$$
2. **Convective / Robin Fluid-Wall Mode (`h_conv_W_m2K`, `T_conv_ref_K`):**
   $$\mathcal{R}_{w,\mathrm{conv}} = -k_{\mathrm{eff}}(\nabla T_f \cdot \mathbf{n}_\Gamma) - h_{\mathrm{conv}}\,(T_f - T_{\mathrm{conv,ref}}) = 0$$
   Along canonical `solid_to_fluid` normal $\mathbf{n}_\Gamma$: $T_f > T_{\mathrm{conv,ref}}$ (hotter wall/solid) yields $q_{f,n} > 0$, while $T_{\mathrm{conv,ref}} > T_f$ (hotter fluid) yields $q_{f,n} < 0$. Along `fluid_outward_opposing` normal $\mathbf{n}_{f,\mathrm{out}} = -\mathbf{n}_\Gamma$, `-k_eff * (grad(T_f) . n_f_out) = h_conv * (T_conv_ref - T_f)` identically.

---

## 3. Differentiable Loss Assembly & Decoupling Guarantees

`CouplingLossEvaluator` (`src/coupling/coupling_losses.py`) forms:
$$\mathcal{L}_{\mathrm{coupling}} = w_T \mathrm{MSE}(\mathcal{R}_{T,\mathrm{norm}}) + w_q \mathrm{MSE}(\mathcal{R}_{q,\mathrm{norm}}) + w_w \mathrm{MSE}(\mathcal{R}_{w,\mathrm{norm}})$$
preserving PyTorch `autograd` graphs (`create_graph=True`) through both fluid and solid fields without altering `Stage1BaselinePINN`, `ThermalConductionPINN`, or M4 frontend/backend inference behavior.

---

## 4. Assumptions & Limitations

1. **Zero Interface Thickness / Perfect Thermal Contact:** Thermal contact resistance across $\Gamma$ is assumed zero ($T_f = T_s$); coating/TBC resistance is not modeled in this foundation.
2. **Fluid Energy & Turbulence Status:** On the 2D NACA 0012 baseline, fluid wall BC remains adiabatic, total energy remains `PROVISIONAL_ENERGY_FORMULATION`, and full SA transport remains `PROVISIONAL_INCONCLUSIVE`.
3. **Missing Physical Inputs:** Real turbine blade CAD, solid alloy $\rho_s, c_{p,s}, k_s(T)$, cooling-channel BCs, and 3D CHT validation data are absent and strictly rejected if omitted (`ValueError`).
