# AeroTwin M5 — Manufactured Solution Methodology for Aero-Thermal Coupling

**Module:** `src/coupling/manufactured_solutions.py`  
**Verification Engine:** Independent `SymPy` symbolic calculus (`float64` NumPy lambdification; zero PyTorch autograd used inside any reference oracle).

---

## 1. Verification Objectives

Because real 3D turbine conjugate heat transfer (CHT) datasets do not yet exist in the repository, M5 interface physics are verified mathematically via Method of Manufactured Solutions (MMS) across three independent scenarios:
1. **Planar 3D+t Conjugate Interface (Constant Conductivities, $k_f \neq k_s$):** Verifies temperature continuity, flux continuity across a $40\times$ conductivity jump ($k_f = 0.04$, $k_s = 1.60\ \mathrm{W/(m\cdot K)}$), non-adiabatic fluid-wall flux residual, and `float64` autograd precision.
2. **Tilted 3D+t Non-Axis-Aligned Interface with Spatially Varying Conductivities ($k_f(\mathbf{x}) \neq k_s(\mathbf{x})$):** Verifies oblique normal projection $\mathbf{n}_\Gamma = (1/3, -2/3, 2/3)$, opposing fluid/solid outward normal cross-checking ($\mathbf{n}_f \cdot \mathbf{n}_s = -1$), and non-constant conductivity chain-rule evaluation.
3. **Planar 2D Conjugate Interface ($y = 0$, $k_f = 0.03$, $k_s = 1.20$):** Verifies compatibility with 2D `(x, y)` aerodynamic coordinate conventions.

---

## 2. Analytical Construction

On a smooth interface $\phi(\mathbf{x}) = 0$ with unit normal $\mathbf{n}_\Gamma = \nabla \phi$ (`solid_to_fluid`), let $T_\Gamma$ and normal flux $g$ depend strictly on coordinates orthogonal to $\mathbf{n}_\Gamma$ and time $t$ (so $\nabla T_\Gamma \cdot \mathbf{n}_\Gamma \equiv 0$). Setting:
$$T_s(\mathbf{x}, t) = T_\Gamma - \frac{g}{k_s(\mathbf{x})}\phi(\mathbf{x}) + c_s \phi(\mathbf{x})^2, \qquad T_f(\mathbf{x}, t) = T_\Gamma - \frac{g}{k_f(\mathbf{x})}\phi(\mathbf{x}) + c_f \phi(\mathbf{x})^2$$
guarantees at $\phi = 0$:
1. $T_f|_{\Gamma} = T_\Gamma = T_s|_{\Gamma}$ (temperature continuity holds identically).
2. $\nabla T_s|_{\Gamma} \cdot \mathbf{n}_\Gamma = -g / k_s(\mathbf{x})$ and $\nabla T_f|_{\Gamma} \cdot \mathbf{n}_\Gamma = -g / k_f(\mathbf{x})$, so normal temperature gradients jump whenever $k_f \neq k_s$, yet normal heat fluxes satisfy:
   $$q_{f,n} = -k_f (\nabla T_f \cdot \mathbf{n}_\Gamma) = g = -k_s (\nabla T_s \cdot \mathbf{n}_\Gamma) = q_{s,n}$$

SymPy symbolically computes $\nabla T_f$, $\nabla T_s$, $q_{f,n}$, $q_{s,n}$, and verifies `sp.simplify((T_f - T_s)|_Gamma) == 0` and `sp.simplify((q_f_n - q_s_n)|_Gamma) == 0` using exact rational coefficients (`sp.Integer(0)`).

---

## 3. Numerical Precision & Sensitivity Checks

- **IEEE 754 `float64` Threshold:** PyTorch autograd residuals ($\mathcal{R}_T$, $\mathcal{R}_q$, $\mathcal{R}_{w,\mathrm{flux}}$) and normal flux comparisons against lambdified SymPy arrays must remain below `1e-12` max absolute error and `1e-12` relative $L_2$ error.
- **Controlled Perturbation & Orientation Sensitivity:**
  - Perturbing $T_f \to T_f + 2.5\ \mathrm{K}$ yields exact `mae_K == 2.5` (`< 1e-12` tolerance).
  - Supplying non-opposing normals to `verify_opposing_normals` raises `ValueError` immediately.
- **Scope Boundary:** Passing SymPy MMS establishes mathematical correctness of the differential, projection, and normalization operators only — it does **not** establish physical turbine CHT accuracy.
