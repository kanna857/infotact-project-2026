# AeroTwin M2 — Thermal Analytical Benchmark & SymPy Verification Methodology

**Module:** `src/thermal/evaluation/analytical_reference.py` & `src/thermal/data/synthetic_benchmarks.py`  
**Verification Engine:** Independent `SymPy 1.14.0` symbolic calculus (`float64` NumPy lambdification; zero PyTorch autograd used in the reference oracle).

---

## 1. Manufactured Solutions

### Benchmark 1 — Constant-Property Separable Transient Eigenmode ($Q = 0$)
On domain $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}] \times [z_{\min}, z_{\max}] \times [t_{\min}, t_{\max}]$ with lengths $(L_x, L_y, L_z)$:
$$T(x, y, z, t) = T_{\mathrm{ref}} + A \sin\!\left(\frac{\pi (x - x_{\min})}{L_x}\right)\sin\!\left(\frac{\pi (y - y_{\min})}{L_y}\right)\sin\!\left(\frac{\pi (z - z_{\min})}{L_z}\right)\exp\big(-\lambda (t - t_{\min})\big)$$
Substituting into $\rho_s c_{p,s} \partial_t T = k_s \nabla^2 T$ gives $-\rho_s c_{p,s} \lambda = -k_s \left(\frac{\pi^2}{L_x^2} + \frac{\pi^2}{L_y^2} + \frac{\pi^2}{L_z^2}\right)$, hence:
$$\lambda = \frac{k_s}{\rho_s c_{p,s}}\left(\frac{\pi^2}{L_x^2} + \frac{\pi^2}{L_y^2} + \frac{\pi^2}{L_z^2}\right)$$
- **Boundary Behavior:** On all six faces, the corresponding $\sin$ vanishes identically, yielding shifted homogeneous Dirichlet temperature $T = T_{\mathrm{ref}}$ while producing nonzero outward normal conductive heat fluxes $-k_s \nabla T \cdot \mathbf{n}$ across each face interior.
- **Initial Behavior:** At $t = t_{\min}$, $T_0(x, y, z)$ matches the full 3D sine mode amplitude $T_{\mathrm{ref}} + A \prod \sin(\cdot)$.

### Benchmark 2 — Spatially Varying Conductivity $k(x, y, z)$ with Nonzero $Q(x, y, z, t)$
$$T(x, y, z, t) = 300 + 12 e^{-0.4(t-t_{\min})} \cos\!\left(1.3\frac{x-x_{\min}}{L_x}+0.2\right)\sin\!\left(1.1\frac{y-y_{\min}}{L_y}+0.3\right)\left(1 + 0.5\left(\frac{z-z_{\min}}{L_z}\right)^2\right)$$
$$k(x, y, z) = k_0 \left(1 + 0.35 \sin\!\left(\frac{\pi (x-x_{\min})}{L_x}\right) + 0.25\frac{y-y_{\min}}{L_y} + 0.15\cos\!\left(\frac{\pi (z-z_{\min})}{L_z}\right)\right)$$
SymPy independently differentiates $k \frac{\partial T}{\partial x_i}$ and computes $Q_{\mathrm{exact}} = \rho_s c_{p,s} \partial_t T - \nabla \cdot (k \nabla T)$ alongside the naive erroneous form $k \nabla^2 T$, directly proving that $\nabla \cdot (k \nabla T) \neq k \nabla^2 T$ (`> 1.0 W/m^3` discrepancy on the benchmark domain).

---

## 2. Verification Methodology & Numerical Tolerances

1. **Symbolic Check:** `sympy.simplify(rho * cp * dT/dt - k * Laplacian(T)) == 0` verified symbolically before numerical evaluation.
2. **PyTorch vs. SymPy Oracle Comparison (`float64` CPU):**
   - `dT/dt`, `dT/dx`, `dT/dy`, `dT/dz` compared via `np.allclose(..., rtol=1e-12, atol=1e-12)`.
   - `div(k * grad(T))` and dimensional residual `residual_dim` checked to `< 1e-12` max absolute error in `float64`.
   - Equivalence `div(k * grad(T)) == k * Laplacian(T)` for constant $k$ checked to `rtol=1e-13, atol=1e-13`.
   - Neumann/Robin normal conductive flux signs checked analytically to `< 1e-13` (loss `< 1e-26`).
3. **Strict Rule:** Tolerances reflect genuine IEEE 754 `float64` automatic-differentiation precision and were never relaxed to pass defective operators.
