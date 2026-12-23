# AeroTwin NACA 0012 Complete CFD Dataset Documentation

## 1. Dataset Identity & Verified Simulation Configuration

- **Dataset Name:** `NACA_0012_M03_AoA10_static_C0435`
- **Geometry:** 2D NACA 0012 airfoil (chord `c = 0.435 m`)
- **Mach Number:** `0.3`
- **Angle of Attack:** `10 degrees`
- **Flow Regime:** Steady compressible RANS (single-condition case)
- **Turbulence Model:** Spalart-Allmaras
- **Solver:** `fluent16.2.0  build-id: 10212` (ANSYS Fluent 16.2)
- **Mesh Size:** `595,315` nodes, `593,208` interior quadrilateral cells
- **Units:** SI (`m`, `Pa`, `m/s`, `K`, `kg/m^3`, `Pa*s`, `m^2/s`)

## 2. Primary Extracted Variables (`naca0012_cell_data.csv` & `.parquet`)

1. `x` — x-coordinate (`m`) [`SV_CENTROID_SLIDE[0]`]
2. `y` — y-coordinate (`m`) [`SV_CENTROID_SLIDE[1]`]
3. `p` — static pressure (`Pa`) [`SV_P`]
4. `u` — x-velocity (`m/s`) [`SV_U`]
5. `v` — y-velocity (`m/s`) [`SV_V`]
6. `T` — static temperature (`K`) [`SV_T`]
7. `rho` — density (`kg/m^3`) [`SV_DENSITY`]
8. `mu_lam` — laminar dynamic viscosity (`Pa*s`) [`SV_MU_LAM`]
9. `nut` — turbulent kinematic viscosity (`m^2/s`) [`SV_NUT`]
10. `mu_t` — turbulent dynamic viscosity (`Pa*s`) [`SV_MU_T`]

## 3. Additional PINN Training-Ready Dataset (`naca0012_pinn_training_data.csv` & `.parquet`)

All `10` original SI columns and all `593,208` cell records are preserved unmodified (no outliers removed), supplemented with:

- `x_star = x / 0.435`
- `y_star = y / 0.435`
- `u_star = u / 102.0225`
- `v_star = v / 102.0225`
- `Cp = (p - 101325) / (0.5 * 1.22570 * 102.0225^2)`

## 4. Scientific Scope Caveat

This dataset represents a single steady 2D Fluent RANS simulation of a NACA 0012 airfoil. It is not experimental wind-tunnel data and does not represent a real 3D turbine blade simulation.
