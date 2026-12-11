"""Thermal physics operators package."""

from src.thermal.physics.boundary_conditions import (
    compute_boundary_flux_scale,
    dirichlet_bc_residual,
    neumann_bc_residual,
    robin_bc_residual,
)
from src.thermal.physics.heat_equation import (
    compute_heat_residual_scale,
    constant_k_laplacian_3d,
    heat_conduction_residual,
    heat_flux_divergence_3d,
    temperature_first_derivatives,
)
from src.thermal.physics.initial_conditions import initial_condition_residual
from src.thermal.physics.material_properties import (
    ThermalMaterialConfig,
    evaluate_thermal_conductivity,
    synthetic_benchmark_material,
)

__all__ = [
    "ThermalMaterialConfig",
    "compute_boundary_flux_scale",
    "compute_heat_residual_scale",
    "constant_k_laplacian_3d",
    "dirichlet_bc_residual",
    "evaluate_thermal_conductivity",
    "heat_conduction_residual",
    "heat_flux_divergence_3d",
    "initial_condition_residual",
    "neumann_bc_residual",
    "robin_bc_residual",
    "synthetic_benchmark_material",
    "temperature_first_derivatives",
]
