"""AeroTwin M2: Standalone 3D transient thermal conduction PINN foundation."""

from src.thermal.config import (
    DEEPXDE_AVAILABLE,
    DEEPXDE_STATUS,
    ThermalDomainConfig,
    ThermalLossWeights,
    ThermalModelConfig,
    ThermalSmokeTestConfig,
    set_thermal_seed,
)
from src.thermal.data import BOUNDARY_FACES, SeparableTransientBenchmark, sample_thermal_collocation
from src.thermal.evaluation import (
    build_sympy_separable_oracle,
    build_sympy_varying_k_oracle,
    compute_temperature_error_metrics,
    evaluate_oracle_array,
    run_thermal_smoke_test,
    summarize_thermal_residual,
)
from src.thermal.models import ThermalConductionPINN
from src.thermal.physics import (
    ThermalMaterialConfig,
    compute_boundary_flux_scale,
    compute_heat_residual_scale,
    constant_k_laplacian_3d,
    dirichlet_bc_residual,
    evaluate_thermal_conductivity,
    heat_conduction_residual,
    heat_flux_divergence_3d,
    initial_condition_residual,
    neumann_bc_residual,
    robin_bc_residual,
    synthetic_benchmark_material,
    temperature_first_derivatives,
)

__all__ = [
    "BOUNDARY_FACES",
    "DEEPXDE_AVAILABLE",
    "DEEPXDE_STATUS",
    "SeparableTransientBenchmark",
    "ThermalConductionPINN",
    "ThermalDomainConfig",
    "ThermalLossWeights",
    "ThermalMaterialConfig",
    "ThermalModelConfig",
    "ThermalSmokeTestConfig",
    "build_sympy_separable_oracle",
    "build_sympy_varying_k_oracle",
    "compute_boundary_flux_scale",
    "compute_heat_residual_scale",
    "compute_temperature_error_metrics",
    "constant_k_laplacian_3d",
    "dirichlet_bc_residual",
    "evaluate_oracle_array",
    "evaluate_thermal_conductivity",
    "heat_conduction_residual",
    "heat_flux_divergence_3d",
    "initial_condition_residual",
    "neumann_bc_residual",
    "robin_bc_residual",
    "run_thermal_smoke_test",
    "sample_thermal_collocation",
    "set_thermal_seed",
    "summarize_thermal_residual",
    "synthetic_benchmark_material",
    "temperature_first_derivatives",
]
