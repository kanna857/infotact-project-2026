"""AeroTwin M5: Mathematical and software foundation for aero-thermal interface coupling."""

from src.coupling.config import (
    CouplingConfig,
    CouplingLossWeights,
    CouplingScalesConfig,
    CouplingStage,
    NormalConvention,
    VALID_COUPLED_STAGES,
    VALID_NORMAL_CONVENTIONS,
    validate_finite_tensor,
    validate_positive_tensor,
)
from src.coupling.coupling_losses import CouplingLossEvaluator
from src.coupling.coupling_residuals import (
    compute_interface_coupling_residuals,
    heat_flux_continuity_residual,
)
from src.coupling.evaluation import (
    compare_tensor_against_reference,
    describe_coupling_readiness,
    summarize_coupling_residuals,
)
from src.coupling.heat_flux import (
    compute_normal_heat_flux,
    compute_spatial_temperature_gradient,
    non_adiabatic_fluid_wall_residual,
    resolve_fluid_conductivity,
    resolve_solid_conductivity,
)
from src.coupling.interface import (
    InterfacePoints,
    build_interface_from_tensors,
    orient_normals_solid_to_fluid,
    sample_interface_batch,
    sample_interface_from_geometry,
    validate_unit_normals,
    verify_opposing_normals,
)
from src.coupling.manufactured_solutions import (
    build_sympy_2d_conjugate_oracle,
    build_sympy_planar_conjugate_oracle,
    build_sympy_tilted_varying_k_oracle,
    evaluate_coupling_oracle,
)
from src.coupling.temperature_continuity import temperature_continuity_residual

__all__ = [
    "CouplingConfig",
    "CouplingLossEvaluator",
    "CouplingLossWeights",
    "CouplingScalesConfig",
    "CouplingStage",
    "InterfacePoints",
    "NormalConvention",
    "VALID_COUPLED_STAGES",
    "VALID_NORMAL_CONVENTIONS",
    "build_interface_from_tensors",
    "build_sympy_2d_conjugate_oracle",
    "build_sympy_planar_conjugate_oracle",
    "build_sympy_tilted_varying_k_oracle",
    "compare_tensor_against_reference",
    "compute_interface_coupling_residuals",
    "compute_normal_heat_flux",
    "compute_spatial_temperature_gradient",
    "describe_coupling_readiness",
    "evaluate_coupling_oracle",
    "heat_flux_continuity_residual",
    "non_adiabatic_fluid_wall_residual",
    "orient_normals_solid_to_fluid",
    "resolve_fluid_conductivity",
    "resolve_solid_conductivity",
    "sample_interface_batch",
    "sample_interface_from_geometry",
    "summarize_coupling_residuals",
    "temperature_continuity_residual",
    "validate_finite_tensor",
    "validate_positive_tensor",
    "validate_unit_normals",
    "verify_opposing_normals",
]
