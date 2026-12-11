"""Thermal evaluation, SymPy analytical reference oracles, and smoke test utilities."""

from src.thermal.evaluation.analytical_reference import (
    build_sympy_separable_oracle,
    build_sympy_varying_k_oracle,
    evaluate_oracle_array,
)
from src.thermal.evaluation.thermal_metrics import (
    compute_temperature_error_metrics,
    run_thermal_smoke_test,
    summarize_thermal_residual,
)

__all__ = [
    "build_sympy_separable_oracle",
    "build_sympy_varying_k_oracle",
    "compute_temperature_error_metrics",
    "evaluate_oracle_array",
    "run_thermal_smoke_test",
    "summarize_thermal_residual",
]
