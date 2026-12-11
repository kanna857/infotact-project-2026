"""Tests for 3D transient heat-equation operator and material property validation."""

from __future__ import annotations

import pytest
import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.evaluation.analytical_reference import build_sympy_varying_k_oracle, evaluate_oracle_array
from src.thermal.physics.heat_equation import (
    compute_heat_residual_scale,
    constant_k_laplacian_3d,
    heat_conduction_residual,
    temperature_first_derivatives,
)
from src.thermal.physics.material_properties import (
    ThermalMaterialConfig,
    evaluate_thermal_conductivity,
    synthetic_benchmark_material,
)


def test_material_config_rejects_missing_or_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        ThermalMaterialConfig(
            material_name="bad",
            rho_s=-1.0,
            cp_s=500.0,
            k_s=10.0,
            q_vol=0.0,
            source="test",
            is_synthetic=True,
            validation_status="INVALID",
        )
    with pytest.raises(ValueError):
        ThermalMaterialConfig(
            material_name="bad_nan",
            rho_s=1000.0,
            cp_s=float("nan"),
            k_s=10.0,
            q_vol=0.0,
            source="test",
            is_synthetic=True,
            validation_status="INVALID",
        )
    with pytest.raises(ValueError):
        ThermalMaterialConfig(
            material_name="bad_none",
            rho_s=1000.0,
            cp_s=500.0,
            k_s=None,  # type: ignore[arg-type]
            q_vol=0.0,
            source="test",
            is_synthetic=True,
            validation_status="INVALID",
        )


def test_constant_k_equivalence_with_laplacian() -> None:
    domain = ThermalDomainConfig()
    mat = synthetic_benchmark_material(rho_s=2.0, cp_s=0.5, k_s=0.25, q_vol=0.0)
    coords = torch.tensor(
        [[0.2, 0.3, 0.4, 0.1], [0.7, 0.6, 0.8, 0.9]],
        dtype=torch.float64,
        requires_grad=True,
    )
    x, y, z, t = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    T = 300.0 + (x ** 2) * torch.sin(y) + torch.cos(z) * torch.exp(-0.5 * t)

    out = heat_conduction_residual(coords, T, mat, domain)
    dT_dx, dT_dy, dT_dz, _ = temperature_first_derivatives(T, coords, create_graph=True)
    lap = constant_k_laplacian_3d(coords, dT_dx, dT_dy, dT_dz)
    assert torch.allclose(out["flux_div"], mat.k_s * lap, rtol=1e-13, atol=1e-13)
    assert out["scale_W_m3"].item() == pytest.approx(compute_heat_residual_scale(mat, domain))


def test_spatially_varying_conductivity_preserves_chain_rule_and_matches_sympy() -> None:
    domain = ThermalDomainConfig(x_min=0.0, x_max=1.5, y_min=0.0, y_max=1.2, z_min=0.0, z_max=1.0, t_min=0.0, t_max=2.0)
    oracle = build_sympy_varying_k_oracle(domain, rho_s=2.0, cp_s=0.5, k0=0.4)

    def _k_fn(coords: torch.Tensor, _T: torch.Tensor) -> torch.Tensor:
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        return 0.4 * (
            1.0
            + 0.35 * torch.sin(torch.pi * x / domain.lx)
            + 0.25 * (y / domain.ly)
            + 0.15 * torch.cos(torch.pi * z / domain.lz)
        )

    mat = synthetic_benchmark_material(rho_s=2.0, cp_s=0.5, k_s=0.4, custom_k_fn=_k_fn, name="VaryingK_Benchmark")
    coords = torch.tensor(
        [[0.4, 0.5, 0.3, 0.7], [1.1, 0.9, 0.8, 1.4], [0.2, 0.2, 0.6, 0.1]],
        dtype=torch.float64,
        requires_grad=True,
    )
    x, y, z, t = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    T = 300.0 + 12.0 * torch.exp(-0.4 * t) * torch.cos(1.3 * x / domain.lx + 0.2) * torch.sin(
        1.1 * y / domain.ly + 0.3
    ) * (1.0 + 0.5 * (z / domain.lz) ** 2)

    ref = evaluate_oracle_array(oracle, coords.detach().numpy())
    q_exact = torch.tensor(ref["Q_exact"], dtype=torch.float64)

    out = heat_conduction_residual(coords, T, mat, domain, q_field=q_exact)

    # Full div(k*grad(T)) matches SymPy to float64 precision and differs strongly from naive k*Laplacian(T)
    assert torch.allclose(out["flux_div"], torch.tensor(ref["div_k_grad_T"], dtype=torch.float64), rtol=1e-12, atol=1e-12)
    assert float(torch.max(torch.abs(out["residual_dim"])).item()) < 1e-12
    assert float(torch.max(torch.abs(out["flux_div"] - torch.tensor(ref["naive_k_lap_T"], dtype=torch.float64))).item()) > 1.0


def test_temperature_dependent_conductivity_positivity_guard() -> None:
    mat = synthetic_benchmark_material(k_s=1.0, k_temp_coeff=0.05)
    coords = torch.zeros(2, 4, dtype=torch.float64)
    T_ok = torch.tensor([300.0, 320.0], dtype=torch.float64)
    k_ok = evaluate_thermal_conductivity(coords, T_ok, mat)
    assert torch.allclose(k_ok, torch.tensor([1.0, 2.0], dtype=torch.float64))

    # Drop T far enough to push k <= k_min and confirm rejection
    with pytest.raises(ValueError):
        evaluate_thermal_conductivity(coords, torch.tensor([250.0, 250.0], dtype=torch.float64), mat)
