"""End-to-end verification of PyTorch thermal residuals vs SymPy oracle and smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.thermal.config import (
    ThermalDomainConfig,
    ThermalLossWeights,
    ThermalModelConfig,
    ThermalSmokeTestConfig,
)
from src.thermal.data.collocation import sample_thermal_collocation
from src.thermal.data.synthetic_benchmarks import SeparableTransientBenchmark
from src.thermal.evaluation.analytical_reference import build_sympy_separable_oracle, evaluate_oracle_array
from src.thermal.evaluation.thermal_metrics import (
    compute_temperature_error_metrics,
    run_thermal_smoke_test,
    summarize_thermal_residual,
)
from src.thermal.physics.heat_equation import heat_conduction_residual
from src.thermal.physics.material_properties import synthetic_benchmark_material


def test_pytorch_autograd_heat_residual_matches_sympy_oracle_at_machine_precision() -> None:
    domain = ThermalDomainConfig(x_min=0.0, x_max=1.5, y_min=0.0, y_max=1.0, z_min=0.0, z_max=0.8, t_min=0.0, t_max=2.0)
    mat = synthetic_benchmark_material(rho_s=2.0, cp_s=0.6, k_s=0.25, q_vol=0.0)
    bench = SeparableTransientBenchmark(domain=domain, material=mat, amplitude_K=12.0)
    oracle = build_sympy_separable_oracle(domain, mat, amplitude_K=12.0)

    coll = sample_thermal_collocation(domain, n_interior=256, n_initial=32, n_per_face=16, seed=7)
    coords = coll["interior"]
    x, y, z, t = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    kx, ky, kz = torch.pi / domain.lx, torch.pi / domain.ly, torch.pi / domain.lz

    # Construct differentiable analytical PyTorch tensor field T(coords)
    T = domain.T_ref_K + 12.0 * torch.sin(kx * x) * torch.sin(ky * y) * torch.sin(kz * z) * torch.exp(
        -bench.lambda_decay * t
    )
    out = heat_conduction_residual(coords, T, mat, domain)
    sym = evaluate_oracle_array(oracle, coords.detach().numpy())

    assert np.allclose(out["dT_dt"].detach().numpy(), sym["dT_dt"], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["dT_dx"].detach().numpy(), sym["dT_dx"], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["dT_dy"].detach().numpy(), sym["dT_dy"], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["dT_dz"].detach().numpy(), sym["dT_dz"], rtol=1e-12, atol=1e-12)
    assert np.allclose(out["flux_div"].detach().numpy(), sym["div_k_grad_T"], rtol=1e-12, atol=1e-12)

    stats = summarize_thermal_residual(out["residual_dim"].detach().numpy())
    assert stats["max_abs"] < 1e-12

    err_metrics = compute_temperature_error_metrics(
        T.detach().numpy(), sym["T"], T_ref_baseline_K=domain.T_ref_K
    )
    assert err_metrics["max_abs_K"] < 1e-12


def test_controlled_thermal_smoke_test_isolated_and_finite(tmp_path: Path) -> None:
    smoke_cfg = ThermalSmokeTestConfig(
        steps=5,
        lr=1e-3,
        n_interior=64,
        n_initial=32,
        n_boundary_per_face=16,
        output_dir=str(tmp_path / "m2_smoke"),
    )
    summary = run_thermal_smoke_test(
        smoke_cfg=smoke_cfg,
        model_cfg=ThermalModelConfig(hidden_width=32, hidden_depth=3, dtype="float64"),
        domain_cfg=ThermalDomainConfig(),
        loss_weights=ThermalLossWeights(pde=1.0, initial=1.0, dirichlet=1.0, neumann=1.0, robin=1.0),
    )
    assert summary["steps_completed"] == 5
    assert Path(summary["checkpoint_path"]).exists()
    for step_row in summary["step_history"]:
        for key in ("total_loss", "L_pde", "L_initial", "L_dirichlet", "L_neumann", "L_robin", "grad_norm"):
            assert np.isfinite(step_row[key])

    # Confirm aerodynamic checkpoints folder stays untouched
    assert list(Path("results/checkpoints").iterdir()) == []
