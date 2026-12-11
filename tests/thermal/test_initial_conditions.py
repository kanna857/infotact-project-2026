"""Tests for thermal initial condition residual and exact separable IC satisfaction."""

from __future__ import annotations

import pytest
import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.data.collocation import sample_thermal_collocation
from src.thermal.data.synthetic_benchmarks import SeparableTransientBenchmark
from src.thermal.physics.initial_conditions import initial_condition_residual


def test_initial_condition_residual_and_guards() -> None:
    domain = ThermalDomainConfig(t_min=0.0, t_max=1.0, T_ref_K=300.0, delta_T_ref_K=10.0)
    bench = SeparableTransientBenchmark(domain=domain, amplitude_K=10.0)
    coll = sample_thermal_collocation(domain, n_interior=32, n_initial=40, n_per_face=8, seed=11)

    t0_coords = coll["initial"]
    assert torch.all(t0_coords[:, 3] == domain.t_min)

    T0_exact = bench.evaluate_torch(t0_coords)["T"]
    res_ok = initial_condition_residual(T0_exact, T0_exact, delta_T_ref_K=domain.delta_T_ref_K)
    assert float(res_ok["loss_initial"].item()) == 0.0

    res_shift = initial_condition_residual(T0_exact + 2.0, T0_exact, delta_T_ref_K=10.0)
    assert float(res_shift["loss_initial"].item()) == pytest.approx(0.04)

    with pytest.raises(FloatingPointError):
        initial_condition_residual(torch.tensor([float("nan")], dtype=torch.float64), torch.tensor([300.0], dtype=torch.float64))
