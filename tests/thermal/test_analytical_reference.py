"""Tests for independent SymPy analytical reference oracle and deterministic collocation sampling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.data.collocation import BOUNDARY_FACES, sample_thermal_collocation
from src.thermal.data.synthetic_benchmarks import SeparableTransientBenchmark
from src.thermal.evaluation.analytical_reference import build_sympy_separable_oracle, evaluate_oracle_array
from src.thermal.physics.material_properties import synthetic_benchmark_material


def test_sympy_separable_oracle_matches_closed_form_and_boundary_dirichlet() -> None:
    domain = ThermalDomainConfig(x_min=0.0, x_max=2.0, y_min=-0.5, y_max=1.0, z_min=1.0, z_max=2.5, t_min=0.0, t_max=1.5)
    mat = synthetic_benchmark_material(rho_s=2.5, cp_s=0.8, k_s=0.3, q_vol=0.0)
    bench = SeparableTransientBenchmark(domain=domain, material=mat, amplitude_K=15.0)
    oracle = build_sympy_separable_oracle(domain, mat, amplitude_K=15.0)

    assert oracle["lambda_numeric"] == pytest.approx(bench.lambda_decay, rel=1e-14, abs=1e-14)
    assert oracle["symbolic_residual"] == 0

    coll = sample_thermal_collocation(domain, n_interior=128, n_initial=64, n_per_face=32, seed=42)
    pts_int = coll["interior"].detach().numpy()
    sym_out = evaluate_oracle_array(oracle, pts_int)
    ben_out = bench.evaluate_numpy(pts_int)

    for key in ("T", "dT_dx", "dT_dy", "dT_dz", "dT_dt"):
        assert np.allclose(sym_out[key], ben_out[key], rtol=1e-13, atol=1e-13)
    assert float(np.max(np.abs(sym_out["residual_dim"]))) < 1e-13

    # Verify exact boundary values T == T_ref_K on all 6 faces
    for fname in BOUNDARY_FACES:
        b_np = coll["boundaries"][fname]["coords"].detach().numpy()
        b_ref = bench.evaluate_numpy(b_np)
        assert np.allclose(b_ref["T"], domain.T_ref_K, rtol=1e-13, atol=1e-13)


def test_collocation_sampling_determinism_and_domain_bounds() -> None:
    domain = ThermalDomainConfig(x_min=-1.0, x_max=1.0, y_min=0.0, y_max=3.0, z_min=2.0, z_max=5.0, t_min=0.5, t_max=2.5)
    c1 = sample_thermal_collocation(domain, n_interior=50, n_initial=25, n_per_face=15, seed=99)
    c2 = sample_thermal_collocation(domain, n_interior=50, n_initial=25, n_per_face=15, seed=99)

    assert torch.equal(c1["interior"].detach(), c2["interior"].detach())
    assert torch.equal(c1["initial"].detach(), c2["initial"].detach())
    assert c1["metadata"]["counts"] == {"interior": 50, "initial": 25, "per_face": 15, "total_boundary": 90}

    pts = c1["interior"].detach().numpy()
    assert np.all((pts[:, 0] >= domain.x_min) & (pts[:, 0] <= domain.x_max))
    assert np.all((pts[:, 1] >= domain.y_min) & (pts[:, 1] <= domain.y_max))
    assert np.all((pts[:, 2] >= domain.z_min) & (pts[:, 2] <= domain.z_max))
    assert np.all((pts[:, 3] >= domain.t_min) & (pts[:, 3] <= domain.t_max))
