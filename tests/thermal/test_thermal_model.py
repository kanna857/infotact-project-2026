"""Tests for standalone ThermalConductionPINN architecture, determinism, and AD derivatives."""

from __future__ import annotations

import pytest
import torch

from src.thermal.config import (
    DEEPXDE_AVAILABLE,
    DEEPXDE_STATUS,
    ThermalDomainConfig,
    ThermalModelConfig,
)
from src.thermal.models.thermal_pinn import ThermalConductionPINN


def test_model_output_shapes_reproducibility_and_positivity() -> None:
    domain = ThermalDomainConfig(x_min=0.0, x_max=2.0, y_min=-1.0, y_max=1.0, z_min=0.0, z_max=1.0, t_min=0.0, t_max=5.0)
    cfg = ThermalModelConfig(hidden_width=32, hidden_depth=3, activation="tanh", dtype="float64", seed=123)

    m1 = ThermalConductionPINN(cfg, domain)
    m2 = ThermalConductionPINN(cfg, domain)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    coords = torch.tensor(
        [[0.2, -0.5, 0.3, 0.0], [1.8, 0.7, 0.9, 4.5], [1.0, 0.0, 0.5, 2.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    out1 = m1(coords)
    out2 = m2(coords)
    assert out1.shape == (3, 1)
    assert out1.dtype == torch.float64
    assert torch.all(torch.isfinite(out1))
    assert torch.all(out1 > cfg.t_min_positive_K)
    assert torch.equal(out1, out2)
    assert isinstance(DEEPXDE_AVAILABLE, bool)
    assert isinstance(DEEPXDE_STATUS, str)


def test_model_supports_float32_optional_mode_and_silu_activation() -> None:
    cfg32 = ThermalModelConfig(hidden_width=24, hidden_depth=2, activation="silu", dtype="float32", seed=7)
    model = ThermalConductionPINN(cfg32, ThermalDomainConfig())
    x = torch.rand(10, 4, dtype=torch.float32, requires_grad=True)
    y = model(x)
    assert y.shape == (10, 1)
    assert y.dtype == torch.float32
    assert torch.all(torch.isfinite(y))


def test_model_first_and_second_autograd_derivatives_and_backprop() -> None:
    model = ThermalConductionPINN(ThermalModelConfig(hidden_width=32, hidden_depth=3, dtype="float64"))
    coords = torch.rand(16, 4, dtype=torch.float64, requires_grad=True)
    T = model(coords).reshape(-1)

    grads = torch.autograd.grad(T, coords, grad_outputs=torch.ones_like(T), create_graph=True)[0]
    assert grads.shape == (16, 4)
    assert torch.all(torch.isfinite(grads))

    d2T_dx2 = torch.autograd.grad(
        grads[:, 0], coords, grad_outputs=torch.ones_like(grads[:, 0]), create_graph=True
    )[0][:, 0]
    assert d2T_dx2.shape == (16,)
    assert torch.all(torch.isfinite(d2T_dx2))

    # Backprop through 2nd-order spatial derivative reaches network parameters
    loss = torch.mean((grads[:, 3] - d2T_dx2) ** 2)
    loss.backward()
    has_grad = any(p.grad is not None and torch.all(torch.isfinite(p.grad)) for p in model.parameters())
    assert has_grad
