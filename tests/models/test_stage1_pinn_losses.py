"""Unit tests for modular Stage 1 PINN loss components, NaN outflow masking, and SA guard."""

from __future__ import annotations

import math
import pytest
import torch

from src.models.losses import Stage1LossWeights, Stage1PINNLoss, masked_mse
from src.models.pinn_baseline import Stage1BaselinePINN, Stage1PINNConfig
from src.physics.nondimensionalization import BASELINE_NACA0012


def test_sa_transport_loss_is_blocked() -> None:
    """Ensure enabling unresolved SA transport PDE loss raises NotImplementedError cleanly."""
    with pytest.raises(NotImplementedError, match="PROVISIONAL_INCONCLUSIVE"):
        Stage1PINNLoss(Stage1LossWeights(enable_sa_transport=True))


def test_all_eight_loss_components_and_parameter_gradients() -> None:
    """Evaluate all 8 separated loss terms (PDE + wall + inflow + outflow + data) without optimization."""
    torch.manual_seed(42)
    ref = BASELINE_NACA0012
    model = Stage1BaselinePINN(Stage1PINNConfig(dtype=torch.float64), ref=ref)
    loss_fn = Stage1PINNLoss(Stage1LossWeights(), ref=ref)

    # 1. Interior collocation batch
    c_int = torch.tensor([[0.2, 0.05], [0.6, -0.04], [2.5, 0.2], [10.0, 2.0]], dtype=torch.float64, requires_grad=True)
    d_int = torch.tensor([0.04, 0.03, 2.0, 10.0], dtype=torch.float64)
    pred_int = model(c_int, wall_dist_nd=d_int)
    pde_dict = loss_fn.pde_losses(c_int, pred_int)

    # 2. Wall boundary batch (d == 0)
    c_wall = torch.tensor([[0.25, 0.02], [0.5, -0.02]], dtype=torch.float64, requires_grad=True)
    d_wall = torch.zeros(2, dtype=torch.float64)
    n_wall = torch.tensor([[0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
    l_wall = loss_fn.wall_bc_loss(c_wall, model(c_wall, wall_dist_nd=d_wall), n_wall)

    # 3. Far-field inflow batch
    c_in = torch.tensor([[-100.0, 0.0], [-50.0, -60.0]], dtype=torch.float64)
    l_in = loss_fn.inflow_bc_loss(model(c_in))

    # 4. Far-field outflow batch with verified NaN targets for (u, v, T, nut)
    c_out = torch.tensor([[150.0, 20.0], [150.0, -10.0]], dtype=torch.float64, requires_grad=True)
    n_out = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    nan_t = torch.full((2,), float("nan"), dtype=torch.float64)
    p_targ = torch.full((2,), ref.p_inf, dtype=torch.float64)
    l_out = loss_fn.outflow_bc_loss(
        c_out,
        model(c_out),
        n_out,
        target_p=p_targ,
        target_u=nan_t,
        target_v=nan_t,
        target_T=nan_t,
        target_nut=nan_t,
    )

    # 5. Optional supervised CFD data batch
    data_targets = {
        "u_star": torch.full((4,), 0.9, dtype=torch.float64),
        "v_star": torch.full((4,), 0.15, dtype=torch.float64),
        "p_prime_star": torch.full((4,), -0.2, dtype=torch.float64),
        "T_dev_star": torch.full((4,), -0.05, dtype=torch.float64),
        "nut_ff_star": torch.full((4,), 1.2, dtype=torch.float64),
    }
    l_data = loss_fn.data_loss(pred_int, data_targets)

    components = {
        **pde_dict,
        "wall_bc": l_wall,
        "inflow_bc": l_in,
        "outflow_bc": l_out,
        "data": l_data,
    }
    total = loss_fn.total_loss(components)
    for k, v in {**components, "total": total}.items():
        assert torch.isfinite(v), f"Loss term {k} is not finite: {v}"
        print(f"[STAGE 1 INIT LOSS] {k:12s} = {float(v.item()):.6e}")

    # Verify gradients flow cleanly through total_loss without running any optimizer step
    grads = torch.autograd.grad(total, [p for p in model.parameters() if p.requires_grad])
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(torch.max(torch.abs(g)).item()) > 0.0 for g in grads)


def test_masked_mse_handles_all_nan_safely() -> None:
    """Confirm all-NaN targets return None and mixed NaN/finite targets exclude NaN from backward."""
    pred = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    all_nan = torch.full((3,), float("nan"), dtype=torch.float64)
    assert masked_mse(pred, all_nan, 1.0) is None

    mixed = torch.tensor([1.5, float("nan"), 2.5], dtype=torch.float64)
    loss = masked_mse(pred, mixed, 1.0)
    assert loss is not None and torch.isfinite(loss)
    g = torch.autograd.grad(loss, pred)[0]
    assert torch.isfinite(g).all()
    assert float(g[1].item()) == 0.0
    assert math.isclose(float(g[0].item()), -0.5, rel_tol=1e-14)
    assert math.isclose(float(g[2].item()), 0.5, rel_tol=1e-14)
