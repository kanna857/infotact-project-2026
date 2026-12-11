"""Unit tests for Stage 1 baseline PINN architecture (no training or optimization)."""

from __future__ import annotations

import math
import torch

from src.models.pinn_baseline import Stage1BaselinePINN, Stage1PINNConfig
from src.physics.compressible_rans import grad_2d
from src.physics.nondimensionalization import BASELINE_NACA0012
from src.physics.spalart_allmaras import sa_eddy_viscosity
from src.physics.thermodynamics import ideal_gas_pressure
from src.physics.transport_properties import sutherland_viscosity


def test_forward_shapes_positivity_eos_and_closures_float64() -> None:
    """Verify forward pass shapes, strict positivity, EOS/Sutherland/SA identities, and wall damping."""
    torch.manual_seed(42)
    model = Stage1BaselinePINN(Stage1PINNConfig(dtype=torch.float64), ref=BASELINE_NACA0012)
    summary = model.parameter_summary()
    print(f"[MODEL SUMMARY f64] {summary}")
    assert summary["total_parameters"] == summary["trainable_parameters"]
    assert summary["total_parameters"] > 0

    coords_nd = torch.tensor(
        [[-140.0, 20.0], [0.0, 0.0], [0.5, 0.02], [2.5, -0.3], [50.0, 10.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    wall_dist_nd = torch.tensor([141.0, 0.0, 0.01, 2.0, 50.0], dtype=torch.float64)

    out = model(coords_nd, wall_dist_nd=wall_dist_nd)
    expected_keys = {
        "u_star", "v_star", "p_abs_star", "p_prime_star", "T_star", "T_dev_star",
        "rho_star", "nut_ff_star", "H_star", "u", "v", "p", "T", "rho", "nut",
        "mu_lam", "mu_t", "mu_eff", "k_eff", "H_si",
    }
    assert set(out.keys()) == expected_keys
    for k, v in out.items():
        assert v.shape == (5,), f"{k} shape mismatch"
        assert torch.isfinite(v).all(), f"Non-finite {k}"

    assert torch.all(out["p"] > 0.0) and torch.all(out["T"] > 0.0) and torch.all(out["rho"] > 0.0)
    assert torch.all(out["mu_lam"] > 0.0) and torch.all(out["nut"] >= 0.0) and torch.all(out["mu_t"] >= 0.0)
    # Wall distance == 0 forces nut == 0 and mu_t == 0 identically
    assert float(out["nut"][1].item()) == 0.0
    assert float(out["mu_t"][1].item()) == 0.0

    # Internal consistency checks for EOS, Sutherland, and SA closure
    assert torch.allclose(ideal_gas_pressure(out["rho"], out["T"], r_gas=BASELINE_NACA0012.r_gas), out["p"], rtol=1e-13)
    assert torch.allclose(sutherland_viscosity(out["T"]), out["mu_lam"], rtol=1e-13)
    assert torch.allclose(sa_eddy_viscosity(out["rho"], out["nut"], out["mu_lam"]), out["mu_t"], rtol=1e-13)


def test_zero_output_head_anchors_exact_freestream() -> None:
    """Confirm bias calibration reproduces exact freestream targets when output head is zeroed."""
    cfg = Stage1PINNConfig(output_init_gain=0.0, dtype=torch.float64)
    model = Stage1BaselinePINN(cfg, ref=BASELINE_NACA0012)
    coords_nd = torch.tensor([[-50.0, 5.0], [10.0, -3.0]], dtype=torch.float64)
    out = model(coords_nd)
    ca, sa = BASELINE_NACA0012.freestream_direction
    assert torch.allclose(out["u_star"], torch.full((2,), ca, dtype=torch.float64), atol=1e-13)
    assert torch.allclose(out["v_star"], torch.full((2,), sa, dtype=torch.float64), atol=1e-13)
    assert torch.allclose(out["p_prime_star"], torch.zeros(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out["T_star"], torch.ones(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out["rho_star"], torch.ones(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out["nut_ff_star"], torch.ones(2, dtype=torch.float64), atol=1e-12)


def test_first_second_coordinate_derivatives_and_derived_closure_gradients() -> None:
    """Verify non-vanishing 1st & 2nd spatial derivatives and parameter differentiability through closures."""
    torch.manual_seed(42)
    for act in ("silu", "tanh"):
        model = Stage1BaselinePINN(Stage1PINNConfig(activation=act, dtype=torch.float64))
        coords_nd = torch.tensor(
            [[-120.0, 15.0], [0.1, 0.02], [1.5, -0.2]],
            dtype=torch.float64,
            requires_grad=True,
        )
        wall_d = torch.tensor([121.0, 0.015, 1.0], dtype=torch.float64)
        out = model(coords_nd, wall_dist_nd=wall_d)

        du_dx, du_dy = grad_2d(out["u_star"], coords_nd)
        d2u_dx2, d2u_dxdy = grad_2d(du_dx, coords_nd)
        _, d2u_dy2 = grad_2d(du_dy, coords_nd)
        for d_ten in (du_dx, du_dy, d2u_dx2, d2u_dxdy, d2u_dy2):
            assert torch.isfinite(d_ten).all()
            assert torch.any(torch.abs(d_ten) > 0.0)

        # Differentiability of derived closures (rho, mu_lam, mu_t, k_eff) wrt network parameters (no optimizer step!)
        derived_obj = torch.mean(out["rho_star"] ** 2 + (out["mu_t"] / BASELINE_NACA0012.mu_ref) ** 2 + out["k_eff"] ** 2)
        param_grads = torch.autograd.grad(derived_obj, [p for p in model.parameters() if p.requires_grad])
        assert all(torch.isfinite(g).all() for g in param_grads)
        assert any(float(torch.max(torch.abs(g)).item()) > 0.0 for g in param_grads)


def test_float32_vs_float64_model_forward_compatibility() -> None:
    """Compare float32 model forward outputs against float64 reference weights."""
    torch.manual_seed(42)
    m64 = Stage1BaselinePINN(Stage1PINNConfig(dtype=torch.float64))
    m32 = Stage1BaselinePINN(Stage1PINNConfig(dtype=torch.float32))
    m32.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})

    coords64 = torch.tensor([[0.2, 0.05], [1.5, -0.3]], dtype=torch.float64)
    out64 = m64(coords64)
    out32 = m32(coords64.float())
    for k in ("u_star", "v_star", "p_prime_star", "T_star", "rho_star"):
        diff = float(torch.max(torch.abs(out32[k].double() - out64[k])).item())
        assert diff < 1e-6, f"{k} f32 vs f64 diff too large: {diff}"
