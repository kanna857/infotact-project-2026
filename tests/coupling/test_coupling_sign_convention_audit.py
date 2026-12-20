"""Independent first-principles sign-convention & 1D analytical audit for src/coupling/."""

from __future__ import annotations

import pytest
import sympy as sp
import torch

from src.coupling.config import CouplingConfig
from src.coupling.coupling_losses import CouplingLossEvaluator
from src.coupling.coupling_residuals import compute_interface_coupling_residuals
from src.coupling.heat_flux import compute_normal_heat_flux, non_adiabatic_fluid_wall_residual


def _sympy_1d_conjugate_robin_oracle(
    *,
    T_wall: float,
    T_inf: float,
    k_fluid: float,
    k_solid: float,
    h_conv: float,
) -> dict:
    """Independent SymPy 1D analytical fluid-solid thermal solution at interface z = 0.

    Geometry:
        Solid: z <= 0, Interface Gamma: z = 0, Fluid: z >= 0
        Canonical normal n_gamma = (0, 0, +1) [solid_to_fluid]
        Fluid-outward normal n_f_out = (0, 0, -1) [fluid_outward_opposing]

    Fluid exponential boundary layer of thickness delta = k_fluid / h_conv:
        T_f(z) = T_inf + (T_wall - T_inf) * exp(-z / delta)
    Linear solid conduction profile matched at z = 0:
        T_s(z) = T_wall - (q_s2f / k_solid) * z
    """
    z = sp.Symbol("z", real=True)
    Tw = sp.nsimplify(T_wall, rational=True)
    Tinf = sp.nsimplify(T_inf, rational=True)
    kf = sp.nsimplify(k_fluid, rational=True)
    ks = sp.nsimplify(k_solid, rational=True)
    h = sp.nsimplify(h_conv, rational=True)
    delta = kf / h

    Tf_expr = Tinf + (Tw - Tinf) * sp.exp(-z / delta)
    q_s2f_expr = h * (Tw - Tinf)  # Fourier flux q . n_gamma = -k_f * dT_f/dz(0)
    Ts_expr = Tw - (q_s2f_expr / ks) * z

    dTf_dz_0 = sp.diff(Tf_expr, z).subs(z, 0)
    dTs_dz_0 = sp.diff(Ts_expr, z).subs(z, 0)

    qf_n_s2f = sp.simplify(-kf * dTf_dz_0)
    qs_n_s2f = sp.simplify(-ks * dTs_dz_0)
    qf_n_fout = sp.simplify(-kf * dTf_dz_0 * (-1))

    # Symbolic conservation & Robin checks
    assert sp.simplify(Tf_expr.subs(z, 0) - Ts_expr.subs(z, 0)) == 0
    assert sp.simplify(qf_n_s2f - qs_n_s2f) == 0
    assert sp.simplify(qf_n_s2f - h * (Tw - Tinf)) == 0
    assert sp.simplify(qf_n_fout - h * (Tinf - Tw)) == 0

    return {
        "delta_m": float(delta),
        "expected_q_s2f": float(qf_n_s2f),
        "expected_q_fout": float(qf_n_fout),
    }


@pytest.mark.parametrize(
    ("case_label", "T_wall", "T_inf", "expected_sign"),
    [
        ("fluid_hotter_than_solid", 300.0, 340.0, -1.0),
        ("solid_hotter_than_fluid", 340.0, 300.0, +1.0),
        ("equal_fluid_and_wall_temp", 300.0, 300.0, 0.0),
    ],
)
def test_1d_analytical_flux_and_robin_across_thermal_regimes(
    case_label: str,
    T_wall: float,
    T_inf: float,
    expected_sign: float,
) -> None:
    k_f, k_s, h_conv = 0.05, 1.50, 25.0
    oracle = _sympy_1d_conjugate_robin_oracle(
        T_wall=T_wall,
        T_inf=T_inf,
        k_fluid=k_f,
        k_solid=k_s,
        h_conv=h_conv,
    )
    expected_q = oracle["expected_q_s2f"]
    if expected_sign != 0.0:
        assert expected_q * expected_sign > 0.0
    else:
        assert expected_q == 0.0

    cf = torch.tensor([[0.2, -0.1, 0.0], [0.5, 0.3, 0.0]], dtype=torch.float64, requires_grad=True)
    cs = torch.tensor([[0.2, -0.1, 0.0], [0.5, 0.3, 0.0]], dtype=torch.float64, requires_grad=True)
    n_s2f = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    n_fout = -n_s2f

    Tf = T_inf + (T_wall - T_inf) * torch.exp(-cf[:, 2] / oracle["delta_m"])
    Ts = T_wall - (expected_q / k_s) * cs[:, 2]

    # 1. Direct heat_flux.py checks under solid_to_fluid & fluid_outward_opposing conventions
    hf_s2f = compute_normal_heat_flux(
        Tf, cf, n_s2f, torch.full((2,), k_f, dtype=torch.float64), normal_convention="solid_to_fluid"
    )
    hs_s2f = compute_normal_heat_flux(
        Ts, cs, n_s2f, torch.full((2,), k_s, dtype=torch.float64), normal_convention="solid_to_fluid"
    )
    hf_fout = compute_normal_heat_flux(
        Tf, cf, n_fout, torch.full((2,), k_f, dtype=torch.float64), normal_convention="fluid_outward_opposing"
    )
    assert torch.allclose(hf_s2f["q_normal_W_m2"], torch.full((2,), expected_q, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(hs_s2f["q_normal_W_m2"], torch.full((2,), expected_q, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(hf_fout["q_normal_W_m2"], torch.full((2,), expected_q, dtype=torch.float64), atol=1e-12)

    # 2. Convective Robin BC residual under BOTH normal conventions
    robin_s2f = non_adiabatic_fluid_wall_residual(
        Tf, cf, n_s2f, k_fluid=k_f, h_conv_W_m2K=h_conv, T_conv_ref_K=T_inf, normal_convention="solid_to_fluid"
    )
    robin_fout = non_adiabatic_fluid_wall_residual(
        Tf, cf, n_fout, k_fluid=k_f, h_conv_W_m2K=h_conv, T_conv_ref_K=T_inf, normal_convention="fluid_outward_opposing"
    )
    assert float(torch.max(torch.abs(robin_s2f["residual_W_m2"].detach()))) < 1e-12
    assert float(torch.max(torch.abs(robin_fout["residual_W_m2"].detach()))) < 1e-12
    assert torch.allclose(
        robin_s2f["q_target_normal_W_m2"].detach(),
        torch.full((2,), expected_q, dtype=torch.float64),
        atol=1e-12,
    )

    # 3. coupling_residuals.py with opposing fluid/solid normals + non-adiabatic convective wall
    coup = compute_interface_coupling_residuals(
        T_fluid=Tf,
        T_solid=Ts,
        coords_fluid=cf,
        coords_solid=cs,
        fluid_normals=n_fout,
        solid_normals=n_s2f,
        k_fluid=k_f,
        k_solid=k_s,
        include_non_adiabatic_fluid_wall=True,
        h_conv_W_m2K=h_conv,
        T_conv_ref_K=T_inf,
        config=CouplingConfig(stage="TWO_WAY_CHT_STAGE_C", spatial_dim=3, dtype="float64"),
    )
    assert float(coup["temperature_continuity"]["max_abs_K"].detach()) < 1e-12
    assert float(coup["heat_flux_continuity"]["max_abs_W_m2"].detach()) < 1e-12
    assert float(torch.max(torch.abs(coup["non_adiabatic_fluid_wall"]["residual_W_m2"].detach()))) < 1e-12

    # 4. coupling_losses.py end-to-end total loss vanishes identically
    losses = CouplingLossEvaluator(
        CouplingConfig(stage="TWO_WAY_CHT_STAGE_C", spatial_dim=3, dtype="float64")
    ).compute_losses(
        T_fluid=Tf,
        T_solid=Ts,
        coords_fluid=cf,
        coords_solid=cs,
        fluid_normals=n_fout,
        solid_normals=n_s2f,
        k_fluid=k_f,
        k_solid=k_s,
        include_non_adiabatic_fluid_wall=True,
        h_conv_W_m2K=h_conv,
        T_conv_ref_K=T_inf,
    )
    assert float(losses["total_coupling_loss"].detach()) < 1e-24


def test_wrong_normal_sign_produces_exact_double_flux_conservation_error() -> None:
    """Deliberately mislabeling fluid-outward normal as solid_to_fluid exposes 2 * q_n error."""
    k_f, k_s, h_conv = 0.05, 1.50, 25.0
    T_wall, T_inf = 300.0, 340.0
    delta = k_f / h_conv
    expected_q = h_conv * (T_wall - T_inf)  # -1000.0 W/m^2

    cf = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    cs = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    n_s2f = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    n_fout = -n_s2f

    Tf = T_inf + (T_wall - T_inf) * torch.exp(-cf[:, 2] / delta)
    Ts = T_wall - (expected_q / k_s) * cs[:, 2]

    # Passing n_fout while claiming normal_convention='solid_to_fluid' flips fluid flux sign -> +1000 vs -1000
    qf_wrong = compute_normal_heat_flux(
        Tf, cf, n_fout, torch.tensor([k_f], dtype=torch.float64), normal_convention="solid_to_fluid"
    )["q_normal_W_m2"]
    qs_right = compute_normal_heat_flux(
        Ts, cs, n_s2f, torch.tensor([k_s], dtype=torch.float64), normal_convention="solid_to_fluid"
    )["q_normal_W_m2"]
    assert float((qf_wrong - qs_right).detach()[0]) == pytest.approx(-2.0 * expected_q, abs=1e-12)
