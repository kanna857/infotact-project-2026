"""Multi-resolution MMS grid-refinement verification for PyTorch AD and discrete comparators."""

from __future__ import annotations

import math
import numpy as np
import torch

from manufactured_oracle import DOMAIN_X, DOMAIN_Y, eval_torch_fields, get_oracle, make_grid
from src.physics.compressible_rans import continuity_residual, momentum_residuals
from src.physics.energy_equation import energy_residual
from src.physics.nondimensionalization import BASELINE_NACA0012
from src.physics.spalart_allmaras import sa_eddy_viscosity
from src.physics.transport_properties import (
    effective_thermal_conductivity,
    effective_viscosity,
    sutherland_viscosity,
)


def _error_metrics(pred: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    diff = np.abs(pred - target)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    rel_l2 = float(np.linalg.norm(pred - target) / np.maximum(np.linalg.norm(target), 1e-30))
    return max_abs, mean_abs, rel_l2


def test_pointwise_ad_remains_at_machine_precision_across_refined_grids() -> None:
    """Verify strong-form PyTorch AD PDE residuals have zero truncation error across 4 grid levels.

    Unlike mesh-discretized stencils, analytical AD differentiates the exact expression
    graph pointwise, so error remains at float64 machine precision (~1e-15 to 1e-12)
    across 17x17, 33x33, 65x65, and 129x129 grids rather than scaling with h^p.
    """
    oracle = get_oracle()
    ref = BASELINE_NACA0012
    resolutions = [17, 33, 65, 129]

    for n in resolutions:
        x_np, y_np = make_grid(n, n)
        coords = torch.tensor(
            np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
        )
        flds = eval_torch_fields(coords)
        mu_lam = sutherland_viscosity(flds["T"])
        mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam)
        mu_eff = effective_viscosity(mu_lam, mu_t)
        k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)

        rc = continuity_residual(coords, flds["rho"], flds["u"], flds["v"]).detach().numpy()
        rx, ry = momentum_residuals(coords, flds["rho"], flds["u"], flds["v"], flds["p"], mu_eff)
        re = energy_residual(coords, flds["rho"], flds["u"], flds["v"], flds["T"], mu_eff, k_eff, ref=ref).detach().numpy()

        for eq_name, pred, sym_key in [
            ("continuity", rc, "res_cont"),
            ("mom_x", rx.detach().numpy(), "res_momx"),
            ("mom_y", ry.detach().numpy(), "res_momy"),
            ("energy", re, "res_energy"),
        ]:
            max_abs, mean_abs, rel_l2 = _error_metrics(pred, oracle.eval_scalar(sym_key, x_np, y_np))
            print(f"[AD-MMS {n}x{n}] {eq_name:10s}: max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} rel_l2={rel_l2:.3e}")
            assert rel_l2 < 1e-11, f"{eq_name} AD error exceeded 1e-11 on {n}x{n}"


def test_finite_difference_and_integral_conservation_convergence_rates() -> None:
    """Verify genuine O(h^2) grid refinement error decay between discrete operators and PyTorch AD.

    1) Interior 2nd-order central finite-difference divergence of exact fluxes vs AD residual.
    2) 2D Gauss divergence-theorem trapezoidal integral balance on manufactured energy flux.
    Observed convergence rate p = log2(e_{h} / e_{h/2}) must decrease monotonically near p ~= 2.0.
    """
    ref = BASELINE_NACA0012
    grids = [17, 33, 65, 129]
    fd_errors_momx = []
    fd_errors_ener = []
    gauss_errors_cont = []

    for n in grids:
        xs = np.linspace(DOMAIN_X[0], DOMAIN_X[1], n, dtype=np.float64)
        ys = np.linspace(DOMAIN_Y[0], DOMAIN_Y[1], n, dtype=np.float64)
        dx = xs[1] - xs[0]
        dy = ys[1] - ys[0]
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        coords = torch.tensor(
            np.column_stack([xx.ravel(), yy.ravel()]), dtype=torch.float64, requires_grad=True
        )
        flds = eval_torch_fields(coords)
        mu_lam = sutherland_viscosity(flds["T"])
        mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam)
        mu_eff = effective_viscosity(mu_lam, mu_t)
        k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)

        # AD residuals
        rc_ad = continuity_residual(coords, flds["rho"], flds["u"], flds["v"]).detach().numpy().reshape(n, n)
        rx_ad, _ = momentum_residuals(coords, flds["rho"], flds["u"], flds["v"], flds["p"], mu_eff)
        rx_ad_np = rx_ad.detach().numpy().reshape(n, n)
        re_ad_np = energy_residual(coords, flds["rho"], flds["u"], flds["v"], flds["T"], mu_eff, k_eff, ref=ref).detach().numpy().reshape(n, n)

        # Independent 2nd-order central FD divergence of analytical fluxes from SymPy oracle
        oracle = get_oracle()
        # Use exact analytical interior fluxes on the grid:
        rho_np = flds["rho"].detach().numpy().reshape(n, n)
        u_np = flds["u"].detach().numpy().reshape(n, n)
        v_np = flds["v"].detach().numpy().reshape(n, n)
        p_np = flds["p"].detach().numpy().reshape(n, n)
        txx = oracle.eval_scalar("tau_xx", xx.ravel(), yy.ravel()).reshape(n, n)
        txy = oracle.eval_scalar("tau_xy", xx.ravel(), yy.ravel()).reshape(n, n)
        fx_mx = rho_np * (u_np ** 2) + p_np - txx
        fy_mx = rho_np * u_np * v_np - txy
        fd_rx = (fx_mx[1:-1, 2:] - fx_mx[1:-1, :-2]) / (2.0 * dx) + (fy_mx[2:, 1:-1] - fy_mx[:-2, 1:-1]) / (2.0 * dy)
        fd_errors_momx.append(_error_metrics(fd_rx, rx_ad_np[1:-1, 1:-1]))

        fe_x = (
            oracle.eval_scalar("e_conv_x", xx.ravel(), yy.ravel())
            + oracle.eval_scalar("e_cond_x", xx.ravel(), yy.ravel())
            + oracle.eval_scalar("e_visc_x", xx.ravel(), yy.ravel())
        ).reshape(n, n)
        fe_y = (
            oracle.eval_scalar("e_conv_y", xx.ravel(), yy.ravel())
            + oracle.eval_scalar("e_cond_y", xx.ravel(), yy.ravel())
            + oracle.eval_scalar("e_visc_y", xx.ravel(), yy.ravel())
        ).reshape(n, n)
        fd_re = (fe_x[1:-1, 2:] - fe_x[1:-1, :-2]) / (2.0 * dx) + (fe_y[2:, 1:-1] - fe_y[:-2, 1:-1]) / (2.0 * dy)
        fd_errors_ener.append(_error_metrics(fd_re, re_ad_np[1:-1, 1:-1]))

        # Gauss divergence theorem balance via 2D trapezoidal rule vs AD interior integral
        fx_c = (rho_np * u_np)
        fy_c = (rho_np * v_np)
        flux_right = np.trapezoid(fx_c[:, -1], ys)
        flux_left = -np.trapezoid(fx_c[:, 0], ys)
        flux_top = np.trapezoid(fy_c[-1, :], xs)
        flux_bot = -np.trapezoid(fy_c[0, :], xs)
        boundary_int = flux_right + flux_left + flux_top + flux_bot
        vol_int = np.trapezoid(np.trapezoid(rc_ad, xs, axis=1), ys, axis=0)
        gauss_errors_cont.append(abs(boundary_int - vol_int))

    for label, errs in [("FD_mom_x", fd_errors_momx), ("FD_energy", fd_errors_ener)]:
        for i, n in enumerate(grids):
            max_e, mean_e, rel_e = errs[i]
            rate_str = "   -   " if i == 0 else f"{math.log2(errs[i-1][2] / rel_e):.3f}"
            print(f"[{label:9s} {n:3d}x{n:<3d}] max_abs={max_e:.4e} mean_abs={mean_e:.4e} rel_l2={rel_e:.4e} rate={rate_str}")
            if i > 0:
                assert max_e < errs[i - 1][0]
                assert mean_e < errs[i - 1][1]
                assert rel_e < errs[i - 1][2]
                obs_rate = math.log2(errs[i - 1][2] / rel_e)
                assert 1.85 <= obs_rate <= 2.15, f"{label} convergence rate {obs_rate:.3f} outside O(h^2)"

    for i, n in enumerate(grids):
        g_err = gauss_errors_cont[i]
        rate_str = "   -   " if i == 0 else f"{math.log2(gauss_errors_cont[i-1] / g_err):.3f}"
        print(f"[Gauss_cont {n:3d}x{n:<3d}] abs_imbalance={g_err:.4e} rate={rate_str}")
        if i > 0:
            assert g_err < gauss_errors_cont[i - 1]
            obs_rate = math.log2(gauss_errors_cont[i - 1] / g_err)
            assert 1.90 <= obs_rate <= 2.10, f"Gauss convergence rate {obs_rate:.3f} outside O(h^2)"
