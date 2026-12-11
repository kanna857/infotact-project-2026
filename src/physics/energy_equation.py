"""2D steady compressible RANS conservative total-energy operator.

Note: Consistent with docs/energy_equation_verification.md and
docs/discrete_residual_verification.md, this module implements Fluent's
verified working total-energy PDE:
    div(rho * u * H) = div(k_eff * grad(T)) + div(tau_eff . u)
with H = c_p * T + 0.5 * (u^2 + v^2). Native .cas Scheme flags
(energy/kinetic? #f) and (energy/pressure-work? #f) and unstored Fluent face
operators remain documented caveats distinguishing AD PDE residuals from
Fluent's section 3302 iterative energy residual.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from src.physics.compressible_rans import (
    divergence_2d,
    grad_2d,
    viscous_stress_tensor_2d,
)
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
from src.physics.thermodynamics import total_enthalpy, total_enthalpy_nondim


def energy_flux_components(
    coords: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    T: torch.Tensor,
    mu_eff: torch.Tensor,
    k_eff: torch.Tensor,
    nondim: bool = False,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute decomposed total-energy flux vectors: convective, conductive, viscous work.

    If nondim=False: SI inputs -> fluxes in [W/m^2].
    If nondim=True: dimensionless inputs (coords=(x*,y*), rho*, u*, v*, T*, mu_eff*,
        k_eff_nd = (1/Pr_ref + mu_t*/Pr_t) / Re_c) -> dimensionless fluxes scaled by
        (rho_inf * u_inf * cp * T_inf).
    """
    du_dx, du_dy = grad_2d(u, coords)
    dv_dx, dv_dy = grad_2d(v, coords)
    dT_dx, dT_dy = grad_2d(T, coords)

    mu_factor = (mu_eff * (ref.eckert / ref.re_c)) if nondim else mu_eff
    tau_xx, tau_xy, tau_yy = viscous_stress_tensor_2d(
        du_dx, du_dy, dv_dx, dv_dy, mu_factor
    )

    H = total_enthalpy_nondim(u, v, T, ref) if nondim else total_enthalpy(u, v, T, ref.cp)

    conv_x = rho * u * H
    conv_y = rho * v * H
    cond_x = -k_eff * dT_dx
    cond_y = -k_eff * dT_dy
    visc_x = -(u * tau_xx + v * tau_xy)
    visc_y = -(u * tau_xy + v * tau_yy)

    return {
        "convective": (conv_x, conv_y),
        "conductive": (cond_x, cond_y),
        "viscous_work": (visc_x, visc_y),
        "total": (conv_x + cond_x + visc_x, conv_y + cond_y + visc_y),
    }


def energy_residual(
    coords: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    T: torch.Tensor,
    mu_eff: torch.Tensor,
    k_eff: torch.Tensor,
    nondim: bool = False,
    ref: ReferenceConditions = BASELINE_NACA0012,
    scale_si_to_nondim: bool = False,
) -> torch.Tensor:
    """Compute conservative total-energy residual div(rho*u*H - k_eff*grad(T) - tau_eff.u)."""
    fluxes = energy_flux_components(
        coords=coords,
        rho=rho,
        u=u,
        v=v,
        T=T,
        mu_eff=mu_eff,
        k_eff=k_eff,
        nondim=nondim,
        ref=ref,
    )
    fx, fy = fluxes["total"]
    res = divergence_2d(fx, fy, coords)
    if (not nondim) and scale_si_to_nondim:
        return res / ref.energy_residual_scale
    return res
