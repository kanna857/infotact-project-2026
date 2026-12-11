"""Verified Spalart-Allmaras constants and turbulent-viscosity closure.

VERIFIED COMPONENTS:
- Model constants extracted from Fluent .cas (cb1, cb2, sigma, kappa, cv1, cw2, cw3, derived cw1).
- Turbulent eddy-viscosity algebraic closure: chi = rho*nut/mu_lam, fv1 = chi^3/(chi^3 + cv1^3),
  mu_t = rho*nut*fv1 (verified across 593,208 cells to 4.84e-16 max relative error).

PROVISIONAL / UNRESOLVED (INTENTIONALLY EXCLUDED FROM FULL TRANSPORT PDE):
- Curvature correction factor f_r1 (curvature-correction? = #t, C_curv = 1.0 in .cas).
- Exact production positivity limiter when S_tilde_raw <= 0.
- Implicit/explicit f_t2 trip-term status.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

SA_CLOSURE_VERIFIED: bool = True
SA_TRANSPORT_STATUS: str = "PROVISIONAL_INCONCLUSIVE"
SA_UNRESOLVED_TERMS = (
    "curvature_correction_fr1",
    "production_positivity_limiter",
    "ft2_trip_term_status",
)


@dataclass(frozen=True)
class SAConstants:
    """Verified Spalart-Allmaras model constants from Fluent .cas section 37."""

    cb1: float = 0.1355
    cb2: float = 0.622
    sigma: float = 0.667
    kappa: float = 0.41
    cv1: float = 7.1
    cw2: float = 0.3
    cw3: float = 2.0
    c_curv: float = 1.0

    @property
    def cw1(self) -> float:
        return self.cb1 / (self.kappa ** 2) + (1.0 + self.cb2) / self.sigma


SA_DEFAULTS = SAConstants()


def sa_chi(
    rho: torch.Tensor,
    nut: torch.Tensor,
    mu_lam: torch.Tensor,
) -> torch.Tensor:
    """Dimensionless viscosity ratio chi = rho * nu_tilde / mu_lam."""
    if torch.any(rho <= 0):
        raise ValueError(f"rho must be positive; got min={float(rho.min()):.3e}")
    if torch.any(mu_lam <= 0):
        raise ValueError(f"mu_lam must be positive; got min={float(mu_lam.min()):.3e}")
    if torch.any(nut < 0):
        raise ValueError(f"SA working variable nut must be >= 0; got min={float(nut.min()):.3e}")
    return (rho * nut) / mu_lam


def sa_fv1(chi: torch.Tensor, cv1: float = SA_DEFAULTS.cv1) -> torch.Tensor:
    """Spalart-Allmaras viscous damping function f_v1 = chi^3 / (chi^3 + C_v1^3).

    Uses normalized ratio r = chi / C_v1 so large chi values do not overflow float32.
    """
    r = chi / cv1
    r3 = r * r * r
    return r3 / (r3 + 1.0)


def sa_eddy_viscosity(
    rho: torch.Tensor,
    nut: torch.Tensor,
    mu_lam: torch.Tensor,
    cv1: float = SA_DEFAULTS.cv1,
) -> torch.Tensor:
    """Verified turbulent eddy viscosity closure mu_t = rho * nu_tilde * f_v1(chi)."""
    chi = sa_chi(rho, nut, mu_lam)
    fv1 = sa_fv1(chi, cv1=cv1)
    return rho * nut * fv1


def sa_wall_damping_ansatz(
    wall_dist: torch.Tensor,
    raw_nut: torch.Tensor,
    d0: float,
) -> torch.Tensor:
    """Smooth wall-vanishing and non-negative SA ansatz: d/(d+d0) * softplus(raw_nut)."""
    if d0 <= 0:
        raise ValueError("d0 must be strictly positive.")
    d_nonneg = torch.clamp(wall_dist, min=0.0)
    return (d_nonneg / (d_nonneg + d0)) * F.softplus(raw_nut)
