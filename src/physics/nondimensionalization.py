"""Non-dimensionalization constants and reversible scaling transforms for AeroTwin."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple, TypeVar

import torch

TensorOrFloat = TypeVar("TensorOrFloat", torch.Tensor, float)


@dataclass(frozen=True)
class ReferenceConditions:
    """Immutable aerodynamic and thermodynamic reference scales.

    Defaults match verified ANSYS Fluent 16.2 case constants for the NACA 0012
    baseline (Mach 0.3, AoA 10 deg, c = 0.435 m).
    """

    c: float = 0.4350000023841858
    u_inf: float = 102.0225276220302
    rho_inf: float = 1.225701948054398
    p_inf: float = 101325.0000000004
    t_inf: float = 288.0000000000019
    mu_ref: float = 1.7894e-05
    cp: float = 1006.429992675781
    k_lam: float = 0.02419999986886978
    r_gas: float = 287.03790283203125
    pr_t: float = 0.85
    aoa_deg: float = 10.0
    nut_ff_inflow: float = 0.0004790704628770029

    @property
    def cv(self) -> float:
        return self.cp - self.r_gas

    @property
    def gamma_thermo(self) -> float:
        return self.cp / self.cv

    @property
    def a_inf(self) -> float:
        return math.sqrt(self.gamma_thermo * self.r_gas * self.t_inf)

    @property
    def mach_inf(self) -> float:
        return self.u_inf / self.a_inf

    @property
    def re_c(self) -> float:
        return self.rho_inf * self.u_inf * self.c / self.mu_ref

    @property
    def nu_ref(self) -> float:
        return self.mu_ref / self.rho_inf

    @property
    def pr_ref(self) -> float:
        return self.cp * self.mu_ref / self.k_lam

    @property
    def eckert(self) -> float:
        return (self.u_inf ** 2) / (self.cp * self.t_inf)

    @property
    def p_scale(self) -> float:
        return self.rho_inf * (self.u_inf ** 2)

    @property
    def q_dyn(self) -> float:
        return 0.5 * self.p_scale

    @property
    def p_inf_nd(self) -> float:
        return self.p_inf / self.p_scale

    @property
    def h_ref(self) -> float:
        return self.cp * self.t_inf + 0.5 * (self.u_inf ** 2)

    @property
    def dT_comp(self) -> float:
        return self.t_inf * (self.mach_inf ** 2)

    @property
    def freestream_direction(self) -> Tuple[float, float]:
        rad = math.radians(self.aoa_deg)
        return math.cos(rad), math.sin(rad)

    @property
    def freestream_velocity(self) -> Tuple[float, float]:
        dx, dy = self.freestream_direction
        return self.u_inf * dx, self.u_inf * dy

    @property
    def mass_residual_scale(self) -> float:
        return self.rho_inf * self.u_inf / self.c

    @property
    def momentum_residual_scale(self) -> float:
        return self.p_scale / self.c

    @property
    def energy_residual_scale(self) -> float:
        return self.rho_inf * self.u_inf * self.cp * self.t_inf / self.c


BASELINE_NACA0012 = ReferenceConditions()


def nondimensionalize_coords(
    x: TensorOrFloat, y: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> Tuple[TensorOrFloat, TensorOrFloat]:
    return x / ref.c, y / ref.c


def dimensionalize_coords(
    x_star: TensorOrFloat, y_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> Tuple[TensorOrFloat, TensorOrFloat]:
    return x_star * ref.c, y_star * ref.c


def nondimensionalize_velocity(
    u: TensorOrFloat, v: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> Tuple[TensorOrFloat, TensorOrFloat]:
    return u / ref.u_inf, v / ref.u_inf


def dimensionalize_velocity(
    u_star: TensorOrFloat, v_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> Tuple[TensorOrFloat, TensorOrFloat]:
    return u_star * ref.u_inf, v_star * ref.u_inf


def nondimensionalize_pressure_gauge(
    p: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return (p - ref.p_inf) / ref.p_scale


def dimensionalize_pressure_from_gauge(
    p_prime_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return p_prime_star * ref.p_scale + ref.p_inf


def nondimensionalize_pressure_abs(
    p: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return p / ref.p_scale


def dimensionalize_pressure_from_abs(
    p_abs_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return p_abs_star * ref.p_scale


def pressure_gauge_to_abs_nd(
    p_prime_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return p_prime_star + ref.p_inf_nd


def nondimensionalize_temperature(
    T: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return T / ref.t_inf


def dimensionalize_temperature(
    T_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return T_star * ref.t_inf


def nondimensionalize_temperature_dev(
    T: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return (T - ref.t_inf) / ref.dT_comp


def dimensionalize_temperature_from_dev(
    T_dev_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return T_dev_star * ref.dT_comp + ref.t_inf


def nondimensionalize_density(
    rho: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return rho / ref.rho_inf


def dimensionalize_density(
    rho_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return rho_star * ref.rho_inf


def nondimensionalize_viscosity(
    mu: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return mu / ref.mu_ref


def dimensionalize_viscosity(
    mu_star: TensorOrFloat, ref: ReferenceConditions = BASELINE_NACA0012
) -> TensorOrFloat:
    return mu_star * ref.mu_ref


def nondimensionalize_nut(
    nut: TensorOrFloat,
    ref: ReferenceConditions = BASELINE_NACA0012,
    use_freestream_inflow: bool = False,
) -> TensorOrFloat:
    scale = ref.nut_ff_inflow if use_freestream_inflow else ref.nu_ref
    return nut / scale


def dimensionalize_nut(
    nut_star: TensorOrFloat,
    ref: ReferenceConditions = BASELINE_NACA0012,
    use_freestream_inflow: bool = False,
) -> TensorOrFloat:
    scale = ref.nut_ff_inflow if use_freestream_inflow else ref.nu_ref
    return nut_star * scale
