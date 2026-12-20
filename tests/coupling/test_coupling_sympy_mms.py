"""SymPy MMS mathematical verification for M5 aero-thermal interface coupling."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp
import torch

from src.coupling import (
    CouplingConfig,
    build_sympy_2d_conjugate_oracle,
    build_sympy_planar_conjugate_oracle,
    build_sympy_tilted_varying_k_oracle,
    compare_tensor_against_reference,
    compute_interface_coupling_residuals,
    evaluate_coupling_oracle,
    summarize_coupling_residuals,
)


def test_sympy_planar_3d_conjugate_oracle_constant_k_float64_precision() -> None:
    oracle = build_sympy_planar_conjugate_oracle(z_gamma=0.25, k_fluid=0.04, k_solid=1.60)
    assert oracle["symbolic_temp_jump_gamma"] == sp.Integer(0)
    assert oracle["symbolic_flux_jump_gamma"] == sp.Integer(0)

    rng = np.random.default_rng(42)
    n_pts = 48
    xy = rng.uniform(0.0, 1.0, size=(n_pts, 2))
    z = np.full((n_pts, 1), oracle["z_gamma"], dtype=np.float64)
    t = rng.uniform(0.0, 1.0, size=(n_pts, 1))
    coords_np = np.hstack([xy, z, t])
    ref = evaluate_coupling_oracle(oracle, coords_np)

    # Confirm distinct normal temperature gradients on fluid vs solid sides (k_f != k_s)
    assert np.max(np.abs(ref["grad_T_fluid_z"] - ref["grad_T_solid_z"])) > 1000.0

    coords_f = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    coords_s = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    normals = torch.tensor(
        np.tile(oracle["normal_solid_to_fluid"], (n_pts, 1)), dtype=torch.float64
    )

    # Build PyTorch expressions identical to SymPy oracle inside AD graph
    def _t_gamma(c: torch.Tensor) -> torch.Tensor:
        return 320.0 + 15.0 * torch.exp(-0.3 * c[:, 3]) * torch.cos(1.2 * c[:, 0] + 0.1) * torch.sin(
            1.4 * c[:, 1] + 0.2
        )

    def _g_flux(c: torch.Tensor) -> torch.Tensor:
        return 450.0 * torch.exp(-0.2 * c[:, 3]) * (
            1.0 + 0.3 * torch.sin(1.1 * c[:, 0]) * torch.cos(0.9 * c[:, 1])
        )

    dz_f = coords_f[:, 2] - oracle["z_gamma"]
    dz_s = coords_s[:, 2] - oracle["z_gamma"]
    T_fluid = _t_gamma(coords_f) - (_g_flux(coords_f) / oracle["k_fluid_val"]) * dz_f - 5.0 * (dz_f ** 2)
    T_solid = _t_gamma(coords_s) - (_g_flux(coords_s) / oracle["k_solid_val"]) * dz_s + 8.0 * (dz_s ** 2)

    res = compute_interface_coupling_residuals(
        T_fluid=T_fluid,
        T_solid=T_solid,
        coords_fluid=coords_f,
        coords_solid=coords_s,
        interface_normals=normals,
        k_fluid=oracle["k_fluid_val"],
        k_solid=oracle["k_solid_val"],
        include_non_adiabatic_fluid_wall=True,
        config=CouplingConfig(stage="TWO_WAY_CHT_STAGE_C", spatial_dim=3, dtype="float64"),
    )

    summary = summarize_coupling_residuals(res)
    assert summary["temperature_max_abs_K"] < 1e-12
    assert summary["heat_flux_max_abs_W_m2"] < 1e-12
    assert summary["non_adiabatic_wall_max_abs_W_m2"] < 1e-12

    qf_cmp = compare_tensor_against_reference(
        res["fluid_flux_details"]["q_normal_W_m2"], ref["q_fluid_n"], name="q_fluid_n"
    )
    qs_cmp = compare_tensor_against_reference(
        res["solid_flux_details"]["q_normal_W_m2"], ref["q_solid_n"], name="q_solid_n"
    )
    assert qf_cmp["max_abs_error"] < 1e-12
    assert qf_cmp["rel_l2"] < 1e-12
    assert qs_cmp["max_abs_error"] < 1e-12
    assert qs_cmp["rel_l2"] < 1e-12


def test_sympy_tilted_3d_varying_conductivity_and_normal_orientation() -> None:
    oracle = build_sympy_tilted_varying_k_oracle(k_fluid_0=0.06, k_solid_0=2.40)
    assert oracle["symbolic_temp_jump_gamma"] == sp.Integer(0)
    assert oracle["symbolic_flux_jump_gamma"] == sp.Integer(0)

    rng = np.random.default_rng(123)
    n_pts = 40
    x_np = rng.uniform(-0.2, 0.8, size=n_pts)
    y_np = rng.uniform(-0.2, 0.8, size=n_pts)
    z_np = oracle["z_on_plane_fn"](x_np, y_np)
    t_np = rng.uniform(0.0, 1.0, size=n_pts)
    coords_np = np.column_stack([x_np, y_np, z_np, t_np])
    ref = evaluate_coupling_oracle(oracle, coords_np)

    coords_f = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    coords_s = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    n_solid_to_fluid = torch.tensor(
        np.tile(oracle["normal_solid_to_fluid"], (n_pts, 1)), dtype=torch.float64
    )
    n_fluid_outward = -n_solid_to_fluid

    def _fields(c: torch.Tensor):
        dx = c[:, 0] - 0.1
        dy = c[:, 1] - 0.2
        dz = c[:, 2] - 0.3
        phi = (1.0 / 3.0) * dx - (2.0 / 3.0) * dy + (2.0 / 3.0) * dz
        s1 = (2.0 * dx + dy) / np.sqrt(5.0)
        s2 = (-2.0 * dx + 4.0 * dy + 5.0 * dz) / (3.0 * np.sqrt(5.0))
        t_gamma = 310.0 + 12.0 * torch.exp(-0.25 * c[:, 3]) * (
            torch.cos(1.1 * s1 + 0.3) + 0.5 * torch.sin(0.9 * s2)
        )
        g_flux = 600.0 * torch.exp(-0.15 * c[:, 3]) * (
            1.0 + 0.25 * torch.cos(1.3 * s1) * torch.sin(0.8 * s2 + 0.4)
        )
        k_s = 2.40 * (1.0 + 0.35 * torch.sin(1.2 * c[:, 0]) + 0.20 * torch.cos(0.9 * c[:, 1]) + 0.15 * dz)
        k_f = 0.06 * (1.0 + 0.25 * torch.cos(1.5 * c[:, 0]) + 0.30 * torch.sin(1.1 * c[:, 2]))
        return t_gamma, g_flux, phi, k_f, k_s

    tg_f, g_f, phi_f, k_f, _ = _fields(coords_f)
    tg_s, g_s, phi_s, _, k_s = _fields(coords_s)
    T_fluid = tg_f - (g_f / k_f) * phi_f - 3.0 * (phi_f ** 2)
    T_solid = tg_s - (g_s / k_s) * phi_s + 4.0 * (phi_s ** 2)

    # Verify with separate opposing fluid/solid normals (auto-checked & aligned)
    res = compute_interface_coupling_residuals(
        T_fluid=T_fluid,
        T_solid=T_solid,
        coords_fluid=coords_f,
        coords_solid=coords_s,
        fluid_normals=n_fluid_outward,
        solid_normals=n_solid_to_fluid,
        k_fluid=k_f.detach(),
        k_solid=k_s.detach(),
        config=CouplingConfig(stage="TWO_WAY_CHT_STAGE_C", spatial_dim=3, dtype="float64"),
    )
    summary = summarize_coupling_residuals(res)
    assert summary["temperature_max_abs_K"] < 1e-12
    assert summary["heat_flux_max_abs_W_m2"] < 1e-12

    qf_cmp = compare_tensor_against_reference(
        res["fluid_flux_details"]["q_normal_W_m2"], ref["q_fluid_n"], name="tilted_qf"
    )
    assert qf_cmp["max_abs_error"] < 1e-12
    assert qf_cmp["rel_l2"] < 1e-12

    # Controlled perturbation test: +2.5 K jump on T_fluid must produce exact 2.5 K residual
    res_perturbed = compute_interface_coupling_residuals(
        T_fluid=T_fluid + 2.5,
        T_solid=T_solid,
        coords_fluid=coords_f,
        coords_solid=coords_s,
        interface_normals=n_solid_to_fluid,
        k_fluid=k_f.detach(),
        k_solid=k_s.detach(),
    )
    assert float(res_perturbed["temperature_continuity"]["mae_K"].detach()) == pytest.approx(2.5, abs=1e-12)


def test_sympy_2d_conjugate_oracle_float64_precision() -> None:
    oracle = build_sympy_2d_conjugate_oracle(y_gamma=0.0, k_fluid=0.03, k_solid=1.20)
    assert oracle["symbolic_temp_jump_gamma"] == sp.Integer(0)
    assert oracle["symbolic_flux_jump_gamma"] == sp.Integer(0)

    x_np = np.linspace(-0.2, 0.6, 25, dtype=np.float64)
    y_np = np.zeros_like(x_np)
    coords_np = np.column_stack([x_np, y_np])
    ref = evaluate_coupling_oracle(oracle, coords_np)

    coords_f = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    coords_s = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    normals = torch.tensor(np.tile(oracle["normal_solid_to_fluid"], (len(x_np), 1)), dtype=torch.float64)

    def _t_gamma(c: torch.Tensor) -> torch.Tensor:
        return 300.0 + 10.0 * torch.cos(2.0 * c[:, 0] + 0.25)

    def _g_flux(c: torch.Tensor) -> torch.Tensor:
        return 300.0 * (1.0 + 0.4 * torch.sin(1.7 * c[:, 0]))

    T_fluid = _t_gamma(coords_f) - (_g_flux(coords_f) / oracle["k_fluid_val"]) * coords_f[:, 1] - 2.5 * (
        coords_f[:, 1] ** 2
    )
    T_solid = _t_gamma(coords_s) - (_g_flux(coords_s) / oracle["k_solid_val"]) * coords_s[:, 1] + 6.0 * (
        coords_s[:, 1] ** 2
    )

    res = compute_interface_coupling_residuals(
        T_fluid=T_fluid,
        T_solid=T_solid,
        coords_fluid=coords_f,
        coords_solid=coords_s,
        interface_normals=normals,
        k_fluid=oracle["k_fluid_val"],
        k_solid=oracle["k_solid_val"],
        config=CouplingConfig(stage="TWO_WAY_CHT_STAGE_C", spatial_dim=2, dtype="float64"),
    )
    summary = summarize_coupling_residuals(res)
    assert summary["temperature_max_abs_K"] < 1e-12
    assert summary["heat_flux_max_abs_W_m2"] < 1e-12
    qf_cmp = compare_tensor_against_reference(
        res["fluid_flux_details"]["q_normal_W_m2"], ref["q_fluid_n"], name="2d_qf"
    )
    assert qf_cmp["max_abs_error"] < 1e-12
