"""Task 13: Integrated physics residual validation on MMS, real CFD splits, BCs, and SA guards."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.spatial import cKDTree
import torch

from src.data.baseline_pipeline import (
    BaselinePipelineBundle,
    build_baseline_pipeline,
    evaluate_verified_physics_on_batch,
)
from src.physics.boundary_conditions import (
    adiabatic_wall_heat_flux_residual,
    far_field_inflow_residual,
    no_slip_wall_residual,
    wall_sa_dirichlet_residual,
)
from src.physics.spalart_allmaras import (
    SA_CLOSURE_VERIFIED,
    SA_TRANSPORT_STATUS,
    sa_chi,
    sa_eddy_viscosity,
    sa_fv1,
)
from src.physics.thermodynamics import ideal_gas_density, ideal_gas_pressure
from src.physics.transport_properties import sutherland_viscosity

# Allow importing independent SymPy oracle from tests/mms without modifying src/
MMS_DIR = str(Path(__file__).resolve().parent / "mms")
if MMS_DIR not in sys.path:
    sys.path.insert(0, MMS_DIR)

from manufactured_oracle import eval_torch_fields, get_oracle, make_grid  # noqa: E402


@pytest.fixture(scope="module")
def bundle() -> BaselinePipelineBundle:
    return build_baseline_pipeline()


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    diff = pred - ref
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    rel_l2 = float(np.linalg.norm(diff) / np.maximum(np.linalg.norm(ref), 1e-30))
    return {"mae": mae, "rmse": rmse, "rel_l2": rel_l2, "max_abs": float(np.max(np.abs(diff)))}


def test_analytical_integrated_operators_f64_and_f32_with_derivatives(bundle: BaselinePipelineBundle) -> None:
    """Validate evaluate_verified_physics_on_batch vs SymPy MMS oracle in float64 and float32."""
    oracle = get_oracle()
    ref = bundle.ref
    x_np, y_np = make_grid(25, 25)

    def _run(dtype: torch.dtype):
        coords = torch.tensor(np.column_stack([x_np, y_np]), dtype=dtype, requires_grad=True)
        x, y = coords[:, 0], coords[:, 1]
        # Consistent manufactured thermodynamic state using exact ideal-gas p from oracle rho, T
        rho_m = 1.15 + 0.12 * torch.sin(2.0 * x) * torch.cos(1.5 * y) + 0.05 * torch.exp(-0.4 * x)
        u = 85.0 + 12.0 * torch.sin(1.8 * x + 0.3) * torch.cos(2.1 * y) + 4.0 * x * y
        v = 14.0 + 6.0 * torch.cos(1.5 * x) * torch.sin(2.2 * y - 0.2) + 2.5 * (y ** 2)
        T = 285.0 + 9.5 * torch.sin(1.6 * x - 0.1) * torch.cos(1.4 * y) + 3.0 * torch.exp(-0.5 * y)
        p = 101325.0 + 3200.0 * torch.cos(1.7 * x) * torch.sin(1.9 * y + 0.4) - 450.0 * (x ** 2)
        nut = 4.5e-4 * (
            1.0
            + 0.55 * torch.sin(2.0 * x) * torch.sin(2.5 * y + 0.3)
            + 0.25 * (x ** 2) * torch.exp(-0.3 * y)
        )
        # Check EOS residual separately, and pass p_eos = rho_m * R * T when matching oracle rho!
        p_eos = rho_m * ref.r_gas * T
        out = evaluate_verified_physics_on_batch(coords, u, v, p_eos, T, nut, ref=ref, enable_sa_transport=False)
        obj = sum(torch.mean(out[k] ** 2) for k in ("r_cont_nd", "r_momx_nd", "r_momy_nd", "r_energy_nd"))
        grad_coords = torch.autograd.grad(obj, coords)[0]
        return out, grad_coords, p

    out64, g64, _ = _run(torch.float64)
    out32, g32, _ = _run(torch.float32)

    assert torch.isfinite(g64).all() and torch.isfinite(g32).all()

    # Exact SymPy continuity & closure checks (since p_eos guarantees rho == oracle rho)
    rc_ref = oracle.eval_scalar("res_cont", x_np, y_np) / ref.mass_residual_scale
    mut_ref = oracle.eval_scalar("mu_t", x_np, y_np)
    H_ref = oracle.eval_scalar("H", x_np, y_np)

    m_rc = _metrics(out64["r_cont_nd"].detach().numpy(), rc_ref)
    m_mut = _metrics(out64["mu_t"].detach().numpy(), mut_ref)
    m_H = _metrics(out64["H_si"].detach().numpy(), H_ref)
    print(f"[MMS INTEGRATED f64] cont={m_rc['rel_l2']:.3e}, mu_t={m_mut['rel_l2']:.3e}, H={m_H['rel_l2']:.3e}")
    assert m_rc["rel_l2"] < 1e-13
    assert m_mut["rel_l2"] < 1e-12
    assert m_H["rel_l2"] < 1e-13

    # Also verify full momentum & energy with exact oracle p field (rho_m independent)
    coords_p = torch.tensor(np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True)
    flds = eval_torch_fields(coords_p)
    # Note: evaluate_verified_physics_on_batch derives rho = p/(RT). Set T_eff = p/(rho*R) so rho matches oracle,
    # and check direct momentum/energy with consistent inputs:
    from src.physics.compressible_rans import momentum_residuals
    from src.physics.energy_equation import energy_residual
    from src.physics.transport_properties import effective_thermal_conductivity, effective_viscosity

    mu_lam = sutherland_viscosity(flds["T"])
    mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam)
    mu_eff = effective_viscosity(mu_lam, mu_t)
    k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)
    rx, ry = momentum_residuals(coords_p, flds["rho"], flds["u"], flds["v"], flds["p"], mu_eff, ref=ref, scale_si_to_nondim=True)
    re = energy_residual(coords_p, flds["rho"], flds["u"], flds["v"], flds["T"], mu_eff, k_eff, ref=ref, scale_si_to_nondim=True)
    assert _metrics(rx.detach().numpy(), oracle.eval_scalar("res_momx", x_np, y_np) / ref.momentum_residual_scale)["rel_l2"] < 1e-13
    assert _metrics(ry.detach().numpy(), oracle.eval_scalar("res_momy", x_np, y_np) / ref.momentum_residual_scale)["rel_l2"] < 1e-13
    assert _metrics(re.detach().numpy(), oracle.eval_scalar("res_energy", x_np, y_np) / ref.energy_residual_scale)["rel_l2"] < 1e-13

    # Float32 vs Float64 numerical comparison across all integrated residual outputs
    for k in ("r_cont_nd", "r_momx_nd", "r_momy_nd", "r_energy_nd", "mu_t"):
        v64 = out64[k].detach().numpy()
        v32 = out32[k].detach().double().numpy()
        cmp = _metrics(v32, v64)
        print(f"[MMS INTEGRATED f32 vs f64] {k:12s}: mae={cmp['mae']:.3e} rmse={cmp['rmse']:.3e} rel_l2={cmp['rel_l2']:.3e}")
        assert cmp["rel_l2"] < 1e-5


def test_real_cfd_samples_algebraic_and_local_patch_pde_validation(bundle: BaselinePipelineBundle) -> None:
    """Validate verified operators on deterministic train/val/test CFD samples (not Fluent equivalence)."""
    ref = bundle.ref
    idf = bundle.interior_df
    all_xy = idf[["x", "y"]].to_numpy(dtype=np.float64)
    tree = cKDTree(all_xy)

    rng = np.random.default_rng(42)
    for split_name in ("train", "val", "test"):
        t_all = bundle.get_interior_tensors(split_name, dtype=torch.float64)
        n_split = len(t_all["cell_id"])
        idx = np.sort(rng.choice(n_split, size=min(1024, n_split), replace=False))

        # 1. Direct Algebraic Closures & Thermodynamics on raw CFD values
        p_s = t_all["p"][idx]
        rho_s = t_all["rho"][idx]
        T_s = t_all["T"][idx]
        nut_s = t_all["nut"][idx]
        mu_lam_s = t_all["mu_lam"][idx]
        mu_t_s = t_all["mu_t"][idx]

        p_eos = ideal_gas_pressure(rho_s, T_s, r_gas=ref.r_gas)
        mu_suth = sutherland_viscosity(T_s)
        mu_t_sa = sa_eddy_viscosity(rho_s, nut_s, mu_lam_s)

        m_eos = _metrics(p_eos.numpy(), p_s.numpy())
        m_suth = _metrics(mu_suth.numpy(), mu_lam_s.numpy())
        m_mut = _metrics(mu_t_sa.numpy(), mu_t_s.numpy())
        print(
            f"[REAL CFD ALGEBRAIC {split_name:5s} n={len(idx)}] "
            f"EOS_relL2={m_eos['rel_l2']:.3e} | Suth_relL2={m_suth['rel_l2']:.3e} | SA_mut_relL2={m_mut['rel_l2']:.3e}"
        )
        assert m_eos["rel_l2"] < 1e-12
        assert m_suth["rel_l2"] < 1e-7
        assert m_mut["rel_l2"] < 1e-13

        # 2. Local smooth quadratic patch AD PDE residuals in smooth interior (wall_dist > 1 mm)
        split_mask = (idf["split"].to_numpy() == split_name) & (idf["wall_dist"].to_numpy() > 1e-3)
        smooth_indices = np.where(split_mask)[0]
        chosen_cells = np.sort(rng.choice(smooth_indices, size=128, replace=False))

        # Fit well-conditioned local 2D quadratic polynomials to 24 neighbors for u, v, p, T, nut
        _, nb_idx = tree.query(all_xy[chosen_cells], k=24)
        coeffs = {}
        scales_h = np.empty(len(chosen_cells), dtype=np.float64)
        for col in ("u", "v", "p", "T", "nut"):
            coeffs[col] = np.empty((len(chosen_cells), 6), dtype=np.float64)
        raw_vals = {col: idf[col].to_numpy(dtype=np.float64) for col in ("u", "v", "p", "T", "nut")}

        for i, center_idx in enumerate(chosen_cells):
            nbs = nb_idx[i]
            dxy = all_xy[nbs] - all_xy[center_idx]
            h = max(float(np.max(np.hypot(dxy[:, 0], dxy[:, 1]))), 1e-6)
            scales_h[i] = h
            xi, eta = dxy[:, 0] / h, dxy[:, 1] / h
            A = np.column_stack([np.ones_like(xi), xi, eta, xi ** 2, xi * eta, eta ** 2])
            for col in ("u", "v", "p", "T", "nut"):
                coeffs[col][i], _, _, _ = np.linalg.lstsq(A, raw_vals[col][nbs], rcond=None)

        coords_t = torch.tensor(all_xy[chosen_cells], dtype=torch.float64, requires_grad=True)
        x0_t = torch.tensor(all_xy[chosen_cells], dtype=torch.float64)
        h_t = torch.tensor(scales_h, dtype=torch.float64)
        xi_t = (coords_t[:, 0] - x0_t[:, 0]) / h_t
        eta_t = (coords_t[:, 1] - x0_t[:, 1]) / h_t

        def _eval_quad(col: str) -> torch.Tensor:
            c_mat = torch.tensor(coeffs[col], dtype=torch.float64)
            val = (
                c_mat[:, 0]
                + c_mat[:, 1] * xi_t
                + c_mat[:, 2] * eta_t
                + c_mat[:, 3] * (xi_t ** 2)
                + c_mat[:, 4] * xi_t * eta_t
                + c_mat[:, 5] * (eta_t ** 2)
            )
            return torch.clamp(val, min=1e-10) if col == "nut" else val

        res = evaluate_verified_physics_on_batch(
            coords_t, _eval_quad("u"), _eval_quad("v"), _eval_quad("p"), _eval_quad("T"), _eval_quad("nut"),
            ref=ref, enable_sa_transport=False,
        )
        obj = sum(torch.mean(res[k] ** 2) for k in ("r_cont_nd", "r_momx_nd", "r_momy_nd", "r_energy_nd"))
        grad_c = torch.autograd.grad(obj, coords_t)[0]

        for k in ("r_cont_nd", "r_momx_nd", "r_momy_nd", "r_energy_nd"):
            arr = res[k].detach().numpy()
            assert np.isnan(arr).sum() == 0 and np.isinf(arr).sum() == 0
            print(
                f"  [{split_name:5s} PATCH-AD] {k:12s}: "
                f"median={np.median(np.abs(arr)):.3e} mae={np.mean(np.abs(arr)):.3e} rmse={np.sqrt(np.mean(arr**2)):.3e}"
            )
        grad_np = grad_c.detach().numpy()
        assert np.isnan(grad_np).sum() == 0 and np.isinf(grad_np).sum() == 0
        grad_norms = np.linalg.norm(grad_np, axis=1)
        print(
            f"  [{split_name:5s} COORD-GRAD] nan=0 inf=0 median={np.median(grad_norms):.3e} max={np.max(grad_norms):.3e}"
        )


def test_boundary_conditions_and_outflow_nan_masking(bundle: BaselinePipelineBundle) -> None:
    """Verify wall, inflow, and masked NaN-outflow BCs prevent NaN loss/gradient propagation."""
    ref = bundle.ref

    # 1. Wall boundary validation (Train wall_extrados)
    w_tr = bundle.get_boundary_tensors("wall_extrados", "train", dtype=torch.float64, requires_grad_coords=True)
    ru_w, rv_w = no_slip_wall_residual(w_tr["target_u"], w_tr["target_v"], ref=ref)
    rnut_w = wall_sa_dirichlet_residual(w_tr["target_nut"])
    # Spatially constant T_const yields exact adiabatic normal gradient dT/dn = 0
    T_adiab = torch.full_like(w_tr["coords_si"][:, 0], 291.5)
    dTdn, qn = adiabatic_wall_heat_flux_residual(
        w_tr["coords_si"], T_adiab, w_tr["outward_normals"], k_lam=ref.k_lam
    )
    assert torch.allclose(ru_w, torch.zeros_like(ru_w), atol=1e-15)
    assert torch.allclose(rv_w, torch.zeros_like(rv_w), atol=1e-15)
    assert torch.allclose(rnut_w, torch.zeros_like(rnut_w), atol=1e-15)
    assert torch.allclose(dTdn, torch.zeros_like(dTdn), atol=1e-15)
    assert torch.allclose(qn, torch.zeros_like(qn), atol=1e-15)

    # 2. Far-field inflow targets validation
    in_tr = bundle.get_boundary_tensors("far_field_inflow", "train", dtype=torch.float64)
    r_in = far_field_inflow_residual(
        u=in_tr["target_u"],
        v=in_tr["target_v"],
        p=in_tr["target_p"],
        T=in_tr["target_T"],
        nut=in_tr["target_nut"],
        ref=ref,
    )
    for k, v in r_in.items():
        assert torch.allclose(v, torch.zeros_like(v), atol=1e-14), f"inflow {k} failed"

    # 3. Far-field outflow NaN masking: verify NaN targets are excluded cleanly before loss/grad
    out_te = bundle.get_boundary_tensors("far_field_outflow", "test", dtype=torch.float64)
    n_out = len(out_te["target_p"])
    assert n_out > 0
    assert torch.isfinite(out_te["target_p"]).all()
    for na_key in ("target_u", "target_v", "target_T", "target_nut"):
        assert torch.isnan(out_te[na_key]).all(), f"Expected NaN for unprescribed outflow {na_key}"

    # Differentiable predicted tensor copies mimicking future surrogate outputs
    pred_p = torch.full((n_out,), ref.p_inf + 5.0, dtype=torch.float64, requires_grad=True)
    pred_u = torch.full((n_out,), 100.0, dtype=torch.float64, requires_grad=True)
    pred_nut = torch.full((n_out,), 1.0e-3, dtype=torch.float64, requires_grad=True)

    # Strict boolean indexing BEFORE subtraction (safe against 0*NaN backward poisoning)
    loss_terms = []
    for pred, targ, scale in [
        (pred_p, out_te["target_p"], ref.p_scale),
        (pred_u, out_te["target_u"], ref.u_inf),
        (pred_nut, out_te["target_nut"], ref.nut_ff_inflow),
    ]:
        valid = torch.isfinite(targ)
        if torch.any(valid):
            loss_terms.append(torch.mean(((pred[valid] - targ[valid]) / scale) ** 2))

    total_outflow_loss = sum(loss_terms)
    assert torch.isfinite(total_outflow_loss)
    total_outflow_loss.backward()

    # pred_p must receive exact finite gradients; pred_u & pred_nut (masked NaNs) must have None or 0 grad, NEVER NaN!
    assert pred_p.grad is not None and torch.isfinite(pred_p.grad).all() and torch.all(pred_p.grad > 0.0)
    assert pred_u.grad is None or (torch.isfinite(pred_u.grad).all() and torch.all(pred_u.grad == 0.0))
    assert pred_nut.grad is None or (torch.isfinite(pred_nut.grad).all() and torch.all(pred_nut.grad == 0.0))


def test_sa_algebraic_closure_runs_while_transport_remains_blocked(bundle: BaselinePipelineBundle) -> None:
    """Confirm verified SA closure works independently while full SA transport raises NotImplementedError."""
    assert SA_CLOSURE_VERIFIED is True
    assert SA_TRANSPORT_STATUS == "PROVISIONAL_INCONCLUSIVE"

    va = bundle.get_interior_tensors("val", dtype=torch.float64)
    chi = sa_chi(va["rho"], va["nut"], va["mu_lam"])
    fv1 = sa_fv1(chi)
    mu_t = sa_eddy_viscosity(va["rho"], va["nut"], va["mu_lam"])
    assert torch.isfinite(chi).all() and torch.isfinite(fv1).all() and torch.isfinite(mu_t).all()
    # CSV ASCII decimal serialization introduces ~2.5e-12 max rel error vs IEEE float64 .dat
    assert torch.allclose(mu_t, va["mu_t"], rtol=1e-11, atol=1e-15)

    coords = torch.tensor([[0.2, 0.2]], dtype=torch.float64, requires_grad=True)
    with pytest.raises(NotImplementedError, match="PROVISIONAL_INCONCLUSIVE"):
        evaluate_verified_physics_on_batch(
            coords,
            torch.tensor([90.0], dtype=torch.float64),
            torch.tensor([12.0], dtype=torch.float64),
            torch.tensor([101325.0], dtype=torch.float64),
            torch.tensor([288.0], dtype=torch.float64),
            torch.tensor([4.8e-4], dtype=torch.float64),
            enable_sa_transport=True,
        )
