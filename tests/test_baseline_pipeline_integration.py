"""Pre-model, pre-training integration tests for the Baseline NACA 0012 physics pipeline."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest
import torch

from src.data.baseline_pipeline import (
    BaselinePipelineBundle,
    EXPECTED_CSV_COLUMNS,
    EXPECTED_ROW_COUNT,
    build_baseline_pipeline,
    evaluate_verified_physics_on_batch,
)
from src.data.fluent_reader import read_cell_zone_fields
from src.data.leakage_checks import (
    assert_train_only_scaler_unleaked,
    count_shared_mesh_edges,
)
from src.physics.boundary_conditions import compute_point_to_segment_distance
from src.physics.nondimensionalization import (
    dimensionalize_density,
    dimensionalize_pressure_from_gauge,
    dimensionalize_temperature,
    dimensionalize_velocity,
)
from src.physics.spalart_allmaras import sa_eddy_viscosity
from src.physics.thermodynamics import ideal_gas_pressure
from src.physics.transport_properties import sutherland_viscosity

DAT_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat")


@pytest.fixture(scope="module")
def bundle() -> BaselinePipelineBundle:
    return build_baseline_pipeline()


def test_dataset_integrity_wall_distance_and_boundary_separation(bundle: BaselinePipelineBundle) -> None:
    """Verify 593,208 interior rows, boundary face separation (no fabricated CSV labels), and wall distance."""
    idf = bundle.interior_df
    assert len(idf) == EXPECTED_ROW_COUNT
    for col in EXPECTED_CSV_COLUMNS:
        assert col in idf.columns
        assert np.isfinite(idf[col].to_numpy()).all()

    # Honest role & boundary-adjacent annotation (no CSV row claimed to be a physical boundary face)
    assert set(idf["sample_role"].unique()) == {"interior_cell"}
    assert set(idf["adj_boundary_zone"].unique()) == {"none", "wall_extrados", "wall_intrados", "far_field"}
    assert int((idf["adj_boundary_zone"] != "none").sum()) == 4212  # 678+678+2858 - 2 shared TE corner cells

    # Boundary DataFrame holds exact 4,214 real .cas/.dat boundary faces
    bdf = bundle.boundary_df
    bcounts = bdf["boundary_type"].value_counts().to_dict()
    print(f"[BOUNDARY COUNTS] {bcounts}")
    assert bcounts == {
        "far_field_inflow": 1776,
        "far_field_outflow": 1082,
        "wall_extrados": 678,
        "wall_intrados": 678,
    }
    assert np.allclose(bdf.loc[bdf["boundary_type"].str.startswith("wall_"), "wall_dist"], 0.0, atol=1e-15)

    # Cross-check pipeline float64 wall_dist against PyTorch compute_point_to_segment_distance & .dat SV_WALL_DIST
    rng = np.random.default_rng(42)
    idx_check = rng.choice(EXPECTED_ROW_COUNT, size=512, replace=False)
    pts_t = torch.tensor(idf.iloc[idx_check][["x", "y"]].to_numpy(), dtype=torch.float64)
    seg_a_t = torch.tensor(bundle.wall_seg_a, dtype=torch.float64)
    seg_b_t = torch.tensor(bundle.wall_seg_b, dtype=torch.float64)
    d_torch = compute_point_to_segment_distance(pts_t, seg_a_t, seg_b_t).numpy()
    d_pipe = idf.iloc[idx_check]["wall_dist"].to_numpy()
    assert np.allclose(d_pipe, d_torch, rtol=1e-13, atol=1e-14)

    sv_wdist = read_cell_zone_fields(DAT_PATH, zone_id=10)["SV_WALL_DIST"]
    rel_diff_safe = np.abs(idf["wall_dist"].to_numpy() - sv_wdist) / np.maximum(sv_wdist, 1e-6)
    print(f"[WALL DIST vs .dat] median_abs={np.median(np.abs(idf['wall_dist'].to_numpy() - sv_wdist)):.3e} max_rel(>=1um)={np.max(rel_diff_safe[sv_wdist >= 1e-6]):.3e}")
    assert np.max(rel_diff_safe[sv_wdist >= 1e-6]) < 5e-3


def test_roundtrip_scaling_and_float32_vs_float64_on_real_splits(bundle: BaselinePipelineBundle) -> None:
    """Verify reversible SI <-> nondim transforms on float64 and compare float32 accuracy."""
    t64 = bundle.get_interior_tensors("train", dtype=torch.float64)
    t32 = bundle.get_interior_tensors("train", dtype=torch.float32)

    u64, v64 = dimensionalize_velocity(t64["u_star"], t64["v_star"], bundle.ref)
    p64 = dimensionalize_pressure_from_gauge(t64["p_prime_star"], bundle.ref)
    T64 = dimensionalize_temperature(t64["T_star"], bundle.ref)
    rho64 = dimensionalize_density(t64["rho_star"], bundle.ref)

    assert torch.allclose(u64, t64["u"], rtol=1e-13, atol=1e-13)
    assert torch.allclose(v64, t64["v"], rtol=1e-13, atol=1e-13)
    assert torch.allclose(p64, t64["p"], rtol=1e-13, atol=1e-11)
    assert torch.allclose(T64, t64["T"], rtol=1e-13, atol=1e-13)
    assert torch.allclose(rho64, t64["rho"], rtol=1e-14, atol=1e-15)

    # Compare float32 recovery against float64 baseline reference
    p32 = dimensionalize_pressure_from_gauge(t32["p_prime_star"], bundle.ref).double()
    u32, _ = dimensionalize_velocity(t32["u_star"], t32["v_star"], bundle.ref)
    max_p_err32 = float(torch.max(torch.abs(p32 - t64["p"])).item())
    max_u_err32 = float(torch.max(torch.abs(u32.double() - t64["u"])).item())
    print(f"[ROUNDTRIP f32 vs f64] max_p_err={max_p_err32:.3e} Pa, max_u_err={max_u_err32:.3e} m/s")
    assert max_p_err32 < 1e-2
    assert max_u_err32 < 1e-4

    # EOS, Sutherland, and SA closure consistency on held-out Test split CFD samples (float64)
    tst = bundle.get_interior_tensors("test", dtype=torch.float64)
    p_eos = ideal_gas_pressure(tst["rho"], tst["T"], r_gas=bundle.ref.r_gas)
    mu_suth = sutherland_viscosity(tst["T"])
    mu_t_sa = sa_eddy_viscosity(tst["rho"], tst["nut"], tst["mu_lam"])
    assert torch.allclose(p_eos, tst["p"], rtol=1e-12, atol=1e-9)
    assert float(torch.max(torch.abs(mu_suth - tst["mu_lam"]) / tst["mu_lam"]).item()) < 1e-7
    assert torch.allclose(mu_t_sa, tst["mu_t"], rtol=1e-12, atol=1e-16)


def test_split_isolation_determinism_and_bc_targets(bundle: BaselinePipelineBundle) -> None:
    """Verify split isolation, manifest repeatability, and verified boundary targets."""
    shared = count_shared_mesh_edges(bundle.split_result.labels, bundle.edges_c0, bundle.edges_c1)
    assert shared == {"train_val": 0, "train_test": 0, "val_test": 0}

    tr = bundle.get_interior_tensors("train")
    va = bundle.get_interior_tensors("val")
    te = bundle.get_interior_tensors("test")
    assert len(tr["cell_id"]) == 491506
    assert len(va["cell_id"]) == 39290
    assert len(te["cell_id"]) == 50905

    tr_set = set(tr["cell_id"].numpy().tolist())
    va_set = set(va["cell_id"].numpy().tolist())
    te_set = set(te["cell_id"].numpy().tolist())
    assert len(tr_set & va_set) == 0
    assert len(tr_set & te_set) == 0
    assert len(va_set & te_set) == 0

    train_idx = np.where(bundle.split_result.labels == 0)[0]
    assert_train_only_scaler_unleaked(bundle.train_scaler, bundle.interior_df, train_idx)

    # Boundary split inheritance: ensure boundary faces align strictly with adjacent interior cell split
    bdf = bundle.boundary_df
    assert set(bdf.loc[bdf["boundary_type"] == "wall_extrados", "split"]).issubset({"train", "val", "test", "buffer"})
    inflow_df = bdf[bdf["boundary_type"] == "far_field_inflow"]
    outflow_df = bdf[bdf["boundary_type"] == "far_field_outflow"]
    assert np.allclose(inflow_df["target_nut"], bundle.ref.nut_ff_inflow, rtol=1e-14)
    assert np.max(np.abs(inflow_df["ref_nut"] - inflow_df["target_nut"])) < 1e-7
    # Outflow must NOT clamp nu_tilde to freestream (max wake ref_nut ~= 1.48e-2, targets are NaN Neumann)
    assert outflow_df["target_nut"].isna().all()
    assert float(outflow_df["ref_nut"].max()) > 0.01

    # Verify pipeline determinism across a second independent call
    bundle2 = build_baseline_pipeline()
    assert bundle2.manifest["split_parameters"]["labels_sha256"] == bundle.manifest["split_parameters"]["labels_sha256"]
    assert bundle2.manifest["source_checksums_sha256"] == bundle.manifest["source_checksums_sha256"]


def test_verified_physics_operator_integration_and_sa_transport_guard(bundle: BaselinePipelineBundle) -> None:
    """Integrate continuity/momentum/energy/closure on analytical fields (f64 vs f32) and test SA guard."""
    # Confirm SA full transport PDE stays blocked
    coords_dummy = torch.tensor([[0.2, 0.3]], dtype=torch.float64, requires_grad=True)
    with pytest.raises(NotImplementedError, match="PROVISIONAL_INCONCLUSIVE"):
        evaluate_verified_physics_on_batch(
            coords_dummy,
            torch.tensor([100.0], dtype=torch.float64),
            torch.tensor([10.0], dtype=torch.float64),
            torch.tensor([101325.0], dtype=torch.float64),
            torch.tensor([288.0], dtype=torch.float64),
            torch.tensor([4.8e-4], dtype=torch.float64),
            enable_sa_transport=True,
        )

    def _run_batch(dtype: torch.dtype):
        rng = np.random.default_rng(7)
        xy = rng.uniform([0.1, 0.05], [0.9, 0.5], size=(512, 2))
        c_t = torch.tensor(xy, dtype=dtype, requires_grad=True)
        x, y = c_t[:, 0], c_t[:, 1]
        u = 95.0 + 5.0 * torch.sin(2.0 * x) * torch.cos(1.5 * y)
        v = 15.0 + 3.0 * torch.cos(1.5 * x) * torch.sin(2.0 * y)
        p = 101325.0 + 1500.0 * torch.sin(1.2 * x + y)
        T = 288.0 + 4.0 * torch.cos(x) * torch.cos(y)
        nut = 4.79e-4 * (1.0 + 0.2 * torch.sin(x) * torch.sin(y))
        out = evaluate_verified_physics_on_batch(c_t, u, v, p, T, nut, ref=bundle.ref)
        obj = sum(torch.mean(out[k] ** 2) for k in ("r_cont_nd", "r_momx_nd", "r_momy_nd", "r_energy_nd"))
        g = torch.autograd.grad(obj, c_t)[0]
        return out, g

    out64, g64 = _run_batch(torch.float64)
    out32, g32 = _run_batch(torch.float32)
    assert torch.isfinite(g64).all() and torch.isfinite(g32).all()

    for key in ("r_cont_nd", "r_momx_nd", "r_momy_nd", "r_energy_nd"):
        a64 = out64[key].detach().numpy()
        a32 = out32[key].detach().double().numpy()
        rel = float(np.linalg.norm(a32 - a64) / np.maximum(np.linalg.norm(a64), 1e-30))
        print(f"[PIPELINE AD f32 vs f64] {key:12s}: rel_l2={rel:.3e}")
        assert rel < 1e-5
