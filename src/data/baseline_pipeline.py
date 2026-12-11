"""Baseline NACA 0012 physics data pipeline (pre-model, pre-training integration).

Integrates strictly verified components from Tasks 1-11:
- Read-only CSV validation & SHA-256 verification
- Tier 1 2-hop mesh-buffered spatial split & train-only empirical scalers
- Verified nondimensionalization, ideal-gas thermodynamics, Sutherland viscosity
- SA algebraic closure (chi, f_v1, mu_t) ONLY (SA transport PDE kept disabled)
- Exact float64 geometric wall distance (separated from SA)
- Genuine .cas/.dat boundary face extraction (wall + classified far-field inflow/outflow)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch

from src.data.leakage_checks import (
    assert_boundary_interior_disjoint,
    assert_disjoint_and_complete_splits,
    assert_train_only_scaler_unleaked,
    check_duplicate_coordinates,
    compute_min_centroid_separation,
    count_shared_mesh_edges,
)
from src.data.spatial_split import (
    SPLIT_IDS,
    SpatialSplitResult,
    build_baseline_spatial_split,
    fit_train_only_scaler,
)
from src.data.split_metadata import build_split_manifest, compute_file_sha256
from src.physics.boundary_conditions import (
    adiabatic_wall_heat_flux_residual,
    classify_far_field_faces,
    far_field_inflow_residual,
    far_field_outflow_residual,
    no_slip_wall_residual,
    wall_sa_dirichlet_residual,
)
from src.physics.compressible_rans import continuity_residual, momentum_residuals
from src.physics.energy_equation import energy_residual
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    ReferenceConditions,
    dimensionalize_density,
    dimensionalize_pressure_from_gauge,
    dimensionalize_temperature,
    dimensionalize_velocity,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_nut,
    nondimensionalize_pressure_abs,
    nondimensionalize_pressure_gauge,
    nondimensionalize_temperature,
    nondimensionalize_temperature_dev,
    nondimensionalize_velocity,
    nondimensionalize_viscosity,
)
from src.physics.spalart_allmaras import (
    SA_CLOSURE_VERIFIED,
    SA_TRANSPORT_STATUS,
    sa_eddy_viscosity,
)
from src.physics.thermodynamics import (
    ideal_gas_density_from_gauge_nondim,
    ideal_gas_pressure,
    total_enthalpy,
    total_enthalpy_nondim,
)
from src.physics.transport_properties import (
    effective_conductivity_nondim_coeff,
    effective_thermal_conductivity,
    effective_viscosity,
    sutherland_viscosity,
)

EXPECTED_CSV_COLUMNS = ("x", "y", "p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t")
EXPECTED_ROW_COUNT = 593_208
SCALER_TARGET_COLUMNS = ("p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t")


@dataclass
class BoundaryZoneGeometry:
    zone_id: int
    zone_name: str
    midpoints: np.ndarray  # (M, 2) float64 [m]
    outward_normals: np.ndarray  # (M, 2) float64 unit vector pointing out of cell c0
    lengths: np.ndarray  # (M,) float64 [m]
    adj_c0: np.ndarray  # (M,) int64 0-based cell index
    seg_a: np.ndarray  # (M, 2) float64 [m]
    seg_b: np.ndarray  # (M, 2) float64 [m]


@dataclass
class BaselinePipelineBundle:
    """Immutable validated data container for pre-model Tier 1 physics integration."""

    ref: ReferenceConditions
    interior_df: pd.DataFrame
    boundary_df: pd.DataFrame
    split_result: SpatialSplitResult
    train_scaler: Dict[str, Dict[str, float]]
    manifest: Dict[str, object]
    wall_seg_a: np.ndarray
    wall_seg_b: np.ndarray
    edges_c0: np.ndarray
    edges_c1: np.ndarray
    limitations: Tuple[str, ...]

    def get_interior_tensors(
        self,
        split_name: str,
        dtype: torch.dtype = torch.float64,
        requires_grad_coords: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Return strictly isolated SI + nondimensional tensors for one Tier 1 split."""
        if split_name not in ("train", "val", "test"):
            raise ValueError(f"Invalid split_name '{split_name}'; choose train/val/test.")
        mask = self.split_result.labels == SPLIT_IDS[split_name]
        sub = self.interior_df.loc[mask]

        def _t(col: str, req_grad: bool = False) -> torch.Tensor:
            return torch.tensor(sub[col].to_numpy(), dtype=dtype, requires_grad=req_grad)

        coords_si = torch.tensor(
            sub[["x", "y"]].to_numpy(), dtype=dtype, requires_grad=requires_grad_coords
        )
        coords_nd = torch.tensor(
            sub[["x_star", "y_star"]].to_numpy(), dtype=dtype, requires_grad=requires_grad_coords
        )
        return {
            "cell_id": torch.tensor(sub["cell_id"].to_numpy(), dtype=torch.int64),
            "coords_si": coords_si,
            "coords_nd": coords_nd,
            "wall_dist": _t("wall_dist"),
            "wall_dist_star": _t("wall_dist_star"),
            "p": _t("p"),
            "u": _t("u"),
            "v": _t("v"),
            "T": _t("T"),
            "rho": _t("rho"),
            "mu_lam": _t("mu_lam"),
            "nut": _t("nut"),
            "mu_t": _t("mu_t"),
            "u_star": _t("u_star"),
            "v_star": _t("v_star"),
            "p_prime_star": _t("p_prime_star"),
            "p_abs_star": _t("p_abs_star"),
            "T_star": _t("T_star"),
            "T_dev_star": _t("T_dev_star"),
            "rho_star": _t("rho_star"),
            "mu_lam_star": _t("mu_lam_star"),
            "mu_t_star": _t("mu_t_star"),
            "nut_star": _t("nut_star"),
            "nut_ff_star": _t("nut_ff_star"),
        }

    def get_boundary_tensors(
        self,
        boundary_type: str,
        split_name: str,
        dtype: torch.dtype = torch.float64,
        requires_grad_coords: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Return strictly isolated boundary-face tensors for a verified zone type & split."""
        if split_name not in ("train", "val", "test"):
            raise ValueError(f"Invalid split_name '{split_name}'; choose train/val/test.")
        sub = self.boundary_df[
            (self.boundary_df["boundary_type"] == boundary_type)
            & (self.boundary_df["split"] == split_name)
        ]
        out: Dict[str, torch.Tensor] = {
            "coords_si": torch.tensor(
                sub[["x", "y"]].to_numpy(), dtype=dtype, requires_grad=requires_grad_coords
            ),
            "coords_nd": torch.tensor(
                sub[["x_star", "y_star"]].to_numpy(), dtype=dtype, requires_grad=requires_grad_coords
            ),
            "outward_normals": torch.tensor(sub[["nx_out", "ny_out"]].to_numpy(), dtype=dtype),
            "face_length": torch.tensor(sub["ds"].to_numpy(), dtype=dtype),
            "adj_c0": torch.tensor(sub["adj_c0"].to_numpy(), dtype=torch.int64),
        }
        for col in (
            "target_u", "target_v", "target_p", "target_T", "target_nut", "target_q_n",
            "ref_p", "ref_u", "ref_v", "ref_T", "ref_nut", "ref_flux",
        ):
            if col in sub.columns:
                out[col] = torch.tensor(sub[col].to_numpy(), dtype=dtype)
        return out


def load_and_validate_baseline_csv(csv_path: Path) -> pd.DataFrame:
    """Read naca0012_cell_data.csv read-only and enforce strict schema/finite/positivity invariants."""
    df = pd.read_csv(csv_path, dtype=np.float64)
    if tuple(df.columns) != EXPECTED_CSV_COLUMNS:
        raise ValueError(f"Unexpected CSV columns {tuple(df.columns)} != {EXPECTED_CSV_COLUMNS}")
    if len(df) != EXPECTED_ROW_COUNT:
        raise ValueError(f"Unexpected CSV row count {len(df)} != {EXPECTED_ROW_COUNT}")
    arr = df.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite NaN/Inf values detected in baseline CSV.")
    for pos_col in ("p", "T", "rho", "mu_lam"):
        if np.any(df[pos_col].to_numpy() <= 0.0):
            raise ValueError(f"Non-positive physical value found in '{pos_col}'.")
    for nonneg_col in ("nut", "mu_t"):
        if np.any(df[nonneg_col].to_numpy() < 0.0):
            raise ValueError(f"Negative value found in '{nonneg_col}'.")
    if check_duplicate_coordinates(df["x"].to_numpy(), df["y"].to_numpy()) != 0:
        raise ValueError("Duplicate (x, y) centroid coordinates detected in baseline CSV.")
    return df


def read_cas_mesh_connectivity(
    cas_path: Path, cell_xy: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Dict[int, BoundaryZoneGeometry]]:
    """Read interior cell edges (zone 11) & boundary face zones (12, 13, 14) in one .cas pass."""
    cas = cas_path.read_bytes()

    idx3010 = cas.find(b"(3010 ")
    if idx3010 == -1:
        raise ValueError(f"Node section (3010) not found in {cas_path}")
    paren = cas.find(b"\n(", idx3010)
    parts = re.findall(r"[0-9a-fA-F]+", cas[idx3010:paren].decode("latin1"))
    n_nodes = int(parts[3], 16) - int(parts[2], 16) + 1
    nodes = np.frombuffer(cas[paren + 2 : paren + 2 + 16 * n_nodes], dtype="<f8").reshape(n_nodes, 2).copy()

    def _parse_zone_faces(zid: int) -> np.ndarray:
        pat = rf"\(3013\s+\({zid:x}\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\d+\s+2\)\r?\n\(".encode()
        mz = re.search(pat, cas)
        if mz is None:
            raise ValueError(f"Face zone {zid} (section 3013) not found in {cas_path}")
        nf = int(mz.group(2), 16) - int(mz.group(1), 16) + 1
        return np.frombuffer(cas[mz.end() : mz.end() + 16 * nf], dtype="<i4").reshape(nf, 4)

    f11 = _parse_zone_faces(11)
    c0_int = f11[:, 2].astype(np.int64) - 1
    c1_int = f11[:, 3].astype(np.int64) - 1
    valid_int = (c0_int >= 0) & (c1_int >= 0)

    zone_names = {12: "extrados", 13: "intrados", 14: "far_field"}
    boundary_zones: Dict[int, BoundaryZoneGeometry] = {}
    for zid, zname in zone_names.items():
        farr = _parse_zone_faces(zid)
        p0 = nodes[farr[:, 0] - 1]
        p1 = nodes[farr[:, 1] - 1]
        adj_c0 = farr[:, 2].astype(np.int64) - 1
        mids = 0.5 * (p0 + p1)
        dx = p1[:, 0] - p0[:, 0]
        dy = p1[:, 1] - p0[:, 1]
        ds = np.hypot(dx, dy)
        # Normal candidate oriented strictly outward from adjacent cell centroid c0
        nx = dy / ds
        ny = -dx / ds
        to_face = mids - cell_xy[adj_c0]
        flip = (nx * to_face[:, 0] + ny * to_face[:, 1]) < 0.0
        nx = np.where(flip, -nx, nx)
        ny = np.where(flip, -ny, ny)
        boundary_zones[zid] = BoundaryZoneGeometry(
            zone_id=zid,
            zone_name=zname,
            midpoints=mids,
            outward_normals=np.column_stack([nx, ny]),
            lengths=ds,
            adj_c0=adj_c0,
            seg_a=p0,
            seg_b=p1,
        )

    return c0_int[valid_int].copy(), c1_int[valid_int].copy(), boundary_zones


def compute_exact_wall_distance_float64(
    points_xy: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray
) -> np.ndarray:
    """Exact vectorized cKDTree-certified Euclidean point-to-segment distance in float64 [m]."""
    mids = 0.5 * (seg_a + seg_b)
    ab = seg_b - seg_a
    ab_len_sq = np.maximum(np.sum(ab * ab, axis=1), 1e-30)
    h_max = 0.5 * float(np.sqrt(np.max(ab_len_sq)))
    tree = cKDTree(mids)

    n = len(points_xy)
    k = min(32, len(seg_a))
    mid_dists_k, knn_idx = tree.query(points_xy, k=k, workers=-1)
    if k == 1:
        mid_dists_k = mid_dists_k[:, None]
        knn_idx = knn_idx[:, None]

    # Chunked K-segment exact distance
    d_out = np.empty(n, dtype=np.float64)
    for start in range(0, n, 32768):
        end = min(start + 32768, n)
        pts = points_xy[start:end]
        idx_mat = knn_idx[start:end]
        a = seg_a[idx_mat]
        b_vec = ab[idx_mat]
        denom = ab_len_sq[idx_mat]
        t = np.clip(np.sum((pts[:, None, :] - a) * b_vec, axis=2) / denom, 0.0, 1.0)
        proj = a + t[:, :, None] * b_vec
        d_out[start:end] = np.sqrt(np.min(np.sum((pts[:, None, :] - proj) ** 2, axis=2), axis=1))

    # Triangle-inequality exactness certificate:
    # Any segment j outside the k-nearest midpoints has ||m_j - p|| >= mid_dists_k[:, -1],
    # so dist(p, seg_j) >= mid_dists_k[:, -1] - h_max. Whenever d_out + h_max <= mid_dists_k[:, -1],
    # no unvisited segment can yield a smaller distance. Refine the remaining subset exactly.
    uncertain = np.where((d_out + h_max) > mid_dists_k[:, -1])[0]
    if len(uncertain) > 0:
        for start in range(0, len(uncertain), 4096):
            batch_idx = uncertain[start : start + 4096]
            pts = points_xy[batch_idx]
            t = np.clip(
                np.sum((pts[:, None, :] - seg_a[None, :, :]) * ab[None, :, :], axis=2) / ab_len_sq[None, :],
                0.0,
                1.0,
            )
            proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
            d_out[batch_idx] = np.sqrt(np.min(np.sum((pts[:, None, :] - proj) ** 2, axis=2), axis=1))

    return d_out


def _read_dat_face_zone_fields(dat_bytes: bytes, zone_id: int) -> Dict[str, np.ndarray]:
    pat = rf'\(0 "([^"]+),\s*domain\s+\d+,\s*[^\n]*zone\s+{zone_id},\s*(\d+)\s+faces:"\)\r?\n\((3300|3314)\s+\(([^\)]+)\)\r?\n\('.encode()
    out: Dict[str, np.ndarray] = {}
    for m in re.finditer(pat, dat_bytes):
        name = m.group(1).decode("latin1")
        nf = int(m.group(2))
        dim = int(m.group(4).decode("latin1").split()[2])
        arr = np.frombuffer(dat_bytes[m.end() : m.end() + 8 * dim * nf], dtype="<f8")
        out[name] = arr.reshape(nf, dim).copy() if dim > 1 else arr.copy()
    return out


def build_boundary_face_dataframe(
    boundary_zones: Mapping[int, BoundaryZoneGeometry],
    dat_path: Path,
    split_labels: np.ndarray,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> pd.DataFrame:
    """Assemble verified boundary-face DataFrame from .cas zones 12, 13, 14 and .dat face arrays."""
    dat_bytes = dat_path.read_bytes()
    id_to_split = {v: k for k, v in SPLIT_IDS.items()}
    u_inf, v_inf = ref.freestream_velocity
    rows = []

    for zid in (12, 13):
        bz = boundary_zones[zid]
        zf = _read_dat_face_zone_fields(dat_bytes, zid)
        nf = len(bz.adj_c0)
        xs, ys = nondimensionalize_coords(bz.midpoints[:, 0], bz.midpoints[:, 1], ref)
        for i in range(nf):
            rows.append({
                "zone_id": zid,
                "boundary_type": f"wall_{bz.zone_name}",
                "x": float(bz.midpoints[i, 0]),
                "y": float(bz.midpoints[i, 1]),
                "x_star": float(xs[i]),
                "y_star": float(ys[i]),
                "nx_out": float(bz.outward_normals[i, 0]),
                "ny_out": float(bz.outward_normals[i, 1]),
                "ds": float(bz.lengths[i]),
                "wall_dist": 0.0,
                "adj_c0": int(bz.adj_c0[i]),
                "split": id_to_split[int(split_labels[bz.adj_c0[i]])],
                "target_u": 0.0,
                "target_v": 0.0,
                "target_p": np.nan,
                "target_T": np.nan,
                "target_nut": 0.0,
                "target_q_n": 0.0,
                "bc_policy": "no_slip_adiabatic_zero_nut",
                "ref_p": float(zf["SV_P"][i]),
                "ref_u": 0.0,
                "ref_v": 0.0,
                "ref_T": float(zf["SV_T"][i]),
                "ref_nut": float(zf["SV_NUT"][i]),
                "ref_flux": float(zf["SV_FLUX"][i]),
            })

    # Far-field zone 14: classify inflow vs outflow via verified operator
    bz14 = boundary_zones[14]
    zf14 = _read_dat_face_zone_fields(dat_bytes, 14)
    wall_a = np.vstack([boundary_zones[12].seg_a, boundary_zones[13].seg_a])
    wall_b = np.vstack([boundary_zones[12].seg_b, boundary_zones[13].seg_b])
    d14 = compute_exact_wall_distance_float64(bz14.midpoints, wall_a, wall_b)
    inflow_mask, _ = classify_far_field_faces(
        torch.tensor(bz14.outward_normals, dtype=torch.float64),
        ref.freestream_direction,
    )
    inflow_np = inflow_mask.numpy()
    xs14, ys14 = nondimensionalize_coords(bz14.midpoints[:, 0], bz14.midpoints[:, 1], ref)

    for i in range(len(bz14.adj_c0)):
        is_in = bool(inflow_np[i])
        rows.append({
            "zone_id": 14,
            "boundary_type": "far_field_inflow" if is_in else "far_field_outflow",
            "x": float(bz14.midpoints[i, 0]),
            "y": float(bz14.midpoints[i, 1]),
            "x_star": float(xs14[i]),
            "y_star": float(ys14[i]),
            "nx_out": float(bz14.outward_normals[i, 0]),
            "ny_out": float(bz14.outward_normals[i, 1]),
            "ds": float(bz14.lengths[i]),
            "wall_dist": float(d14[i]),
            "adj_c0": int(bz14.adj_c0[i]),
            "split": id_to_split[int(split_labels[bz14.adj_c0[i]])],
            "target_u": float(u_inf) if is_in else np.nan,
            "target_v": float(v_inf) if is_in else np.nan,
            "target_p": float(ref.p_inf),
            "target_T": float(ref.t_inf) if is_in else np.nan,
            "target_nut": float(ref.nut_ff_inflow) if is_in else np.nan,
            "target_q_n": np.nan,
            "bc_policy": "far_field_dirichlet_inflow" if is_in else "far_field_pressure_zero_normal_grad",
            "ref_p": float(zf14["SV_P"][i]),
            "ref_u": float(zf14["SV_U"][i]),
            "ref_v": float(zf14["SV_V"][i]),
            "ref_T": float(zf14["SV_T"][i]),
            "ref_nut": float(zf14["SV_NUT"][i]),
            "ref_flux": float(zf14["SV_FLUX"][i]),
        })

    return pd.DataFrame(rows)


def build_baseline_pipeline(
    csv_path: Path = Path("datasets/processed/naca0012_cell_data.csv"),
    cas_path: Path = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas"),
    dat_path: Path = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat"),
    ref: ReferenceConditions = BASELINE_NACA0012,
    buffer_hops: int = 2,
    seed: int = 42,
) -> BaselinePipelineBundle:
    """Construct the complete verified, leakage-free baseline physics data bundle."""
    df = load_and_validate_baseline_csv(csv_path)
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    cell_xy = np.column_stack([x, y])

    c0_int, c1_int, boundary_zones = read_cas_mesh_connectivity(cas_path, cell_xy)
    wall_seg_a = np.vstack([boundary_zones[12].seg_a, boundary_zones[13].seg_a])
    wall_seg_b = np.vstack([boundary_zones[12].seg_b, boundary_zones[13].seg_b])

    split_res = build_baseline_spatial_split(
        x=x, y=y, edges_c0=c0_int, edges_c1=c1_int, chord=ref.c, buffer_hops=buffer_hops, seed=seed
    )
    assert_disjoint_and_complete_splits(split_res.labels, EXPECTED_ROW_COUNT)
    shared_edges = count_shared_mesh_edges(split_res.labels, c0_int, c1_int)
    if any(v != 0 for v in shared_edges.values()):
        raise AssertionError(f"Non-zero shared mesh edges detected: {shared_edges}")
    min_gaps = compute_min_centroid_separation(x, y, split_res.labels)

    # Boundary vs interior centroid disjointness check & adj_boundary_zone honest annotation
    all_bc_mids = np.vstack([boundary_zones[z].midpoints for z in (12, 13, 14)])
    assert_boundary_interior_disjoint(cell_xy, all_bc_mids)

    adj_zone_col = np.full(EXPECTED_ROW_COUNT, "none", dtype=object)
    adj_zone_col[boundary_zones[14].adj_c0] = "far_field"
    adj_zone_col[boundary_zones[12].adj_c0] = "wall_extrados"
    adj_zone_col[boundary_zones[13].adj_c0] = "wall_intrados"

    # Compute exact float64 geometric wall distance (independent of SA transport)
    wdist = compute_exact_wall_distance_float64(cell_xy, wall_seg_a, wall_seg_b)

    # Assemble augmented interior DataFrame (source CSV itself is never altered on disk)
    id_to_split = {v: k for k, v in SPLIT_IDS.items()}
    out_df = df.copy()
    out_df["cell_id"] = split_res.cell_ids
    out_df["sample_role"] = "interior_cell"
    out_df["adj_boundary_zone"] = adj_zone_col
    out_df["split_id"] = split_res.labels
    out_df["split"] = [id_to_split[int(sid)] for sid in split_res.labels]
    out_df["regime"] = split_res.regime_labels
    out_df["wall_dist"] = wdist
    out_df["wall_dist_star"] = wdist / ref.c

    xs, ys = nondimensionalize_coords(x, y, ref)
    us, vs = nondimensionalize_velocity(df["u"].to_numpy(), df["v"].to_numpy(), ref)
    out_df["x_star"] = xs
    out_df["y_star"] = ys
    out_df["u_star"] = us
    out_df["v_star"] = vs
    out_df["p_prime_star"] = nondimensionalize_pressure_gauge(df["p"].to_numpy(), ref)
    out_df["p_abs_star"] = nondimensionalize_pressure_abs(df["p"].to_numpy(), ref)
    out_df["T_star"] = nondimensionalize_temperature(df["T"].to_numpy(), ref)
    out_df["T_dev_star"] = nondimensionalize_temperature_dev(df["T"].to_numpy(), ref)
    out_df["rho_star"] = nondimensionalize_density(df["rho"].to_numpy(), ref)
    out_df["mu_lam_star"] = nondimensionalize_viscosity(df["mu_lam"].to_numpy(), ref)
    out_df["mu_t_star"] = nondimensionalize_viscosity(df["mu_t"].to_numpy(), ref)
    out_df["nut_star"] = nondimensionalize_nut(df["nut"].to_numpy(), ref, use_freestream_inflow=False)
    out_df["nut_ff_star"] = nondimensionalize_nut(df["nut"].to_numpy(), ref, use_freestream_inflow=True)

    train_idx = np.where(split_res.labels == SPLIT_IDS["train"])[0]
    train_scaler = fit_train_only_scaler(out_df, train_idx, SCALER_TARGET_COLUMNS)
    assert_train_only_scaler_unleaked(train_scaler, out_df, train_idx)

    manifest = build_split_manifest(
        split_result=split_res,
        csv_path=csv_path,
        cas_path=cas_path,
        dat_path=dat_path,
        shared_edges=shared_edges,
        min_centroid_gaps_m=min_gaps,
        train_scaler=train_scaler,
        duplicate_coords=0,
    )

    boundary_df = build_boundary_face_dataframe(boundary_zones, dat_path, split_res.labels, ref=ref)

    limitations = (
        "Baseline CSV contains 593,208 interior cell centroids only; physical wall and far-field boundary faces come from .cas/.dat zones 12-14.",
        "Full Spalart-Allmaras transport PDE residual remains disabled (SA_TRANSPORT_STATUS='PROVISIONAL_INCONCLUSIVE').",
        "Total-energy operator retains .cas UI flag caveat (energy/kinetic? #f, energy/pressure-work? #f) and Fluent 3302 residual non-equivalence.",
        "Single operating condition only (M=0.3, AoA=10 deg); Tiers 2-4 multi-condition generalization remains blocked.",
        "Executed on CPU (CUDA/GPU hardware unavailable on host).",
    )

    return BaselinePipelineBundle(
        ref=ref,
        interior_df=out_df,
        boundary_df=boundary_df,
        split_result=split_res,
        train_scaler=train_scaler,
        manifest=manifest,
        wall_seg_a=wall_seg_a,
        wall_seg_b=wall_seg_b,
        edges_c0=c0_int,
        edges_c1=c1_int,
        limitations=limitations,
    )


def evaluate_verified_physics_on_batch(
    coords_si: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    T: torch.Tensor,
    nut: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
    enable_sa_transport: bool = False,
) -> Dict[str, torch.Tensor]:
    """Evaluate Task-11-approved physics operators from smooth differentiable field tensors.

    Rejects enable_sa_transport=True because full SA transport remains PROVISIONAL_INCONCLUSIVE.
    """
    if enable_sa_transport:
        raise NotImplementedError(
            f"Full SA transport PDE is blocked ({SA_TRANSPORT_STATUS}); only algebraic closure mu_t is verified ({SA_CLOSURE_VERIFIED})."
        )
    if not coords_si.requires_grad:
        raise ValueError("coords_si must have requires_grad=True for AD evaluation.")

    # Compute thermodynamic & transport closures purely via verified operators
    rho = p / (ref.r_gas * T)
    mu_lam = sutherland_viscosity(T)
    mu_t = sa_eddy_viscosity(rho, nut, mu_lam)
    mu_eff = effective_viscosity(mu_lam, mu_t)
    k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)

    r_cont_nd = continuity_residual(coords_si, rho, u, v, ref=ref, scale_si_to_nondim=True)
    r_mx_nd, r_my_nd = momentum_residuals(
        coords_si, rho, u, v, p, mu_eff, nondim=False, ref=ref, scale_si_to_nondim=True
    )
    r_ener_nd = energy_residual(
        coords_si, rho, u, v, T, mu_eff, k_eff, nondim=False, ref=ref, scale_si_to_nondim=True
    )

    # Also verify nondimensional EOS identity
    p_prime_star = nondimensionalize_pressure_gauge(p, ref)
    T_star = nondimensionalize_temperature(T, ref)
    rho_star_eos = ideal_gas_density_from_gauge_nondim(p_prime_star, T_star, ref)
    H_si = total_enthalpy(u, v, T, cp=ref.cp)
    H_star = total_enthalpy_nondim(u / ref.u_inf, v / ref.u_inf, T_star, ref)

    return {
        "rho": rho,
        "rho_star_eos": rho_star_eos,
        "mu_lam": mu_lam,
        "mu_t": mu_t,
        "mu_eff": mu_eff,
        "k_eff": k_eff,
        "H_si": H_si,
        "H_star": H_star,
        "r_cont_nd": r_cont_nd,
        "r_momx_nd": r_mx_nd,
        "r_momy_nd": r_my_nd,
        "r_energy_nd": r_ener_nd,
    }
