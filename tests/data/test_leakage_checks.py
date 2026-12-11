"""Tests for spatial, mesh-edge, duplicate, and boundary-interior leakage detection."""

from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
import pytest

from src.data.leakage_checks import (
    assert_boundary_interior_disjoint,
    assert_disjoint_and_complete_splits,
    compute_min_centroid_separation,
    count_shared_mesh_edges,
)
from src.data.spatial_split import (
    SPLIT_IDS,
    build_baseline_spatial_split,
    read_interior_cell_edges,
)

CAS_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
CSV_PATH = Path("datasets/processed/naca0012_cell_data.csv")


def _extract_boundary_midpoints(cas_path: Path) -> np.ndarray:
    cas = cas_path.read_bytes()
    idx3010 = cas.find(b"(3010 ")
    paren = cas.find(b"\n(", idx3010)
    parts = re.findall(r"[0-9a-fA-F]+", cas[idx3010:paren].decode("latin1"))
    n_nodes = int(parts[3], 16) - int(parts[2], 16) + 1
    nodes = np.frombuffer(cas[paren + 2 : paren + 2 + 16 * n_nodes], dtype="<f8").reshape(n_nodes, 2)

    mids = []
    for zid in (12, 13, 14):
        mz = re.search(rf"\(3013\s+\({zid:x}\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\d+\s+2\)\r?\n\(".encode(), cas)
        nf = int(mz.group(2), 16) - int(mz.group(1), 16) + 1
        farr = np.frombuffer(cas[mz.end() : mz.end() + 16 * nf], dtype="<i4").reshape(nf, 4)
        mids.append(0.5 * (nodes[farr[:, 0] - 1] + nodes[farr[:, 1] - 1]))
    return np.vstack(mids)


def test_zero_shared_mesh_edges_and_positive_centroid_separation() -> None:
    """Verify 2-hop buffered split has zero shared interior faces and positive Euclidean gaps."""
    df = pd.read_csv(CSV_PATH, usecols=["x", "y"])
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    c0, c1 = read_interior_cell_edges(CAS_PATH)

    split_res = build_baseline_spatial_split(x, y, edges_c0=c0, edges_c1=c1, buffer_hops=2, seed=42)
    shared = count_shared_mesh_edges(split_res.labels, c0, c1)
    assert shared == {"train_val": 0, "train_test": 0, "val_test": 0}

    gaps = compute_min_centroid_separation(x, y, split_res.labels)
    print(f"[GAPS m] {gaps}")
    assert gaps["train_val"] > 0.0
    assert gaps["train_test"] > 0.0
    assert gaps["val_test"] > 0.0

    # Boundary face midpoints (extrados, intrados, far_field) do not overlap cell centroids
    bc_mids = _extract_boundary_midpoints(CAS_PATH)
    min_bc_gap = assert_boundary_interior_disjoint(np.column_stack([x, y]), bc_mids)
    print(f"[MIN BOUNDARY-INTERIOR GAP m] {min_bc_gap:.3e}")
    assert min_bc_gap > 0.0


def test_unbuffered_split_triggers_edge_leakage_and_overlap_guard_works() -> None:
    """Contrast unbuffered spatial split (has adjacent cell edges) and test overlap detection."""
    x = np.linspace(0.0, 2.0, 10, dtype=np.float64)
    y = np.zeros(10, dtype=np.float64)
    c0 = np.arange(0, 9, dtype=np.int64)
    c1 = np.arange(1, 10, dtype=np.int64)

    labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int8)
    shared_raw = count_shared_mesh_edges(labels, c0, c1)
    assert shared_raw["train_val"] == 1
    assert shared_raw["val_test"] == 1

    with pytest.raises(AssertionError, match="Expected 11 rows"):
        assert_disjoint_and_complete_splits(labels, expected_count=11)

    bad_labels = np.array([0, 0, 99, 0], dtype=np.int8)
    with pytest.raises(AssertionError, match="Invalid split labels"):
        assert_disjoint_and_complete_splits(bad_labels, expected_count=4)
