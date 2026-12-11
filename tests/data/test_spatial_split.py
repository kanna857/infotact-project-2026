"""Tests for baseline spatial split generation, regime balance, and determinism."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.data.leakage_checks import (
    assert_disjoint_and_complete_splits,
    check_duplicate_coordinates,
)
from src.data.split_metadata import compute_split_assignment_hash
from src.data.spatial_split import (
    SPLIT_IDS,
    build_baseline_spatial_split,
    read_interior_cell_edges,
    sample_indices_deterministically,
)

CAS_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
CSV_PATH = Path("datasets/processed/naca0012_cell_data.csv")


def test_baseline_csv_integrity_and_spatial_split_distribution() -> None:
    """Verify 593,208 rows, zero duplicates, regime representation, and exact determinism."""
    df = pd.read_csv(CSV_PATH)
    assert df.shape == (593208, 10)
    assert list(df.columns) == ["x", "y", "p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t"]
    assert int(df.isna().sum().sum()) == 0

    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    assert check_duplicate_coordinates(x, y) == 0

    c0, c1 = read_interior_cell_edges(CAS_PATH)
    res1 = build_baseline_spatial_split(x, y, edges_c0=c0, edges_c1=c1, buffer_hops=2, seed=42)
    res2 = build_baseline_spatial_split(x, y, edges_c0=c0, edges_c1=c1, buffer_hops=2, seed=42)

    assert compute_split_assignment_hash(res1) == compute_split_assignment_hash(res2)
    counts = assert_disjoint_and_complete_splits(res1.labels, expected_count=593208)
    assert sum(counts.values()) == 593208

    for sname in ("train", "val", "test", "buffer"):
        print(f"[SPLIT] {sname:6s}: {res1.counts[sname]:6d} ({res1.percentages[sname]:5.2f}%)")
    print(f"[SPLIT HASH] {compute_split_assignment_hash(res1)}")

    # Ensure every physical flow regime is substantially preserved in Train and evaluated
    for rname, rcounts in res1.regime_counts.items():
        print(f"[REGIME] {rname:22s}: {rcounts}")
        assert rcounts["train"] > 50000
        assert rcounts["val"] > 500
        assert rcounts["test"] > 500

    # Deterministic within-split subsampling consistency
    train_idx = np.where(res1.labels == SPLIT_IDS["train"])[0]
    sub1 = sample_indices_deterministically(train_idx, 1000, seed=42)
    sub2 = sample_indices_deterministically(train_idx, 1000, seed=42)
    assert np.array_equal(sub1, sub2)
