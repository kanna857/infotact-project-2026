"""Automated leakage, duplicate, mesh-isolation, and scaler checks."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.data.condition_split import OperatingConditionCase
from src.data.spatial_split import SPLIT_IDS


def assert_disjoint_and_complete_splits(
    labels: np.ndarray, expected_count: int
) -> Dict[str, int]:
    """Verify every cell index 0..N-1 belongs to exactly one split or buffer."""
    if len(labels) != expected_count:
        raise AssertionError(f"Expected {expected_count} rows, got {len(labels)}")
    valid_ids = set(SPLIT_IDS.values())
    present_ids = set(np.unique(labels).tolist())
    if not present_ids.issubset(valid_ids):
        raise AssertionError(f"Invalid split labels found: {present_ids - valid_ids}")

    idx_sets = {name: np.where(labels == sid)[0] for name, sid in SPLIT_IDS.items()}
    names = list(idx_sets.keys())
    for i, na in enumerate(names):
        for nb in names[i + 1 :]:
            inter = np.intersect1d(idx_sets[na], idx_sets[nb], assume_unique=True)
            if len(inter) > 0:
                raise AssertionError(f"Cell ID leakage between {na} and {nb}: {len(inter)} overlapping IDs")

    total = sum(len(v) for v in idx_sets.values())
    if total != expected_count:
        raise AssertionError(f"Split counts sum to {total}, expected {expected_count}")
    return {k: len(v) for k, v in idx_sets.items()}


def check_duplicate_coordinates(x: np.ndarray, y: np.ndarray) -> int:
    """Return exact duplicate (x, y) centroid coordinate count (expected 0)."""
    xy = np.column_stack([x, y])
    _, counts = np.unique(xy, axis=0, return_counts=True)
    return int(np.sum(counts > 1))


def count_shared_mesh_edges(
    labels: np.ndarray, edges_c0: np.ndarray, edges_c1: np.ndarray
) -> Dict[str, int]:
    """Count Fluent .cas interior faces bridging Train/Val/Test directly."""
    pairs = [
        ("train_val", SPLIT_IDS["train"], SPLIT_IDS["val"]),
        ("train_test", SPLIT_IDS["train"], SPLIT_IDS["test"]),
        ("val_test", SPLIT_IDS["val"], SPLIT_IDS["test"]),
    ]
    out: Dict[str, int] = {}
    la, lb = labels[edges_c0], labels[edges_c1]
    for pname, ida, idb in pairs:
        hit = ((la == ida) & (lb == idb)) | ((la == idb) & (lb == ida))
        out[pname] = int(np.sum(hit))
    return out


def compute_min_centroid_separation(
    x: np.ndarray, y: np.ndarray, labels: np.ndarray
) -> Dict[str, float]:
    """Compute exact minimum Euclidean centroid gap [m] between Train/Val/Test sets."""
    xy = np.column_stack([x, y])
    res: Dict[str, float] = {}
    for pname, na, nb in [("train_val", "train", "val"), ("train_test", "train", "test"), ("val_test", "val", "test")]:
        pts_a = xy[labels == SPLIT_IDS[na]]
        pts_b = xy[labels == SPLIT_IDS[nb]]
        tree_a = cKDTree(pts_a)
        dists, _ = tree_a.query(pts_b, k=1)
        res[pname] = float(np.min(dists))
    return res


def assert_train_only_scaler_unleaked(
    scaler: Mapping[str, Mapping[str, float]],
    df: pd.DataFrame,
    train_indices: np.ndarray,
    rtol: float = 1e-12,
) -> None:
    """Verify fitted scaler parameters match train_indices identically (zero Val/Test leakage)."""
    train_df = df.iloc[train_indices]
    for col, params in scaler.items():
        if params.get("n_train") != len(train_indices):
            raise AssertionError(
                f"Scaler {col} n_train={params.get('n_train')} != len(train_indices)={len(train_indices)}"
            )
        exp_mean = float(np.mean(train_df[col].to_numpy(dtype=np.float64)))
        exp_std = float(max(np.std(train_df[col].to_numpy(dtype=np.float64), ddof=0), 1e-30))
        if not np.isclose(params["mean"], exp_mean, rtol=rtol, atol=1e-15):
            raise AssertionError(f"Scaler mean leakage in '{col}': {params['mean']} != train {exp_mean}")
        if not np.isclose(params["std"], exp_std, rtol=rtol, atol=1e-15):
            raise AssertionError(f"Scaler std leakage in '{col}': {params['std']} != train {exp_std}")


def assert_boundary_interior_disjoint(
    interior_xy: np.ndarray, boundary_face_xy: np.ndarray
) -> float:
    """Confirm cell centroids and boundary-face midpoints have strictly positive separation."""
    tree = cKDTree(interior_xy)
    dists, _ = tree.query(boundary_face_xy, k=1)
    min_d = float(np.min(dists))
    if min_d <= 0.0:
        raise AssertionError("Boundary midpoint coincides identically with interior cell centroid.")
    return min_d


def assert_condition_group_isolation(
    train_cases: Sequence[OperatingConditionCase],
    val_cases: Sequence[OperatingConditionCase],
    test_cases: Sequence[OperatingConditionCase],
) -> None:
    """Ensure zero operating condition ID or (Mach, AoA, Re) key overlap across splits."""
    sets = [
        ("train", {c.case_id for c in train_cases}, {c.condition_key for c in train_cases}),
        ("val", {c.case_id for c in val_cases}, {c.condition_key for c in val_cases}),
        ("test", {c.case_id for c in test_cases}, {c.condition_key for c in test_cases}),
    ]
    for i, (na, ida, ka) in enumerate(sets):
        for nb, idb, kb in sets[i + 1 :]:
            if ida & idb:
                raise AssertionError(f"Case ID overlap between {na} and {nb}: {ida & idb}")
            if ka & kb:
                raise AssertionError(f"Condition parameter overlap between {na} and {nb}: {ka & kb}")
