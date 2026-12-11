"""Deterministic spatially buffered splitting for the NACA 0012 baseline dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd

SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test", "buffer")
SPLIT_IDS: Dict[str, int] = {"train": 0, "val": 1, "test": 2, "buffer": 3}
DEFAULT_CHORD_M: float = 0.4350000023841858


@dataclass(frozen=True)
class SpatialSplitResult:
    """Container holding mutually exclusive spatial split assignments and diagnostics."""

    cell_ids: np.ndarray
    labels: np.ndarray  # int8 array using SPLIT_IDS encoding
    regime_labels: np.ndarray  # object/str array of physical regimes
    seed: int
    buffer_hops: int
    counts: Dict[str, int]
    percentages: Dict[str, float]
    regime_counts: Dict[str, Dict[str, int]]


def read_interior_cell_edges(cas_path: Path, zone_id: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    """Read (c0, c1) 0-based interior cell adjacency pairs from Fluent .cas section 3013."""
    with open(cas_path, "rb") as f:
        cas = f.read()

    pat = rf"\(3013\s+\({zone_id:x}\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\d+\s+2\)\r?\n\(".encode()
    m = re.search(pat, cas)
    if m is None:
        raise ValueError(f"Interior face zone {zone_id} (section 3013) not found in {cas_path}")

    n_faces = int(m.group(2), 16) - int(m.group(1), 16) + 1
    farr = np.frombuffer(cas[m.end() : m.end() + 16 * n_faces], dtype="<i4").reshape(n_faces, 4)
    c0 = farr[:, 2].astype(np.int64) - 1
    c1 = farr[:, 3].astype(np.int64) - 1
    valid = (c0 >= 0) & (c1 >= 0)
    return c0[valid].copy(), c1[valid].copy()


def classify_flow_regimes(
    x: np.ndarray, y: np.ndarray, chord: float = DEFAULT_CHORD_M
) -> np.ndarray:
    """Partition 100% of cell centroids into 4 mutually exclusive aerodynamic flow regimes."""
    xc = x / chord
    yc = y / chord
    r_le = np.hypot(xc, yc)

    le_mask = r_le < 0.22
    bl_mask = (~le_mask) & (xc >= -0.22) & (xc <= 1.05) & (np.abs(yc) <= 0.40)
    wake_mask = (~le_mask) & (~bl_mask) & (xc > 1.05) & (xc <= 10.0) & (yc >= -1.0) & (yc <= 2.0)

    out = np.full(len(x), "far_field_outer", dtype=object)
    out[wake_mask] = "wake_region"
    out[bl_mask] = "upper_lower_bl_near"
    out[le_mask] = "leading_edge_suction"
    return out


def _dilate_cell_mask(
    mask: np.ndarray, c0: np.ndarray, c1: np.ndarray, hops: int
) -> np.ndarray:
    """Exact graph dilation on interior cell edges (handles duplicate vertex indices cleanly)."""
    m = mask.copy()
    for _ in range(hops):
        nxt = m.copy()
        hit_c1 = m[c1]
        hit_c0 = m[c0]
        nxt[c0[hit_c1]] = True
        nxt[c1[hit_c0]] = True
        m = nxt
    return m


def build_baseline_spatial_split(
    x: np.ndarray,
    y: np.ndarray,
    edges_c0: np.ndarray | None = None,
    edges_c1: np.ndarray | None = None,
    cas_path: Path | None = None,
    chord: float = DEFAULT_CHORD_M,
    buffer_hops: int = 2,
    seed: int = 42,
) -> SpatialSplitResult:
    """Build deterministic spatially blocked Train/Val/Test split with mesh-edge buffer.

    Raw contiguous spatial blocks are held out across leading-edge off-peak wedges,
    mid/aft boundary-layer bands, near/mid wake zones, and far-field angular sectors,
    leaving primary leading-edge/stagnation/suction-peak and representative regions
    well populated in Train. A k-hop mesh-edge buffer isolates Train, Val, and Test.
    """
    if edges_c0 is None or edges_c1 is None:
        if cas_path is None:
            raise ValueError("Provide either (edges_c0, edges_c1) or cas_path.")
        edges_c0, edges_c1 = read_interior_cell_edges(cas_path)

    n = len(x)
    xc = x / chord
    yc = y / chord
    r_le = np.hypot(xc, yc)
    r_mid = np.hypot(xc - 0.5, yc)
    theta_le = np.degrees(np.arctan2(yc, xc))
    theta_mid = np.degrees(np.arctan2(yc, xc - 0.5))

    val_raw = (
        ((r_le >= 0.08) & (r_le <= 0.21) & (theta_le >= 110.0) & (theta_le <= 145.0))
        | ((xc >= 0.24) & (xc <= 0.39) & (yc > 0.0) & (yc <= 0.38))
        | ((xc >= 2.00) & (xc <= 3.00) & (yc >= -0.50) & (yc <= 0.80))
        | (
            (r_mid > 5.0)
            & (((theta_mid >= 35.0) & (theta_mid <= 75.0)) | ((theta_mid >= -150.0) & (theta_mid <= -120.0)))
        )
    )
    test_raw = (
        ((r_le >= 0.08) & (r_le <= 0.21) & (theta_le >= -145.0) & (theta_le <= -110.0))
        | ((xc >= 0.55) & (xc <= 0.75) & (yc > 0.0) & (yc <= 0.38))
        | ((xc >= 0.36) & (xc <= 0.54) & (yc < 0.0) & (yc >= -0.38))
        | ((xc >= 3.50) & (xc <= 5.00) & (yc >= -0.60) & (yc <= 1.00))
        | (
            (r_mid > 5.0)
            & (((theta_mid >= -75.0) & (theta_mid <= -35.0)) | ((theta_mid >= 120.0) & (theta_mid <= 150.0)))
        )
    )

    if buffer_hops > 0:
        val_dil = _dilate_cell_mask(val_raw, edges_c0, edges_c1, buffer_hops)
        test_dil = _dilate_cell_mask(test_raw, edges_c0, edges_c1, buffer_hops)
        val_clean = val_raw & (~test_dil)
        test_clean = test_raw & (~val_dil)
        buf_val = _dilate_cell_mask(val_clean, edges_c0, edges_c1, buffer_hops) & (~val_clean)
        buf_test = _dilate_cell_mask(test_clean, edges_c0, edges_c1, buffer_hops) & (~test_clean)
        buf_mask = buf_val | buf_test
    else:
        val_clean = val_raw & (~test_raw)
        test_clean = test_raw & (~val_raw)
        buf_mask = np.zeros(n, dtype=bool)

    train_mask = ~(val_clean | test_clean | buf_mask)

    labels = np.full(n, SPLIT_IDS["train"], dtype=np.int8)
    labels[val_clean] = SPLIT_IDS["val"]
    labels[test_clean] = SPLIT_IDS["test"]
    labels[buf_mask] = SPLIT_IDS["buffer"]

    regimes = classify_flow_regimes(x, y, chord=chord)
    counts = {name: int(np.sum(labels == sid)) for name, sid in SPLIT_IDS.items()}
    percentages = {name: float(100.0 * cnt / n) for name, cnt in counts.items()}

    regime_counts: Dict[str, Dict[str, int]] = {}
    for rname in ("leading_edge_suction", "upper_lower_bl_near", "wake_region", "far_field_outer"):
        rmask = regimes == rname
        regime_counts[rname] = {
            sname: int(np.sum(rmask & (labels == sid))) for sname, sid in SPLIT_IDS.items()
        }

    return SpatialSplitResult(
        cell_ids=np.arange(n, dtype=np.int64),
        labels=labels,
        regime_labels=regimes,
        seed=seed,
        buffer_hops=buffer_hops,
        counts=counts,
        percentages=percentages,
        regime_counts=regime_counts,
    )


def sample_indices_deterministically(
    indices: np.ndarray, n_samples: int, seed: int
) -> np.ndarray:
    """Deterministically draw without replacement from one split's cell indices."""
    if n_samples > len(indices):
        raise ValueError(f"Requested {n_samples} samples, but split has only {len(indices)} cells.")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=n_samples, replace=False)
    return np.sort(chosen)


def fit_train_only_scaler(
    df: pd.DataFrame,
    train_indices: np.ndarray,
    columns: Iterable[str],
) -> Dict[str, Dict[str, float]]:
    """Fit mean/std empirical scalers strictly on training indices only (anti-leakage)."""
    train_slice = df.iloc[train_indices]
    scaler: Dict[str, Dict[str, float]] = {}
    for col in columns:
        vals = train_slice[col].to_numpy(dtype=np.float64)
        scaler[col] = {
            "mean": float(np.mean(vals)),
            "std": float(max(np.std(vals, ddof=0), 1e-30)),
            "n_train": int(len(vals)),
        }
    return scaler


def apply_fitted_scaler(
    df: pd.DataFrame, scaler: Mapping[str, Mapping[str, float]]
) -> pd.DataFrame:
    """Apply frozen training-fitted mean/std transforms to any split without refitting."""
    out = pd.DataFrame(index=df.index)
    for col, params in scaler.items():
        out[col] = (df[col].to_numpy(dtype=np.float64) - params["mean"]) / params["std"]
    return out
