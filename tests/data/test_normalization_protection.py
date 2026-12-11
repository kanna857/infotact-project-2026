"""Tests verifying normalization/preprocessing parameters fit strictly on training data only."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.leakage_checks import assert_train_only_scaler_unleaked
from src.data.spatial_split import (
    SPLIT_IDS,
    apply_fitted_scaler,
    build_baseline_spatial_split,
    fit_train_only_scaler,
    read_interior_cell_edges,
)

CAS_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
CSV_PATH = Path("datasets/processed/naca0012_cell_data.csv")


def test_train_only_scaler_fitting_and_leakage_detection() -> None:
    """Verify scaler fits strictly on Train cells and leakage detector rejects full-dataset contamination."""
    df = pd.read_csv(CSV_PATH)
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    c0, c1 = read_interior_cell_edges(CAS_PATH)
    split_res = build_baseline_spatial_split(x, y, edges_c0=c0, edges_c1=c1, buffer_hops=2, seed=42)

    train_idx = np.where(split_res.labels == SPLIT_IDS["train"])[0]
    val_idx = np.where(split_res.labels == SPLIT_IDS["val"])[0]
    test_idx = np.where(split_res.labels == SPLIT_IDS["test"])[0]

    cols = ["p", "u", "v", "T", "rho", "nut"]
    scaler = fit_train_only_scaler(df, train_idx, cols)
    assert_train_only_scaler_unleaked(scaler, df, train_idx)

    # Transforming Val and Test uses frozen Train statistics cleanly
    val_scaled = apply_fitted_scaler(df.iloc[val_idx], scaler)
    test_scaled = apply_fitted_scaler(df.iloc[test_idx], scaler)
    assert np.isfinite(val_scaled.to_numpy()).all()
    assert np.isfinite(test_scaled.to_numpy()).all()
    # Assert Val and Test transformed means differ slightly from 0.0 (proving no per-split refit)
    assert abs(float(test_scaled["u"].mean())) > 1e-3

    # Intentionally contaminate scaler using ALL 593,208 rows (including Val/Test/Buffer)
    leaked_scaler = fit_train_only_scaler(df, np.arange(len(df)), cols)
    with pytest.raises(AssertionError, match="n_train="):
        assert_train_only_scaler_unleaked(leaked_scaler, df, train_idx)

    # Contaminate mean while spoofing n_train -> detector must catch mean mismatch
    spoofed = {
        "p": {"mean": float(df["p"].mean()), "std": scaler["p"]["std"], "n_train": int(len(train_idx))}
    }
    with pytest.raises(AssertionError, match="mean leakage"):
        assert_train_only_scaler_unleaked(spoofed, df, train_idx)
