"""Tests for multi-condition split guards (Tiers 1-4) and reproducible manifests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.condition_split import (
    AEROTWIN_CASE_MATRIX,
    OperatingConditionCase,
    design_condition_split,
)
from src.data.leakage_checks import (
    assert_condition_group_isolation,
    count_shared_mesh_edges,
)
from src.data.split_metadata import (
    build_split_manifest,
    compute_file_sha256,
    compute_split_assignment_hash,
)
from src.data.spatial_split import (
    SPLIT_IDS,
    build_baseline_spatial_split,
    fit_train_only_scaler,
    read_interior_cell_edges,
)

CAS_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
DAT_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat")
CSV_PATH = Path("datasets/processed/naca0012_cell_data.csv")


def test_only_baseline_case_is_available_and_future_tiers_block_execution() -> None:
    """Confirm only Baseline (M=0.3, AoA=10) exists and Tiers 2-4 raise until CFD runs exist."""
    avail = [c.case_id for c in AEROTWIN_CASE_MATRIX if c.available]
    unavail = [c.case_id for c in AEROTWIN_CASE_MATRIX if not c.available]
    assert avail == ["Baseline"]
    assert unavail == ["Case_2", "Case_3", "Case_4", "Case_5", "Case_6"]

    # Attempting to execute Tier 2 or Tier 3 with require_available=True must fail cleanly
    with pytest.raises(RuntimeError, match="missing CFD simulations"):
        design_condition_split(
            [c for c in AEROTWIN_CASE_MATRIX if c.mach == 0.3],
            tier_name="Tier_2_Unseen_AoA",
            test_case_ids=["Case_3"],
            val_case_ids=["Case_2"],
            require_available=True,
        )


def test_future_tier_blueprints_enforce_indivisible_condition_isolation() -> None:
    """Verify dry-run blueprints (require_available=False) for Tier 2, Tier 3, Tier 4, and Re_c."""
    # Tier 2: Unseen AoA (fixed M=0.3, holding out Case_3 AoA=5 for Test and Case_2 AoA=0 for Val)
    aoa_cases = [c for c in AEROTWIN_CASE_MATRIX if c.mach == 0.3]
    t2 = design_condition_split(
        aoa_cases, "Tier_2_Unseen_AoA", test_case_ids=["Case_3"], val_case_ids=["Case_2"], require_available=False
    )
    assert t2.executable_now is False
    assert_condition_group_isolation(t2.train_cases, t2.val_cases, t2.test_cases)

    # Tier 3: Unseen Mach (fixed AoA=10, holding out Case_6 M=0.4 for Test)
    mach_cases = [c for c in AEROTWIN_CASE_MATRIX if c.aoa_deg == 10.0]
    t3 = design_condition_split(
        mach_cases, "Tier_3_Unseen_Mach", test_case_ids=["Case_6"], require_available=False
    )
    assert [c.case_id for c in t3.train_cases] == ["Baseline", "Case_5"]
    assert_condition_group_isolation(t3.train_cases, t3.val_cases, t3.test_cases)

    # Tier 4: Jointly unseen (M, AoA) + future Re_c blueprint
    tier4_hypothetical = list(AEROTWIN_CASE_MATRIX) + [
        OperatingConditionCase("Future_Joint_M02_A5", mach=0.2, aoa_deg=5.0, reynolds=2.0e6, available=False),
        OperatingConditionCase("Future_Re6M", mach=0.3, aoa_deg=10.0, reynolds=6.0e6, available=False),
    ]
    t4 = design_condition_split(
        tier4_hypothetical,
        "Tier_4_Joint_and_Reynolds",
        test_case_ids=["Future_Joint_M02_A5", "Future_Re6M"],
        val_case_ids=["Case_4"],
        require_available=False,
    )
    assert_condition_group_isolation(t4.train_cases, t4.val_cases, t4.test_cases)

    # Condition parameter duplication under a renamed case ID must raise ValueError
    dup_cases = [
        AEROTWIN_CASE_MATRIX[0],
        OperatingConditionCase("Duplicate_Baseline", mach=0.3, aoa_deg=10.0, reynolds=3039924.39, available=False),
    ]
    with pytest.raises(ValueError, match="Identical"):
        design_condition_split(dup_cases, "Bad_Split", test_case_ids=["Duplicate_Baseline"], require_available=False)


def test_reproducible_manifest_and_dataset_checksums() -> None:
    """Verify source SHA-256 checksums and repeatable split manifest generation."""
    df = pd.read_csv(CSV_PATH)
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    c0, c1 = read_interior_cell_edges(CAS_PATH)
    res = build_baseline_spatial_split(x, y, edges_c0=c0, edges_c1=c1, buffer_hops=2, seed=42)
    shared = count_shared_mesh_edges(res.labels, c0, c1)
    train_idx = np.where(res.labels == SPLIT_IDS["train"])[0]
    scaler = fit_train_only_scaler(df, train_idx, ["p", "u", "v", "T", "rho", "nut"])

    manifest = build_split_manifest(
        split_result=res,
        csv_path=CSV_PATH,
        cas_path=CAS_PATH,
        dat_path=DAT_PATH,
        shared_edges=shared,
        min_centroid_gaps_m={"train_val": 1e-4, "train_test": 1e-4, "val_test": 1e-1},
        train_scaler=scaler,
        duplicate_coords=0,
    )
    assert manifest["source_checksums_sha256"]["cas"] == "6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163"
    assert manifest["source_checksums_sha256"]["dat"] == "DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD"
    assert manifest["source_checksums_sha256"]["csv"] == "3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328"
    assert manifest["split_parameters"]["labels_sha256"] == compute_split_assignment_hash(res)
    assert compute_file_sha256(CSV_PATH) == manifest["source_checksums_sha256"]["csv"]
