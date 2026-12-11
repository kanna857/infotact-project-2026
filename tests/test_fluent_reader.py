"""Tests for Fluent legacy .cas/.dat reader and extracted NACA 0012 dataset."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

from src.data.fluent_reader import (
    read_case_nodes_and_faces,
    read_cell_zone_fields,
    read_face_zone_fields,
    read_fluent_header,
)


CAS_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
DAT_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat")
CSV_PATH = Path("datasets/processed/naca0012_cell_data.csv")
SUMMARY_PATH = Path("datasets/processed/dataset_summary.json")


def test_fluent_headers_and_mesh_counts() -> None:
    cas_hdr = read_fluent_header(CAS_PATH)
    dat_hdr = read_fluent_header(DAT_PATH)
    assert cas_hdr["dimensions"] == 2
    assert dat_hdr["grid_size"] == [593208, 1188523, 595315]

    nodes, face_zones = read_case_nodes_and_faces(CAS_PATH)
    assert nodes.shape == (595315, 2)
    assert sum(z["face_count"] for z in face_zones) == 1188523


def test_cell_and_face_zone_fields() -> None:
    cell_fields = read_cell_zone_fields(DAT_PATH, zone_id=10)
    assert cell_fields["SV_CENTROID_SLIDE"].shape == (593208, 2)
    for key in ["SV_P", "SV_U", "SV_V", "SV_T", "SV_DENSITY", "SV_MU_LAM", "SV_NUT", "SV_MU_T"]:
        assert cell_fields[key].shape == (593208,)
        assert np.isfinite(cell_fields[key]).all()

    extrados_fields = read_face_zone_fields(DAT_PATH, zone_id=12)
    assert extrados_fields["SV_P"].shape == (678,)


def test_exported_csv_matches_summary() -> None:
    assert CSV_PATH.exists()
    assert SUMMARY_PATH.exists()
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        summary = json.load(f)

    df = pd.read_csv(CSV_PATH)
    assert len(df) == 593208
    assert list(df.columns) == ["x", "y", "p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t"]
    assert int(df.isna().sum().sum()) == 0
    for col, stats in summary["column_statistics"].items():
        assert np.isclose(df[col].min(), stats["min"], rtol=1e-12, atol=1e-15)
        assert np.isclose(df[col].max(), stats["max"], rtol=1e-12, atol=1e-15)
        assert np.isclose(df[col].mean(), stats["mean"], rtol=1e-12, atol=1e-15)
