"""Extract verified NACA 0012 CFD cell data and boundary summaries from raw Fluent files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.data.fluent_reader import (
    read_case_nodes_and_faces,
    read_cell_zone_fields,
    read_face_zone_fields,
    read_fluent_header,
)


EXPECTED_CELL_COUNT = 593_208

# Mapping: (output_csv_column, fluent_variable_name, units)
CELL_FIELD_SPEC = [
    ("p", "SV_P", "Pa"),
    ("u", "SV_U", "m/s"),
    ("v", "SV_V", "m/s"),
    ("T", "SV_T", "K"),
    ("rho", "SV_DENSITY", "kg/m^3"),
    ("mu_lam", "SV_MU_LAM", "Pa*s"),
    ("nut", "SV_NUT", "m^2/s"),
    ("mu_t", "SV_MU_T", "Pa*s"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def summarize_array(arr: np.ndarray) -> Dict[str, float | int]:
    return {
        "count": int(arr.shape[0]),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()),
    }


def main() -> None:
    cas_path = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
    dat_path = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat")
    processed_dir = Path("datasets/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    csv_path = processed_dir / "naca0012_cell_data.csv"

    cas_header = read_fluent_header(cas_path)
    dat_header = read_fluent_header(dat_path)
    nodes, face_zones = read_case_nodes_and_faces(cas_path)
    cell_fields = read_cell_zone_fields(dat_path, zone_id=10)

    # 1. Verify SV_CENTROID_SLIDE and all requested arrays have exact length 593,208
    required_sv = ["SV_CENTROID_SLIDE"] + [sv for _, sv, _ in CELL_FIELD_SPEC]
    for sv in required_sv:
        if sv not in cell_fields:
            raise KeyError(f"Expected Fluent variable '{sv}' missing from .dat cell zone 10")
        if cell_fields[sv].shape[0] != EXPECTED_CELL_COUNT:
            raise ValueError(
                f"Variable '{sv}' count {cell_fields[sv].shape[0]} != expected {EXPECTED_CELL_COUNT}"
            )

    coords = cell_fields["SV_CENTROID_SLIDE"]
    if coords.shape != (EXPECTED_CELL_COUNT, 2):
        raise ValueError(f"SV_CENTROID_SLIDE shape {coords.shape} != ({EXPECTED_CELL_COUNT}, 2)")

    data_dict = {
        "x": coords[:, 0],
        "y": coords[:, 1],
    }
    for col, sv, _ in CELL_FIELD_SPEC:
        arr = cell_fields[sv]
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D array for {sv}, got shape {arr.shape}")
        data_dict[col] = arr

    df = pd.DataFrame(data_dict)

    # 2. Data quality checks: NaN, Inf, missing, duplicates
    nan_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    inf_counts = {col: int(np.isinf(df[col].to_numpy()).sum()) for col in df.columns}
    dup_xy_count = int(df.duplicated(subset=["x", "y"]).sum())
    dup_row_count = int(df.duplicated().sum())

    if any(v != 0 for v in nan_counts.values()):
        raise ValueError(f"NaN/missing values detected: {nan_counts}")
    if any(v != 0 for v in inf_counts.values()):
        raise ValueError(f"Inf values detected: {inf_counts}")

    # 3. Export CSV preserving original SI float64 precision (no normalization or synthetic edits)
    df.to_csv(csv_path, index=False)

    # 4. Re-load exported CSV from disk to validate end-to-end integrity
    df_reloaded = pd.read_csv(csv_path)
    assert len(df_reloaded) == EXPECTED_CELL_COUNT, f"CSV rows {len(df_reloaded)} != {EXPECTED_CELL_COUNT}"
    assert list(df_reloaded.columns) == list(df.columns), "CSV column mismatch"
    assert int(df_reloaded.isna().sum().sum()) == 0, "NaNs found in reloaded CSV"

    col_units = {"x": "m", "y": "m", **{col: unit for col, _, unit in CELL_FIELD_SPEC}}
    column_stats = {}
    for col in df_reloaded.columns:
        stats = summarize_array(df_reloaded[col].to_numpy())
        stats["unit"] = col_units[col]
        # Max absolute difference between raw .dat float64 array and CSV-reloaded float64 array
        stats["csv_roundtrip_max_abs_diff"] = float(
            np.max(np.abs(df_reloaded[col].to_numpy() - df[col].to_numpy()))
        )
        column_stats[col] = stats

    # Ideal-gas consistency check: R_eff = p / (rho * T)
    r_eff = df_reloaded["p"] / (df_reloaded["rho"] * df_reloaded["T"])

    summary = {
        "dataset": {
            "name": "NACA_0012_M03_AoA10_static_C0435",
            "geometry": "NACA 0012",
            "dimensions": 2,
            "mach_number": 0.3,
            "angle_of_attack_deg": 10.0,
            "flow_regime": "Steady, compressible RANS",
            "turbulence_model": "Spalart-Allmaras",
            "units": "SI",
            "solver_version": dat_header["version"],
            "nodes_count": int(nodes.shape[0]),
            "cells_count": EXPECTED_CELL_COUNT,
        },
        "source_files": {
            "cas": {
                "path": str(cas_path.as_posix()),
                "size_bytes": cas_path.stat().st_size,
                "sha256": sha256_file(cas_path),
            },
            "dat": {
                "path": str(dat_path.as_posix()),
                "size_bytes": dat_path.stat().st_size,
                "sha256": sha256_file(dat_path),
            },
        },
        "exported_csv": {
            "path": str(csv_path.as_posix()),
            "row_count": int(len(df_reloaded)),
            "column_count": int(len(df_reloaded.columns)),
            "columns": list(df_reloaded.columns),
            "size_bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
        },
        "quality_checks": {
            "all_arrays_exact_length": True,
            "expected_length": EXPECTED_CELL_COUNT,
            "nan_counts": nan_counts,
            "inf_counts": inf_counts,
            "duplicate_xy_pairs": dup_xy_count,
            "duplicate_full_rows": dup_row_count,
            "ideal_gas_R_mean_J_per_kgK": float(r_eff.mean()),
            "ideal_gas_R_min_J_per_kgK": float(r_eff.min()),
            "ideal_gas_R_max_J_per_kgK": float(r_eff.max()),
        },
        "column_statistics": column_stats,
        "first_5_rows": df_reloaded.head(5).to_dict(orient="records"),
        "last_5_rows": df_reloaded.tail(5).to_dict(orient="records"),
    }

    for summary_path in [processed_dir / "dataset_summary.json", Path("dataset_summary.json")]:
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    # 5. Boundary-zone summary from .cas + .dat face zones
    boundary_summary = {"zones": []}
    for fz in face_zones:
        zid = int(fz["zone_id"])
        fz_fields = read_face_zone_fields(dat_path, zid)
        var_stats = {}
        for sv_name, arr in fz_fields.items():
            if arr.ndim == 1:
                var_stats[sv_name] = summarize_array(arr)
            else:
                var_stats[sv_name] = {
                    "count": int(arr.shape[0]),
                    "dim": int(arr.shape[1]),
                    "min": [float(x) for x in arr.min(axis=0)],
                    "max": [float(x) for x in arr.max(axis=0)],
                    "nan_count": int(np.isnan(arr).sum()),
                    "inf_count": int(np.isinf(arr).sum()),
                }
        entry = dict(fz)
        entry["solution_variables"] = var_stats
        boundary_summary["zones"].append(entry)

    boundary_json_path = processed_dir / "boundary_zone_summary.json"
    with open(boundary_json_path, "w", encoding="utf-8") as f:
        json.dump(boundary_summary, f, indent=2)

    print("Extraction & validation completed:")
    print(f"  CSV path   : {csv_path}")
    print(f"  Rows       : {len(df_reloaded):,}")
    print(f"  Columns    : {list(df_reloaded.columns)}")
    print(f"  CSV size   : {csv_path.stat().st_size:,} bytes ({csv_path.stat().st_size / (1024**2):.2f} MiB)")
    print(f"  Dup (x, y) : {dup_xy_count}")
    print(f"  Dup rows   : {dup_row_count}")
    print(f"  R_eff mean : {r_eff.mean():.4f} J/(kg*K)")


if __name__ == "__main__":
    main()
