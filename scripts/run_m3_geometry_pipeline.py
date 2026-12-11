"""Reproducible M3 pipeline artifact generator (synthetic geometry, figures, exports & metadata).

No CFD simulations, no PINN training, and no sealed test-partition access.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry import (
    GeometryThermalAdapter,
    SyntheticBladeConfig,
    compute_geometry_metrics,
    create_synthetic_tetrahedral_box_mesh,
    export_frontend_geometry_json,
    generate_geometry_figures,
    generate_synthetic_blade_mesh,
    identify_surface_zones,
    inspect_geometry_dependencies,
    load_mesh,
    sample_blade_zone_suite,
    sample_volume_interior_collocation,
    save_mesh_obj,
    save_mesh_ply_ascii,
    save_mesh_stl_ascii,
    save_mesh_vtk_legacy,
    validate_mesh,
)


def main() -> None:
    root = Path("results/geometry")
    for sub in ("synthetic", "processed", "figures", "metadata"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    dep_audit = inspect_geometry_dependencies()

    # 1. Generate synthetic blade demonstration surface mesh
    cfg = SyntheticBladeConfig()
    blade = generate_synthetic_blade_mesh(cfg)
    zones = identify_surface_zones(blade)
    val_rep = validate_mesh(blade)
    metrics = compute_geometry_metrics(blade, zones=zones, validation=val_rep)

    # Save synthetic exports across formats
    stl_p = save_mesh_stl_ascii(blade, root / "synthetic" / "synthetic_blade_demo.stl")
    obj_p = save_mesh_obj(blade, root / "synthetic" / "synthetic_blade_demo.obj")
    ply_p = save_mesh_ply_ascii(blade, root / "synthetic" / "synthetic_blade_demo.ply")
    vtk_p = save_mesh_vtk_legacy(blade, root / "synthetic" / "synthetic_blade_demo.vtk")

    # Also re-ingest each format cleanly to verify ingestion metadata
    ingestion_audit = {}
    for p in (stl_p, obj_p, ply_p, vtk_p):
        loaded = load_mesh(p)  # units left default -> must report UNKNOWN
        ingestion_audit[loaded.mesh_format] = loaded.summary_dict()

    # 2. Sample surface collocation points across regions & test Thermal PINN adapter input compatibility
    coll_suite = sample_blade_zone_suite(blade, zones, seed=42, n_general=400, n_le=200, n_te=200, n_root_tip=200)
    adapter = GeometryThermalAdapter(blade, zones)
    thermal_sample = adapter.to_thermal_spatiotemporal_tensor(
        coll_suite["all_surface"], t_values=np.linspace(0.0, 1.0, len(coll_suite["all_surface"]["coords_xyz"]))
    )

    # 3. Genuine volumetric tet-box check for interior sampling distinction
    tet_box = create_synthetic_tetrahedral_box_mesh(nx=4, ny=4, nz=4)
    tet_vtk = save_mesh_vtk_legacy(tet_box, root / "synthetic" / "synthetic_tet_box_demo.vtk")
    tet_loaded = load_mesh(tet_vtk)
    tet_val = validate_mesh(tet_loaded)
    tet_vol_pts = sample_volume_interior_collocation(tet_loaded, n_points=300, seed=42)

    # 4. Generate all 8 figures + frontend JSON export
    figures = generate_geometry_figures(blade, zones, coll_suite, out_dir=root / "figures")
    frontend_json = export_frontend_geometry_json(
        blade, zones, out_path=root / "processed" / "synthetic_blade_frontend.json"
    )

    collocation_summary = {
        k: coll_suite[k]["metadata"] for k in ("all_surface", "leading_edge", "trailing_edge", "root_and_tip")
    }
    collocation_summary["tet_box_volume_interior"] = tet_vol_pts["metadata"]
    collocation_summary["thermal_adapter_compatibility"] = {
        "coords_xyzt_shape": list(thermal_sample["coords_xyzt"].shape),
        "dtype": str(thermal_sample["coords_xyzt"].dtype),
        "requires_grad": bool(thermal_sample["coords_xyzt"].requires_grad),
        "geometry_metadata": thermal_sample["geometry_metadata"],
    }

    (root / "metadata" / "dependency_audit.json").write_text(json.dumps(dep_audit, indent=2), encoding="utf-8")
    (root / "metadata" / "geometry_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (root / "metadata" / "ingestion_audit.json").write_text(json.dumps(ingestion_audit, indent=2), encoding="utf-8")
    (root / "metadata" / "collocation_summary.json").write_text(
        json.dumps(collocation_summary, indent=2), encoding="utf-8"
    )
    (root / "metadata" / "volumetric_tet_box_validation.json").write_text(
        json.dumps(tet_val.to_dict(), indent=2), encoding="utf-8"
    )

    def sha(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while c := f.read(4 * 1024 * 1024):
                h.update(c)
        return h.hexdigest().upper()

    preservation = {
        "csv_sha256": sha(Path("datasets/processed/naca0012_cell_data.csv")),
        "task17_best_ckpt_sha256": sha(
            Path("results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/best_val_model.pt")
        ),
        "task18_meta_sha256": sha(Path("results/experiments/task18_evaluation/evaluation_metadata.json")),
        "global_checkpoints_empty": list(Path("results/checkpoints").iterdir()) == [],
    }
    summary = {
        "synthetic_blade_metrics": metrics,
        "ingestion_formats_verified": sorted(ingestion_audit.keys()),
        "volumetric_tet_box_valid": tet_val.is_valid,
        "volumetric_tet_box_cells": tet_loaded.volume_cell_count,
        "figures": figures,
        "frontend_json_bytes": (root / "processed" / "synthetic_blade_frontend.json").stat().st_size,
        "preservation": preservation,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
