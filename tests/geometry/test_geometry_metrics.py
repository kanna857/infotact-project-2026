"""Tests for geometry metrics summary and frontend JSON export compatibility."""

from __future__ import annotations

from pathlib import Path

from src.geometry.config import SYNTHETIC_GEOMETRY_LABEL
from src.geometry.geometry_metrics import compute_geometry_metrics
from src.geometry.surface_zones import identify_surface_zones
from src.geometry.synthetic_blade import generate_synthetic_blade_mesh
from src.geometry.visualization import export_frontend_geometry_json


def test_geometry_metrics_and_frontend_export_compatibility(tmp_path: Path) -> None:
    blade = generate_synthetic_blade_mesh()
    zones = identify_surface_zones(blade)
    metrics = compute_geometry_metrics(blade, zones=zones)

    assert metrics["is_valid"] is True
    assert metrics["is_watertight"] is True
    assert metrics["is_manifold"] is True
    assert metrics["enclosed_or_cell_volume"] > 0.0
    assert metrics["density_stats"]["total_surface_area"] > 0.0
    assert abs(sum(metrics["zone_surface_areas"].values()) - metrics["density_stats"]["total_surface_area"]) < 1e-11

    out_json = tmp_path / "blade_frontend.json"
    payload = export_frontend_geometry_json(blade, zones, out_path=out_json)
    assert out_json.exists()
    assert payload["is_synthetic"] is True
    assert payload["provenance_label"] == SYNTHETIC_GEOMETRY_LABEL
    assert "NOT REAL ENGINEERING CAD" in payload["frontend_placeholder_warning"]
    assert len(payload["vertices_xyz"]) == blade.vertex_count
    assert len(payload["face_indices"]) == blade.face_count
    assert len(payload["face_normals"]) == blade.face_count
    assert len(payload["surface_zones"]["face_zone_labels"]) == blade.face_count
