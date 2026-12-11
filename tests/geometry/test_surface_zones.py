"""Tests for surface-zone identification and explicit UNKNOWN preservation on unlabeled imports."""

from __future__ import annotations

from pathlib import Path

from src.geometry.config import ALLOWED_SURFACE_ZONES
from src.geometry.mesh_loader import load_mesh, save_mesh_obj
from src.geometry.surface_zones import identify_surface_zones
from src.geometry.synthetic_blade import generate_synthetic_blade_mesh


def test_synthetic_blade_zones_exact_and_unlabeled_import_marked_unknown(tmp_path: Path) -> None:
    blade = generate_synthetic_blade_mesh()
    zones = identify_surface_zones(blade)

    assert zones.identification_method == "procedural_parametric_construction"
    assert set(zones.zone_counts.keys()) == {
        "leading_edge",
        "trailing_edge",
        "pressure_side",
        "suction_side",
        "blade_root",
        "blade_tip",
    }
    assert sum(zones.zone_counts.values()) == blade.face_count
    assert float(zones.confidence.min()) == 1.0

    # Export to OBJ (strips procedural zone metadata) and re-import as external unlabeled mesh
    obj_path = save_mesh_obj(blade, tmp_path / "unlabeled_blade.obj")
    imported = load_mesh(obj_path)
    ext_zones = identify_surface_zones(imported)
    assert ext_zones.identification_method == "unlabeled_external_mesh_marked_unknown"
    assert ext_zones.zone_counts == {"UNKNOWN": imported.face_count}
    assert float(ext_zones.confidence.max()) == 0.0
    assert all(z in ALLOWED_SURFACE_ZONES for z in ext_zones.face_zones.tolist())
