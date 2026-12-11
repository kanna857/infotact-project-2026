"""Tests for synthetic turbine blade demonstration geometry and volumetric tet box generator."""

from __future__ import annotations

import numpy as np

from src.geometry.config import SYNTHETIC_GEOMETRY_LABEL, SyntheticBladeConfig
from src.geometry.mesh_processing import compute_face_normals_and_areas, compute_mesh_volume
from src.geometry.mesh_validation import validate_mesh
from src.geometry.synthetic_blade import (
    create_synthetic_tetrahedral_box_mesh,
    generate_synthetic_blade_mesh,
)


def test_synthetic_blade_is_watertight_manifold_positive_volume_and_labeled() -> None:
    cfg = SyntheticBladeConfig(span_m=2.5, root_chord_m=1.0, tip_chord_m=0.55, twist_tip_deg=28.0, n_span=20, n_chord=32)
    blade = generate_synthetic_blade_mesh(cfg)

    assert blade.is_synthetic is True
    assert blade.provenance_label == SYNTHETIC_GEOMETRY_LABEL
    assert blade.representation_kind == "surface_only"
    assert blade.volume_cells is None

    rep = validate_mesh(blade)
    assert rep.is_valid is True
    assert rep.is_watertight is True
    assert rep.is_manifold is True
    assert rep.stats["boundary_edges"] == 0
    assert rep.stats["non_manifold_edges"] == 0
    assert rep.stats["connected_components"] == 1

    # Confirm outward winding via positive signed divergence volume
    vol = compute_mesh_volume(blade)
    assert vol is not None and vol > 0.0
    normals, _ = compute_face_normals_and_areas(blade)
    assert np.all(np.isfinite(normals))


def test_synthetic_tet_box_has_valid_positive_volume_cells() -> None:
    tet_box = create_synthetic_tetrahedral_box_mesh(nx=3, ny=3, nz=3)
    assert tet_box.representation_kind == "volumetric_and_surface"
    assert tet_box.volume_cell_count == 3 * 3 * 3 * 5
    rep = validate_mesh(tet_box)
    assert rep.is_valid is True
    assert rep.stats["non_positive_volume_cells"] == 0
    assert np.isclose(compute_mesh_volume(tet_box), 1.0, atol=1e-12)
