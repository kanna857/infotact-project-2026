"""Tests for 3D mesh validation (fatal errors, warnings, manifoldness, watertightness, volume positivity)."""

from __future__ import annotations

import numpy as np

from src.geometry.mesh_loader import MeshData
from src.geometry.mesh_validation import validate_mesh


def test_validation_catches_empty_nan_invalid_and_degenerate_meshes() -> None:
    empty = MeshData(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64), mesh_format="stl", geometry_id="empty")
    assert validate_mesh(empty).is_valid is False

    nan_mesh = MeshData(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, float("nan"), 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        mesh_format="stl",
        geometry_id="nan",
    )
    rep_nan = validate_mesh(nan_mesh)
    assert rep_nan.is_valid is False
    assert any(e.code == "NON_FINITE_COORDS" for e in rep_nan.fatal_errors)

    bad_idx = MeshData(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 5]]),
        mesh_format="obj",
        geometry_id="bad_idx",
    )
    assert validate_mesh(bad_idx).is_valid is False

    deg_tri = MeshData(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 0, 2]]),
        mesh_format="obj",
        geometry_id="deg",
    )
    assert validate_mesh(deg_tri).is_valid is False


def test_validation_warnings_for_open_non_manifold_duplicate_isolated_zero_area() -> None:
    # 4 vertices forming 3 triangles sharing edge (0, 1) -> non-manifold + boundary edges + isolated v4 + zero-area tri
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],  # collinear on edge (0,1) -> zero area
            [1.0, 0.0, 0.0],  # duplicate of vertex 1 + isolated if unused
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 1, 4],  # 3rd face on edge (0,1) AND collinear zero-area
        ],
        dtype=np.int64,
    )
    mesh = MeshData(vertices=verts, faces=faces, mesh_format="obj", geometry_id="warn_case")
    rep = validate_mesh(mesh)
    assert rep.is_valid is True
    assert rep.is_manifold is False
    assert rep.is_watertight is False
    codes = {w.code for w in rep.warnings}
    assert {"NON_MANIFOLD_EDGES", "OPEN_SURFACE_BOUNDARY_EDGES", "ZERO_AREA_FACES", "DUPLICATE_VERTICES", "ISOLATED_VERTICES"} <= codes


def test_validation_rejects_inverted_tetrahedral_volume_cells() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    # Swapped vertices (0, 2, 1, 3) produces negative signed volume
    inverted_tets = np.array([[0, 2, 1, 3]])
    mesh = MeshData(vertices=verts, faces=faces, volume_cells=inverted_tets, volume_cell_type="tetra", mesh_format="vtk", geometry_id="inv_tet")
    rep = validate_mesh(mesh)
    assert rep.is_valid is False
    assert any(e.code == "NON_POSITIVE_VOLUME_CELLS" for e in rep.fatal_errors)
