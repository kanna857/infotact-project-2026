"""Tests for non-destructive mesh processing: deduplication, normals, area, volume, simplification."""

from __future__ import annotations

import numpy as np
import pytest

from src.geometry.mesh_loader import MeshData
from src.geometry.mesh_processing import (
    compute_face_normals_and_areas,
    compute_mesh_density_stats,
    compute_mesh_volume,
    compute_surface_area,
    compute_vertex_normals,
    deduplicate_vertices,
    extract_mesh_connectivity,
    simplify_mesh_vertex_clustering,
)
from src.geometry.mesh_validation import validate_mesh


def _unit_cube_surface() -> MeshData:
    v = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Consistently outward-wound 12 triangles covering the closed unit cube
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # z=0 (-z)
            [4, 5, 6], [4, 6, 7],  # z=1 (+z)
            [0, 1, 5], [0, 5, 4],  # y=0 (-y)
            [3, 7, 6], [3, 6, 2],  # y=1 (+y)
            [0, 4, 7], [0, 7, 3],  # x=0 (-x)
            [1, 2, 6], [1, 6, 5],  # x=1 (+x)
        ],
        dtype=np.int64,
    )
    return MeshData(vertices=v, faces=f, mesh_format="obj", geometry_id="unit_cube", units="m")


def test_unit_cube_area_volume_normals_and_connectivity() -> None:
    cube = _unit_cube_surface()
    rep = validate_mesh(cube)
    assert rep.is_valid and rep.is_watertight and rep.is_manifold

    assert compute_surface_area(cube) == pytest.approx(6.0, abs=1e-12)
    assert compute_mesh_volume(cube) == pytest.approx(1.0, abs=1e-12)

    fn, areas = compute_face_normals_and_areas(cube)
    assert np.allclose(np.linalg.norm(fn, axis=1), 1.0, atol=1e-12)
    assert np.allclose(areas, 0.5, atol=1e-12)

    vn = compute_vertex_normals(cube)
    assert np.allclose(np.linalg.norm(vn, axis=1), 1.0, atol=1e-12)

    conn = extract_mesh_connectivity(cube)
    assert len(conn["unique_edges"]) == 18
    assert len(conn["boundary_edges"]) == 0
    assert len(conn["non_manifold_edges"]) == 0

    dens = compute_mesh_density_stats(cube)
    assert dens["edge_length_min"] == pytest.approx(1.0)
    assert dens["edge_length_max"] == pytest.approx(np.sqrt(2.0))


def test_stl_soup_deduplication_preserves_original_and_open_mesh_has_no_volume() -> None:
    cube = _unit_cube_surface()
    # Expand into triangle soup (36 duplicate vertices)
    soup = MeshData(
        vertices=cube.vertices[cube.faces.reshape(-1)],
        faces=np.arange(36, dtype=np.int64).reshape(12, 3),
        mesh_format="stl",
        geometry_id="cube_soup",
    )
    assert soup.vertex_count == 36
    assert compute_mesh_volume(soup) is None

    dedup, info = deduplicate_vertices(soup)
    assert soup.vertex_count == 36  # original untouched
    assert dedup.vertex_count == 8
    assert info["removed_vertices"] == 28
    assert compute_mesh_volume(dedup) == pytest.approx(1.0, abs=1e-12)


def test_optional_mesh_simplification_preserves_original() -> None:
    from src.geometry.synthetic_blade import generate_synthetic_blade_mesh

    blade = generate_synthetic_blade_mesh()
    orig_faces = blade.face_count
    simp, stats = simplify_mesh_vertex_clustering(blade, grid_divisions=10)
    assert blade.face_count == orig_faces
    assert simp.face_count < orig_faces
    assert stats["face_reduction_ratio"] > 0.0
