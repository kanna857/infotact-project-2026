"""Comprehensive read-only 3D mesh validation distinguishing fatal errors from warnings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np

from src.geometry.mesh_loader import MeshData


@dataclass(frozen=True)
class ValidationFinding:
    severity: str  # "ERROR" or "WARNING"
    code: str
    message: str
    count: int


@dataclass
class MeshValidationReport:
    geometry_id: str
    is_valid: bool
    is_watertight: bool
    is_manifold: bool
    fatal_errors: List[ValidationFinding]
    warnings: List[ValidationFinding]
    stats: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "geometry_id": self.geometry_id,
            "is_valid": self.is_valid,
            "is_watertight": self.is_watertight,
            "is_manifold": self.is_manifold,
            "fatal_errors": [asdict(x) for x in self.fatal_errors],
            "warnings": [asdict(x) for x in self.warnings],
            "stats": self.stats,
        }


def _connected_components(n_verts: int, edges: np.ndarray) -> int:
    if n_verts == 0:
        return 0
    parent = np.arange(n_verts, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[rv] = ru

    roots = {find(i) for i in range(n_verts)}
    return len(roots)


def validate_mesh(
    mesh: MeshData,
    *,
    area_tol: float = 1e-12,
    dup_tol: float = 1e-12,
) -> MeshValidationReport:
    """Validate mesh integrity without modifying or silently repairing the input mesh."""
    errors: List[ValidationFinding] = []
    warnings: List[ValidationFinding] = []

    if mesh.vertex_count == 0 or mesh.vertices.ndim != 2 or mesh.vertices.shape[1] != 3:
        errors.append(ValidationFinding("ERROR", "EMPTY_VERTICES", "Mesh contains zero valid 3D vertices.", mesh.vertex_count))
        return MeshValidationReport(mesh.geometry_id, False, False, False, errors, warnings, {})

    if mesh.face_count == 0 or mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3:
        errors.append(ValidationFinding("ERROR", "EMPTY_FACES", "Mesh contains zero triangular faces.", mesh.face_count))
        return MeshValidationReport(mesh.geometry_id, False, False, False, errors, warnings, {})

    nonfinite_v = int(np.sum(~np.isfinite(mesh.vertices).all(axis=1)))
    if nonfinite_v > 0:
        errors.append(ValidationFinding("ERROR", "NON_FINITE_COORDS", "Vertices contain NaN or Inf values.", nonfinite_v))

    bad_idx = int(np.sum((mesh.faces < 0) | (mesh.faces >= mesh.vertex_count)))
    if bad_idx > 0:
        errors.append(ValidationFinding("ERROR", "INVALID_FACE_INDICES", "Face indices out of vertex range.", bad_idx))

    degenerate_idx = int(
        np.sum(
            (mesh.faces[:, 0] == mesh.faces[:, 1])
            | (mesh.faces[:, 1] == mesh.faces[:, 2])
            | (mesh.faces[:, 0] == mesh.faces[:, 2])
        )
    )
    if degenerate_idx > 0:
        errors.append(ValidationFinding("ERROR", "DEGENERATE_INDEX_TRIANGLES", "Triangles contain repeated vertex indices.", degenerate_idx))

    if errors:
        return MeshValidationReport(mesh.geometry_id, False, False, False, errors, warnings, {})

    # Bounding-box & duplicate-vertex checks
    v = mesh.vertices
    extent = v.max(axis=0) - v.min(axis=0)
    if np.any(extent <= 0.0):
        warnings.append(
            ValidationFinding("WARNING", "DEGENERATE_BBOX", f"Bounding box has zero extent along an axis: {extent.tolist()}.", 1)
        )

    # Exact/tolerance duplicate vertex detection via rounded lattice grid
    scale = max(float(np.max(extent)), 1.0)
    quant = np.round(v / max(dup_tol * scale, 1e-15)).astype(np.int64)
    _, uniq_idx = np.unique(quant, axis=0, return_index=True)
    dup_count = mesh.vertex_count - int(len(uniq_idx))
    if dup_count > 0:
        warnings.append(
            ValidationFinding(
                "WARNING",
                "DUPLICATE_VERTICES",
                "Duplicate vertex positions detected (e.g., STL facet soup); not auto-repaired.",
                dup_count,
            )
        )

    # Isolated vertices
    used = np.zeros(mesh.vertex_count, dtype=bool)
    used[mesh.faces.reshape(-1)] = True
    isolated_count = int(np.sum(~used))
    if isolated_count > 0:
        warnings.append(ValidationFinding("WARNING", "ISOLATED_VERTICES", "Unreferenced vertices present.", isolated_count))

    # Zero-area faces
    p0 = v[mesh.faces[:, 0]]
    p1 = v[mesh.faces[:, 1]]
    p2 = v[mesh.faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    zero_area_count = int(np.sum(areas <= area_tol))
    if zero_area_count > 0:
        warnings.append(ValidationFinding("WARNING", "ZERO_AREA_FACES", f"Faces with area <= {area_tol}.", zero_area_count))

    # Edge manifoldness & watertightness
    e0 = mesh.faces[:, [0, 1]]
    e1 = mesh.faces[:, [1, 2]]
    e2 = mesh.faces[:, [2, 0]]
    all_edges = np.sort(np.vstack([e0, e1, e2]), axis=1)
    uniq_edges, edge_counts = np.unique(all_edges, axis=0, return_counts=True)
    boundary_edges = int(np.sum(edge_counts == 1))
    non_manifold_edges = int(np.sum(edge_counts > 2))

    is_manifold = non_manifold_edges == 0
    is_watertight = is_manifold and (boundary_edges == 0)

    if non_manifold_edges > 0:
        warnings.append(
            ValidationFinding("WARNING", "NON_MANIFOLD_EDGES", "Edges shared by >2 faces detected.", non_manifold_edges)
        )
    if boundary_edges > 0:
        warnings.append(
            ValidationFinding("WARNING", "OPEN_SURFACE_BOUNDARY_EDGES", "Open boundary edges present (surface not closed).", boundary_edges)
        )

    n_components = _connected_components(mesh.vertex_count - isolated_count, uniq_edges) if isolated_count == 0 else _connected_components(mesh.vertex_count, uniq_edges)

    # Volume cell positivity check if genuine volume cells exist
    neg_vol_cells = 0
    if mesh.volume_cells is not None and mesh.volume_cell_count > 0:
        if np.any((mesh.volume_cells < 0) | (mesh.volume_cells >= mesh.vertex_count)):
            errors.append(ValidationFinding("ERROR", "INVALID_VOLUME_INDICES", "Volume cell indices out of bounds.", 1))
        elif mesh.volume_cells.shape[1] == 4:
            a, b, c, d = (
                v[mesh.volume_cells[:, 0]],
                v[mesh.volume_cells[:, 1]],
                v[mesh.volume_cells[:, 2]],
                v[mesh.volume_cells[:, 3]],
            )
            signed_vols = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
            neg_vol_cells = int(np.sum(signed_vols <= 0.0))
            if neg_vol_cells > 0:
                errors.append(
                    ValidationFinding("ERROR", "NON_POSITIVE_VOLUME_CELLS", "Volume cells with zero or negative signed volume.", neg_vol_cells)
                )

    stats = {
        "vertex_count": mesh.vertex_count,
        "face_count": mesh.face_count,
        "volume_cell_count": mesh.volume_cell_count,
        "duplicate_vertices": dup_count,
        "isolated_vertices": isolated_count,
        "zero_area_faces": zero_area_count,
        "unique_edges": int(len(uniq_edges)),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "connected_components": n_components,
        "non_positive_volume_cells": neg_vol_cells,
        "min_face_area": float(np.min(areas)),
        "total_surface_area": float(np.sum(areas)),
    }

    return MeshValidationReport(
        geometry_id=mesh.geometry_id,
        is_valid=(len(errors) == 0),
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        fatal_errors=errors,
        warnings=warnings,
        stats=stats,
    )
