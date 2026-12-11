"""Non-destructive 3D geometry processing: deduplication, normals, areas, volumes, density & clustering."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.geometry.mesh_loader import MeshData
from src.geometry.mesh_validation import validate_mesh


def deduplicate_vertices(mesh: MeshData, *, tol: float = 1e-12) -> Tuple[MeshData, Dict[str, Any]]:
    """Return a NEW deduplicated MeshData copy without altering the original mesh in place."""
    if mesh.vertex_count == 0:
        return replace(mesh), {"original_vertices": 0, "deduplicated_vertices": 0, "removed": 0}

    extent = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    scale = max(float(np.max(extent)), 1.0)
    quant = np.round(mesh.vertices / max(tol * scale, 1e-15)).astype(np.int64)
    _, first_idx, inv_map = np.unique(quant, axis=0, return_index=True, return_inverse=True)

    # Preserve sorted vertex ordering for determinism
    order = np.argsort(first_idx)
    remap_inv = np.empty_like(order)
    remap_inv[order] = np.arange(len(order), dtype=np.int64)

    new_verts = mesh.vertices[first_idx[order]].copy()
    new_faces = remap_inv[inv_map[mesh.faces]].astype(np.int64)
    new_vols = remap_inv[inv_map[mesh.volume_cells]].astype(np.int64) if mesh.volume_cells is not None else None

    out = replace(
        mesh,
        vertices=new_verts,
        faces=new_faces,
        volume_cells=new_vols,
        geometry_id=f"{mesh.geometry_id}_dedup",
        metadata={**mesh.metadata, "deduplication_tol": tol},
    )
    info = {
        "original_vertices": mesh.vertex_count,
        "deduplicated_vertices": out.vertex_count,
        "removed_vertices": mesh.vertex_count - out.vertex_count,
    }
    return out, info


def extract_mesh_connectivity(mesh: MeshData) -> Dict[str, Any]:
    """Extract unique undirected edges, boundary edges, and non-manifold edge arrays."""
    f = mesh.faces
    all_edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    uniq_edges, counts = np.unique(all_edges, axis=0, return_counts=True)
    return {
        "unique_edges": uniq_edges,
        "edge_counts": counts,
        "boundary_edges": uniq_edges[counts == 1],
        "interior_manifold_edges": uniq_edges[counts == 2],
        "non_manifold_edges": uniq_edges[counts > 2],
    }


def compute_face_normals_and_areas(mesh: MeshData) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals (N_f, 3) and triangle areas (N_f,)."""
    v = mesh.vertices
    p0, p1, p2 = v[mesh.faces[:, 0]], v[mesh.faces[:, 1]], v[mesh.faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 1e-18, norms, 1.0)[:, None]
    unit_normals = np.where((norms > 1e-18)[:, None], cross / safe, np.array([[0.0, 0.0, 0.0]]))
    return unit_normals, areas


def compute_vertex_normals(mesh: MeshData) -> np.ndarray:
    """Compute area-weighted unit vertex normals (N_v, 3)."""
    face_normals, areas = compute_face_normals_and_areas(mesh)
    weighted = face_normals * areas[:, None]
    v_norm = np.zeros_like(mesh.vertices, dtype=np.float64)
    for col in range(3):
        np.add.at(v_norm, mesh.faces[:, col], weighted)
    mags = np.linalg.norm(v_norm, axis=1)
    safe = np.where(mags > 1e-18, mags, 1.0)[:, None]
    return np.where((mags > 1e-18)[:, None], v_norm / safe, np.array([[0.0, 0.0, 0.0]]))


def compute_surface_area(mesh: MeshData) -> float:
    _, areas = compute_face_normals_and_areas(mesh)
    return float(np.sum(areas))


def compute_mesh_volume(mesh: MeshData) -> Optional[float]:
    """Compute volume strictly for valid volume meshes or verified watertight closed surfaces."""
    if mesh.volume_cells is not None and mesh.volume_cell_count > 0 and mesh.volume_cells.shape[1] == 4:
        v = mesh.vertices
        a, b, c, d = (
            v[mesh.volume_cells[:, 0]],
            v[mesh.volume_cells[:, 1]],
            v[mesh.volume_cells[:, 2]],
            v[mesh.volume_cells[:, 3]],
        )
        return float(np.sum(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0))

    rep = validate_mesh(mesh)
    if not (rep.is_valid and rep.is_watertight):
        return None
    v = mesh.vertices
    p0, p1, p2 = v[mesh.faces[:, 0]], v[mesh.faces[:, 1]], v[mesh.faces[:, 2]]
    signed = np.einsum("ij,ij->i", p0, np.cross(p1, p2)) / 6.0
    return float(abs(np.sum(signed)))


def compute_mesh_density_stats(mesh: MeshData) -> Dict[str, float]:
    """Compute edge length and triangle area density distributions."""
    v = mesh.vertices
    conn = extract_mesh_connectivity(mesh)
    edges = conn["unique_edges"]
    e_lens = np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)
    _, areas = compute_face_normals_and_areas(mesh)
    return {
        "edge_length_min": float(np.min(e_lens)),
        "edge_length_mean": float(np.mean(e_lens)),
        "edge_length_median": float(np.median(e_lens)),
        "edge_length_max": float(np.max(e_lens)),
        "face_area_min": float(np.min(areas)),
        "face_area_mean": float(np.mean(areas)),
        "face_area_max": float(np.max(areas)),
        "total_surface_area": float(np.sum(areas)),
    }


def simplify_mesh_vertex_clustering(
    mesh: MeshData,
    *,
    grid_divisions: int = 24,
) -> Tuple[MeshData, Dict[str, Any]]:
    """Non-destructive optional mesh simplification via uniform spatial voxel vertex clustering."""
    if grid_divisions < 4:
        raise ValueError("grid_divisions must be >= 4.")
    v = mesh.vertices
    bmin = v.min(axis=0)
    span = np.maximum(v.max(axis=0) - bmin, 1e-12)
    cell_idx = np.floor((v - bmin) / span * (grid_divisions - 1e-9)).astype(np.int64)
    _, inv = np.unique(cell_idx, axis=0, return_inverse=True)
    n_new = int(inv.max() + 1)

    new_v = np.zeros((n_new, 3), dtype=np.float64)
    counts = np.zeros(n_new, dtype=np.int64)
    np.add.at(new_v, inv, v)
    np.add.at(counts, inv, 1)
    new_v /= counts[:, None]

    remapped_f = inv[mesh.faces]
    valid_f = (
        (remapped_f[:, 0] != remapped_f[:, 1])
        & (remapped_f[:, 1] != remapped_f[:, 2])
        & (remapped_f[:, 0] != remapped_f[:, 2])
    )
    new_f = remapped_f[valid_f].astype(np.int64)

    out = replace(
        mesh,
        vertices=new_v,
        faces=new_f,
        volume_cells=None,
        geometry_id=f"{mesh.geometry_id}_simplified_g{grid_divisions}",
        metadata={**mesh.metadata, "simplified_grid_divisions": grid_divisions},
    )
    return out, {
        "original_vertices": mesh.vertex_count,
        "original_faces": mesh.face_count,
        "simplified_vertices": out.vertex_count,
        "simplified_faces": out.face_count,
        "face_reduction_ratio": float(1.0 - out.face_count / max(mesh.face_count, 1)),
    }
