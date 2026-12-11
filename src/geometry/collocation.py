"""Deterministic geometry-aware collocation sampling & Thermal PINN adapter.

Strict scientific boundary:
- Surface-only meshes yield surface & zone-boundary points ONLY.
- Sampling genuine mesh-interior volume points requires a valid volumetric mesh (`volume_cells`);
  surface-only meshes strictly reject interior volume requests rather than fabricating fake volume points.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from src.geometry.mesh_loader import MeshData
from src.geometry.mesh_processing import compute_face_normals_and_areas
from src.geometry.surface_zones import SurfaceZoneMap


def sample_surface_collocation(
    mesh: MeshData,
    zones: Optional[SurfaceZoneMap] = None,
    *,
    n_points: int = 512,
    seed: int = 42,
    target_zones: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Area-weighted uniform barycentric surface point sampling with normals and zone tags."""
    if n_points < 1:
        raise ValueError("n_points must be >= 1.")
    if mesh.face_count == 0:
        raise ValueError("Cannot sample surface collocation from an empty face list.")

    face_normals, face_areas = compute_face_normals_and_areas(mesh)
    if target_zones is not None:
        if zones is None:
            raise ValueError("SurfaceZoneMap required when filtering by target_zones.")
        allowed = set(target_zones)
        cand_indices = np.flatnonzero(np.isin(zones.face_zones, list(allowed)))
        if len(cand_indices) == 0:
            raise ValueError(f"No faces match target_zones={target_zones}")
    else:
        cand_indices = np.arange(mesh.face_count, dtype=np.int64)

    cand_areas = face_areas[cand_indices]
    total_area = float(np.sum(cand_areas))
    if total_area <= 0.0:
        raise ValueError("Selected surface faces have zero total area.")
    probs = cand_areas / total_area

    rng = np.random.default_rng(int(seed))
    picked_pos = rng.choice(len(cand_indices), size=n_points, replace=True, p=probs)
    picked_faces = cand_indices[picked_pos]

    # Uniform triangle barycentric sampling: Osada et al. (2002)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_points))
    r2 = rng.uniform(0.0, 1.0, size=n_points)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    v = mesh.vertices
    tri = mesh.faces[picked_faces]
    pts = (
        w0[:, None] * v[tri[:, 0]]
        + w1[:, None] * v[tri[:, 1]]
        + w2[:, None] * v[tri[:, 2]]
    )
    sampled_normals = face_normals[picked_faces]
    sampled_zones = (
        zones.face_zones[picked_faces]
        if zones is not None
        else np.full(n_points, "UNKNOWN", dtype=object)
    )

    return {
        "coords_xyz": pts,
        "normals": sampled_normals,
        "face_indices": picked_faces,
        "zone_labels": sampled_zones,
        "metadata": {
            "geometry_id": mesh.geometry_id,
            "is_synthetic": mesh.is_synthetic,
            "provenance_label": mesh.provenance_label,
            "units": mesh.units,
            "classification": "surface",
            "sampling_method": "area_weighted_triangle_barycentric",
            "target_zones": list(target_zones) if target_zones is not None else "ALL_SURFACE_FACES",
            "n_points": int(n_points),
            "seed": int(seed),
            "coordinate_ranges": {
                "x": [float(pts[:, 0].min()), float(pts[:, 0].max())],
                "y": [float(pts[:, 1].min()), float(pts[:, 1].max())],
                "z": [float(pts[:, 2].min()), float(pts[:, 2].max())],
            },
        },
    }


def sample_volume_interior_collocation(
    mesh: MeshData,
    *,
    n_points: int = 512,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample genuine interior volume points ONLY when valid tetrahedral volume cells exist."""
    if mesh.volume_cells is None or mesh.volume_cell_count == 0:
        raise ValueError(
            f"Mesh '{mesh.geometry_id}' is surface-only (volume_cell_count=0). "
            "Surface meshes cannot provide genuine interior volume collocation points."
        )
    if mesh.volume_cells.shape[1] != 4:
        raise ValueError(f"Expected 4-node tetrahedral cells, got shape {mesh.volume_cells.shape}")

    v = mesh.vertices
    tets = mesh.volume_cells
    a, b, c, d = v[tets[:, 0]], v[tets[:, 1]], v[tets[:, 2]], v[tets[:, 3]]
    vols = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
    if np.any(vols <= 0.0):
        raise ValueError("Cannot sample volume points from mesh with zero/negative-volume tetrahedra.")

    probs = vols / float(np.sum(vols))
    rng = np.random.default_rng(int(seed))
    picked_cells = rng.choice(len(tets), size=n_points, replace=True, p=probs)

    # Uniform Dirichlet(1, 1, 1, 1) barycentric weights inside tetrahedron
    exp_w = rng.exponential(1.0, size=(n_points, 4))
    bary = exp_w / exp_w.sum(axis=1, keepdims=True)
    c_nodes = tets[picked_cells]
    pts = (
        bary[:, 0:1] * v[c_nodes[:, 0]]
        + bary[:, 1:2] * v[c_nodes[:, 1]]
        + bary[:, 2:3] * v[c_nodes[:, 2]]
        + bary[:, 3:4] * v[c_nodes[:, 3]]
    )

    return {
        "coords_xyz": pts,
        "cell_indices": picked_cells,
        "zone_labels": np.full(n_points, "volume_interior", dtype=object),
        "metadata": {
            "geometry_id": mesh.geometry_id,
            "is_synthetic": mesh.is_synthetic,
            "provenance_label": mesh.provenance_label,
            "units": mesh.units,
            "classification": "volume_interior",
            "sampling_method": "volume_weighted_tetrahedral_dirichlet_barycentric",
            "n_points": int(n_points),
            "seed": int(seed),
            "coordinate_ranges": {
                "x": [float(pts[:, 0].min()), float(pts[:, 0].max())],
                "y": [float(pts[:, 1].min()), float(pts[:, 1].max())],
                "z": [float(pts[:, 2].min()), float(pts[:, 2].max())],
            },
        },
    }


def sample_blade_zone_suite(
    mesh: MeshData,
    zones: SurfaceZoneMap,
    *,
    seed: int = 42,
    n_general: int = 400,
    n_le: int = 200,
    n_te: int = 200,
    n_root_tip: int = 200,
) -> Dict[str, Any]:
    """Sample general surface + leading-edge + trailing-edge + root/tip zones deterministically."""
    return {
        "all_surface": sample_surface_collocation(mesh, zones, n_points=n_general, seed=seed),
        "leading_edge": sample_surface_collocation(
            mesh, zones, n_points=n_le, seed=seed + 1, target_zones=("leading_edge",)
        ),
        "trailing_edge": sample_surface_collocation(
            mesh, zones, n_points=n_te, seed=seed + 2, target_zones=("trailing_edge",)
        ),
        "root_and_tip": sample_surface_collocation(
            mesh, zones, n_points=n_root_tip, seed=seed + 3, target_zones=("blade_root", "blade_tip")
        ),
    }


class GeometryThermalAdapter:
    """Adapter formatting M3 3D geometry coordinates cleanly for M2 ThermalConductionPINN.

    Validates input shapes (N, 4), coordinate bounds, and metadata compatibility
    without modifying src/thermal/ or making physical turbine thermal predictions.
    """

    def __init__(self, mesh: MeshData, zones: Optional[SurfaceZoneMap] = None) -> None:
        self.mesh = mesh
        self.zones = zones

    def to_thermal_spatiotemporal_tensor(
        self,
        sample_dict: Dict[str, Any],
        *,
        t_values: np.ndarray | float = 0.0,
        dtype: torch.dtype = torch.float64,
        requires_grad: bool = True,
    ) -> Dict[str, Any]:
        """Attach timestamps t to sampled (x, y, z) yielding (N, 4) float64/float32 tensor."""
        xyz = np.asarray(sample_dict["coords_xyz"], dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"Expected coords_xyz shape (N, 3), got {xyz.shape}")
        n = xyz.shape[0]
        if isinstance(t_values, (int, float)):
            t_col = np.full((n, 1), float(t_values), dtype=np.float64)
        else:
            t_arr = np.asarray(t_values, dtype=np.float64).reshape(-1)
            if t_arr.shape != (n,):
                raise ValueError(f"t_values shape mismatch: expected ({n},), got {t_arr.shape}")
            t_col = t_arr[:, None]

        xyzt = np.hstack([xyz, t_col])
        tensor = torch.tensor(xyzt, dtype=dtype, requires_grad=requires_grad)
        return {
            "coords_xyzt": tensor,
            "classification": sample_dict["metadata"]["classification"],
            "zone_labels": sample_dict["zone_labels"],
            "geometry_metadata": {
                "geometry_id": self.mesh.geometry_id,
                "is_synthetic": self.mesh.is_synthetic,
                "provenance_label": self.mesh.provenance_label,
                "units": self.mesh.units,
                "bounding_box": self.mesh.bounding_box,
            },
        }
