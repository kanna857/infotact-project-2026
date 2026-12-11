"""Machine-readable 3D geometry and mesh metrics summary."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from src.geometry.mesh_loader import MeshData
from src.geometry.mesh_processing import (
    compute_face_normals_and_areas,
    compute_mesh_density_stats,
    compute_mesh_volume,
)
from src.geometry.mesh_validation import MeshValidationReport, validate_mesh
from src.geometry.surface_zones import SurfaceZoneMap


def compute_geometry_metrics(
    mesh: MeshData,
    *,
    zones: Optional[SurfaceZoneMap] = None,
    validation: Optional[MeshValidationReport] = None,
) -> Dict[str, Any]:
    """Assemble standardized metrics dictionary for surface or volumetric 3D meshes."""
    val_rep = validation if validation is not None else validate_mesh(mesh)
    density = compute_mesh_density_stats(mesh) if mesh.face_count > 0 else {}
    vol = compute_mesh_volume(mesh)

    zone_areas: Optional[Dict[str, float]] = None
    if zones is not None and mesh.face_count > 0:
        _, areas = compute_face_normals_and_areas(mesh)
        zone_areas = {}
        for z in sorted(set(zones.face_zones.tolist())):
            mask = zones.face_zones == z
            zone_areas[str(z)] = float(np.sum(areas[mask]))

    return {
        **mesh.summary_dict(),
        "is_valid": val_rep.is_valid,
        "is_watertight": val_rep.is_watertight,
        "is_manifold": val_rep.is_manifold,
        "enclosed_or_cell_volume": vol,
        "volume_status": "computed" if vol is not None else "UNAVAILABLE_OPEN_SURFACE_NO_VOLUME_CELLS",
        "density_stats": density,
        "validation_summary": val_rep.to_dict(),
        "surface_zones": zones.to_dict() if zones is not None else None,
        "zone_surface_areas": zone_areas,
    }
