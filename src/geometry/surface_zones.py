"""Configurable surface-zone tagging with explicit UNKNOWN preservation for unlabeled imports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

from src.geometry.config import ALLOWED_SURFACE_ZONES
from src.geometry.mesh_loader import MeshData


@dataclass
class SurfaceZoneMap:
    """Per-face zone classification, confidence, and provenance."""

    geometry_id: str
    face_zones: np.ndarray  # (N_f,) object/str array
    confidence: np.ndarray  # (N_f,) float64 in [0, 1]
    identification_method: str
    zone_counts: Dict[str, int]
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "geometry_id": self.geometry_id,
            "identification_method": self.identification_method,
            "zone_counts": self.zone_counts,
            "mean_confidence": float(np.mean(self.confidence)) if len(self.confidence) > 0 else 0.0,
            "notes": self.notes,
        }


def identify_surface_zones(
    mesh: MeshData,
    *,
    explicit_tag_map: Optional[Mapping[int, str]] = None,
) -> SurfaceZoneMap:
    """Identify surface boundary zones cleanly without fabricating labels for unlabeled external CAD/meshes.

    - If procedural zone array exists in `mesh.metadata['procedural_face_zones']`, preserves those exact tags.
    - Else if `mesh.raw_zone_ids` and `explicit_tag_map` are both provided, maps known IDs explicitly
      and assigns 'UNKNOWN' to any unmapped ID.
    - Otherwise assigns 'UNKNOWN' with confidence=0.0 across all faces.
    """
    n_faces = mesh.face_count

    if "procedural_face_zones" in mesh.metadata:
        zones = np.asarray(mesh.metadata["procedural_face_zones"], dtype=object)
        if zones.shape != (n_faces,):
            raise ValueError("procedural_face_zones length does not match mesh.face_count")
        for z in set(zones.tolist()):
            if z not in ALLOWED_SURFACE_ZONES:
                raise ValueError(f"Unsupported zone label '{z}'")
        conf = np.ones(n_faces, dtype=np.float64)
        method = "procedural_parametric_construction"
        notes = "Exact tags derived deterministically from synthetic blade construction."
    elif mesh.raw_zone_ids is not None and explicit_tag_map is not None:
        zones = np.full(n_faces, "UNKNOWN", dtype=object)
        conf = np.zeros(n_faces, dtype=np.float64)
        for fid, raw_id in enumerate(mesh.raw_zone_ids):
            tag = explicit_tag_map.get(int(raw_id), "UNKNOWN")
            if tag not in ALLOWED_SURFACE_ZONES:
                tag = "UNKNOWN"
            zones[fid] = tag
            conf[fid] = 1.0 if tag != "UNKNOWN" else 0.0
        method = "explicit_mesh_metadata_zone_map"
        notes = "Mapped strictly from mesh physical tag metadata."
    else:
        zones = np.full(n_faces, "UNKNOWN", dtype=object)
        conf = np.zeros(n_faces, dtype=np.float64)
        method = "unlabeled_external_mesh_marked_unknown"
        notes = (
            "Imported mesh carries no verified zone metadata; zones are intentionally marked UNKNOWN "
            "rather than guessed."
        )

    uniq, cnts = np.unique(zones, return_counts=True)
    counts = {str(k): int(v) for k, v in zip(uniq, cnts)}
    return SurfaceZoneMap(
        geometry_id=mesh.geometry_id,
        face_zones=zones,
        confidence=conf,
        identification_method=method,
        zone_counts=counts,
        notes=notes,
    )
