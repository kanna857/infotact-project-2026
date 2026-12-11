"""Read-only service loading existing M3 geometry metadata and frontend mesh exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException

from ..config import BackendSettings
from ..schemas.geometry import (
    BoundingBoxSchema,
    GeometryMeshResponse,
    GeometryMetadataResponse,
    SurfaceZonesPayload,
)


def _resolve_frontend_mesh_path(settings: BackendSettings) -> Path:
    for p in settings.geometry_frontend_candidates:
        if p.exists():
            return p
    raise HTTPException(
        status_code=404,
        detail=(
            "M3 geometry export 'synthetic_blade_frontend.json' not found in "
            f"{[str(c) for c in settings.geometry_frontend_candidates]}."
        ),
    )


def _load_json_strict(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON root must be an object.")
        return data
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in artifact '{path.name}': {exc}") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed reading artifact '{path.name}': {exc}") from exc


def get_geometry_metadata(settings: BackendSettings) -> GeometryMetadataResponse:
    metrics_path = settings.geometry_metrics_path
    mesh_path = _resolve_frontend_mesh_path(settings)
    fe = _load_json_strict(mesh_path)

    metrics = _load_json_strict(metrics_path) if metrics_path.exists() else {}
    val_stats = metrics.get("validation_summary", {}).get("stats", {})
    dens = metrics.get("density_stats", {})
    zones_obj = metrics.get("surface_zones") or fe.get("surface_zones") or {}

    bb_raw = metrics.get("bounding_box") or fe.get("bounding_box")
    bb = BoundingBoxSchema(**bb_raw) if bb_raw and bb_raw.get("min") is not None else None

    is_syn = bool(fe.get("is_synthetic", metrics.get("is_synthetic", True)))
    return GeometryMetadataResponse(
        geometry_id=str(fe.get("geometry_id") or metrics.get("geometry_id") or "N/A"),
        geometry_origin="Synthetic Procedural Demonstration Geometry" if is_syn else "Imported Engineering CAD Mesh",
        is_synthetic=is_syn,
        provenance_label=str(fe.get("provenance_label") or "UNKNOWN"),
        warning_banner=str(
            fe.get("frontend_placeholder_warning")
            or "SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL TURBINE CAD"
        ),
        mesh_format=str(metrics.get("mesh_format") or "json_surface"),
        representation_kind=str(fe.get("representation_kind") or "surface_only"),
        units=str(fe.get("units") or "UNKNOWN"),
        vertex_count=int(fe.get("vertex_count", 0)),
        face_count=int(fe.get("face_count", 0)),
        edge_count=val_stats.get("unique_edges"),
        volume_cell_count=int(metrics.get("volume_cell_count", 0)),
        surface_area=dens.get("total_surface_area"),
        enclosed_volume=metrics.get("enclosed_or_cell_volume"),
        is_valid=metrics.get("is_valid"),
        is_watertight=metrics.get("is_watertight"),
        is_manifold=metrics.get("is_manifold"),
        bounding_box=bb,
        zone_counts={str(k): int(v) for k, v in zones_obj.get("zone_counts", {}).items()},
        zone_surface_areas=metrics.get("zone_surface_areas"),
        source_artifact=str(mesh_path.relative_to(settings.project_root)).replace("\\", "/"),
    )


def get_geometry_mesh(settings: BackendSettings) -> GeometryMeshResponse:
    mesh_path = _resolve_frontend_mesh_path(settings)
    fe = _load_json_strict(mesh_path)

    required = ("vertices_xyz", "face_indices", "face_normals", "bounding_box", "surface_zones")
    missing = [k for k in required if k not in fe]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Malformed M3 geometry JSON '{mesh_path.name}'; missing keys: {missing}",
        )

    verts = fe["vertices_xyz"]
    faces = fe["face_indices"]
    if not isinstance(verts, list) or not isinstance(faces, list) or len(verts) == 0 or len(faces) == 0:
        raise HTTPException(status_code=422, detail="Geometry mesh contains empty vertices or faces.")

    n_v = len(verts)
    for tri in faces:
        if not isinstance(tri, list) or len(tri) != 3 or any((idx < 0 or idx >= n_v) for idx in tri):
            raise HTTPException(status_code=422, detail="Geometry mesh contains out-of-range face indices.")

    return GeometryMeshResponse(
        schema_version=str(fe.get("schema_version", "1.0")),
        geometry_id=str(fe["geometry_id"]),
        is_synthetic=bool(fe.get("is_synthetic", True)),
        provenance_label=str(fe.get("provenance_label", "SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD")),
        frontend_placeholder_warning=str(
            fe.get("frontend_placeholder_warning", "SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL ENGINEERING CAD")
        ),
        units=str(fe.get("units", "UNKNOWN")),
        representation_kind=str(fe.get("representation_kind", "surface_only")),
        bounding_box=BoundingBoxSchema(**fe["bounding_box"]),
        vertex_count=int(fe.get("vertex_count", n_v)),
        face_count=int(fe.get("face_count", len(faces))),
        vertices_xyz=verts,
        face_indices=faces,
        face_normals=fe["face_normals"],
        surface_zones=SurfaceZonesPayload(**fe["surface_zones"]),
        gltf_export_note=str(fe.get("gltf_export_note", "")),
        source_artifact=str(mesh_path.relative_to(settings.project_root)).replace("\\", "/"),
    )
