"""Pydantic response schemas for geometry endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class BoundingBoxSchema(BaseModel):
    min: List[float]
    max: List[float]
    extent: List[float]
    centroid: List[float]


class GeometryMetadataResponse(BaseModel):
    geometry_id: str
    geometry_origin: str
    is_synthetic: bool
    provenance_label: str
    warning_banner: str
    mesh_format: str
    representation_kind: str
    units: str
    vertex_count: int
    face_count: int
    edge_count: Optional[int] = None
    volume_cell_count: int
    surface_area: Optional[float] = None
    enclosed_volume: Optional[float] = None
    is_valid: Optional[bool] = None
    is_watertight: Optional[bool] = None
    is_manifold: Optional[bool] = None
    bounding_box: Optional[BoundingBoxSchema] = None
    zone_counts: Dict[str, int]
    zone_surface_areas: Optional[Dict[str, float]] = None
    source_artifact: str


class SurfaceZonesPayload(BaseModel):
    identification_method: str
    zone_counts: Dict[str, int]
    face_zone_labels: List[str]


class GeometryMeshResponse(BaseModel):
    schema_version: str
    geometry_id: str
    is_synthetic: bool
    provenance_label: str
    frontend_placeholder_warning: str
    units: str
    representation_kind: str
    bounding_box: BoundingBoxSchema
    vertex_count: int
    face_count: int
    vertices_xyz: List[List[float]]
    face_indices: List[List[int]]
    face_normals: List[List[float]]
    surface_zones: SurfaceZonesPayload
    gltf_export_note: str
    source_artifact: str
