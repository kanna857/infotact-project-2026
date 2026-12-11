"""Geometry metadata & mesh delivery routers."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas.geometry import GeometryMeshResponse, GeometryMetadataResponse
from ..services.geometry_service import get_geometry_mesh, get_geometry_metadata

router = APIRouter(prefix="/api/geometry", tags=["geometry"])


@router.get("", response_model=GeometryMetadataResponse)
def read_geometry_metadata(request: Request) -> GeometryMetadataResponse:
    return get_geometry_metadata(request.app.state.settings)


@router.get("/mesh", response_model=GeometryMeshResponse)
def read_geometry_mesh(request: Request) -> GeometryMeshResponse:
    return get_geometry_mesh(request.app.state.settings)
