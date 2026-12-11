"""Health endpoint router."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas.simulation import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        application_name=settings.app_name,
        api_version=settings.api_version,
        read_only_mode=True,
    )
