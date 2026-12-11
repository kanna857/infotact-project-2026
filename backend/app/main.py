"""FastAPI application entrypoint for AeroTwin M4 read-only digital twin dashboard backend."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import BackendSettings
from .routes.geometry import router as geometry_router
from .routes.health import router as health_router
from .routes.simulation import router as simulation_router


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    cfg = settings or BackendSettings()
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.api_version,
        description="Read-only digital twin API serving M3 geometry and verified Task 17/18/M2 metadata.",
    )
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(geometry_router)
    app.include_router(simulation_router)
    return app


app = create_app()
