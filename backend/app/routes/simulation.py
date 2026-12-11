"""Simulation status, aerodynamic metadata, and thermal metadata routers (read-only)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas.simulation import (
    AerodynamicsStatusResponse,
    SimulationStatusResponse,
    ThermalStatusResponse,
)
from ..services.simulation_service import (
    get_aerodynamics_info,
    get_simulation_status,
    get_thermal_info,
)

router = APIRouter(prefix="/api/simulation", tags=["simulation"])


@router.get("/status", response_model=SimulationStatusResponse)
def read_simulation_status(request: Request) -> SimulationStatusResponse:
    return get_simulation_status(request.app.state.settings)


@router.get("/aerodynamics", response_model=AerodynamicsStatusResponse)
def read_aerodynamics_info(request: Request) -> AerodynamicsStatusResponse:
    return get_aerodynamics_info(request.app.state.settings)


@router.get("/thermal", response_model=ThermalStatusResponse)
def read_thermal_info(request: Request) -> ThermalStatusResponse:
    return get_thermal_info(request.app.state.settings)
