"""Pydantic response schemas for health and simulation status/metadata endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    application_name: str
    api_version: str
    read_only_mode: bool


class SubsystemStatus(BaseModel):
    subsystem: str
    status: str
    software_ready: bool
    physically_validated: bool
    summary: str


class SimulationStatusResponse(BaseModel):
    geometry: SubsystemStatus
    aerodynamics: SubsystemStatus
    thermal: SubsystemStatus
    coupling: SubsystemStatus
    readiness_note: str


class HistoricalMetricItem(BaseModel):
    name: str
    unit: str
    value: float
    provenance: str


class AerodynamicsStatusResponse(BaseModel):
    status: str
    warning_banner: str
    reference_case: str
    geometry: Optional[str] = None
    mach_number: Optional[float] = None
    angle_of_attack_deg: Optional[float] = None
    chord_m: Optional[float] = None
    turbulence_model: Optional[str] = None
    cfd_cell_count: Optional[int] = None
    cfd_reference_available: bool
    pilot_training_summary: Optional[Dict[str, Any]] = None
    historical_evaluation_summary: Optional[Dict[str, Any]] = None
    historical_metrics: List[HistoricalMetricItem]
    limitations: List[str]


class ThermalStatusResponse(BaseModel):
    status: str
    warning_banner: str
    governing_equation: str
    heat_equation_status: str
    material_configuration_status: str
    boundary_condition_status: str
    initial_condition_status: str
    benchmark_verification_status: str
    deepxde_status: str
    smoke_test_summary: Optional[Dict[str, Any]] = None
    missing_physical_inputs: List[str]
    limitations: List[str]
