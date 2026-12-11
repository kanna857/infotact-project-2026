"""Read-only simulation status, historical aerodynamic metadata, and M2 thermal summary service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from ..config import BackendSettings
from ..schemas.simulation import (
    AerodynamicsStatusResponse,
    HistoricalMetricItem,
    SimulationStatusResponse,
    SubsystemStatus,
    ThermalStatusResponse,
)


def _read_optional_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Corrupted JSON artifact '{path.name}': {exc}") from exc


def get_simulation_status(settings: BackendSettings) -> SimulationStatusResponse:
    geom_exists = any(p.exists() for p in settings.geometry_frontend_candidates)
    aero_exists = settings.aero_cfd_metadata_path.exists()
    thermal_exists = (settings.project_root / "src" / "thermal" / "models" / "thermal_pinn.py").exists()

    return SimulationStatusResponse(
        geometry=SubsystemStatus(
            subsystem="Geometry",
            status="READY — SYNTHETIC GEOMETRY" if geom_exists else "ARTIFACT MISSING",
            software_ready=geom_exists,
            physically_validated=False,
            summary="M3 pipeline verified on watertight procedural demonstration blade; no real turbine CAD ingested.",
        ),
        aerodynamics=SubsystemStatus(
            subsystem="Aerodynamics",
            status="PILOT — VALIDATION REQUIRED",
            software_ready=aero_exists,
            physically_validated=False,
            summary=(
                "2D NACA 0012 M=0.3 AoA=10 deg RANS infrastructure & 5-epoch pilot exist; "
                "pilot accuracy not established (test split sealed post-Task 18)."
            ),
        ),
        thermal=SubsystemStatus(
            subsystem="Thermal",
            status="FOUNDATION VERIFIED — REAL CASE PENDING" if thermal_exists else "MISSING",
            software_ready=thermal_exists,
            physically_validated=False,
            summary=(
                "M2 3D transient conduction PyTorch engine verified against SymPy MMS; "
                "real turbine material properties and CAD thermal cases remain pending."
            ),
        ),
        coupling=SubsystemStatus(
            subsystem="Aerodynamic-Thermal Coupling",
            status="NOT IMPLEMENTED",
            software_ready=False,
            physically_validated=False,
            summary="Aerodynamic and thermal PINNs are separate; fluid-solid CHT interface has not been built.",
        ),
        readiness_note=(
            "Software readiness is distinct from physical validation: synthetic benchmarks and "
            "infrastructure checks do not constitute real turbine aerodynamic or thermal validation."
        ),
    )


def get_aerodynamics_info(settings: BackendSettings) -> AerodynamicsStatusResponse:
    cfd_meta = _read_optional_json(settings.aero_cfd_metadata_path)
    t17_eval = _read_optional_json(settings.task17_post_eval_path)
    t18_meta = _read_optional_json(settings.task18_meta_path)
    t18_metrics = _read_optional_json(settings.task18_pred_metrics_path)

    if cfd_meta is None:
        raise HTTPException(
            status_code=404,
            detail=f"Aerodynamic CFD metadata not found at {settings.aero_cfd_metadata_path}.",
        )

    phys = cfd_meta.get("physics_and_operating_conditions", {})
    mesh_info = cfd_meta.get("mesh", {})

    historical_metrics: List[HistoricalMetricItem] = []
    if t18_metrics is not None:
        p_stat = t18_metrics.get("pressure_static_pa", {})
        p_g = t18_metrics.get("pressure_gauge_pa", {})
        u_m = t18_metrics.get("x_velocity_ms", {})
        v_m = t18_metrics.get("y_velocity_ms", {})
        cp_m = t18_metrics.get("pressure_coefficient_cp", {})
        historical_metrics.extend(
            [
                HistoricalMetricItem(
                    name="Pressure MAE (Task 18 Pilot Test)",
                    unit="Pa",
                    value=float(p_stat.get("mae", 0.0)),
                    provenance="Historical Task 18 sealed evaluation report (N=50,905)",
                ),
                HistoricalMetricItem(
                    name="Pressure Gauge Rel L2 (Task 18 Pilot Test)",
                    unit="-",
                    value=float(p_g.get("relative_l2_error", 0.0)),
                    provenance="Historical Task 18 sealed evaluation report (N=50,905)",
                ),
                HistoricalMetricItem(
                    name="X-Velocity MAE (Task 18 Pilot Test)",
                    unit="m/s",
                    value=float(u_m.get("mae", 0.0)),
                    provenance="Historical Task 18 sealed evaluation report (N=50,905)",
                ),
                HistoricalMetricItem(
                    name="Y-Velocity MAE (Task 18 Pilot Test)",
                    unit="m/s",
                    value=float(v_m.get("mae", 0.0)),
                    provenance="Historical Task 18 sealed evaluation report (N=50,905)",
                ),
                HistoricalMetricItem(
                    name="Cp MAE (Task 18 Pilot Test)",
                    unit="-",
                    value=float(cp_m.get("mae", 0.0)),
                    provenance="Historical Task 18 sealed evaluation report (N=50,905)",
                ),
                HistoricalMetricItem(
                    name="Cp RMSE (Task 18 Pilot Test)",
                    unit="-",
                    value=float(cp_m.get("rmse", 0.0)),
                    provenance="Historical Task 18 sealed evaluation report (N=50,905)",
                ),
            ]
        )

    return AerodynamicsStatusResponse(
        status="PILOT — VALIDATION REQUIRED",
        warning_banner="AERODYNAMIC PINN — PILOT MODEL; ACCURACY NOT YET ESTABLISHED",
        reference_case=str(cfd_meta.get("dataset_id", "N/A")),
        geometry=str(phys.get("geometry", "N/A")),
        mach_number=phys.get("mach_number"),
        angle_of_attack_deg=phys.get("angle_of_attack_deg"),
        chord_m=phys.get("chord_m"),
        turbulence_model=phys.get("turbulence_model"),
        cfd_cell_count=mesh_info.get("cells"),
        cfd_reference_available=True,
        pilot_training_summary=(
            {
                "experiment_id": t17_eval.get("experiment_id"),
                "epochs_completed": t17_eval.get("epochs_completed"),
                "initial_val_total_loss": t17_eval.get("initial_val_eval", {}).get("total_loss"),
                "final_val_total_loss": t17_eval.get("final_val_eval", {}).get("total_loss"),
            }
            if t17_eval
            else None
        ),
        historical_evaluation_summary=(
            {
                "evaluated_utc": t18_meta.get("evaluated_utc"),
                "n_test_cells": t18_meta.get("split_audit", {}).get("test_count"),
                "test_partition_status": "SEALED_READ_ONLY_HISTORICAL_RECORD",
            }
            if t18_meta
            else None
        ),
        historical_metrics=historical_metrics,
        limitations=[
            "Only one 2D operating condition exists (NACA 0012, Mach 0.3, AoA 10 deg).",
            "Task 17 five-epoch pilot significantly underpredicts velocity and pressure gradients.",
            "Energy residual remains provisional; full Spalart-Allmaras transport PDE is disabled.",
            "No 3D turbine blade CFD dataset exists yet; Task 18 test partition remains sealed.",
        ],
    )


def get_thermal_info(settings: BackendSettings) -> ThermalStatusResponse:
    smoke = _read_optional_json(settings.thermal_smoke_summary_path)
    thermal_ok = (settings.project_root / "src" / "thermal" / "physics" / "heat_equation.py").exists()
    if not thermal_ok:
        raise HTTPException(status_code=404, detail="M2 thermal module files not found under src/thermal/.")

    deepxde_status = str(smoke.get("deepxde_status", "PENDING_NOT_INSTALLED")) if smoke else "PENDING_NOT_INSTALLED"

    return ThermalStatusResponse(
        status="FOUNDATION VERIFIED — REAL CASE PENDING",
        warning_banner="THERMAL PINN — ANALYTICALLY VERIFIED FOUNDATION; REAL TURBINE CASE PENDING",
        governing_equation="rho_s * cp_s * dT/dt = div(k_s * grad(T)) + Q",
        heat_equation_status="VERIFIED_VS_SYMPY_MMS (float64 max residual < 1e-12; constant & varying k_s)",
        material_configuration_status="CONFIGURABLE_VALIDATED_SCHEMA (Synthetic constants only; turbine alloy values NOT invented)",
        boundary_condition_status="VERIFIED_OPERATORS (Dirichlet, Neumann, Robin convective cooling -k*grad(T).n = h*(T - T_inf))",
        initial_condition_status="VERIFIED_OPERATOR (T(x,y,z,t_min) = T0)",
        benchmark_verification_status="15/15 M2 pytest checks passed on separable transient decay & varying-k SymPy oracles",
        deepxde_status=deepxde_status,
        smoke_test_summary=smoke,
        missing_physical_inputs=[
            "Real 3D turbine blade CAD / volumetric solid mesh",
            "Verified blade superalloy properties (rho_s, cp_s, k_s(T))",
            "Physical initial temperature T_0(x) and cooling channel h_c, T_coolant",
            "Reference transient FEM / CHT experimental or numerical validation data",
        ],
        limitations=[
            "Verified strictly on synthetic rectangular domains with manufactured SymPy solutions.",
            "Five-step smoke test confirms finite optimization mechanics only, not predictive accuracy.",
            "DeepXDE is not installed in the Python 3.14 environment; native PyTorch autograd is active.",
            "Fluid-solid conjugate heat transfer coupling is NOT implemented.",
        ],
    )
