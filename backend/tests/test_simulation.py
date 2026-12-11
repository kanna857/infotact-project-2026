"""Simulation status, aerodynamics, and thermal metadata endpoint tests."""

from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_simulation_status_reports_honest_phase_9_states() -> None:
    resp = client.get("/api/simulation/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["geometry"]["status"] == "READY — SYNTHETIC GEOMETRY"
    assert data["aerodynamics"]["status"] == "PILOT — VALIDATION REQUIRED"
    assert data["thermal"]["status"] == "FOUNDATION VERIFIED — REAL CASE PENDING"
    assert data["coupling"]["status"] == "NOT IMPLEMENTED"
    assert isinstance(data["readiness_note"], str) and len(data["readiness_note"]) > 0
    assert data["geometry"]["physically_validated"] is False
    assert data["aerodynamics"]["physically_validated"] is False
    assert data["thermal"]["physically_validated"] is False


def test_aerodynamics_status_returns_task17_and_task18_truth() -> None:
    resp = client.get("/api/simulation/aerodynamics")
    assert resp.status_code == 200
    data = resp.json()
    assert "PILOT MODEL" in data["warning_banner"]
    assert abs(data["mach_number"] - 0.3) < 1e-6
    assert abs(data["angle_of_attack_deg"] - 10.0) < 1e-6
    assert data["turbulence_model"] == "Spalart-Allmaras"
    assert data["cfd_cell_count"] == 593208
    assert len(data["historical_metrics"]) >= 4
    assert len(data["limitations"]) >= 3


def test_thermal_status_returns_m2_foundation_state() -> None:
    resp = client.get("/api/simulation/thermal")
    assert resp.status_code == 200
    data = resp.json()
    assert "REAL TURBINE CASE PENDING" in data["warning_banner"]
    assert data["deepxde_status"] == "PENDING_NOT_INSTALLED"
    assert data["smoke_test_summary"]["steps_completed"] == 5
    assert "Real 3D turbine blade CAD" in " ".join(data["missing_physical_inputs"])
    assert len(data["limitations"]) >= 2
