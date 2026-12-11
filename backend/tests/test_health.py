"""Health and read-only enforcement tests for AeroTwin M4 FastAPI backend."""

from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_health_endpoint_ok() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["application_name"] == "AeroTwin Digital Twin API"
    assert payload["api_version"] == "0.4.0"
    assert payload["read_only_mode"] is True


def test_read_only_post_disallowed() -> None:
    # Only GET routes exist; mutation methods must never be accepted.
    for path in (
        "/api/health",
        "/api/geometry",
        "/api/geometry/mesh",
        "/api/simulation/status",
        "/api/simulation/aerodynamics",
        "/api/simulation/thermal",
    ):
        resp = client.post(path, json={})
        assert resp.status_code == 405
