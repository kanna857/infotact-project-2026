"""Geometry endpoint tests for AeroTwin M4 backend."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import BackendSettings
from backend.app.main import app, create_app


client = TestClient(app)


def test_geometry_metadata_endpoint() -> None:
    resp = client.get("/api/geometry")
    assert resp.status_code == 200
    data = resp.json()
    assert data["geometry_id"] == "synthetic_twisted_blade_demo_v1"
    assert data["is_synthetic"] is True
    assert "SYNTHETIC" in data["warning_banner"].upper()
    assert data["vertex_count"] == 1278
    assert data["face_count"] == 2552
    assert data["edge_count"] == 3828
    assert data["is_valid"] is True
    assert data["is_watertight"] is True
    assert data["is_manifold"] is True
    assert data["units"] == "synthetic_meters_demo"
    assert data["bounding_box"] is not None
    assert data["zone_counts"].get("blade_root") == 44
    assert data["zone_counts"].get("blade_tip") == 44


def test_geometry_mesh_endpoint_loads_m3_export() -> None:
    resp = client.get("/api/geometry/mesh")
    assert resp.status_code == 200
    mesh = resp.json()
    assert mesh["geometry_id"] == "synthetic_twisted_blade_demo_v1"
    assert mesh["is_synthetic"] is True
    assert mesh["vertex_count"] == 1278
    assert mesh["face_count"] == 2552
    assert len(mesh["vertices_xyz"]) == 1278
    assert len(mesh["face_indices"]) == 2552
    assert len(mesh["face_normals"]) == 2552
    assert len(mesh["surface_zones"]["face_zone_labels"]) == 2552
    assert mesh["source_artifact"] == "results/geometry/processed/synthetic_blade_frontend.json"


def test_geometry_missing_artifact_returns_404(tmp_path: Path) -> None:
    isolated = create_app(BackendSettings(project_root=tmp_path))
    iso_client = TestClient(isolated)
    resp = iso_client.get("/api/geometry/mesh")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_geometry_malformed_artifact_returns_422(tmp_path: Path) -> None:
    processed = tmp_path / "results" / "geometry" / "processed"
    processed.mkdir(parents=True)
    (processed / "synthetic_blade_frontend.json").write_text('{"geometry_id": "bad"}', encoding="utf-8")
    isolated = create_app(BackendSettings(project_root=tmp_path))
    iso_client = TestClient(isolated)
    resp = iso_client.get("/api/geometry/mesh")
    assert resp.status_code == 422
    assert "missing keys" in resp.json()["detail"].lower()
