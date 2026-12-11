"""Read-only configuration for the AeroTwin M4 FastAPI digital twin backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BackendSettings:
    """Paths and server settings (strictly read-only wrt CFD, checkpoints, and M3 exports)."""

    app_name: str = "AeroTwin Digital Twin API"
    api_version: str = "0.4.0"
    project_root: Path = REPO_ROOT
    cors_origins: List[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    @property
    def geometry_frontend_candidates(self) -> List[Path]:
        # Actual M3 export is under results/geometry/processed/, with metadata/ checked as secondary path
        return [
            self.project_root / "results" / "geometry" / "processed" / "synthetic_blade_frontend.json",
            self.project_root / "results" / "geometry" / "metadata" / "synthetic_blade_frontend.json",
        ]

    @property
    def geometry_metrics_path(self) -> Path:
        return self.project_root / "results" / "geometry" / "metadata" / "geometry_metrics.json"

    @property
    def aero_cfd_metadata_path(self) -> Path:
        return self.project_root / "datasets" / "metadata" / "naca0012_m03_aoa10_metadata.json"

    @property
    def task17_post_eval_path(self) -> Path:
        return (
            self.project_root
            / "results"
            / "experiments"
            / "task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5"
            / "post_training_evaluation.json"
        )

    @property
    def task18_meta_path(self) -> Path:
        return self.project_root / "results" / "experiments" / "task18_evaluation" / "evaluation_metadata.json"

    @property
    def task18_pred_metrics_path(self) -> Path:
        return (
            self.project_root
            / "results"
            / "experiments"
            / "task18_evaluation"
            / "metrics"
            / "test_prediction_metrics.json"
        )

    @property
    def thermal_smoke_summary_path(self) -> Path:
        return self.project_root / "results" / "experiments" / "m2_thermal_smoke" / "smoke_summary.json"
