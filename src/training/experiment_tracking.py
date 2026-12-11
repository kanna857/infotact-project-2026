"""Non-overwriting experiment manifest generation and structured metric logging.

Strictly avoids writing model weight checkpoints or overwriting existing experiment runs
or historical metric artifacts (such as results/metrics/eda_summary.json).
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import uuid
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.models.pinn_baseline import Stage1BaselinePINN
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
from src.training.config import Stage1TrainingConfig


def build_experiment_manifest(
    config: Stage1TrainingConfig,
    model: Stage1BaselinePINN,
    bundle: BaselinePipelineBundle,
    *,
    run_id: str,
    ref: ReferenceConditions = BASELINE_NACA0012,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build complete reproducible Stage 1 experiment metadata manifest."""
    split_params = dict(bundle.manifest["split_parameters"])
    source_hashes = dict(bundle.manifest["source_checksums_sha256"])

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "infrastructure_dry_run_only",
        "training_executed": False,
        "optimizer_step_called": False,
        "checkpoints_saved": False,
        "sa_transport_status": "PROVISIONAL_INCONCLUSIVE_DISABLED",
        "environment": {
            "os": platform.platform(),
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": config.device,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "reference_dtype": config.reference_dtype,
            "comparison_dtype": config.comparison_dtype,
        },
        "model": {
            "class": type(model).__name__,
            "config": config.to_serializable_dict()["model"],
            "parameter_summary": model.parameter_summary(),
        },
        "dataset": {
            "case_id": bundle.manifest.get("case_id"),
            "operating_condition": bundle.manifest.get("operating_condition"),
            "source_checksums_sha256": source_hashes,
        },
        "split_metadata": {
            "method": split_params.get("method"),
            "seed": split_params.get("seed"),
            "buffer_hops": split_params.get("buffer_hops"),
            "total_cells": split_params.get("total_cells"),
            "counts": split_params.get("counts"),
            "percentages": split_params.get("percentages"),
            "labels_sha256": split_params.get("labels_sha256"),
        },
        "physics_constants": asdict(ref),
        "training_configuration": config.to_serializable_dict(),
    }
    if extra_metadata is not None:
        manifest["extra_metadata"] = dict(extra_metadata)

    canonical_json = json.dumps(manifest, sort_keys=True, default=str).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(canonical_json).hexdigest().upper()
    return manifest


class ExperimentTracker:
    """Append-only, non-overwriting experiment logger storing manifests and metric records."""

    def __init__(
        self,
        base_dir: Path = Path("results/metrics/experiments"),
        run_id: Optional[str] = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        if run_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"dryrun_{stamp}_{uuid.uuid4().hex[:8]}"
        self.run_id = run_id
        self.run_dir = self.base_dir / self.run_id

        # Strict non-overwrite guarantee: fail if directory already exists
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.manifest_path = self.run_dir / "experiment_manifest.json"
        self.metrics_path = self.run_dir / "metrics.jsonl"

    def write_manifest(self, manifest: Mapping[str, Any]) -> Path:
        """Write experiment_manifest.json once (never overwrites an existing manifest)."""
        if self.manifest_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment manifest: {self.manifest_path}")
        with open(self.manifest_path, "x", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=False)
        return self.manifest_path

    def log_metrics(
        self,
        *,
        step: int,
        phase: str,
        loss_components: Mapping[str, float],
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append one structured JSON-line metric record without overwriting prior entries."""
        record: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "step": int(step),
            "phase": str(phase),
            "loss_components": {k: float(v) for k, v in loss_components.items()},
        }
        if extra is not None:
            record["extra"] = dict(extra)
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=False) + "\n")
        return record
