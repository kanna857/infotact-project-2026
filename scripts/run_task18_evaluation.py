"""Reproducible CLI runner for Task 18 read-only pilot evaluation and aerodynamic validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.baseline_pipeline import build_baseline_pipeline
from src.evaluation.pilot_validation import run_task18_evaluation


def main() -> None:
    bundle = build_baseline_pipeline()
    results = run_task18_evaluation(bundle)
    summary = {
        "runtime_s": results["metadata"]["runtime_s"],
        "n_test_cells": results["metadata"]["split_audit"]["test_count"],
        "weights_sha256_before": results["metadata"]["weights_sha256_before"],
        "weights_sha256_after": results["metadata"]["weights_sha256_after"],
        "max_parameter_delta": results["metadata"]["max_parameter_delta"],
        "prediction_metrics": results["prediction_metrics"],
        "physics_residual_metrics": results["physics_residual_metrics"],
        "trailing_edge_metrics": results["trailing_edge_metrics"],
        "figures": results["figures"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
