"""Evaluation modules for AeroTwin PINN pilot validation."""

from src.evaluation.pilot_validation import (
    compute_model_weights_sha256,
    compute_pressure_coefficient,
    compute_regression_metrics,
    evaluate_model_predictions_batched,
    evaluate_physics_residuals_batched,
    load_frozen_pilot_checkpoint,
    run_task18_evaluation,
    summarize_residual_array,
    verify_task17_split_integrity,
)

__all__ = [
    "compute_model_weights_sha256",
    "compute_pressure_coefficient",
    "compute_regression_metrics",
    "evaluate_model_predictions_batched",
    "evaluate_physics_residuals_batched",
    "load_frozen_pilot_checkpoint",
    "run_task18_evaluation",
    "summarize_residual_array",
    "verify_task17_split_integrity",
]
