"""Stage 1 AeroTwin PINN training infrastructure (dry-run and experiment management)."""

from src.training.config import (
    BatchSamplingConfig,
    CollocationSamplingConfig,
    EarlyStoppingConfig,
    EarlyStoppingMonitor,
    GradClipConfig,
    SchedulerConfig,
    SeedConfig,
    Stage1TrainingConfig,
    TrailingEdgeDiagnosticConfig,
    build_optimizer_and_scheduler_config_only,
    set_reproducible_seeds,
)
from src.training.dry_run import (
    compute_pointwise_nondim_pde_residuals,
    run_training_infrastructure_dry_run,
)
from src.training.experiment_tracking import ExperimentTracker, build_experiment_manifest
from src.training.pilot_runner import (
    PILOT_EPOCH_HARD_CAP,
    PilotTrainingConfig,
    generate_training_plots,
    run_controlled_pilot_training,
)
from src.training.safeguards import (
    check_losses_finite,
    compare_float64_vs_float32_losses,
    evaluate_trailing_edge_wake_diagnostic,
    inspect_gradients,
    verify_outflow_nan_masking,
)
from src.training.samplers import (
    CollocationSampler,
    IsolatedSplitDataProvider,
    points_inside_closed_segments,
)

__all__ = [
    "BatchSamplingConfig",
    "CollocationSampler",
    "CollocationSamplingConfig",
    "EarlyStoppingConfig",
    "EarlyStoppingMonitor",
    "ExperimentTracker",
    "GradClipConfig",
    "IsolatedSplitDataProvider",
    "PILOT_EPOCH_HARD_CAP",
    "PilotTrainingConfig",
    "SchedulerConfig",
    "SeedConfig",
    "Stage1TrainingConfig",
    "TrailingEdgeDiagnosticConfig",
    "build_experiment_manifest",
    "build_optimizer_and_scheduler_config_only",
    "check_losses_finite",
    "compare_float64_vs_float32_losses",
    "compute_pointwise_nondim_pde_residuals",
    "evaluate_trailing_edge_wake_diagnostic",
    "generate_training_plots",
    "inspect_gradients",
    "points_inside_closed_segments",
    "run_controlled_pilot_training",
    "run_training_infrastructure_dry_run",
    "set_reproducible_seeds",
    "verify_outflow_nan_masking",
]
