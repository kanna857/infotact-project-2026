"""Training configuration, deterministic seeding, scheduler, early-stopping, and gradient-clipping specs for Stage 1 AeroTwin PINN.

Infrastructure only: no training loops or optimizer steps are executed here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
import torch

from src.models.losses import Stage1LossWeights
from src.models.pinn_baseline import Stage1PINNConfig


@dataclass(frozen=True)
class SeedConfig:
    """Deterministic seed configuration across Python, NumPy, and PyTorch."""

    python_seed: int = 42
    numpy_seed: int = 42
    torch_seed: int = 42
    split_seed: int = 42
    collocation_seed: int = 1042
    boundary_seed: int = 2042
    deterministic_algorithms: bool = True
    warn_only: bool = True


def set_reproducible_seeds(seed: int = 42, *, deterministic: bool = True, warn_only: bool = True) -> Dict[str, Any]:
    """Set deterministic seeds for Python, NumPy, and CPU PyTorch."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=bool(warn_only))
    return {
        "seed": int(seed),
        "deterministic_algorithms": bool(deterministic),
        "warn_only": bool(warn_only),
        "cuda_available": bool(torch.cuda.is_available()),
    }


@dataclass(frozen=True)
class SchedulerConfig:
    """Learning-rate scheduler specification (configuration only; not stepped)."""

    name: Literal["cosine_annealing", "reduce_on_plateau", "step_lr", "none"] = "reduce_on_plateau"
    initial_lr: float = 1e-3
    min_lr: float = 1e-6
    factor: float = 0.5
    patience: int = 250
    t_max: int = 5000
    step_size: int = 1000
    gamma: float = 0.5

    def __post_init__(self) -> None:
        if self.initial_lr <= 0.0 or self.min_lr <= 0.0:
            raise ValueError("Learning rates must be strictly positive.")
        if self.min_lr > self.initial_lr:
            raise ValueError("min_lr must not exceed initial_lr.")
        if not (0.0 < self.factor < 1.0):
            raise ValueError("factor must lie strictly in (0, 1).")
        if self.patience < 1 or self.t_max < 1 or self.step_size < 1:
            raise ValueError("patience, t_max, and step_size must be >= 1.")


def build_optimizer_and_scheduler_config_only(
    parameters: Sequence[torch.nn.Parameter],
    scheduler_cfg: SchedulerConfig,
    *,
    weight_decay: float = 0.0,
) -> Dict[str, Any]:
    """Instantiate an optimizer and scheduler for dry-run inspection without stepping."""
    optimizer = torch.optim.Adam(list(parameters), lr=scheduler_cfg.initial_lr, weight_decay=weight_decay)
    if scheduler_cfg.name == "reduce_on_plateau":
        scheduler: Optional[Any] = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_cfg.factor,
            patience=scheduler_cfg.patience,
            min_lr=scheduler_cfg.min_lr,
        )
    elif scheduler_cfg.name == "cosine_annealing":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=scheduler_cfg.t_max,
            eta_min=scheduler_cfg.min_lr,
        )
    elif scheduler_cfg.name == "step_lr":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.step_size,
            gamma=scheduler_cfg.gamma,
        )
    elif scheduler_cfg.name == "none":
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler name: {scheduler_cfg.name}")

    return {
        "optimizer": optimizer,
        "scheduler": scheduler,
        "optimizer_class": type(optimizer).__name__,
        "scheduler_class": type(scheduler).__name__ if scheduler is not None else None,
        "initial_lr": scheduler_cfg.initial_lr,
    }


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Validation-metric early stopping configuration."""

    metric_name: str = "val_total_loss"
    patience: int = 500
    min_delta: float = 1e-7
    mode: Literal["min", "max"] = "min"

    def __post_init__(self) -> None:
        if self.patience < 1:
            raise ValueError("EarlyStoppingConfig.patience must be >= 1.")
        if self.min_delta < 0.0:
            raise ValueError("EarlyStoppingConfig.min_delta must be >= 0.")


class EarlyStoppingMonitor:
    """Tracks validation metric history to determine when training should stop."""

    def __init__(self, config: EarlyStoppingConfig) -> None:
        self.config = config
        self.best_value: Optional[float] = None
        self.best_step: Optional[int] = None
        self.epochs_without_improvement: int = 0
        self.should_stop: bool = False
        self.history: List[Dict[str, Any]] = []

    def update(self, step: int, metric_value: float) -> Dict[str, Any]:
        """Record one validation metric observation and return monitor status."""
        if not np.isfinite(metric_value):
            raise ValueError(f"Non-finite validation metric encountered at step {step}: {metric_value}")

        improved = False
        if self.best_value is None:
            improved = True
        elif self.config.mode == "min":
            improved = metric_value < (self.best_value - self.config.min_delta)
        else:
            improved = metric_value > (self.best_value + self.config.min_delta)

        if improved:
            self.best_value = float(metric_value)
            self.best_step = int(step)
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= self.config.patience:
            self.should_stop = True

        status = {
            "step": int(step),
            "metric_name": self.config.metric_name,
            "value": float(metric_value),
            "improved": improved,
            "best_value": self.best_value,
            "best_step": self.best_step,
            "epochs_without_improvement": self.epochs_without_improvement,
            "should_stop": self.should_stop,
        }
        self.history.append(status)
        return status


@dataclass(frozen=True)
class GradClipConfig:
    """Gradient clipping and norm monitoring configuration."""

    enabled: bool = True
    max_norm: float = 10.0
    norm_type: float = 2.0
    warn_norm_threshold: float = 100.0
    error_on_nonfinite: bool = True

    def __post_init__(self) -> None:
        if self.max_norm <= 0.0:
            raise ValueError("GradClipConfig.max_norm must be strictly positive.")
        if self.norm_type <= 0.0:
            raise ValueError("GradClipConfig.norm_type must be strictly positive.")


@dataclass(frozen=True)
class CollocationSamplingConfig:
    """Stratified physics collocation-point sampling configuration (nondimensional units)."""

    total_points: int = 2048
    boundary_layer_fraction: float = 0.50
    wake_fraction: float = 0.30
    far_field_fraction: float = 0.20
    boundary_layer_x_range: tuple[float, float] = (-0.15, 1.25)
    boundary_layer_y_range: tuple[float, float] = (-0.25, 0.25)
    wake_x_range: tuple[float, float] = (0.95, 4.0)
    wake_y_range: tuple[float, float] = (-0.50, 0.50)
    far_field_radius_range: tuple[float, float] = (1.5, 40.0)
    min_wall_dist_nd: float = 1e-4

    def __post_init__(self) -> None:
        if self.total_points < 8:
            raise ValueError("total_points must be >= 8.")
        frac_sum = self.boundary_layer_fraction + self.wake_fraction + self.far_field_fraction
        if not np.isclose(frac_sum, 1.0, atol=1e-9):
            raise ValueError(f"Collocation zone fractions must sum to 1.0, got {frac_sum}")


@dataclass(frozen=True)
class BatchSamplingConfig:
    """Batch sizes for supervised CFD, collocation, and boundary batches."""

    train_data_batch_size: int = 1024
    val_data_batch_size: int = 1024
    test_data_batch_size: int = 1024
    wall_batch_size: int = 128
    inflow_batch_size: int = 128
    outflow_batch_size: int = 128
    buffer_hops: int = 2


@dataclass(frozen=True)
class TrailingEdgeDiagnosticConfig:
    """Diagnostic slice around the difficult trailing-edge wake seam (Task 14)."""

    x_nd_min: float = 0.98
    x_nd_max: float = 1.15
    abs_y_nd_max: float = 0.025
    discard_samples: bool = False

    def __post_init__(self) -> None:
        if self.discard_samples:
            raise ValueError("Difficult trailing-edge wake-seam samples must NEVER be silently discarded.")


@dataclass(frozen=True)
class Stage1TrainingConfig:
    """Top-level configuration for Stage 1 AeroTwin PINN infrastructure."""

    experiment_name: str = "stage1_naca0012_baseline_infra"
    device: Literal["cpu"] = "cpu"
    reference_dtype: Literal["float64"] = "float64"
    comparison_dtype: Literal["float32"] = "float32"
    model: Stage1PINNConfig = field(default_factory=Stage1PINNConfig)
    loss_weights: Stage1LossWeights = field(default_factory=Stage1LossWeights)
    seeds: SeedConfig = field(default_factory=SeedConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    grad_clip: GradClipConfig = field(default_factory=GradClipConfig)
    collocation: CollocationSamplingConfig = field(default_factory=CollocationSamplingConfig)
    batches: BatchSamplingConfig = field(default_factory=BatchSamplingConfig)
    trailing_edge_diag: TrailingEdgeDiagnosticConfig = field(default_factory=TrailingEdgeDiagnosticConfig)
    max_planned_epochs: int = 0  # 0 enforces infrastructure-only dry-run mode

    def __post_init__(self) -> None:
        if self.device != "cpu":
            raise ValueError("CPU-first environment only: CUDA training is not verified.")
        if self.reference_dtype != "float64":
            raise ValueError("reference_dtype must remain float64 per Task 14/15 requirements.")
        if self.loss_weights.enable_sa_transport:
            raise NotImplementedError(
                "Full Spalart-Allmaras transport PDE remains PROVISIONAL_INCONCLUSIVE and disabled."
            )
        if self.model.dtype != torch.float64:
            raise ValueError("Stage1PINNConfig.dtype must remain torch.float64 for reference configuration.")

    def to_serializable_dict(self) -> Dict[str, Any]:
        """Convert configuration tree to a JSON-serializable dictionary."""
        raw = asdict(self)
        raw["model"]["dtype"] = str(self.model.dtype)
        return raw
