"""Unit tests for Stage 1 training configuration, seeding, scheduler specs, early stopping, and gradient safeguards."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from src.models.losses import Stage1LossWeights
from src.models.pinn_baseline import Stage1BaselinePINN
from src.training.config import (
    CollocationSamplingConfig,
    EarlyStoppingConfig,
    EarlyStoppingMonitor,
    GradClipConfig,
    SchedulerConfig,
    Stage1TrainingConfig,
    TrailingEdgeDiagnosticConfig,
    build_optimizer_and_scheduler_config_only,
    set_reproducible_seeds,
)
from src.training.safeguards import check_losses_finite, inspect_gradients


def test_default_config_enforces_safety_and_blocks_sa_transport() -> None:
    cfg = Stage1TrainingConfig()
    assert cfg.device == "cpu"
    assert cfg.reference_dtype == "float64"
    assert cfg.comparison_dtype == "float32"
    assert cfg.max_planned_epochs == 0
    assert cfg.loss_weights.enable_sa_transport is False

    with pytest.raises(NotImplementedError):
        Stage1TrainingConfig(loss_weights=Stage1LossWeights(enable_sa_transport=True))

    with pytest.raises(ValueError):
        TrailingEdgeDiagnosticConfig(discard_samples=True)


def test_collocation_fraction_validation() -> None:
    with pytest.raises(ValueError):
        CollocationSamplingConfig(boundary_layer_fraction=0.5, wake_fraction=0.5, far_field_fraction=0.5)


def test_reproducible_seeds_across_python_numpy_torch() -> None:
    info1 = set_reproducible_seeds(1234, deterministic=True)
    r1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    info2 = set_reproducible_seeds(1234, deterministic=True)
    r2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    assert info1 == info2
    assert r1 == r2
    assert info1["cuda_available"] is False


@pytest.mark.parametrize(
    "sched_name,expected_cls",
    [
        ("reduce_on_plateau", "ReduceLROnPlateau"),
        ("cosine_annealing", "CosineAnnealingLR"),
        ("step_lr", "StepLR"),
        ("none", None),
    ],
)
def test_scheduler_config_builders_without_stepping(sched_name: str, expected_cls: str | None) -> None:
    model = Stage1BaselinePINN()
    sched_cfg = SchedulerConfig(name=sched_name, initial_lr=1e-3, min_lr=1e-6)
    built = build_optimizer_and_scheduler_config_only(model.parameters(), sched_cfg)
    assert built["optimizer_class"] == "Adam"
    assert built["scheduler_class"] == expected_cls
    assert built["optimizer"].param_groups[0]["lr"] == pytest.approx(1e-3)


def test_early_stopping_monitor_patience_and_nonfinite_rejection() -> None:
    monitor = EarlyStoppingMonitor(EarlyStoppingConfig(patience=3, min_delta=1e-4, mode="min"))
    s0 = monitor.update(0, 1.0)
    assert s0["improved"] is True
    assert s0["should_stop"] is False

    assert monitor.update(1, 1.00005)["improved"] is False
    assert monitor.update(2, 1.00010)["improved"] is False
    s3 = monitor.update(3, 1.00020)
    assert s3["epochs_without_improvement"] == 3
    assert s3["should_stop"] is True

    with pytest.raises(ValueError):
        monitor.update(4, float("nan"))


def test_gradient_and_loss_safeguards_catch_nonfinite_and_clip() -> None:
    with pytest.raises(FloatingPointError):
        check_losses_finite({"ok": torch.tensor(1.0), "bad": torch.tensor(float("nan"))})

    with pytest.raises(FloatingPointError):
        check_losses_finite({"bad_inf": torch.tensor(float("inf"))})

    lin = torch.nn.Linear(2, 1, dtype=torch.float64)
    x = torch.tensor([[3.0, -4.0]], dtype=torch.float64)
    y = (lin(x) ** 2).sum()
    y.backward()

    clip_cfg = GradClipConfig(enabled=True, max_norm=0.25, warn_norm_threshold=0.1)
    stats = inspect_gradients(lin, clip_cfg, apply_dry_clip=True)
    assert stats["params_with_grad"] == 2
    assert stats["nonfinite_params"] == []
    assert stats["total_norm_after_clip"] <= 0.25 + 1e-12

    # Inject NaN gradient and verify safeguard raises cleanly
    lin.weight.grad[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        inspect_gradients(lin, clip_cfg, apply_dry_clip=False)
