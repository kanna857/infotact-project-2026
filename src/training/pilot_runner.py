"""Controlled Stage 1 AeroTwin PINN pilot training runner, checkpointing, and isolated train/val evaluation.

Strict constraints enforced:
- Maximum 5 pilot epochs (no long unattended training runs).
- CPU execution with float64 initial reference precision.
- Full Spalart-Allmaras transport PDE remains disabled (PROVISIONAL_INCONCLUSIVE).
- Tier 1 test partition is strictly NEVER accessed during training, validation, or pilot evaluation.
- Non-overwriting experiment directories with unique experiment IDs and saved checkpoints.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
import time
import uuid

import numpy as np
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.models.losses import Stage1LossWeights, Stage1PINNLoss
from src.models.pinn_baseline import Stage1BaselinePINN, Stage1PINNConfig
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
from src.training.dry_run import compute_pointwise_nondim_pde_residuals
from src.training.experiment_tracking import ExperimentTracker, build_experiment_manifest
from src.training.safeguards import (
    check_losses_finite,
    evaluate_trailing_edge_wake_diagnostic,
    inspect_gradients,
    verify_outflow_nan_masking,
)
from src.training.samplers import CollocationSampler, IsolatedSplitDataProvider


PILOT_EPOCH_HARD_CAP = 5


@dataclass(frozen=True)
class PilotTrainingConfig:
    """Configuration for the first controlled <=5-epoch Stage 1 baseline pilot experiment."""

    experiment_prefix: str = "task17_pilot_m03_aoa10"
    epochs: int = 5
    steps_per_epoch: int = 20
    collocation_batch_size: int = 512
    eval_data_batch_size: int = 2048
    eval_collocation_points: int = 512
    severe_loss_threshold: float = 1e8
    base_experiments_dir: str = "results/experiments"
    device: str = "cpu"
    reference_dtype: str = "float64"
    model: Stage1PINNConfig = field(default_factory=Stage1PINNConfig)
    loss_weights: Stage1LossWeights = field(
        default_factory=lambda: Stage1LossWeights(
            continuity=1.0,
            momentum_x=1.0,
            momentum_y=1.0,
            energy=1.0,
            wall_bc=1.0,
            inflow_bc=1.0,
            outflow_bc=1.0,
            data=0.1,
            enable_sa_transport=False,
        )
    )
    seeds: SeedConfig = field(default_factory=SeedConfig)
    scheduler: SchedulerConfig = field(
        default_factory=lambda: SchedulerConfig(
            name="reduce_on_plateau",
            initial_lr=1e-3,
            min_lr=1e-6,
            factor=0.5,
            patience=2,
        )
    )
    early_stopping: EarlyStoppingConfig = field(
        default_factory=lambda: EarlyStoppingConfig(
            metric_name="val_total_loss",
            patience=5,
            min_delta=1e-9,
            mode="min",
        )
    )
    grad_clip: GradClipConfig = field(
        default_factory=lambda: GradClipConfig(
            enabled=True,
            max_norm=5.0,
            norm_type=2.0,
            warn_norm_threshold=50.0,
            error_on_nonfinite=True,
        )
    )
    collocation: CollocationSamplingConfig = field(default_factory=CollocationSamplingConfig)
    batches: BatchSamplingConfig = field(
        default_factory=lambda: BatchSamplingConfig(
            train_data_batch_size=1024,
            val_data_batch_size=2048,
            test_data_batch_size=1024,
            wall_batch_size=128,
            inflow_batch_size=128,
            outflow_batch_size=128,
            buffer_hops=2,
        )
    )
    trailing_edge_diag: TrailingEdgeDiagnosticConfig = field(default_factory=TrailingEdgeDiagnosticConfig)

    def __post_init__(self) -> None:
        if not (1 <= self.epochs <= PILOT_EPOCH_HARD_CAP):
            raise ValueError(
                f"Controlled Task 17 pilot requires 1 <= epochs <= {PILOT_EPOCH_HARD_CAP}, got {self.epochs}."
            )
        if self.steps_per_epoch < 1 or self.collocation_batch_size < 16:
            raise ValueError("steps_per_epoch must be >= 1 and collocation_batch_size >= 16.")
        if self.device != "cpu":
            raise ValueError("CPU execution only: CUDA execution is not verified or permitted.")
        if self.reference_dtype != "float64" or self.model.dtype != torch.float64:
            raise ValueError("Initial pilot must use float64 reference precision.")
        if self.loss_weights.enable_sa_transport:
            raise NotImplementedError("Full Spalart-Allmaras transport PDE remains disabled for Task 17.")

    def to_serializable_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["model"]["dtype"] = str(self.model.dtype)
        return raw


def check_parameters_finite(model: torch.nn.Module) -> Dict[str, Any]:
    """Verify every model parameter tensor is strictly finite."""
    nonfinite: List[str] = []
    for name, param in model.named_parameters():
        if not torch.isfinite(param.detach()).all():
            nonfinite.append(name)
    return {"all_finite": len(nonfinite) == 0, "nonfinite_parameters": nonfinite}


def _compute_train_step_losses(
    model: Stage1BaselinePINN,
    loss_fn: Stage1PINNLoss,
    train_data: Mapping[str, torch.Tensor],
    train_colloc: Mapping[str, torch.Tensor],
    train_bc: Mapping[str, Mapping[str, torch.Tensor]],
) -> tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute all 8 loss terms plus pointwise collocation predictions on isolated train batches."""
    pred_colloc = model(train_colloc["coords_nd"], wall_dist_nd=train_colloc["wall_dist_nd"])
    pde_losses = loss_fn.pde_losses(train_colloc["coords_nd"], pred_colloc)

    pred_wall = model(
        train_bc["wall"]["coords_nd"],
        wall_dist_nd=torch.zeros_like(train_bc["wall"]["coords_nd"][:, :1]),
    )
    loss_wall = loss_fn.wall_bc_loss(train_bc["wall"]["coords_nd"], pred_wall, train_bc["wall"]["outward_normals"])

    pred_inflow = model(train_bc["inflow"]["coords_nd"])
    loss_inflow = loss_fn.inflow_bc_loss(pred_inflow)

    pred_outflow = model(train_bc["outflow"]["coords_nd"])
    loss_outflow = loss_fn.outflow_bc_loss(
        coords_nd=train_bc["outflow"]["coords_nd"],
        pred=pred_outflow,
        outward_normals=train_bc["outflow"]["outward_normals"],
        target_p=train_bc["outflow"]["target_p"],
        target_u=train_bc["outflow"]["target_u"],
        target_v=train_bc["outflow"]["target_v"],
        target_T=train_bc["outflow"]["target_T"],
        target_nut=train_bc["outflow"]["target_nut"],
    )

    pred_data = model(train_data["coords_nd"], wall_dist_nd=train_data["wall_dist_star"])
    loss_data = loss_fn.data_loss(pred_data, train_data)

    components: Dict[str, torch.Tensor] = {
        **pde_losses,
        "wall_bc": loss_wall,
        "inflow_bc": loss_inflow,
        "outflow_bc": loss_outflow,
        "data": loss_data,
    }
    total = loss_fn.total_loss(components)
    return components, total, pred_colloc


def evaluate_fixed_split_losses(
    model: Stage1BaselinePINN,
    loss_fn: Stage1PINNLoss,
    fixed_data: Mapping[str, torch.Tensor],
    fixed_bc: Mapping[str, Mapping[str, torch.Tensor]],
    fixed_colloc: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Evaluate isolated split data/BC losses (and PDE losses when collocation coordinates are given)."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pred_data = model(fixed_data["coords_nd"], wall_dist_nd=fixed_data["wall_dist_star"])
            loss_data = loss_fn.data_loss(pred_data, fixed_data)

            pred_inflow = model(fixed_bc["inflow"]["coords_nd"])
            loss_inflow = loss_fn.inflow_bc_loss(pred_inflow)

        wall_coords = fixed_bc["wall"]["coords_nd"].detach().clone().requires_grad_(True)
        pred_wall = model(wall_coords, wall_dist_nd=torch.zeros_like(wall_coords[:, :1]))
        loss_wall = loss_fn.wall_bc_loss(wall_coords, pred_wall, fixed_bc["wall"]["outward_normals"])

        out_coords = fixed_bc["outflow"]["coords_nd"].detach().clone().requires_grad_(True)
        pred_outflow = model(out_coords)
        loss_outflow = loss_fn.outflow_bc_loss(
            coords_nd=out_coords,
            pred=pred_outflow,
            outward_normals=fixed_bc["outflow"]["outward_normals"],
            target_p=fixed_bc["outflow"]["target_p"],
            target_u=fixed_bc["outflow"]["target_u"],
            target_v=fixed_bc["outflow"]["target_v"],
            target_T=fixed_bc["outflow"]["target_T"],
            target_nut=fixed_bc["outflow"]["target_nut"],
        )

        components: Dict[str, torch.Tensor] = {
            "wall_bc": loss_wall.detach(),
            "inflow_bc": loss_inflow.detach(),
            "outflow_bc": loss_outflow.detach(),
            "data": loss_data.detach(),
        }

        if fixed_colloc is not None:
            c_coords = fixed_colloc["coords_nd"].detach().clone().requires_grad_(True)
            pred_c = model(c_coords, wall_dist_nd=fixed_colloc["wall_dist_nd"])
            pde_c = loss_fn.pde_losses(c_coords, pred_c)
            for k, v in pde_c.items():
                components[k] = v.detach()
            total = loss_fn.total_loss(components)
        else:
            w = loss_fn.weights
            total = (
                w.wall_bc * components["wall_bc"]
                + w.inflow_bc * components["inflow_bc"]
                + w.outflow_bc * components["outflow_bc"]
                + w.data * components["data"]
            )

        components["total_loss"] = total.detach()
        return check_losses_finite(components)
    finally:
        model.train(was_training)


def save_pilot_checkpoint(
    path: Path,
    *,
    model: Stage1BaselinePINN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Mapping[str, Any],
    experiment_id: str,
    label: str,
) -> Path:
    """Save a model + optimizer state checkpoint safely without overwriting mismatched files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": experiment_id,
        "checkpoint_label": label,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": dict(metrics),
        "dtype": str(next(model.parameters()).dtype),
        "device": "cpu",
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, path)
    return path


def _write_epoch_csv(csv_path: Path, rows: List[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_controlled_pilot_training(
    bundle: BaselinePipelineBundle,
    config: PilotTrainingConfig = PilotTrainingConfig(),
    *,
    experiment_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a controlled <=5-epoch Stage 1 training pilot on Tier 1 train/val partitions only."""
    if experiment_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        experiment_id = f"{config.experiment_prefix}_{stamp}_{uuid.uuid4().hex[:8]}"

    tracker = ExperimentTracker(base_dir=Path(config.base_experiments_dir), run_id=experiment_id)
    exp_dir = tracker.run_dir
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=False)

    seed_info = set_reproducible_seeds(
        config.seeds.torch_seed,
        deterministic=config.seeds.deterministic_algorithms,
        warn_only=config.seeds.warn_only,
    )

    # Save exact training config immediately
    config_path = exp_dir / "training_config.json"
    with open(config_path, "x", encoding="utf-8") as f:
        json.dump(config.to_serializable_dict(), f, indent=2)

    model = Stage1BaselinePINN(config.model, ref=bundle.ref).to(device="cpu", dtype=torch.float64)
    loss_fn = Stage1PINNLoss(config.loss_weights, ref=bundle.ref)

    opt_sched = build_optimizer_and_scheduler_config_only(model.parameters(), config.scheduler)
    optimizer: torch.optim.Optimizer = opt_sched["optimizer"]
    scheduler = opt_sched["scheduler"]
    early_stopper = EarlyStoppingMonitor(config.early_stopping)

    # Write manifest via compatibility adapter using Stage1TrainingConfig
    infra_cfg = Stage1TrainingConfig(
        experiment_name=experiment_id,
        model=config.model,
        loss_weights=config.loss_weights,
        seeds=config.seeds,
        scheduler=config.scheduler,
        early_stopping=config.early_stopping,
        grad_clip=config.grad_clip,
        collocation=config.collocation,
        batches=config.batches,
        trailing_edge_diag=config.trailing_edge_diag,
        max_planned_epochs=0,
    )
    manifest = build_experiment_manifest(
        infra_cfg,
        model,
        bundle,
        run_id=experiment_id,
        ref=bundle.ref,
        extra_metadata={
            "task": "Task 17 Controlled Stage 1 Pilot",
            "mode": "controlled_pilot_training",
            "planned_epochs": config.epochs,
            "steps_per_epoch": config.steps_per_epoch,
            "provisional_energy_formulation": "Enabled as provisional total-energy PDE residual (Task 14/15 caveat retained)",
            "test_partition_accessed": False,
        },
    )
    manifest["mode"] = "controlled_pilot_training"
    manifest["training_executed"] = True
    manifest["optimizer_step_called"] = True
    manifest["checkpoints_saved"] = True
    manifest_path = tracker.write_manifest(manifest)

    # Strict train/val isolation provider (TEST partition is never sampled)
    data_provider = IsolatedSplitDataProvider(
        bundle,
        batch_config=config.batches,
        dtype=torch.float64,
        seed=config.seeds.split_seed,
    )
    collocation_sampler = CollocationSampler(
        bundle.wall_seg_a,
        bundle.wall_seg_b,
        config=config.collocation,
        ref=bundle.ref,
        seed=config.seeds.collocation_seed,
    )

    # Fixed isolated evaluation sets (sampled once from train and val ONLY)
    eval_rng = IsolatedSplitDataProvider(
        bundle,
        batch_config=config.batches,
        dtype=torch.float64,
        seed=config.seeds.split_seed + 5000,
    )
    fixed_train_eval_data = eval_rng.sample_interior_batch(
        "train", batch_size=config.eval_data_batch_size, requires_grad_coords=False
    )
    fixed_train_eval_bc = eval_rng.sample_boundary_batches("train", requires_grad_coords=False)

    fixed_val_eval_data = eval_rng.sample_interior_batch(
        "val", batch_size=config.eval_data_batch_size, requires_grad_coords=False
    )
    fixed_val_eval_bc = eval_rng.sample_boundary_batches("val", requires_grad_coords=False)

    eval_colloc_sampler = CollocationSampler(
        bundle.wall_seg_a,
        bundle.wall_seg_b,
        config=config.collocation,
        ref=bundle.ref,
        seed=config.seeds.collocation_seed + 5000,
    )
    fixed_eval_colloc = eval_colloc_sampler.sample(
        n_points=config.eval_collocation_points,
        dtype=torch.float64,
        requires_grad_coords=False,
    )

    # Epoch 0: evaluate initial untrained baseline and save initial checkpoint
    initial_train_eval = evaluate_fixed_split_losses(
        model, loss_fn, fixed_train_eval_data, fixed_train_eval_bc, fixed_eval_colloc
    )
    initial_val_eval = evaluate_fixed_split_losses(
        model, loss_fn, fixed_val_eval_data, fixed_val_eval_bc, fixed_colloc=None
    )
    init_ckpt_path = save_pilot_checkpoint(
        ckpt_dir / "initial_model.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        metrics={"train_eval": initial_train_eval, "val_eval": initial_val_eval},
        experiment_id=experiment_id,
        label="initial",
    )
    best_val_ckpt_path = ckpt_dir / "best_val_model.pt"

    early_stopper.update(step=0, metric_value=initial_val_eval["total_loss"])
    save_pilot_checkpoint(
        best_val_ckpt_path,
        model=model,
        optimizer=optimizer,
        epoch=0,
        metrics={"train_eval": initial_train_eval, "val_eval": initial_val_eval},
        experiment_id=experiment_id,
        label="best_val",
    )

    tracker.log_metrics(
        step=0,
        phase="initial_eval",
        loss_components={
            **{f"train_eval_{k}": v for k, v in initial_train_eval.items()},
            **{f"val_{k}": v for k, v in initial_val_eval.items()},
        },
        extra={"lr": float(optimizer.param_groups[0]["lr"]), "seed_info": seed_info},
    )

    epoch_rows: List[Dict[str, Any]] = []
    stopped_early = False
    stop_reason: Optional[str] = None
    last_completed_epoch = 0

    for epoch in range(1, config.epochs + 1):
        epoch_t0 = time.perf_counter()
        model.train()

        accum_losses: Dict[str, List[float]] = {
            "total_loss": [],
            "continuity": [],
            "momentum_x": [],
            "momentum_y": [],
            "energy": [],
            "wall_bc": [],
            "inflow_bc": [],
            "outflow_bc": [],
            "data": [],
        }
        step_grad_norms_before: List[float] = []
        step_grad_norms_after: List[float] = []
        last_te_diag: Optional[Dict[str, Any]] = None

        for step_idx in range(config.steps_per_epoch):
            train_data = data_provider.sample_interior_batch("train", requires_grad_coords=False)
            train_colloc = collocation_sampler.sample(
                n_points=config.collocation_batch_size,
                dtype=torch.float64,
                requires_grad_coords=True,
            )
            train_bc = data_provider.sample_boundary_batches("train", requires_grad_coords=True)

            optimizer.zero_grad(set_to_none=True)
            components, total_loss, pred_colloc = _compute_train_step_losses(
                model, loss_fn, train_data, train_colloc, train_bc
            )

            try:
                scalars = check_losses_finite({**components, "total_loss": total_loss})
            except FloatingPointError as exc:
                stopped_early = True
                stop_reason = f"Epoch {epoch} step {step_idx}: non-finite training loss ({exc})"
                break

            if scalars["total_loss"] > config.severe_loss_threshold:
                stopped_early = True
                stop_reason = (
                    f"Epoch {epoch} step {step_idx}: severe numerical instability "
                    f"(total_loss={scalars['total_loss']:.3e} > {config.severe_loss_threshold:.3e})"
                )
                break

            # Outflow NaN masking safeguard check on first step of each epoch
            if step_idx == 0:
                out_coords = train_bc["outflow"]["coords_nd"].detach().clone().requires_grad_(True)
                try:
                    verify_outflow_nan_masking(out_coords, model, loss_fn, train_bc["outflow"])
                except Exception as exc:
                    stopped_early = True
                    stop_reason = f"Epoch {epoch}: boundary NaN-masking verification failed ({exc})"
                    break

                pointwise_res = compute_pointwise_nondim_pde_residuals(
                    train_colloc["coords_nd"], pred_colloc, ref=bundle.ref
                )
                last_te_diag = evaluate_trailing_edge_wake_diagnostic(
                    train_colloc["coords_nd"], pointwise_res, diag_cfg=config.trailing_edge_diag
                )

            total_loss.backward()

            try:
                grad_info = inspect_gradients(model, config.grad_clip, apply_dry_clip=True)
            except FloatingPointError as exc:
                optimizer.zero_grad(set_to_none=True)
                stopped_early = True
                stop_reason = f"Epoch {epoch} step {step_idx}: non-finite gradient ({exc})"
                break

            optimizer.step()

            param_fin = check_parameters_finite(model)
            if not param_fin["all_finite"]:
                stopped_early = True
                stop_reason = (
                    f"Epoch {epoch} step {step_idx}: non-finite model parameters "
                    f"{param_fin['nonfinite_parameters']}"
                )
                break

            for k in accum_losses:
                accum_losses[k].append(scalars[k])
            step_grad_norms_before.append(grad_info["total_norm_before_clip"])
            step_grad_norms_after.append(grad_info["total_norm_after_clip"])

        if stopped_early:
            break

        # Validation evaluation strictly on isolated val partition
        try:
            val_eval = evaluate_fixed_split_losses(
                model, loss_fn, fixed_val_eval_data, fixed_val_eval_bc, fixed_colloc=None
            )
            train_eval = evaluate_fixed_split_losses(
                model, loss_fn, fixed_train_eval_data, fixed_train_eval_bc, fixed_eval_colloc
            )
        except Exception as exc:
            stopped_early = True
            stop_reason = f"Epoch {epoch}: non-finite validation evaluation ({exc})"
            break

        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_eval["total_loss"])
            else:
                scheduler.step()
        next_lr = float(optimizer.param_groups[0]["lr"])

        es_status = early_stopper.update(step=epoch, metric_value=val_eval["total_loss"])
        if es_status["improved"]:
            save_pilot_checkpoint(
                best_val_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={"train_eval": train_eval, "val_eval": val_eval},
                experiment_id=experiment_id,
                label="best_val",
            )

        epoch_duration_s = float(time.perf_counter() - epoch_t0)
        mean_train_losses = {k: float(np.mean(v)) for k, v in accum_losses.items()}
        mean_grad_before = float(np.mean(step_grad_norms_before))
        max_grad_before = float(np.max(step_grad_norms_before))
        mean_grad_after = float(np.mean(step_grad_norms_after))

        row: Dict[str, Any] = {
            "epoch": epoch,
            "duration_s": epoch_duration_s,
            "lr_epoch_start": current_lr,
            "lr_after_scheduler": next_lr,
            "train_total_loss": mean_train_losses["total_loss"],
            "val_total_loss": val_eval["total_loss"],
            "train_eval_total_loss": train_eval["total_loss"],
            "continuity_loss": mean_train_losses["continuity"],
            "momentum_x_loss": mean_train_losses["momentum_x"],
            "momentum_y_loss": mean_train_losses["momentum_y"],
            "energy_loss": mean_train_losses["energy"],
            "wall_bc_loss": mean_train_losses["wall_bc"],
            "inflow_bc_loss": mean_train_losses["inflow_bc"],
            "outflow_bc_loss": mean_train_losses["outflow_bc"],
            "data_loss": mean_train_losses["data"],
            "val_data_loss": val_eval["data"],
            "val_wall_bc_loss": val_eval["wall_bc"],
            "val_inflow_bc_loss": val_eval["inflow_bc"],
            "val_outflow_bc_loss": val_eval["outflow_bc"],
            "grad_norm_mean": mean_grad_before,
            "grad_norm_max": max_grad_before,
            "grad_norm_after_clip_mean": mean_grad_after,
            "all_losses_finite": True,
            "all_grads_finite": True,
            "all_params_finite": True,
            "val_improved": es_status["improved"],
        }
        epoch_rows.append(row)
        last_completed_epoch = epoch

        tracker.log_metrics(
            step=epoch,
            phase="epoch_summary",
            loss_components=row,
            extra={
                "early_stopping": es_status,
                "trailing_edge_diag": last_te_diag,
            },
        )

        if es_status["should_stop"] and epoch < config.epochs:
            stopped_early = True
            stop_reason = f"Early stopping patience reached at epoch {epoch}"
            break

    # Save final pilot checkpoint (exact last model state)
    final_train_eval = evaluate_fixed_split_losses(
        model, loss_fn, fixed_train_eval_data, fixed_train_eval_bc, fixed_eval_colloc
    )
    final_val_eval = evaluate_fixed_split_losses(
        model, loss_fn, fixed_val_eval_data, fixed_val_eval_bc, fixed_colloc=None
    )
    final_ckpt_path = save_pilot_checkpoint(
        ckpt_dir / "final_pilot_model.pt",
        model=model,
        optimizer=optimizer,
        epoch=last_completed_epoch,
        metrics={"train_eval": final_train_eval, "val_eval": final_val_eval},
        experiment_id=experiment_id,
        label="final_pilot",
    )

    epoch_csv_path = exp_dir / "epoch_metrics.csv"
    _write_epoch_csv(epoch_csv_path, epoch_rows)

    post_eval = {
        "experiment_id": experiment_id,
        "epochs_completed": last_completed_epoch,
        "planned_epochs": config.epochs,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "test_partition_accessed": False,
        "initial_train_eval": initial_train_eval,
        "final_train_eval": final_train_eval,
        "initial_val_eval": initial_val_eval,
        "final_val_eval": final_val_eval,
        "best_val_total_loss": early_stopper.best_value,
        "best_val_epoch": early_stopper.best_step,
        "checkpoints": {
            "initial": str(init_ckpt_path),
            "best_val": str(best_val_ckpt_path),
            "final_pilot": str(final_ckpt_path),
        },
        "artifacts": {
            "experiment_dir": str(exp_dir),
            "manifest": str(manifest_path),
            "training_config": str(config_path),
            "metrics_jsonl": str(tracker.metrics_path),
            "epoch_csv": str(epoch_csv_path),
        },
    }
    post_eval_path = exp_dir / "post_training_evaluation.json"
    with open(post_eval_path, "x", encoding="utf-8") as f:
        json.dump(post_eval, f, indent=2)

    return {
        **post_eval,
        "epoch_history": epoch_rows,
        "post_eval_path": str(post_eval_path),
    }


def generate_training_plots(
    experiment_dir: Path,
    epoch_rows: List[Mapping[str, Any]],
    *,
    initial_val_loss: float,
    initial_train_eval_loss: float,
) -> Dict[str, str]:
    """Generate high-resolution training curve and per-component loss plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = experiment_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    epochs = [int(r["epoch"]) for r in epoch_rows]

    # Plot 1: Total Train vs. Val Loss & Gradient Norm / LR
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    axes[0].plot(
        [0] + epochs,
        [initial_train_eval_loss] + [r["train_eval_total_loss"] for r in epoch_rows],
        marker="o",
        linewidth=2.0,
        label="Train Eval Total Loss",
    )
    axes[0].plot(
        [0] + epochs,
        [initial_val_loss] + [r["val_total_loss"] for r in epoch_rows],
        marker="s",
        linewidth=2.0,
        label="Val Total Loss",
    )
    axes[0].plot(
        epochs,
        [r["train_total_loss"] for r in epoch_rows],
        marker="^",
        linestyle="--",
        linewidth=1.6,
        label="Train Epoch Mean Loss",
    )
    axes[0].set_title("Stage 1 Pilot Total Loss (CPU float64)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Total Loss")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        epochs,
        [r["grad_norm_mean"] for r in epoch_rows],
        marker="o",
        linewidth=2.0,
        label="Mean Grad L2 Norm (pre-clip)",
    )
    axes[1].plot(
        epochs,
        [r["grad_norm_max"] for r in epoch_rows],
        marker="d",
        linestyle=":",
        linewidth=1.8,
        label="Max Grad L2 Norm (pre-clip)",
    )
    axes[1].set_title("Gradient Magnitude Stability")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("L2 Gradient Norm")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    curves_path = fig_dir / "training_curves.png"
    fig.savefig(curves_path, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Per-component PDE & Boundary / Data Losses
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    for col, label in [
        ("continuity_loss", "Continuity PDE"),
        ("momentum_x_loss", "X-Momentum PDE"),
        ("momentum_y_loss", "Y-Momentum PDE"),
        ("energy_loss", "Provisional Energy PDE"),
    ]:
        axes[0].plot(epochs, [r[col] for r in epoch_rows], marker="o", linewidth=1.8, label=label)
    axes[0].set_title("Physics PDE Residual Losses (Mean per Epoch)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Unweighted MSE Residual")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for col, label in [
        ("wall_bc_loss", "Wall BC (No-slip + Adiabatic)"),
        ("inflow_bc_loss", "Far-Field Inflow BC"),
        ("outflow_bc_loss", "Far-Field Outflow BC (Masked)"),
        ("data_loss", "Train Data Loss"),
        ("val_data_loss", "Val Data Loss"),
    ]:
        axes[1].plot(epochs, [r[col] for r in epoch_rows], marker="s", linewidth=1.8, label=label)
    axes[1].set_title("Boundary Condition & Supervised Data Losses")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Unweighted MSE Loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    components_path = fig_dir / "loss_components.png"
    fig.savefig(components_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "training_curves": str(curves_path),
        "loss_components": str(components_path),
    }
