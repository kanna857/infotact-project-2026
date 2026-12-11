"""Single-step dry-run orchestration for Stage 1 PINN training infrastructure.

Verifies data loading, split isolation, collocation/BC sampling, PDE losses,
backward gradient norms, gradient clipping, early stopping, NaN masking,
float64 vs float32 comparison, and non-overwriting experiment tracking.

STRICT GUARANTEE: optimizer.step() is NEVER called and NO checkpoints are saved.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.models.losses import Stage1PINNLoss
from src.models.pinn_baseline import Stage1BaselinePINN
from src.physics.compressible_rans import continuity_residual, momentum_residuals
from src.physics.energy_equation import energy_residual
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
from src.training.config import (
    EarlyStoppingMonitor,
    Stage1TrainingConfig,
    build_optimizer_and_scheduler_config_only,
    set_reproducible_seeds,
)
from src.training.experiment_tracking import ExperimentTracker, build_experiment_manifest
from src.training.safeguards import (
    check_losses_finite,
    compare_float64_vs_float32_losses,
    evaluate_trailing_edge_wake_diagnostic,
    inspect_gradients,
    verify_outflow_nan_masking,
)
from src.training.samplers import CollocationSampler, IsolatedSplitDataProvider


def compute_pointwise_nondim_pde_residuals(
    coords_nd: torch.Tensor,
    pred: Mapping[str, torch.Tensor],
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> Dict[str, torch.Tensor]:
    """Compute pointwise nondimensional PDE residuals matching Stage1PINNLoss scaling."""
    r_cont = continuity_residual(coords_nd, pred["rho_star"], pred["u_star"], pred["v_star"])
    mu_eff_star = pred["mu_eff"] / ref.mu_ref
    r_mx, r_my = momentum_residuals(
        coords_nd,
        pred["rho_star"],
        pred["u_star"],
        pred["v_star"],
        pred["p_prime_star"],
        mu_eff_star,
        nondim=True,
        ref=ref,
    )
    k_eff_nd = pred["k_eff"] / (ref.rho_inf * ref.u_inf * ref.c * ref.cp)
    r_ener = energy_residual(
        coords_nd,
        pred["rho_star"],
        pred["u_star"],
        pred["v_star"],
        pred["T_star"],
        mu_eff_star,
        k_eff_nd,
        nondim=True,
        ref=ref,
    )
    return {
        "continuity": r_cont,
        "momentum_x": r_mx,
        "momentum_y": r_my,
        "energy": r_ener,
    }


def run_training_infrastructure_dry_run(
    bundle: BaselinePipelineBundle,
    config: Stage1TrainingConfig = Stage1TrainingConfig(),
    tracker: Optional[ExperimentTracker] = None,
    *,
    collocation_points_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a complete single-batch forward/backward dry run WITHOUT calling optimizer.step()."""
    if config.max_planned_epochs != 0:
        raise ValueError("Task 16 allows dry-run infrastructure validation only (max_planned_epochs must be 0).")

    seed_info = set_reproducible_seeds(
        config.seeds.torch_seed,
        deterministic=config.seeds.deterministic_algorithms,
        warn_only=config.seeds.warn_only,
    )

    model = Stage1BaselinePINN(config.model, ref=bundle.ref).to(device=config.device, dtype=torch.float64)
    loss_fn = Stage1PINNLoss(config.loss_weights, ref=bundle.ref)

    # Snapshot exact parameter tensors to verify optimizer.step() is never called
    initial_param_snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}

    opt_sched_info = build_optimizer_and_scheduler_config_only(model.parameters(), config.scheduler)
    early_stopper = EarlyStoppingMonitor(config.early_stopping)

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

    # 1. Sample TRAIN batches only (val and test stay isolated)
    train_data = data_provider.sample_interior_batch("train", requires_grad_coords=False)
    train_colloc = collocation_sampler.sample(
        n_points=collocation_points_override,
        dtype=torch.float64,
        requires_grad_coords=True,
    )
    train_bc = data_provider.sample_boundary_batches("train", requires_grad_coords=True)

    # 2. Evaluate TRAIN forward + all 8 loss terms
    model.zero_grad(set_to_none=True)
    pred_colloc = model(train_colloc["coords_nd"], wall_dist_nd=train_colloc["wall_dist_nd"])
    pde_losses = loss_fn.pde_losses(train_colloc["coords_nd"], pred_colloc)

    pred_wall = model(train_bc["wall"]["coords_nd"], wall_dist_nd=torch.zeros_like(train_bc["wall"]["coords_nd"][:, :1]))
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

    train_components: Dict[str, torch.Tensor] = {
        **pde_losses,
        "wall_bc": loss_wall,
        "inflow_bc": loss_inflow,
        "outflow_bc": loss_outflow,
        "data": loss_data,
    }
    train_total = loss_fn.total_loss(train_components)
    train_scalars = check_losses_finite({**train_components, "total_loss": train_total})

    # 3. Trailing-edge wake-seam diagnostic (computed on collocation points without dropping any)
    pointwise_res = compute_pointwise_nondim_pde_residuals(train_colloc["coords_nd"], pred_colloc, ref=bundle.ref)
    te_diag = evaluate_trailing_edge_wake_diagnostic(
        train_colloc["coords_nd"], pointwise_res, diag_cfg=config.trailing_edge_diag
    )

    # 4. Dry-run backward pass + gradient inspection + dry gradient clipping (NO optimizer.step!)
    train_total.backward()
    grad_stats = inspect_gradients(model, config.grad_clip, apply_dry_clip=True)
    model.zero_grad(set_to_none=True)

    # Verify parameters are 100% unchanged after backward + clip check
    max_param_delta = 0.0
    for name, p in model.named_parameters():
        diff = float(torch.max(torch.abs(p.detach() - initial_param_snapshot[name])).cpu().item())
        max_param_delta = max(max_param_delta, diff)
    if max_param_delta != 0.0:
        raise RuntimeError(f"Model parameters changed during dry run! max_delta={max_param_delta}")

    # 5. Isolated VALIDATION evaluation (strictly val split only, no optimizer step)
    val_data = data_provider.sample_interior_batch("val", requires_grad_coords=False)
    val_bc = data_provider.sample_boundary_batches("val", requires_grad_coords=True)
    with torch.no_grad():
        val_pred_data = model(val_data["coords_nd"], wall_dist_nd=val_data["wall_dist_star"])
        val_data_loss = loss_fn.data_loss(val_pred_data, val_data)
        val_inflow_pred = model(val_bc["inflow"]["coords_nd"])
        val_inflow_loss = loss_fn.inflow_bc_loss(val_inflow_pred)

    val_wall_pred = model(val_bc["wall"]["coords_nd"], wall_dist_nd=torch.zeros_like(val_bc["wall"]["coords_nd"][:, :1]))
    val_wall_loss = loss_fn.wall_bc_loss(val_bc["wall"]["coords_nd"], val_wall_pred, val_bc["wall"]["outward_normals"])
    val_outflow_pred = model(val_bc["outflow"]["coords_nd"])
    val_outflow_loss = loss_fn.outflow_bc_loss(
        coords_nd=val_bc["outflow"]["coords_nd"],
        pred=val_outflow_pred,
        outward_normals=val_bc["outflow"]["outward_normals"],
        target_p=val_bc["outflow"]["target_p"],
        target_u=val_bc["outflow"]["target_u"],
        target_v=val_bc["outflow"]["target_v"],
        target_T=val_bc["outflow"]["target_T"],
        target_nut=val_bc["outflow"]["target_nut"],
    )
    val_components = {
        "data": val_data_loss,
        "wall_bc": val_wall_loss,
        "inflow_bc": val_inflow_loss,
        "outflow_bc": val_outflow_loss,
    }
    val_total = (
        config.loss_weights.data * val_data_loss
        + config.loss_weights.wall_bc * val_wall_loss
        + config.loss_weights.inflow_bc * val_inflow_loss
        + config.loss_weights.outflow_bc * val_outflow_loss
    )
    val_scalars = check_losses_finite({**val_components, "val_total_loss": val_total})
    early_stop_status = early_stopper.update(step=0, metric_value=val_scalars["val_total_loss"])

    # 6. Outflow NaN-masking verification & float64 vs float32 comparison on a 64-pt slice
    outflow_check = verify_outflow_nan_masking(
        train_bc["outflow"]["coords_nd"].detach().clone().requires_grad_(True),
        model,
        loss_fn,
        train_bc["outflow"],
    )
    f64_vs_f32 = compare_float64_vs_float32_losses(
        model,
        loss_fn,
        train_colloc["coords_nd"][: min(64, int(train_colloc["coords_nd"].shape[0]))],
        train_colloc["wall_dist_nd"][: min(64, int(train_colloc["wall_dist_nd"].shape[0]))],
    )

    manifest_path = None
    metrics_path = None
    manifest = build_experiment_manifest(
        config,
        model,
        bundle,
        run_id=tracker.run_id if tracker is not None else "in_memory_dry_run",
        ref=bundle.ref,
        extra_metadata={"collocation_count": int(train_colloc["coords_nd"].shape[0])},
    )
    if tracker is not None:
        manifest_path = str(tracker.write_manifest(manifest))
        tracker.log_metrics(
            step=0,
            phase="dry_run_train",
            loss_components=train_scalars,
            extra={"grad_stats": grad_stats, "trailing_edge_diag": te_diag},
        )
        tracker.log_metrics(
            step=0,
            phase="dry_run_val",
            loss_components=val_scalars,
            extra={"early_stopping": early_stop_status},
        )
        metrics_path = str(tracker.metrics_path)

    return {
        "seed_info": seed_info,
        "optimizer_class": opt_sched_info["optimizer_class"],
        "scheduler_class": opt_sched_info["scheduler_class"],
        "split_counts": data_provider.split_counts(),
        "train_losses": train_scalars,
        "val_losses": val_scalars,
        "grad_stats": grad_stats,
        "max_param_delta": max_param_delta,
        "early_stopping_status": early_stop_status,
        "outflow_nan_masking": outflow_check,
        "trailing_edge_diagnostic": te_diag,
        "float64_vs_float32_pde_comparison": f64_vs_f32,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "metrics_path": metrics_path,
    }
