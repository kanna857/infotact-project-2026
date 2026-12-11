"""Task 19 controlled training improvement experiments, sealed-test enforcement, and validation comparison.

Strict guarantees:
- Tier 1 test partition is SEALED and blocked at runtime (PermissionError on any access attempt).
- Architecture (Stage1PINNConfig) remains fixed across controlled experiments.
- Full Spalart-Allmaras transport PDE remains disabled (PROVISIONAL_INCONCLUSIVE).
- Provisional energy equation caveat preserved.
- Non-overwriting experiment and checkpoint directories with SHA-256 verification.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle, compute_exact_wall_distance_float64
from src.data.spatial_split import SPLIT_IDS
from src.data.split_metadata import compute_file_sha256
from src.evaluation.pilot_validation import (
    compute_model_weights_sha256,
    compute_pressure_coefficient,
    compute_regression_metrics,
    evaluate_model_predictions_batched,
    evaluate_physics_residuals_batched,
    summarize_residual_array,
)
from src.models.losses import Stage1LossWeights, Stage1PINNLoss
from src.models.pinn_baseline import Stage1BaselinePINN, Stage1PINNConfig
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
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
from src.training.experiment_tracking import ExperimentTracker, build_experiment_manifest
from src.training.pilot_runner import check_parameters_finite, evaluate_fixed_split_losses, save_pilot_checkpoint
from src.training.safeguards import check_losses_finite, inspect_gradients, verify_outflow_nan_masking
from src.training.samplers import CollocationSampler, IsolatedSplitDataProvider, points_inside_closed_segments


TASK19_ROOT = Path("results/experiments/task19_training_improvement")


class SealedTestBundleProxy:
    """Read-only wrapper over BaselinePipelineBundle that forbids access to the Tier 1 test partition."""

    def __init__(self, bundle: BaselinePipelineBundle) -> None:
        self._bundle = bundle
        self.ref = bundle.ref
        self.wall_seg_a = bundle.wall_seg_a
        self.wall_seg_b = bundle.wall_seg_b
        self.manifest = bundle.manifest
        self.train_scaler = bundle.train_scaler
        self.split_result = bundle.split_result
        self.test_access_blocked = True

    def get_interior_tensors(
        self,
        split_name: str,
        dtype: torch.dtype = torch.float64,
        requires_grad_coords: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if split_name not in ("train", "val"):
            raise PermissionError(
                f"Task 19 SEALED TEST GUARD: access to split '{split_name}' is strictly forbidden. Only train/val allowed."
            )
        return self._bundle.get_interior_tensors(split_name, dtype=dtype, requires_grad_coords=requires_grad_coords)

    def get_boundary_tensors(
        self,
        boundary_type: str,
        split_name: str,
        dtype: torch.dtype = torch.float64,
        requires_grad_coords: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if split_name not in ("train", "val"):
            raise PermissionError(
                f"Task 19 SEALED TEST GUARD: boundary access to split '{split_name}' is strictly forbidden."
            )
        return self._bundle.get_boundary_tensors(
            boundary_type, split_name, dtype=dtype, requires_grad_coords=requires_grad_coords
        )

    def get_split_dataframe(self, split_name: str):
        """Return pandas subset strictly for 'train' or 'val'; never 'test'."""
        if split_name not in ("train", "val"):
            raise PermissionError(f"Task 19 SEALED TEST GUARD: dataframe access to '{split_name}' is forbidden.")
        mask = self._bundle.split_result.labels == SPLIT_IDS[split_name]
        return self._bundle.interior_df.loc[mask]


def compute_train_only_field_scales(sealed_bundle: SealedTestBundleProxy) -> Dict[str, float]:
    """Compute per-field standard deviations strictly on the train partition (zero val/test leakage)."""
    tr = sealed_bundle.get_interior_tensors("train", dtype=torch.float64, requires_grad_coords=False)
    scales: Dict[str, float] = {}
    for key in ("u_star", "v_star", "p_prime_star", "T_dev_star", "nut_ff_star"):
        std_val = float(torch.std(tr[key]).detach().cpu().item())
        scales[key] = max(std_val, 1e-3)
    return scales


class MultiRegionCollocationSampler:
    """Stratified 5-region collocation sampler covering general flow, near-wall, LE, TE, and wake."""

    REGIONS: Tuple[str, ...] = ("general_flow", "near_wall", "leading_edge", "trailing_edge", "wake")

    def __init__(
        self,
        wall_seg_a: np.ndarray,
        wall_seg_b: np.ndarray,
        *,
        region_fractions: Optional[Mapping[str, float]] = None,
        ref: ReferenceConditions = BASELINE_NACA0012,
        seed: int = 1042,
        min_wall_dist_nd: float = 1e-4,
    ) -> None:
        self.wall_seg_a = np.asarray(wall_seg_a, dtype=np.float64)
        self.wall_seg_b = np.asarray(wall_seg_b, dtype=np.float64)
        self.ref = ref
        self.rng = np.random.default_rng(seed)
        self.min_wall_dist_nd = float(min_wall_dist_nd)
        self.fractions = dict(
            region_fractions
            or {
                "general_flow": 0.20,
                "near_wall": 0.25,
                "leading_edge": 0.20,
                "trailing_edge": 0.15,
                "wake": 0.20,
            }
        )
        if not np.isclose(sum(self.fractions.values()), 1.0, atol=1e-9):
            raise ValueError(f"Region fractions must sum to 1.0, got {self.fractions}")

    def _filter_exterior(self, coords_nd: np.ndarray, max_wd_nd: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        coords_si = coords_nd * self.ref.c
        inside = points_inside_closed_segments(coords_si, self.wall_seg_a, self.wall_seg_b)
        wd_si = compute_exact_wall_distance_float64(coords_si, self.wall_seg_a, self.wall_seg_b)
        wd_nd = wd_si / self.ref.c
        valid = (~inside) & (wd_nd >= self.min_wall_dist_nd)
        if max_wd_nd is not None:
            valid = valid & (wd_nd <= max_wd_nd)
        return coords_nd[valid], wd_nd[valid]

    def _draw_region(self, target_n: int, gen_fn, max_wd_nd: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        pts_list, wd_list = [], []
        count = 0
        attempts = 0
        while count < target_n:
            attempts += 1
            if attempts > 60:
                raise RuntimeError(f"Collocation draw failed to gather {target_n} valid exterior points.")
            need = max(64, int(np.ceil((target_n - count) * 2.0)))
            cand = gen_fn(need)
            v_pts, v_wd = self._filter_exterior(cand, max_wd_nd=max_wd_nd)
            if len(v_pts) > 0:
                pts_list.append(v_pts)
                wd_list.append(v_wd)
                count += len(v_pts)
        return np.concatenate(pts_list, axis=0)[:target_n], np.concatenate(wd_list, axis=0)[:target_n]

    def sample(self, n_points: int = 256, dtype: torch.dtype = torch.float64, requires_grad_coords: bool = True) -> Dict[str, torch.Tensor]:
        counts = {r: int(round(n_points * self.fractions[r])) for r in self.REGIONS[:-1]}
        counts[self.REGIONS[-1]] = max(0, n_points - sum(counts.values()))

        def _gen_general(k: int) -> np.ndarray:
            u_r = self.rng.uniform(np.log(0.6), np.log(40.0), size=k)
            r = np.exp(u_r)
            th = self.rng.uniform(0.0, 2.0 * np.pi, size=k)
            return np.column_stack([0.25 + r * np.cos(th), r * np.sin(th)])

        def _gen_near_wall(k: int) -> np.ndarray:
            return np.column_stack(
                [self.rng.uniform(-0.05, 1.05, size=k), self.rng.uniform(-0.08, 0.08, size=k)]
            )

        def _gen_le(k: int) -> np.ndarray:
            r = self.rng.uniform(0.005, 0.25, size=k)
            th = self.rng.uniform(0.0, 2.0 * np.pi, size=k)
            return np.column_stack([r * np.cos(th), r * np.sin(th)])

        def _gen_te(k: int) -> np.ndarray:
            return np.column_stack(
                [self.rng.uniform(0.90, 1.35, size=k), self.rng.uniform(-0.12, 0.12, size=k)]
            )

        def _gen_wake(k: int) -> np.ndarray:
            return np.column_stack(
                [self.rng.uniform(1.05, 6.0, size=k), self.rng.uniform(-0.60, 1.40, size=k)]
            )

        batches = [
            self._draw_region(counts["general_flow"], _gen_general),
            self._draw_region(counts["near_wall"], _gen_near_wall, max_wd_nd=0.06),
            self._draw_region(counts["leading_edge"], _gen_le),
            self._draw_region(counts["trailing_edge"], _gen_te),
            self._draw_region(counts["wake"], _gen_wake),
        ]
        coords_nd = np.concatenate([b[0] for b in batches], axis=0)
        wd_nd = np.concatenate([b[1] for b in batches], axis=0)
        reg_ids = np.concatenate(
            [np.full(len(b[0]), idx, dtype=np.int64) for idx, b in enumerate(batches)]
        )

        perm = self.rng.permutation(len(coords_nd))
        coords_nd = coords_nd[perm]
        wd_nd = wd_nd[perm]
        reg_ids = reg_ids[perm]

        c_t = torch.tensor(coords_nd, dtype=dtype)
        if requires_grad_coords:
            c_t = c_t.requires_grad_(True)
        return {
            "coords_nd": c_t,
            "coords_si": torch.tensor(coords_nd * self.ref.c, dtype=dtype),
            "wall_dist_nd": torch.tensor(wd_nd[:, None], dtype=dtype),
            "wall_dist_si": torch.tensor((wd_nd * self.ref.c)[:, None], dtype=dtype),
            "region_ids": torch.tensor(reg_ids, dtype=torch.int64),
        }


class MultiRegionTrainDataSampler:
    """Stratified 5-region minibatch sampler drawn strictly from the Tier 1 train partition."""

    def __init__(
        self,
        train_tensors: Mapping[str, torch.Tensor],
        *,
        region_fractions: Optional[Mapping[str, float]] = None,
        seed: int = 42,
    ) -> None:
        self.train_tensors = train_tensors
        self.rng = np.random.default_rng(seed + 777)
        self.fractions = dict(
            region_fractions
            or {
                "general_flow": 0.20,
                "near_wall": 0.25,
                "leading_edge": 0.20,
                "trailing_edge": 0.15,
                "wake": 0.20,
            }
        )
        xy = train_tensors["coords_nd"].detach().cpu().numpy()
        wd = train_tensors["wall_dist_star"].detach().cpu().numpy().reshape(-1)
        xc, yc = xy[:, 0], xy[:, 1]
        r_le = np.hypot(xc, yc)

        le_idx = np.flatnonzero(r_le <= 0.25)
        nw_idx = np.flatnonzero(wd <= 0.06)
        te_idx = np.flatnonzero((xc >= 0.90) & (xc <= 1.35) & (np.abs(yc) <= 0.15))
        wk_idx = np.flatnonzero((xc > 1.05) & (xc <= 10.0) & (yc >= -1.0) & (yc <= 2.0))
        all_idx = np.arange(len(xc), dtype=np.int64)

        self.region_pools: Dict[str, np.ndarray] = {
            "general_flow": all_idx,
            "near_wall": nw_idx if len(nw_idx) > 0 else all_idx,
            "leading_edge": le_idx if len(le_idx) > 0 else all_idx,
            "trailing_edge": te_idx if len(te_idx) > 0 else all_idx,
            "wake": wk_idx if len(wk_idx) > 0 else all_idx,
        }

    def sample(self, batch_size: int = 1024) -> Dict[str, torch.Tensor]:
        chosen: List[np.ndarray] = []
        keys = ("general_flow", "near_wall", "leading_edge", "trailing_edge", "wake")
        counts = {r: int(round(batch_size * self.fractions[r])) for r in keys[:-1]}
        counts[keys[-1]] = max(0, batch_size - sum(counts.values()))
        for r in keys:
            pool = self.region_pools[r]
            k = counts[r]
            replace = k > len(pool)
            chosen.append(self.rng.choice(pool, size=k, replace=replace))
        idx = np.concatenate(chosen, axis=0)
        self.rng.shuffle(idx)
        idx_t = torch.tensor(idx, dtype=torch.long)
        return {k: v[idx_t].clone().detach() for k, v in self.train_tensors.items()}


@dataclass(frozen=True)
class Task19ExperimentConfig:
    """Configuration for a controlled Task 19 experiment (train + val only)."""

    experiment_id: str
    stage_label: str
    description: str
    data_weight: float
    sampling_strategy: str = "baseline"  # "baseline" or "multi_region"
    use_train_field_scaling: bool = False
    epochs: int = 20
    steps_per_epoch: int = 15
    collocation_batch_size: int = 256
    train_data_batch_size: int = 1024
    initial_lr: float = 1e-3
    scheduler_name: str = "reduce_on_plateau"
    scheduler_patience: int = 4
    early_stopping_patience: int = 8
    max_grad_norm: float = 5.0
    severe_loss_threshold: float = 1e8
    seed: int = 42
    model: Stage1PINNConfig = field(default_factory=Stage1PINNConfig)
    wall_bc_weight: float = 1.0
    inflow_bc_weight: float = 1.0
    outflow_bc_weight: float = 1.0
    pde_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.sampling_strategy not in ("baseline", "multi_region"):
            raise ValueError(f"Invalid sampling_strategy: {self.sampling_strategy}")
        if self.epochs < 1 or self.epochs > 50:
            raise ValueError(f"Task 19 controlled epochs must be in [1, 50], got {self.epochs}")
        if self.model.dtype != torch.float64:
            raise ValueError("CPU float64 reference dtype must remain preserved.")

    def to_loss_weights(self) -> Stage1LossWeights:
        return Stage1LossWeights(
            continuity=self.pde_weight,
            momentum_x=self.pde_weight,
            momentum_y=self.pde_weight,
            energy=self.pde_weight,
            wall_bc=self.wall_bc_weight,
            inflow_bc=self.inflow_bc_weight,
            outflow_bc=self.outflow_bc_weight,
            data=self.data_weight,
            enable_sa_transport=False,
        )

    def to_serializable_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["model"]["dtype"] = str(self.model.dtype)
        return raw


def evaluate_full_validation_partition(
    model: Stage1BaselinePINN,
    sealed_bundle: SealedTestBundleProxy,
    *,
    eval_residuals: bool = True,
) -> Dict[str, Any]:
    """Evaluate any checkpoint on the complete isolated validation partition (39,290 cells)."""
    val_tensors = sealed_bundle.get_interior_tensors("val", dtype=torch.float64, requires_grad_coords=False)
    val_df = sealed_bundle.get_split_dataframe("val")
    val_mask = sealed_bundle.split_result.labels == SPLIT_IDS["val"]
    val_regimes = sealed_bundle.split_result.regime_labels[val_mask]

    pred = evaluate_model_predictions_batched(
        model, val_tensors["coords_nd"], val_tensors["wall_dist_star"], ref=sealed_bundle.ref
    )

    cfd_p = val_df["p"].to_numpy(dtype=np.float64)
    cfd_u = val_df["u"].to_numpy(dtype=np.float64)
    cfd_v = val_df["v"].to_numpy(dtype=np.float64)
    cfd_vmag = np.hypot(cfd_u, cfd_v)
    cfd_cp = compute_pressure_coefficient(cfd_p, ref=sealed_bundle.ref)

    metrics: Dict[str, Any] = {
        "evaluation_split": "val",
        "n_val_cells": int(len(cfd_p)),
        "pressure_static_pa": compute_regression_metrics(pred["p"], cfd_p, name="val_p", unit="Pa"),
        "pressure_gauge_pa": compute_regression_metrics(
            pred["p"] - sealed_bundle.ref.p_inf, cfd_p - sealed_bundle.ref.p_inf, name="val_p_gauge", unit="Pa"
        ),
        "x_velocity_ms": compute_regression_metrics(pred["u"], cfd_u, name="val_u", unit="m/s"),
        "y_velocity_ms": compute_regression_metrics(pred["v"], cfd_v, name="val_v", unit="m/s"),
        "velocity_magnitude_ms": compute_regression_metrics(pred["v_mag"], cfd_vmag, name="val_v_mag", unit="m/s"),
        "pressure_coefficient_cp": compute_regression_metrics(pred["cp"], cfd_cp, name="val_cp", unit="-"),
        "by_flow_regime": {},
    }

    for reg in sorted(set(val_regimes.tolist())):
        rm = val_regimes == reg
        metrics["by_flow_regime"][reg] = {
            "n_cells": int(np.sum(rm)),
            "pressure_pa": compute_regression_metrics(pred["p"][rm], cfd_p[rm], name=f"val_{reg}_p", unit="Pa"),
            "x_velocity_ms": compute_regression_metrics(pred["u"][rm], cfd_u[rm], name=f"val_{reg}_u", unit="m/s"),
            "y_velocity_ms": compute_regression_metrics(pred["v"][rm], cfd_v[rm], name=f"val_{reg}_v", unit="m/s"),
            "velocity_magnitude_ms": compute_regression_metrics(
                pred["v_mag"][rm], cfd_vmag[rm], name=f"val_{reg}_vmag", unit="m/s"
            ),
            "cp": compute_regression_metrics(pred["cp"][rm], cfd_cp[rm], name=f"val_{reg}_cp", unit="-"),
        }

    if eval_residuals:
        res_dict = evaluate_physics_residuals_batched(
            model, val_tensors["coords_nd"], val_tensors["wall_dist_star"], ref=sealed_bundle.ref, batch_size=2048
        )
        statuses = {
            "continuity": "VERIFIED_OPERATOR",
            "momentum_x": "VERIFIED_OPERATOR",
            "momentum_y": "VERIFIED_OPERATOR",
            "energy": "PROVISIONAL_ENERGY_FORMULATION",
        }
        metrics["physics_residuals"] = {
            k: summarize_residual_array(res_dict[k], name=k, status=statuses[k])
            for k in ("continuity", "momentum_x", "momentum_y", "energy")
        }
    return metrics


def run_task19_experiment(
    sealed_bundle: SealedTestBundleProxy,
    cfg: Task19ExperimentConfig,
    *,
    root_dir: Path = TASK19_ROOT,
) -> Dict[str, Any]:
    """Run one controlled Task 19 experiment using strictly isolated train/val partitions."""
    t_start = time.perf_counter()
    for sub in ("diagnostics", "experiments", "checkpoints", "metrics", "figures", "reports"):
        (root_dir / sub).mkdir(parents=True, exist_ok=True)

    exp_dir = root_dir / "experiments" / cfg.experiment_id
    ckpt_dir = root_dir / "checkpoints" / cfg.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir.mkdir(parents=True, exist_ok=False)

    seed_info = set_reproducible_seeds(cfg.seed, deterministic=True, warn_only=True)
    with open(exp_dir / "training_config.json", "x", encoding="utf-8") as f:
        json.dump(cfg.to_serializable_dict(), f, indent=2)

    loss_weights = cfg.to_loss_weights()
    model = Stage1BaselinePINN(cfg.model, ref=sealed_bundle.ref).to(device="cpu", dtype=torch.float64)
    loss_fn = Stage1PINNLoss(loss_weights, ref=sealed_bundle.ref)

    field_scales = compute_train_only_field_scales(sealed_bundle) if cfg.use_train_field_scaling else None

    sched_cfg = SchedulerConfig(
        name=cfg.scheduler_name,  # type: ignore[arg-type]
        initial_lr=cfg.initial_lr,
        min_lr=1e-6,
        factor=0.5,
        patience=cfg.scheduler_patience,
        t_max=max(cfg.epochs, 20),
    )
    opt_sched = build_optimizer_and_scheduler_config_only(model.parameters(), sched_cfg)
    optimizer: torch.optim.Optimizer = opt_sched["optimizer"]
    scheduler = opt_sched["scheduler"]
    grad_clip_cfg = GradClipConfig(enabled=True, max_norm=cfg.max_grad_norm, norm_type=2.0)
    early_stopper = EarlyStoppingMonitor(
        EarlyStoppingConfig(metric_name="val_monitor_loss", patience=cfg.early_stopping_patience, min_delta=1e-8, mode="min")
    )

    # Record manifest cleanly
    infra_compat = Stage1TrainingConfig(
        experiment_name=cfg.experiment_id,
        model=cfg.model,
        loss_weights=loss_weights,
        seeds=SeedConfig(python_seed=cfg.seed, numpy_seed=cfg.seed, torch_seed=cfg.seed, split_seed=cfg.seed),
        scheduler=sched_cfg,
        early_stopping=EarlyStoppingConfig(patience=cfg.early_stopping_patience),
        grad_clip=grad_clip_cfg,
        collocation=CollocationSamplingConfig(),
        batches=BatchSamplingConfig(train_data_batch_size=cfg.train_data_batch_size),
        trailing_edge_diag=TrailingEdgeDiagnosticConfig(),
        max_planned_epochs=0,
    )
    manifest = build_experiment_manifest(
        infra_compat,
        model,
        sealed_bundle,  # type: ignore[arg-type]
        run_id=cfg.experiment_id,
        ref=sealed_bundle.ref,
        extra_metadata={
            "task": "Task 19 Controlled Training Improvement",
            "stage_label": cfg.stage_label,
            "description": cfg.description,
            "sampling_strategy": cfg.sampling_strategy,
            "use_train_field_scaling": cfg.use_train_field_scaling,
            "train_field_scales": field_scales,
            "epochs": cfg.epochs,
            "steps_per_epoch": cfg.steps_per_epoch,
            "test_partition_sealed": True,
            "test_partition_accessed": False,
        },
    )
    manifest["mode"] = "controlled_task19_experiment"
    manifest["training_executed"] = True
    manifest["optimizer_step_called"] = True
    manifest["checkpoints_saved"] = True
    manifest_path = exp_dir / "experiment_manifest.json"
    with open(manifest_path, "x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Samplers strictly bounded to train & val (SealedTestBundleProxy guards test)
    train_tensors = sealed_bundle.get_interior_tensors("train", dtype=torch.float64, requires_grad_coords=False)
    data_provider = IsolatedSplitDataProvider(
        sealed_bundle,  # type: ignore[arg-type]
        batch_config=BatchSamplingConfig(train_data_batch_size=cfg.train_data_batch_size, val_data_batch_size=4096),
        dtype=torch.float64,
        seed=cfg.seed,
    )
    if cfg.sampling_strategy == "multi_region":
        train_data_sampler = MultiRegionTrainDataSampler(train_tensors, seed=cfg.seed)
        colloc_sampler: Any = MultiRegionCollocationSampler(
            sealed_bundle.wall_seg_a, sealed_bundle.wall_seg_b, ref=sealed_bundle.ref, seed=cfg.seed + 1000
        )
    else:
        train_data_sampler = None
        colloc_sampler = CollocationSampler(
            sealed_bundle.wall_seg_a, sealed_bundle.wall_seg_b, ref=sealed_bundle.ref, seed=cfg.seed + 1000
        )

    # Fixed validation set for fast per-epoch monitoring (full 39,290-cell val evaluation runs at the end!)
    val_eval_provider = IsolatedSplitDataProvider(
        sealed_bundle,  # type: ignore[arg-type]
        batch_config=BatchSamplingConfig(val_data_batch_size=4096),
        dtype=torch.float64,
        seed=cfg.seed + 5000,
    )
    fixed_val_data = val_eval_provider.sample_interior_batch("val", batch_size=4096, requires_grad_coords=False)
    fixed_val_bc = val_eval_provider.sample_boundary_batches("val", requires_grad_coords=False)

    # Fixed validation physical monitor: unweighted physical MSE over (u_star, v_star, p_prime_star) + BCs
    def _val_physical_monitor() -> Dict[str, float]:
        model.eval()
        with torch.no_grad():
            vp = model(fixed_val_data["coords_nd"], wall_dist_nd=fixed_val_data["wall_dist_star"])
            mse_u = float(torch.mean((vp["u_star"] - fixed_val_data["u_star"]) ** 2).cpu().item())
            mse_v = float(torch.mean((vp["v_star"] - fixed_val_data["v_star"]) ** 2).cpu().item())
            mse_p = float(torch.mean((vp["p_prime_star"] - fixed_val_data["p_prime_star"]) ** 2).cpu().item())
            l_data_train_eq = float(loss_fn.data_loss(vp, fixed_val_data, field_scales=field_scales).cpu().item())
            l_inf = float(loss_fn.inflow_bc_loss(model(fixed_val_bc["inflow"]["coords_nd"])).cpu().item())

        wc = fixed_val_bc["wall"]["coords_nd"].detach().clone().requires_grad_(True)
        l_wall = float(
            loss_fn.wall_bc_loss(
                wc, model(wc, wall_dist_nd=torch.zeros_like(wc[:, :1])), fixed_val_bc["wall"]["outward_normals"]
            ).detach().cpu().item()
        )
        oc = fixed_val_bc["outflow"]["coords_nd"].detach().clone().requires_grad_(True)
        l_out = float(
            loss_fn.outflow_bc_loss(
                oc,
                model(oc),
                fixed_val_bc["outflow"]["outward_normals"],
                target_p=fixed_val_bc["outflow"]["target_p"],
                target_u=fixed_val_bc["outflow"]["target_u"],
                target_v=fixed_val_bc["outflow"]["target_v"],
                target_T=fixed_val_bc["outflow"]["target_T"],
                target_nut=fixed_val_bc["outflow"]["target_nut"],
            ).detach().cpu().item()
        )
        # Consistent cross-experiment aerodynamic validation loss + objective loss
        aero_val_mse = mse_u + mse_v + mse_p
        obj_val_loss = (
            cfg.wall_bc_weight * l_wall
            + cfg.inflow_bc_weight * l_inf
            + cfg.outflow_bc_weight * l_out
            + cfg.data_weight * l_data_train_eq
        )
        return {
            "val_aero_mse": aero_val_mse,
            "val_u_mse": mse_u,
            "val_v_mse": mse_v,
            "val_p_mse": mse_p,
            "val_wall_bc": l_wall,
            "val_inflow_bc": l_inf,
            "val_outflow_bc": l_out,
            "val_data_loss": l_data_train_eq,
            "val_total_loss": obj_val_loss,
            # Composite monitor prioritizing aerodynamic fidelity + wall BC satisfaction
            "val_monitor_loss": aero_val_mse + 0.25 * (l_wall + l_inf + l_out),
        }

    best_ckpt_path = ckpt_dir / "best_val_model.pt"
    final_ckpt_path = ckpt_dir / "final_model.pt"
    metrics_jsonl_path = exp_dir / "metrics.jsonl"

    init_val = _val_physical_monitor()
    early_stopper.update(step=0, metric_value=init_val["val_monitor_loss"])
    save_pilot_checkpoint(
        best_ckpt_path,
        model=model,
        optimizer=optimizer,
        epoch=0,
        metrics=init_val,
        experiment_id=cfg.experiment_id,
        label="best_val",
    )

    epoch_rows: List[Dict[str, Any]] = []
    stopped_early = False
    stop_reason: Optional[str] = None
    last_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        accum: Dict[str, List[float]] = {
            k: [] for k in ("total_loss", "continuity", "momentum_x", "momentum_y", "energy", "wall_bc", "inflow_bc", "outflow_bc", "data")
        }
        g_norms: List[float] = []

        for step_idx in range(cfg.steps_per_epoch):
            if train_data_sampler is not None:
                tr_data = train_data_sampler.sample(cfg.train_data_batch_size)
            else:
                tr_data = data_provider.sample_interior_batch("train", requires_grad_coords=False)

            tr_col = colloc_sampler.sample(n_points=cfg.collocation_batch_size, dtype=torch.float64, requires_grad_coords=True)
            tr_bc = data_provider.sample_boundary_batches("train", requires_grad_coords=True)

            optimizer.zero_grad(set_to_none=True)
            pred_col = model(tr_col["coords_nd"], wall_dist_nd=tr_col["wall_dist_nd"])
            pde_l = loss_fn.pde_losses(tr_col["coords_nd"], pred_col)
            pred_w = model(tr_bc["wall"]["coords_nd"], wall_dist_nd=torch.zeros_like(tr_bc["wall"]["coords_nd"][:, :1]))
            l_wall = loss_fn.wall_bc_loss(tr_bc["wall"]["coords_nd"], pred_w, tr_bc["wall"]["outward_normals"])
            l_inf = loss_fn.inflow_bc_loss(model(tr_bc["inflow"]["coords_nd"]))
            l_out = loss_fn.outflow_bc_loss(
                tr_bc["outflow"]["coords_nd"],
                model(tr_bc["outflow"]["coords_nd"]),
                tr_bc["outflow"]["outward_normals"],
                target_p=tr_bc["outflow"]["target_p"],
                target_u=tr_bc["outflow"]["target_u"],
                target_v=tr_bc["outflow"]["target_v"],
                target_T=tr_bc["outflow"]["target_T"],
                target_nut=tr_bc["outflow"]["target_nut"],
            )
            l_data = loss_fn.data_loss(
                model(tr_data["coords_nd"], wall_dist_nd=tr_data["wall_dist_star"]),
                tr_data,
                field_scales=field_scales,
            )
            comps = {**pde_l, "wall_bc": l_wall, "inflow_bc": l_inf, "outflow_bc": l_out, "data": l_data}
            total = loss_fn.total_loss(comps)

            try:
                scalars = check_losses_finite({**comps, "total_loss": total})
            except FloatingPointError as exc:
                stopped_early = True
                stop_reason = f"Epoch {epoch} step {step_idx}: non-finite loss ({exc})"
                break

            if scalars["total_loss"] > cfg.severe_loss_threshold:
                stopped_early = True
                stop_reason = f"Epoch {epoch} step {step_idx}: severe instability (loss={scalars['total_loss']:.2e})"
                break

            if step_idx == 0:
                oc_check = tr_bc["outflow"]["coords_nd"].detach().clone().requires_grad_(True)
                verify_outflow_nan_masking(oc_check, model, loss_fn, tr_bc["outflow"])

            total.backward()
            try:
                g_info = inspect_gradients(model, grad_clip_cfg, apply_dry_clip=True)
            except FloatingPointError as exc:
                optimizer.zero_grad(set_to_none=True)
                stopped_early = True
                stop_reason = f"Epoch {epoch} step {step_idx}: non-finite gradient ({exc})"
                break

            optimizer.step()
            p_fin = check_parameters_finite(model)
            if not p_fin["all_finite"]:
                stopped_early = True
                stop_reason = f"Epoch {epoch} step {step_idx}: non-finite params {p_fin['nonfinite_parameters']}"
                break

            for k in accum:
                accum[k].append(scalars[k])
            g_norms.append(g_info["total_norm_before_clip"])

        if stopped_early:
            break

        val_mon = _val_physical_monitor()
        lr_before = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_mon["val_monitor_loss"])
            else:
                scheduler.step()
        lr_after = float(optimizer.param_groups[0]["lr"])

        es = early_stopper.update(step=epoch, metric_value=val_mon["val_monitor_loss"])
        if es["improved"]:
            save_pilot_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=val_mon,
                experiment_id=cfg.experiment_id,
                label="best_val",
            )

        dur_s = float(time.perf_counter() - ep_t0)
        row = {
            "epoch": epoch,
            "duration_s": dur_s,
            "lr": lr_before,
            "lr_after": lr_after,
            **{f"train_{k}": float(np.mean(v)) for k, v in accum.items()},
            **val_mon,
            "grad_norm_mean": float(np.mean(g_norms)),
            "grad_norm_max": float(np.max(g_norms)),
            "val_improved": es["improved"],
        }
        epoch_rows.append(row)
        last_epoch = epoch

        with open(metrics_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **row}) + "\n")

        if es["should_stop"] and epoch < cfg.epochs:
            stopped_early = True
            stop_reason = f"Early stopping patience ({cfg.early_stopping_patience}) reached at epoch {epoch}"
            break

    save_pilot_checkpoint(
        final_ckpt_path,
        model=model,
        optimizer=optimizer,
        epoch=last_epoch,
        metrics=epoch_rows[-1] if epoch_rows else init_val,
        experiment_id=cfg.experiment_id,
        label="final",
    )

    if epoch_rows:
        csv_path = exp_dir / "epoch_metrics.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
            writer.writeheader()
            writer.writerows(epoch_rows)

    # Load best validation checkpoint for final FULL validation evaluation (N=39,290)
    best_payload = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    eval_model = Stage1BaselinePINN(cfg.model, ref=sealed_bundle.ref).to(device="cpu", dtype=torch.float64)
    eval_model.load_state_dict(best_payload["model_state_dict"], strict=True)
    eval_model.eval()
    for p in eval_model.parameters():
        p.requires_grad_(False)

    val_full_metrics = evaluate_full_validation_partition(eval_model, sealed_bundle, eval_residuals=True)

    summary = {
        "experiment_id": cfg.experiment_id,
        "stage_label": cfg.stage_label,
        "description": cfg.description,
        "runtime_s": float(time.perf_counter() - t_start),
        "epochs_completed": last_epoch,
        "planned_epochs": cfg.epochs,
        "steps_per_epoch": cfg.steps_per_epoch,
        "total_optimizer_steps": last_epoch * cfg.steps_per_epoch,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "best_val_epoch": early_stopper.best_step,
        "best_val_monitor_loss": early_stopper.best_value,
        "config": cfg.to_serializable_dict(),
        "seed_info": seed_info,
        "checkpoints": {
            "best_val_path": str(best_ckpt_path),
            "best_val_sha256": compute_file_sha256(best_ckpt_path),
            "best_val_weights_sha256": compute_model_weights_sha256(eval_model),
            "final_path": str(final_ckpt_path),
            "final_sha256": compute_file_sha256(final_ckpt_path),
        },
        "validation_metrics": val_full_metrics,
        "epoch_history": epoch_rows,
        "test_partition_accessed": False,
    }
    with open(exp_dir / "validation_summary.json", "x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def generate_task19_validation_plots(
    experiment_summaries: List[Mapping[str, Any]],
    best_model: Stage1BaselinePINN,
    sealed_bundle: SealedTestBundleProxy,
    *,
    fig_dir: Path = TASK19_ROOT / "figures",
) -> Dict[str, str]:
    """Generate publication-quality validation-only comparison plots (zero test data)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    # 1. Validation loss trajectories across experiments
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180, constrained_layout=True)
    for exp in experiment_summaries:
        hist = exp["epoch_history"]
        if not hist:
            continue
        eps = [r["epoch"] for r in hist]
        axes[0].plot(eps, [r["val_aero_mse"] for r in hist], marker="o", linewidth=1.8, label=exp["experiment_id"])
        axes[1].plot(eps, [r["val_wall_bc"] for r in hist], marker="s", linewidth=1.8, label=exp["experiment_id"])
    axes[0].set_title("Validation Aerodynamic MSE (u* + v* + p'*)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Unweighted Dimensionless MSE")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Wall BC Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Wall BC Loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    p1 = fig_dir / "01_validation_learning_curves.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved["01_validation_learning_curves"] = str(p1)

    # 2. Bar comparison of physical MAE / RMSE on full validation partition
    labels = [e["stage_label"] for e in experiment_summaries]
    u_mae = [e["validation_metrics"]["x_velocity_ms"]["mae"] for e in experiment_summaries]
    v_mae = [e["validation_metrics"]["y_velocity_ms"]["mae"] for e in experiment_summaries]
    cp_mae = [e["validation_metrics"]["pressure_coefficient_cp"]["mae"] for e in experiment_summaries]
    p_mae = [e["validation_metrics"]["pressure_static_pa"]["mae"] for e in experiment_summaries]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=180, constrained_layout=True)
    x_pos = np.arange(len(labels))
    for ax, vals, title, ylabel, col in [
        (axes[0, 0], u_mae, "Validation X-Velocity MAE [m/s]", "MAE [m/s]", "#1f77b4"),
        (axes[0, 1], v_mae, "Validation Y-Velocity MAE [m/s]", "MAE [m/s]", "#2ca02c"),
        (axes[1, 0], cp_mae, "Validation Cp MAE [-]", "MAE [-]", "#ff7f0e"),
        (axes[1, 1], p_mae, "Validation Static Pressure MAE [Pa]", "MAE [Pa]", "#d62728"),
    ]:
        ax.bar(x_pos, vals, color=col, alpha=0.88, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Task 19 Controlled Validation Comparison (Full Val Partition, N=39,290; Test Sealed)", fontweight="bold")
    p2 = fig_dir / "02_experiment_metric_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved["02_experiment_metric_comparison"] = str(p2)

    # 3. Best Task 19 model vs CFD on isolated validation partition (u, v, p, Cp + wake slice)
    val_tensors = sealed_bundle.get_interior_tensors("val", dtype=torch.float64, requires_grad_coords=False)
    val_df = sealed_bundle.get_split_dataframe("val")
    pred = evaluate_model_predictions_batched(
        best_model, val_tensors["coords_nd"], val_tensors["wall_dist_star"], ref=sealed_bundle.ref
    )
    cfd_p = val_df["p"].to_numpy(dtype=np.float64)
    cfd_u = val_df["u"].to_numpy(dtype=np.float64)
    cfd_v = val_df["v"].to_numpy(dtype=np.float64)
    cfd_cp = compute_pressure_coefficient(cfd_p, ref=sealed_bundle.ref)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(cfd_p), size=min(10000, len(cfd_p)), replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.5), dpi=180, constrained_layout=True)
    for ax, ref_a, prd_a, title, unit in [
        (axes[0, 0], cfd_u[idx], pred["u"][idx], "Val X-Velocity u: CFD vs Best Task 19 Model", "m/s"),
        (axes[0, 1], cfd_v[idx], pred["v"][idx], "Val Y-Velocity v: CFD vs Best Task 19 Model", "m/s"),
        (axes[1, 0], cfd_p[idx], pred["p"][idx], "Val Static Pressure p: CFD vs Best Task 19 Model", "Pa"),
        (axes[1, 1], cfd_cp[idx], pred["cp"][idx], "Val Cp: CFD vs Best Task 19 Model", "-"),
    ]:
        ax.scatter(ref_a, prd_a, s=4, alpha=0.35, color="#1f77b4")
        lo, hi = float(min(ref_a.min(), prd_a.min())), float(max(ref_a.max(), prd_a.max()))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.4, label="Ideal y = x")
        ax.set_title(title)
        ax.set_xlabel(f"CFD [{unit}]")
        ax.set_ylabel(f"Predicted [{unit}]")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Validation Partition Scatter (N=39,290; Zero Test Data Accessed)", fontweight="bold")
    p3 = fig_dir / "03_best_model_val_scatter_and_cp.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved["03_best_model_val_scatter_and_cp"] = str(p3)

    # 4. Validation wake & residual comparison across experiments
    val_mask = sealed_bundle.split_result.labels == SPLIT_IDS["val"]
    val_regimes = sealed_bundle.split_result.regime_labels[val_mask]
    wake_m = val_regimes == "wake_region"
    if np.any(wake_m):
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180, constrained_layout=True)
        w_u_cfd = cfd_u[wake_m]
        w_u_pred = pred["u"][wake_m]
        axes[0].hist(w_u_cfd, bins=50, alpha=0.55, label="CFD Wake u [m/s]", color="#1f77b4")
        axes[0].hist(w_u_pred, bins=50, alpha=0.55, label="Best Task 19 Pred Wake u [m/s]", color="#ff7f0e")
        axes[0].set_title(f"Validation Wake X-Velocity Distribution (N_wake={int(np.sum(wake_m)):,})")
        axes[0].set_xlabel("u [m/s]")
        axes[0].set_ylabel("Cell Count")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        cont_med = [e["validation_metrics"]["physics_residuals"]["continuity"]["median_abs"] for e in experiment_summaries]
        momx_med = [e["validation_metrics"]["physics_residuals"]["momentum_x"]["median_abs"] for e in experiment_summaries]
        ener_med = [e["validation_metrics"]["physics_residuals"]["energy"]["median_abs"] for e in experiment_summaries]
        w = 0.25
        axes[1].bar(x_pos - w, cont_med, width=w, label="Continuity")
        axes[1].bar(x_pos, momx_med, width=w, label="X-Momentum")
        axes[1].bar(x_pos + w, ener_med, width=w, label="Energy [Provisional]")
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        axes[1].set_yscale("log")
        axes[1].set_title("Validation Median Absolute Physics Residuals")
        axes[1].set_ylabel("Median |Residual|")
        axes[1].grid(True, axis="y", alpha=0.3)
        axes[1].legend(fontsize=8)

        p4 = fig_dir / "04_val_wake_and_physics_residuals.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved["04_val_wake_and_physics_residuals"] = str(p4)

    return saved
