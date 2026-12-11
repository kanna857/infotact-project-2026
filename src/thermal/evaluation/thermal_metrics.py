"""Thermal validation metrics and controlled smoke-test runner (isolated from aerodynamics)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import torch

from src.thermal.config import (
    DEEPXDE_AVAILABLE,
    DEEPXDE_STATUS,
    ThermalDomainConfig,
    ThermalLossWeights,
    ThermalModelConfig,
    ThermalSmokeTestConfig,
    set_thermal_seed,
)
from src.thermal.data.collocation import sample_thermal_collocation
from src.thermal.data.synthetic_benchmarks import SeparableTransientBenchmark
from src.thermal.models.thermal_pinn import ThermalConductionPINN
from src.thermal.physics.boundary_conditions import (
    dirichlet_bc_residual,
    neumann_bc_residual,
    robin_bc_residual,
)
from src.thermal.physics.heat_equation import heat_conduction_residual
from src.thermal.physics.initial_conditions import initial_condition_residual
from src.thermal.physics.material_properties import ThermalMaterialConfig, synthetic_benchmark_material


def compute_temperature_error_metrics(
    T_pred: np.ndarray,
    T_ref: np.ndarray,
    *,
    T_ref_baseline_K: float = 300.0,
) -> Dict[str, float]:
    """Compute MAE, RMSE, relative L2 (total & perturbation), and max abs error in Kelvin."""
    p = np.asarray(T_pred, dtype=np.float64).reshape(-1)
    r = np.asarray(T_ref, dtype=np.float64).reshape(-1)
    err = p - r
    abs_err = np.abs(err)
    pert_r = r - float(T_ref_baseline_K)
    pert_norm = float(np.linalg.norm(pert_r))
    return {
        "n_samples": int(r.size),
        "mae_K": float(np.mean(abs_err)),
        "rmse_K": float(np.sqrt(np.mean(err * err))),
        "max_abs_K": float(np.max(abs_err)),
        "relative_l2_total": float(np.linalg.norm(err) / max(float(np.linalg.norm(r)), 1e-12)),
        "relative_l2_perturbation": float(np.linalg.norm(err) / max(pert_norm, 1e-12)),
    }


def summarize_thermal_residual(residual_arr: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(residual_arr, dtype=np.float64).reshape(-1)
    abs_arr = np.abs(arr)
    return {
        "mean_abs": float(np.mean(abs_arr)),
        "median_abs": float(np.median(abs_arr)),
        "p95_abs": float(np.percentile(abs_arr, 95.0)),
        "max_abs": float(np.max(abs_arr)),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
    }


def run_thermal_smoke_test(
    smoke_cfg: ThermalSmokeTestConfig = ThermalSmokeTestConfig(),
    model_cfg: ThermalModelConfig = ThermalModelConfig(),
    domain_cfg: ThermalDomainConfig = ThermalDomainConfig(),
    loss_weights: ThermalLossWeights = ThermalLossWeights(),
    material: ThermalMaterialConfig | None = None,
) -> Dict[str, Any]:
    """Run a brief 5-step smoke test on the synthetic separable benchmark (isolated outputs)."""
    t0 = time.perf_counter()
    set_thermal_seed(smoke_cfg.seed, deterministic=True, warn_only=True)
    mat = material if material is not None else synthetic_benchmark_material()
    benchmark = SeparableTransientBenchmark(domain=domain_cfg, material=mat, amplitude_K=10.0)

    out_dir = Path(smoke_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "thermal_smoke_checkpoint.pt"

    dtype = model_cfg.torch_dtype
    model = ThermalConductionPINN(model_cfg=model_cfg, domain_cfg=domain_cfg).to(dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=smoke_cfg.lr)

    batch = sample_thermal_collocation(
        domain=domain_cfg,
        n_interior=smoke_cfg.n_interior,
        n_initial=smoke_cfg.n_initial,
        n_per_face=smoke_cfg.n_boundary_per_face,
        seed=smoke_cfg.seed,
        dtype=dtype,
        requires_grad=True,
    )

    step_history: List[Dict[str, float]] = []
    h_robin_synth = 25.0  # Explicitly labeled synthetic benchmark Robin coeff

    for step in range(1, smoke_cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # 1. PDE residual loss on interior points
        T_int = model(batch["interior"])
        pde_out = heat_conduction_residual(batch["interior"], T_int, mat, domain_cfg)
        L_pde = pde_out["loss_pde"]

        # 2. Initial condition loss at t = t_min
        T_ic_pred = model(batch["initial"])
        T_ic_ref = benchmark.evaluate_torch(batch["initial"])["T"]
        L_initial = initial_condition_residual(
            T_ic_pred, T_ic_ref, delta_T_ref_K=domain_cfg.delta_T_ref_K
        )["loss_initial"]

        # 3. Separate face boundary losses exercising Dirichlet, Neumann, and Robin cleanly
        dir_losses, neu_losses, rob_losses = [], [], []
        for idx, (fname, fdata) in enumerate(batch["boundaries"].items()):
            f_coords = fdata["coords"]
            f_norm = fdata["outward_normals"]
            T_b_pred = model(f_coords)
            oracle = benchmark.evaluate_torch(f_coords)
            if idx < 2:
                dir_losses.append(
                    dirichlet_bc_residual(T_b_pred, oracle["T"], delta_T_ref_K=domain_cfg.delta_T_ref_K)[
                        "loss_dirichlet"
                    ]
                )
            elif idx < 4:
                q_exact = -mat.k_s * (
                    oracle["dT_dx"] * f_norm[:, 0]
                    + oracle["dT_dy"] * f_norm[:, 1]
                    + oracle["dT_dz"] * f_norm[:, 2]
                )
                neu_losses.append(
                    neumann_bc_residual(f_coords, T_b_pred, f_norm, mat, q_exact, domain_cfg)["loss_neumann"]
                )
            else:
                q_exact = -mat.k_s * (
                    oracle["dT_dx"] * f_norm[:, 0]
                    + oracle["dT_dy"] * f_norm[:, 1]
                    + oracle["dT_dz"] * f_norm[:, 2]
                )
                t_inf_exact = oracle["T"] - q_exact / h_robin_synth
                rob_losses.append(
                    robin_bc_residual(
                        f_coords,
                        T_b_pred,
                        f_norm,
                        mat,
                        h_conv=h_robin_synth,
                        T_infinity=t_inf_exact,
                        domain=domain_cfg,
                    )["loss_robin"]
                )

        L_dirichlet = sum(dir_losses) / len(dir_losses)
        L_neumann = sum(neu_losses) / len(neu_losses)
        L_robin = sum(rob_losses) / len(rob_losses)

        total_loss = (
            loss_weights.pde * L_pde
            + loss_weights.initial * L_initial
            + loss_weights.dirichlet * L_dirichlet
            + loss_weights.neumann * L_neumann
            + loss_weights.robin * L_robin
        )

        if not torch.isfinite(total_loss).all():
            raise FloatingPointError(f"Non-finite smoke-test total loss at step {step}: {total_loss.item()}")

        total_loss.backward()
        grad_norm_before = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=smoke_cfg.grad_clip_max_norm).cpu().item()
        )
        optimizer.step()

        step_history.append(
            {
                "step": step,
                "total_loss": float(total_loss.detach().cpu().item()),
                "L_pde": float(L_pde.detach().cpu().item()),
                "L_initial": float(L_initial.detach().cpu().item()),
                "L_dirichlet": float(L_dirichlet.detach().cpu().item()),
                "L_neumann": float(L_neumann.detach().cpu().item()),
                "L_robin": float(L_robin.detach().cpu().item()),
                "grad_norm": grad_norm_before,
            }
        )

    torch.save(
        {
            "purpose": "M2_thermal_smoke_test_only",
            "note": "Smoke-test only; does not establish predictive performance or turbine validation.",
            "model_state_dict": model.state_dict(),
            "step_history": step_history,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
        },
        ckpt_path,
    )

    summary = {
        "purpose": "M2_thermal_smoke_test_only",
        "runtime_s": float(time.perf_counter() - t0),
        "steps_completed": len(step_history),
        "deepxde_available": DEEPXDE_AVAILABLE,
        "deepxde_status": DEEPXDE_STATUS,
        "dtype": model_cfg.dtype,
        "checkpoint_path": str(ckpt_path),
        "initial_step": step_history[0],
        "final_step": step_history[-1],
        "step_history": step_history,
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
