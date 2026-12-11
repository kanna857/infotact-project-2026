"""Deterministic spatiotemporal collocation sampling for 3D transient heat conduction."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch

from src.thermal.config import ThermalDomainConfig


BOUNDARY_FACES: Tuple[str, ...] = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")

_FACE_NORMALS: Dict[str, Tuple[float, float, float]] = {
    "x_min": (-1.0, 0.0, 0.0),
    "x_max": (1.0, 0.0, 0.0),
    "y_min": (0.0, -1.0, 0.0),
    "y_max": (0.0, 1.0, 0.0),
    "z_min": (0.0, 0.0, -1.0),
    "z_max": (0.0, 0.0, 1.0),
}


def sample_thermal_collocation(
    domain: ThermalDomainConfig = ThermalDomainConfig(),
    *,
    n_interior: int = 512,
    n_initial: int = 256,
    n_per_face: int = 128,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
    requires_grad: bool = True,
) -> Dict[str, Any]:
    """Generate deterministic collocation tensors for interior, t=t_min IC, and all 6 box faces."""
    if n_interior < 1 or n_initial < 1 or n_per_face < 1:
        raise ValueError("All collocation sample counts must be >= 1.")

    rng = np.random.default_rng(int(seed))

    def _draw_box(n: int, *, fix_axis: int | None = None, fix_val: float | None = None) -> np.ndarray:
        pts = np.column_stack(
            [
                rng.uniform(domain.x_min, domain.x_max, size=n),
                rng.uniform(domain.y_min, domain.y_max, size=n),
                rng.uniform(domain.z_min, domain.z_max, size=n),
                rng.uniform(domain.t_min, domain.t_max, size=n),
            ]
        )
        if fix_axis is not None and fix_val is not None:
            pts[:, fix_axis] = float(fix_val)
        return pts

    interior_np = _draw_box(n_interior)
    initial_np = _draw_box(n_initial, fix_axis=3, fix_val=domain.t_min)

    face_spec = {
        "x_min": (0, domain.x_min),
        "x_max": (0, domain.x_max),
        "y_min": (1, domain.y_min),
        "y_max": (1, domain.y_max),
        "z_min": (2, domain.z_min),
        "z_max": (2, domain.z_max),
    }

    boundaries: Dict[str, Dict[str, torch.Tensor]] = {}
    coord_ranges: Dict[str, Dict[str, list[float]]] = {
        "interior": {
            "min": interior_np.min(axis=0).tolist(),
            "max": interior_np.max(axis=0).tolist(),
        },
        "initial": {
            "min": initial_np.min(axis=0).tolist(),
            "max": initial_np.max(axis=0).tolist(),
        },
    }

    for fname, (axis, val) in face_spec.items():
        b_np = _draw_box(n_per_face, fix_axis=axis, fix_val=val)
        n_vec = np.broadcast_to(np.asarray(_FACE_NORMALS[fname], dtype=np.float64), (n_per_face, 3)).copy()
        boundaries[fname] = {
            "coords": torch.tensor(b_np, dtype=dtype, requires_grad=requires_grad),
            "outward_normals": torch.tensor(n_vec, dtype=dtype),
        }
        coord_ranges[fname] = {"min": b_np.min(axis=0).tolist(), "max": b_np.max(axis=0).tolist()}

    return {
        "interior": torch.tensor(interior_np, dtype=dtype, requires_grad=requires_grad),
        "initial": torch.tensor(initial_np, dtype=dtype, requires_grad=requires_grad),
        "boundaries": boundaries,
        "metadata": {
            "seed": int(seed),
            "counts": {
                "interior": int(n_interior),
                "initial": int(n_initial),
                "per_face": int(n_per_face),
                "total_boundary": int(6 * n_per_face),
            },
            "coordinate_ranges": coord_ranges,
        },
    }
