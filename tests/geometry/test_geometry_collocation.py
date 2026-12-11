"""Tests for deterministic geometry collocation sampling, surface/volume distinction, vis & Thermal PINN compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.geometry.collocation import (
    GeometryThermalAdapter,
    sample_blade_zone_suite,
    sample_surface_collocation,
    sample_volume_interior_collocation,
)
from src.geometry.surface_zones import identify_surface_zones
from src.geometry.synthetic_blade import (
    create_synthetic_tetrahedral_box_mesh,
    generate_synthetic_blade_mesh,
)
from src.geometry.visualization import generate_geometry_figures
from src.thermal.config import ThermalDomainConfig, ThermalModelConfig
from src.thermal.models.thermal_pinn import ThermalConductionPINN


def test_surface_collocation_determinism_and_strict_volume_rejection_on_surface_mesh() -> None:
    blade = generate_synthetic_blade_mesh()
    zones = identify_surface_zones(blade)

    s1 = sample_surface_collocation(blade, zones, n_points=128, seed=42)
    s2 = sample_surface_collocation(blade, zones, n_points=128, seed=42)
    assert np.array_equal(s1["coords_xyz"], s2["coords_xyz"])
    assert s1["metadata"]["classification"] == "surface"
    assert s1["coords_xyz"].shape == (128, 3)

    le = sample_surface_collocation(blade, zones, n_points=64, seed=10, target_zones=("leading_edge",))
    assert set(le["zone_labels"].tolist()) == {"leading_edge"}

    # Surface-only mesh must strictly forbid fake interior volume collocation sampling
    with pytest.raises(ValueError, match="surface-only"):
        sample_volume_interior_collocation(blade, n_points=64, seed=42)


def test_genuine_volumetric_collocation_and_thermal_pinn_adapter_compatibility() -> None:
    tet_box = create_synthetic_tetrahedral_box_mesh(nx=3, ny=3, nz=3)
    vol_pts = sample_volume_interior_collocation(tet_box, n_points=150, seed=7)
    assert vol_pts["metadata"]["classification"] == "volume_interior"
    pts = vol_pts["coords_xyz"]
    assert np.all((pts >= 0.0) & (pts <= 1.0))

    # Adapter feeds clean (N, 4) float64 tensor directly into unmodified M2 ThermalConductionPINN
    adapter = GeometryThermalAdapter(tet_box)
    t_vals = np.linspace(0.0, 1.0, len(pts))
    adapted = adapter.to_thermal_spatiotemporal_tensor(vol_pts, t_values=t_vals, dtype=torch.float64)
    coords_xyzt = adapted["coords_xyzt"]
    assert coords_xyzt.shape == (150, 4)
    assert coords_xyzt.dtype == torch.float64
    assert coords_xyzt.requires_grad is True

    thermal_model = ThermalConductionPINN(
        ThermalModelConfig(hidden_width=16, hidden_depth=2, dtype="float64"),
        ThermalDomainConfig(),
    )
    out_T = thermal_model(coords_xyzt)
    assert out_T.shape == (150, 1)
    assert torch.all(torch.isfinite(out_T))


def test_geometry_visualization_suite_generates_all_8_figures(tmp_path: Path) -> None:
    blade = generate_synthetic_blade_mesh()
    zones = identify_surface_zones(blade)
    suite = sample_blade_zone_suite(blade, zones, seed=42, n_general=120, n_le=60, n_te=60, n_root_tip=60)
    figs = generate_geometry_figures(blade, zones, suite, out_dir=tmp_path / "figs")
    assert len(figs) == 8
    for path_str in figs.values():
        p = Path(path_str)
        assert p.exists()
        assert p.stat().st_size > 10000
