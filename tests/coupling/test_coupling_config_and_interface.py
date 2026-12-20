"""Unit tests for M5 coupling configuration, normal orientation, and M3 interface sampling."""

from __future__ import annotations

import math

import pytest
import torch

from src.coupling import (
    CouplingConfig,
    CouplingLossWeights,
    CouplingScalesConfig,
    build_interface_from_tensors,
    orient_normals_solid_to_fluid,
    sample_interface_batch,
    sample_interface_from_geometry,
    validate_unit_normals,
    verify_opposing_normals,
)
from src.geometry.surface_zones import identify_surface_zones
from src.geometry.synthetic_blade import generate_synthetic_blade_mesh


def test_coupling_config_rejects_invalid_and_non_finite_values() -> None:
    with pytest.raises(ValueError):
        CouplingScalesConfig(delta_T_ref_K=0.0)
    with pytest.raises(ValueError):
        CouplingScalesConfig(q_ref_W_m2=-10.0)
    with pytest.raises(ValueError):
        CouplingScalesConfig(length_scale_m=float("nan"))
    with pytest.raises(ValueError):
        CouplingScalesConfig(opposing_dot_max=0.1)
    with pytest.raises(ValueError):
        CouplingLossWeights(temperature=-0.5)
    with pytest.raises(ValueError):
        CouplingLossWeights(heat_flux=float("inf"))
    with pytest.raises(ValueError):
        CouplingConfig(spatial_dim=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CouplingConfig(dtype="float16")  # type: ignore[arg-type]


def test_unit_normal_validation_and_opposing_normal_checks() -> None:
    n_solid = torch.tensor([[0.0, 0.0, 1.0], [1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0]], dtype=torch.float64)
    n_fluid_out = -n_solid

    assert torch.allclose(validate_unit_normals(n_solid), n_solid)
    assert torch.allclose(
        orient_normals_solid_to_fluid(n_fluid_out, normal_convention="fluid_outward_opposing"),
        n_solid,
    )

    aligned = verify_opposing_normals(n_fluid_out, n_solid)
    assert aligned["aligned"] is True
    assert aligned["max_dot"] == pytest.approx(-1.0, abs=1e-12)

    # Same-direction normals must be rejected strictly
    with pytest.raises(ValueError, match="not consistently opposing"):
        verify_opposing_normals(n_solid, n_solid)

    # Non-unit normal rejected
    with pytest.raises(ValueError, match="not unit vectors"):
        validate_unit_normals(torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64))

    # Zero normal rejected
    with pytest.raises(ValueError, match="Zero-length"):
        validate_unit_normals(torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64))

    # NaN normal rejected
    with pytest.raises(ValueError, match="Non-finite"):
        validate_unit_normals(torch.tensor([[0.0, math.nan, 1.0]], dtype=torch.float64))


def test_interface_sampling_from_m3_synthetic_blade_preserves_provenance() -> None:
    mesh = generate_synthetic_blade_mesh()
    zones = identify_surface_zones(mesh)

    iface = sample_interface_from_geometry(
        mesh,
        zones,
        n_points=64,
        seed=42,
        target_zones=("suction_side", "pressure_side"),
        time_s=0.5,
    )
    assert iface.n_points == 64
    assert iface.spatial_dim == 3
    assert iface.has_time is True
    assert iface.coords.shape == (64, 4)
    assert iface.normals.shape == (64, 3)
    assert iface.coords.dtype == torch.float64
    assert iface.coords.requires_grad is True
    assert iface.is_synthetic is True
    assert "synthetic_twisted_blade_demo_v1" in iface.provenance
    assert set(iface.zone_labels or ()).issubset({"suction_side", "pressure_side"})

    batch = sample_interface_batch(iface, batch_size=16, seed=7)
    assert batch.n_points == 16
    assert batch.coords.requires_grad is True


def test_build_interface_rejects_mismatched_shapes() -> None:
    coords = torch.zeros((5, 3), dtype=torch.float64)
    normals = torch.tensor([[0.0, 0.0, 1.0]] * 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="Mismatch between coords count"):
        build_interface_from_tensors(coords, normals, spatial_dim=3)
