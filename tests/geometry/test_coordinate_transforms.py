"""Tests for reversible 3D coordinate transformations and round-trip accuracy."""

from __future__ import annotations

import numpy as np

from src.geometry.coordinate_transforms import (
    DomainNormalization3D,
    RigidTransform3D,
    apply_transform_to_mesh,
    blade_to_cartesian_coords,
    cartesian_to_blade_coords,
    rotation_matrix_xyz,
)
from src.geometry.synthetic_blade import generate_synthetic_blade_mesh


def test_rigid_transform_round_trip_precision() -> None:
    rng = np.random.default_rng(42)
    pts = rng.uniform(-5.0, 5.0, size=(200, 3))
    rot = rotation_matrix_xyz(0.35, -0.72, 1.15)
    tf = RigidTransform3D(
        rotation=rot,
        translation=np.array([1.25, -2.5, 0.75]),
        scale=np.array([2.0, 0.5, 1.5]),
    )
    transformed = tf.forward(pts)
    recovered = tf.inverse(transformed)
    assert np.allclose(pts, recovered, rtol=1e-13, atol=1e-13)


def test_domain_normalization_and_blade_coords_round_trip() -> None:
    blade = generate_synthetic_blade_mesh()
    for mode in ("unit_zero_one", "symmetric_minus_one_one"):
        norm_tf = DomainNormalization3D.from_mesh(blade, target_range=mode)
        fwd = norm_tf.forward(blade.vertices)
        lo, hi = (0.0, 1.0) if mode == "unit_zero_one" else (-1.0, 1.0)
        assert float(fwd.min()) >= lo - 1e-14
        assert float(fwd.max()) <= hi + 1e-14
        inv = norm_tf.inverse(fwd)
        assert np.allclose(blade.vertices, inv, rtol=1e-13, atol=1e-13)

        norm_mesh = apply_transform_to_mesh(blade, norm_tf, new_units="normalized", suffix=mode)
        assert norm_mesh.units == "normalized"
        assert blade.units != "normalized"  # original untouched

    blade_coords = cartesian_to_blade_coords(
        blade.vertices, span_axis=1, chord_axis=0, chord_origin=-0.35, chord_length=1.0, span_origin=0.0, span_length=2.5
    )
    cart_back = blade_to_cartesian_coords(
        blade_coords, span_axis=1, chord_axis=0, chord_origin=-0.35, chord_length=1.0, span_origin=0.0, span_length=2.5
    )
    assert np.allclose(blade.vertices, cart_back, rtol=1e-13, atol=1e-13)
