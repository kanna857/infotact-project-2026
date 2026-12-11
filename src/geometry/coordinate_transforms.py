"""Reversible 3D coordinate transformations, rigid frames, blade coordinates, and normalization.

Coordinate Conventions:
- Global Cartesian (X, Y, Z) in source mesh units.
- Local Blade Frame: spanwise coordinate along blade axis, chordwise coordinate along local
  chord line (un-twisted if specified), thickness normal perpendicular to camber chord.
- Normalized Reference Domain: affine box mapping onto [-1, 1]^3 or [0, 1]^3.
All transforms implement exact analytical `.forward(pts)` and `.inverse(pts)` in float64.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal, Optional, Tuple

import numpy as np

from src.geometry.mesh_loader import MeshData


def rotation_matrix_xyz(rx_rad: float, ry_rad: float, rz_rad: float) -> np.ndarray:
    """Construct exact right-handed 3x3 rotation matrix R = Rz @ Ry @ Rx."""
    cx, sx = math.cos(rx_rad), math.sin(rx_rad)
    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


@dataclass(frozen=True)
class RigidTransform3D:
    """Reversible 3D rigid + isotropic/anisotropic scaling transform: y = s * (R @ x) + t."""

    rotation: np.ndarray  # (3, 3) orthonormal
    translation: np.ndarray  # (3,)
    scale: np.ndarray  # (3,) strictly positive

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=np.float64)
        t = np.asarray(self.translation, dtype=np.float64).reshape(3)
        s = np.asarray(self.scale, dtype=np.float64).reshape(3)
        if r.shape != (3, 3):
            raise ValueError(f"Expected 3x3 rotation matrix, got {r.shape}")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-12):
            raise ValueError("Rotation matrix is not orthonormal.")
        if np.any(s <= 0.0):
            raise ValueError("Scale factors must be strictly positive.")
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)
        object.__setattr__(self, "scale", s)

    def forward(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        return (arr @ self.rotation.T) * self.scale[None, :] + self.translation[None, :]

    def inverse(self, pts_transformed: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_transformed, dtype=np.float64)
        unscaled = (arr - self.translation[None, :]) / self.scale[None, :]
        return unscaled @ self.rotation  # R^-1 = R^T for orthonormal R


@dataclass(frozen=True)
class DomainNormalization3D:
    """Reversible affine box normalization from physical bounds onto [0, 1]^3 or [-1, 1]^3."""

    bmin: np.ndarray
    bmax: np.ndarray
    target_range: Literal["unit_zero_one", "symmetric_minus_one_one"] = "symmetric_minus_one_one"

    def __post_init__(self) -> None:
        lo = np.asarray(self.bmin, dtype=np.float64).reshape(3)
        hi = np.asarray(self.bmax, dtype=np.float64).reshape(3)
        if np.any(hi <= lo):
            raise ValueError("Upper bounding box coordinates must exceed lower coordinates.")
        object.__setattr__(self, "bmin", lo)
        object.__setattr__(self, "bmax", hi)

    @classmethod
    def from_mesh(
        cls,
        mesh: MeshData,
        target_range: Literal["unit_zero_one", "symmetric_minus_one_one"] = "symmetric_minus_one_one",
    ) -> "DomainNormalization3D":
        return cls(mesh.vertices.min(axis=0), mesh.vertices.max(axis=0), target_range=target_range)

    def forward(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        unit = (arr - self.bmin[None, :]) / (self.bmax - self.bmin)[None, :]
        if self.target_range == "unit_zero_one":
            return unit
        return 2.0 * unit - 1.0

    def inverse(self, pts_norm: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_norm, dtype=np.float64)
        unit = arr if self.target_range == "unit_zero_one" else 0.5 * (arr + 1.0)
        return self.bmin[None, :] + unit * (self.bmax - self.bmin)[None, :]


def cartesian_to_blade_coords(
    pts_xyz: np.ndarray,
    *,
    span_axis: int = 1,
    chord_axis: int = 0,
    chord_origin: float = 0.0,
    chord_length: float = 1.0,
    span_origin: float = 0.0,
    span_length: float = 1.0,
) -> np.ndarray:
    """Map global (x, y, z) to blade coordinates (s_norm, c_norm, n_norm) with explicit axes."""
    if span_axis == chord_axis or span_axis not in (0, 1, 2) or chord_axis not in (0, 1, 2):
        raise ValueError("Invalid distinct span_axis/chord_axis.")
    normal_axis = ({0, 1, 2} - {span_axis, chord_axis}).pop()
    arr = np.asarray(pts_xyz, dtype=np.float64)
    s_norm = (arr[:, span_axis] - span_origin) / span_length
    c_norm = (arr[:, chord_axis] - chord_origin) / chord_length
    n_norm = arr[:, normal_axis] / chord_length
    return np.column_stack([s_norm, c_norm, n_norm])


def blade_to_cartesian_coords(
    pts_scn: np.ndarray,
    *,
    span_axis: int = 1,
    chord_axis: int = 0,
    chord_origin: float = 0.0,
    chord_length: float = 1.0,
    span_origin: float = 0.0,
    span_length: float = 1.0,
) -> np.ndarray:
    """Exact inverse mapping from blade coordinates (s_norm, c_norm, n_norm) back to (x, y, z)."""
    normal_axis = ({0, 1, 2} - {span_axis, chord_axis}).pop()
    arr = np.asarray(pts_scn, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    out[:, span_axis] = span_origin + arr[:, 0] * span_length
    out[:, chord_axis] = chord_origin + arr[:, 1] * chord_length
    out[:, normal_axis] = arr[:, 2] * chord_length
    return out


def apply_transform_to_mesh(
    mesh: MeshData,
    transform: RigidTransform3D | DomainNormalization3D,
    *,
    new_units: Optional[str] = None,
    suffix: str = "transformed",
) -> MeshData:
    """Return a NEW transformed MeshData copy preserving original source mesh untouched."""
    new_verts = transform.forward(mesh.vertices)
    return replace(
        mesh,
        vertices=new_verts,
        geometry_id=f"{mesh.geometry_id}_{suffix}",
        units=new_units if new_units is not None else mesh.units,
    )
