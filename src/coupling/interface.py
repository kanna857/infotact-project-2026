"""Fluid-solid interface Gamma definition, normal alignment, and sampling helpers.

Canonical Normal Convention:
- `InterfacePoints.normals` always represent unit vectors pointing from SOLID into FLUID
  (`solid_to_fluid`, ||n||_2 = 1 within `normal_unit_tol`).
- If a caller supplies outward normals from the fluid domain (`n_fluid_outward`, pointing
  into the solid wall) and outward normals from the solid domain (`n_solid_outward`, pointing
  into the fluid), `verify_opposing_normals` checks `n_fluid_outward . n_solid_outward <= opposing_dot_max`
  before accepting the interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from src.coupling.config import validate_finite_tensor
from src.geometry.collocation import sample_surface_collocation
from src.geometry.mesh_loader import MeshData
from src.geometry.surface_zones import SurfaceZoneMap


def validate_unit_normals(
    normals: torch.Tensor,
    *,
    spatial_dim: int = 3,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Validate that `normals` has shape (N, spatial_dim), is finite, and has unit Euclidean length."""
    validate_finite_tensor("normals", normals)
    if normals.ndim != 2 or normals.shape[1] != spatial_dim:
        raise ValueError(f"Expected normals shape (N, {spatial_dim}), got {tuple(normals.shape)}.")
    if tol <= 0.0:
        raise ValueError("Normal unit-length tolerance must be > 0.")

    norms = torch.linalg.norm(normals, dim=-1)
    if torch.any(norms <= 1e-12):
        raise ValueError("Zero-length surface normal encountered on fluid-solid interface.")
    max_dev = float(torch.max(torch.abs(norms - 1.0)).detach().cpu().item())
    if max_dev > float(tol):
        raise ValueError(
            f"Interface normals are not unit vectors (max | ||n|| - 1 | = {max_dev:.3e} > tol={tol:.3e})."
        )
    return normals


def orient_normals_solid_to_fluid(
    normals: torch.Tensor,
    *,
    normal_convention: str = "solid_to_fluid",
    spatial_dim: int = 3,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Return canonical solid->fluid unit normals from either supported convention."""
    validated = validate_unit_normals(normals, spatial_dim=spatial_dim, tol=tol)
    if normal_convention == "solid_to_fluid":
        return validated
    if normal_convention == "fluid_outward_opposing":
        return -validated
    raise ValueError(
        f"Unsupported normal_convention={normal_convention!r}; "
        "expected 'solid_to_fluid' or 'fluid_outward_opposing'."
    )


def verify_opposing_normals(
    fluid_outward_normals: torch.Tensor,
    solid_outward_normals: torch.Tensor,
    *,
    spatial_dim: int = 3,
    unit_tol: float = 1e-6,
    opposing_dot_max: float = -0.95,
) -> Dict[str, Any]:
    """Verify that fluid-outward and solid-outward interface normals are unit and anti-parallel."""
    nf = validate_unit_normals(fluid_outward_normals, spatial_dim=spatial_dim, tol=unit_tol)
    ns = validate_unit_normals(solid_outward_normals, spatial_dim=spatial_dim, tol=unit_tol)
    if nf.shape != ns.shape:
        raise ValueError(
            f"Shape mismatch between fluid normals {tuple(nf.shape)} and solid normals {tuple(ns.shape)}."
        )
    dots = torch.sum(nf * ns, dim=-1)
    max_dot = float(torch.max(dots).detach().cpu().item())
    min_dot = float(torch.min(dots).detach().cpu().item())
    if max_dot > float(opposing_dot_max):
        raise ValueError(
            "Fluid and solid outward normals are not consistently opposing on interface Gamma: "
            f"max(n_fluid . n_solid) = {max_dot:.6f} > {opposing_dot_max:.6f}."
        )
    return {
        "aligned": True,
        "n_points": int(nf.shape[0]),
        "min_dot": min_dot,
        "max_dot": max_dot,
        "canonical_solid_to_fluid_normals": ns,
    }


@dataclass(frozen=True)
class InterfacePoints:
    """Validated discrete sample representation of fluid-solid interface Gamma."""

    coords: torch.Tensor
    normals: torch.Tensor
    spatial_dim: int
    zone_labels: Optional[Tuple[str, ...]] = None
    is_synthetic: bool = True
    provenance: str = "UNSPECIFIED"

    def __post_init__(self) -> None:
        validate_finite_tensor("coords", self.coords)
        if self.spatial_dim not in (2, 3):
            raise ValueError(f"spatial_dim must be 2 or 3, got {self.spatial_dim!r}.")
        if self.coords.ndim != 2 or self.coords.shape[1] < self.spatial_dim:
            raise ValueError(
                f"Expected coords shape (N, >= {self.spatial_dim}), got {tuple(self.coords.shape)}."
            )
        if self.coords.shape[1] not in (self.spatial_dim, self.spatial_dim + 1):
            raise ValueError(
                f"coords column count {self.coords.shape[1]} incompatible with spatial_dim={self.spatial_dim} "
                "(expected spatial_dim or spatial_dim + 1 with time)."
            )
        validate_unit_normals(self.normals, spatial_dim=self.spatial_dim)
        if self.normals.shape[0] != self.coords.shape[0]:
            raise ValueError(
                f"Mismatch between coords count ({self.coords.shape[0]}) and normals ({self.normals.shape[0]})."
            )
        if self.zone_labels is not None and len(self.zone_labels) != self.coords.shape[0]:
            raise ValueError("zone_labels length must match interface point count.")

    @property
    def n_points(self) -> int:
        return int(self.coords.shape[0])

    @property
    def has_time(self) -> bool:
        return int(self.coords.shape[1]) == self.spatial_dim + 1

    def with_requires_grad(self, requires_grad: bool = True) -> "InterfacePoints":
        coords = self.coords.detach().clone().requires_grad_(requires_grad)
        return InterfacePoints(
            coords=coords,
            normals=self.normals.detach().clone(),
            spatial_dim=self.spatial_dim,
            zone_labels=self.zone_labels,
            is_synthetic=self.is_synthetic,
            provenance=self.provenance,
        )


def build_interface_from_tensors(
    coords: torch.Tensor,
    normals: torch.Tensor,
    *,
    spatial_dim: int = 3,
    normal_convention: str = "solid_to_fluid",
    unit_tol: float = 1e-6,
    zone_labels: Optional[Sequence[str]] = None,
    is_synthetic: bool = True,
    provenance: str = "ANALYTICAL_OR_CONFIGURED_INTERFACE",
) -> InterfacePoints:
    """Construct validated `InterfacePoints` with canonical `solid_to_fluid` normals."""
    canonical_normals = orient_normals_solid_to_fluid(
        normals, normal_convention=normal_convention, spatial_dim=spatial_dim, tol=unit_tol
    )
    labels_tuple = tuple(str(z) for z in zone_labels) if zone_labels is not None else None
    return InterfacePoints(
        coords=coords,
        normals=canonical_normals,
        spatial_dim=spatial_dim,
        zone_labels=labels_tuple,
        is_synthetic=bool(is_synthetic),
        provenance=str(provenance),
    )


def sample_interface_from_geometry(
    mesh: MeshData,
    zones: Optional[SurfaceZoneMap] = None,
    *,
    n_points: int = 256,
    seed: int = 42,
    target_zones: Optional[Sequence[str]] = None,
    time_s: Optional[float] = None,
    dtype: torch.dtype = torch.float64,
    requires_grad: bool = True,
) -> InterfacePoints:
    """Sample interface points and solid->fluid outward normals from an M3 `MeshData` surface."""
    sampled = sample_surface_collocation(
        mesh,
        zones,
        n_points=n_points,
        seed=seed,
        target_zones=target_zones,
    )
    xyz = np.asarray(sampled["coords_xyz"], dtype=np.float64)
    normals_np = np.asarray(sampled["normals"], dtype=np.float64)

    if time_s is not None:
        t_val = float(time_s)
        if not np.isfinite(t_val):
            raise ValueError(f"time_s must be finite, got {time_s!r}.")
        t_col = np.full((xyz.shape[0], 1), t_val, dtype=np.float64)
        coords_np = np.hstack([xyz, t_col])
    else:
        coords_np = xyz

    coords_t = torch.tensor(coords_np, dtype=dtype, requires_grad=requires_grad)
    normals_t = torch.tensor(normals_np, dtype=dtype)
    zone_labels = [str(z) for z in sampled["zone_labels"].tolist()]
    return InterfacePoints(
        coords=coords_t,
        normals=validate_unit_normals(normals_t, spatial_dim=3, tol=1e-6),
        spatial_dim=3,
        zone_labels=tuple(zone_labels),
        is_synthetic=bool(mesh.is_synthetic),
        provenance=f"M3_SURFACE_SAMPLE:{mesh.geometry_id}",
    )


def sample_interface_batch(
    interface: InterfacePoints,
    *,
    batch_size: int,
    seed: int = 42,
    requires_grad: bool = True,
) -> InterfacePoints:
    """Deterministically subsample `batch_size` points from an existing `InterfacePoints` set."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    n_total = interface.n_points
    if batch_size > n_total:
        raise ValueError(f"Requested batch_size={batch_size} exceeds interface points ({n_total}).")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randperm(n_total, generator=gen)[:batch_size]
    coords_sub = interface.coords.detach()[idx].clone().requires_grad_(requires_grad)
    normals_sub = interface.normals.detach()[idx].clone()
    zones_sub = tuple(interface.zone_labels[int(i)] for i in idx.tolist()) if interface.zone_labels else None
    return InterfacePoints(
        coords=coords_sub,
        normals=normals_sub,
        spatial_dim=interface.spatial_dim,
        zone_labels=zones_sub,
        is_synthetic=interface.is_synthetic,
        provenance=interface.provenance,
    )
