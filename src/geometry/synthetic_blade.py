"""Procedural 3D synthetic turbine blade demonstration geometry (NOT engineering CAD).

Also provides an explicit helper to build a structured 3D tetrahedral box mesh for
testing volumetric mesh ingestion, validation, and interior collocation sampling without
faking volume cells on a surface-only mesh.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from src.geometry.config import SYNTHETIC_GEOMETRY_LABEL, SyntheticBladeConfig
from src.geometry.mesh_loader import MeshData


def _naca_thickness(xc: np.ndarray, t_ratio: float) -> np.ndarray:
    return (
        5.0
        * t_ratio
        * (
            0.2969 * np.sqrt(np.maximum(xc, 0.0))
            - 0.1260 * xc
            - 0.3516 * (xc ** 2)
            + 0.2843 * (xc ** 3)
            - 0.1036 * (xc ** 4)
        )
    )


def generate_synthetic_blade_mesh(
    cfg: SyntheticBladeConfig = SyntheticBladeConfig(),
) -> MeshData:
    """Generate a watertight, manifold triangular surface mesh of a synthetic demonstration blade."""
    n_span = cfg.n_span
    n_chord = cfg.n_chord

    verts: List[np.ndarray] = []
    # Rings 0..n_span (each of size n_chord), plus root center & tip center
    thetas = np.linspace(0.0, 2.0 * math.pi, n_chord, endpoint=False)
    xc_ring = 0.5 * (1.0 - np.cos(thetas))
    sin_ring = np.sin(thetas)
    side_sign = np.where(sin_ring >= 0.0, 1.0, -1.0)

    ring_zone_tag = []
    for j in range(n_chord):
        xc = float(xc_ring[j])
        if xc <= 0.12:
            ring_zone_tag.append("leading_edge")
        elif xc >= 0.88:
            ring_zone_tag.append("trailing_edge")
        elif sin_ring[j] >= 0.0:
            ring_zone_tag.append("suction_side")
        else:
            ring_zone_tag.append("pressure_side")

    for i in range(n_span + 1):
        s = i / n_span
        y_span = s * cfg.span_m
        chord = cfg.root_chord_m * (1.0 - s) + cfg.tip_chord_m * s
        twist_rad = math.radians(cfg.twist_root_deg * (1.0 - s) + cfg.twist_tip_deg * s)
        t_ratio = cfg.max_thickness_ratio * (1.0 - 0.30 * s)
        camber = cfg.camber_ratio * (1.0 - 0.25 * s)
        sweep_x = cfg.sweep_tip_chord_frac * cfg.root_chord_m * (s ** 1.5)

        yt = _naca_thickness(xc_ring, t_ratio)
        yc = 4.0 * camber * xc_ring * (1.0 - xc_ring)

        lx = (xc_ring - 0.35) * chord
        lz = (yc + side_sign * yt) * chord

        cos_t, sin_t = math.cos(twist_rad), math.sin(twist_rad)
        wx = lx * cos_t - lz * sin_t + sweep_x
        wz = lx * sin_t + lz * cos_t
        wy = np.full_like(wx, y_span)
        verts.append(np.column_stack([wx, wy, wz]))

    ring_verts = np.vstack(verts)  # ((n_span+1)*n_chord, 3)
    root_ring = ring_verts[:n_chord]
    tip_ring = ring_verts[n_span * n_chord :]
    root_center = root_ring.mean(axis=0, keepdims=True)
    tip_center = tip_ring.mean(axis=0, keepdims=True)

    all_verts = np.vstack([ring_verts, root_center, tip_center])
    root_center_idx = int(ring_verts.shape[0])
    tip_center_idx = root_center_idx + 1

    faces: List[Tuple[int, int, int]] = []
    face_zones: List[str] = []

    # Lateral skin faces (strictly outward winding)
    for i in range(n_span):
        row_a = i * n_chord
        row_b = (i + 1) * n_chord
        for j in range(n_chord):
            jn = (j + 1) % n_chord
            a0, a1 = row_a + j, row_a + jn
            b0, b1 = row_b + j, row_b + jn
            faces.append((a0, a1, b0))
            faces.append((a1, b1, b0))
            ztag = ring_zone_tag[j]
            face_zones.extend([ztag, ztag])

    # Root cap (y = 0, outward normal = -y)
    for j in range(n_chord):
        jn = (j + 1) % n_chord
        faces.append((root_center_idx, j, jn))
        face_zones.append("blade_root")

    # Tip cap (y = span_m, outward normal = +y)
    top_row = n_span * n_chord
    for j in range(n_chord):
        jn = (j + 1) % n_chord
        faces.append((tip_center_idx, top_row + jn, top_row + j))
        face_zones.append("blade_tip")

    return MeshData(
        vertices=all_verts,
        faces=np.asarray(faces, dtype=np.int64),
        mesh_format="procedural_surface",
        geometry_id=cfg.geometry_id,
        units=cfg.units,
        volume_cells=None,
        volume_cell_type=None,
        is_synthetic=True,
        provenance_label=SYNTHETIC_GEOMETRY_LABEL,
        metadata={
            "blade_config": cfg.to_dict(),
            "procedural_face_zones": np.asarray(face_zones, dtype=object),
            "note": "Synthetic procedural demonstration geometry only; NOT an engineering turbine CAD model.",
        },
    )


def create_synthetic_tetrahedral_box_mesh(
    *,
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
    ),
    geometry_id: str = "synthetic_tet_box_demo",
    units: str = "synthetic_dimensionless",
) -> MeshData:
    """Create a genuine 3D positive-volume tetrahedral mesh (5 tets/hex) for volumetric pipeline tests."""
    from src.geometry.mesh_loader import _extract_boundary_faces_from_tets

    xs = np.linspace(bounds[0][0], bounds[0][1], nx + 1)
    ys = np.linspace(bounds[1][0], bounds[1][1], ny + 1)
    zs = np.linspace(bounds[2][0], bounds[2][1], nz + 1)
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets: List[Tuple[int, int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = [
                    vid(i, j, k),
                    vid(i + 1, j, k),
                    vid(i + 1, j + 1, k),
                    vid(i, j + 1, k),
                    vid(i, j, k + 1),
                    vid(i + 1, j, k + 1),
                    vid(i + 1, j + 1, k + 1),
                    vid(i, j + 1, k + 1),
                ]
                # 5 positive-volume tetrahedra decomposition with parity alternation
                if (i + j + k) % 2 == 0:
                    hex_tets = [
                        (p[0], p[1], p[3], p[4]),
                        (p[1], p[2], p[3], p[6]),
                        (p[1], p[4], p[5], p[6]),
                        (p[3], p[4], p[6], p[7]),
                        (p[1], p[3], p[4], p[6]),
                    ]
                else:
                    hex_tets = [
                        (p[0], p[1], p[2], p[5]),
                        (p[0], p[2], p[3], p[7]),
                        (p[0], p[4], p[5], p[7]),
                        (p[2], p[5], p[6], p[7]),
                        (p[0], p[2], p[5], p[7]),
                    ]
                for a, b, c, d in hex_tets:
                    vol6 = float(np.dot(np.cross(verts[b] - verts[a], verts[c] - verts[a]), verts[d] - verts[a]))
                    tets.append((a, b, c, d) if vol6 > 0.0 else (a, c, b, d))

    tet_arr = np.asarray(tets, dtype=np.int64)
    surf_faces = _extract_boundary_faces_from_tets(tet_arr)

    return MeshData(
        vertices=verts,
        faces=surf_faces,
        mesh_format="procedural_tetrahedral",
        geometry_id=geometry_id,
        units=units,
        volume_cells=tet_arr,
        volume_cell_type="tetra",
        is_synthetic=True,
        provenance_label=SYNTHETIC_GEOMETRY_LABEL,
        metadata={"grid_shape": [nx, ny, nz]},
    )
