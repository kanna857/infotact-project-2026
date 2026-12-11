"""Tests for 3D mesh ingestion across STL, OBJ, PLY, VTK, VTU, and Gmsh MSH."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from src.geometry.mesh_loader import (
    MeshData,
    load_mesh,
    save_mesh_obj,
    save_mesh_ply_ascii,
    save_mesh_stl_ascii,
    save_mesh_vtk_legacy,
)
from src.geometry.synthetic_blade import create_synthetic_tetrahedral_box_mesh


def _tetrahedron_mesh() -> MeshData:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    return MeshData(vertices=verts, faces=faces, mesh_format="custom", geometry_id="tet_surf", units="m")


def test_stl_obj_ply_vtk_roundtrip_and_unknown_units_default(tmp_path: Path) -> None:
    src = _tetrahedron_mesh()

    stl_p = save_mesh_stl_ascii(src, tmp_path / "tet.stl")
    obj_p = save_mesh_obj(src, tmp_path / "tet.obj")
    ply_p = save_mesh_ply_ascii(src, tmp_path / "tet.ply")
    vtk_p = save_mesh_vtk_legacy(src, tmp_path / "tet.vtk")

    for p, fmt in [(stl_p, "stl"), (obj_p, "obj"), (ply_p, "ply"), (vtk_p, "vtk")]:
        loaded = load_mesh(p)  # units omitted -> must strictly remain UNKNOWN
        assert loaded.mesh_format == fmt
        assert loaded.units == "UNKNOWN"
        assert loaded.face_count == 4
        assert loaded.representation_kind == "surface_only"
        assert loaded.volume_cells is None


def test_binary_stl_and_vtu_and_gmsh_msh_ingestion(tmp_path: Path) -> None:
    # 1. Binary STL (1 triangle)
    bin_stl = tmp_path / "tri_bin.stl"
    header = b"binary_stl_test".ljust(80, b"\x00")
    rec = struct.pack("<12fH", 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)
    bin_stl.write_bytes(header + struct.pack("<I", 1) + rec)
    m_stl = load_mesh(bin_stl)
    assert m_stl.face_count == 1
    assert m_stl.vertex_count == 3
    assert m_stl.representation_kind == "surface_only"

    # 2. VTU ASCII with 1 tetrahedron
    vtu_p = tmp_path / "one_tet.vtu"
    vtu_p.write_text(
        """<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="4" NumberOfCells="1">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          0 0 0 1 0 0 0 1 0 0 0 1
        </DataArray>
      </Points>
      <Cells>
        <DataArray type="Int32" Name="connectivity" format="ascii">0 1 2 3</DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">4</DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">10</DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>""",
        encoding="utf-8",
    )
    m_vtu = load_mesh(vtu_p, units="m")
    assert m_vtu.representation_kind == "volumetric_and_surface"
    assert m_vtu.volume_cell_count == 1
    assert m_vtu.face_count == 4
    assert m_vtu.units == "m"

    # 3. Gmsh MSH 2.2 ASCII with surface triangles + physical tags + tetrahedron
    msh_p = tmp_path / "tet.msh"
    msh_p.write_text(
        """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
2
1 2 2 101 1 1 2 3
2 4 2 200 1 1 2 3 4
$EndElements
""",
        encoding="utf-8",
    )
    m_msh = load_mesh(msh_p)
    assert m_msh.face_count == 1
    assert m_msh.volume_cell_count == 1
    assert m_msh.raw_zone_ids is not None
    assert int(m_msh.raw_zone_ids[0]) == 101


def test_volumetric_vtk_roundtrip(tmp_path: Path) -> None:
    box = create_synthetic_tetrahedral_box_mesh(nx=2, ny=2, nz=2)
    vtk_p = save_mesh_vtk_legacy(box, tmp_path / "box_vol.vtk")
    loaded = load_mesh(vtk_p)
    assert loaded.representation_kind == "volumetric_and_surface"
    assert loaded.volume_cell_count == box.volume_cell_count
    assert loaded.face_count == box.face_count
    assert loaded.units == "UNKNOWN"
