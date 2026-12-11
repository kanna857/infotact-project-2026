"""3D mesh ingestion and serialization supporting STL, OBJ, PLY, VTK, VTU, and Gmsh MSH.

Native pure-Python/NumPy parsers are always available regardless of whether optional
packages (`meshio`, `vtk`, `trimesh`) are installed, while delegating to `meshio` cleanly
when available for extended VTU/compressed formats.

Strict metadata discipline:
- Never infer physical length units from numeric magnitudes (defaults to 'UNKNOWN').
- Strictly distinguish surface-only meshes from volumetric meshes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from src.geometry.config import SYNTHETIC_GEOMETRY_LABEL


SUPPORTED_FORMATS: Tuple[str, ...] = ("stl", "obj", "ply", "vtk", "vtu", "msh")


@dataclass
class MeshData:
    """Canonical representation of a 3D surface or volumetric mesh."""

    vertices: np.ndarray  # (N_v, 3) float64
    faces: np.ndarray  # (N_f, 3) int64 triangular surface faces
    mesh_format: str
    geometry_id: str
    units: str = "UNKNOWN"
    volume_cells: Optional[np.ndarray] = None  # (N_c, K) int64 e.g. tetrahedra when genuinely present
    volume_cell_type: Optional[str] = None
    is_synthetic: bool = False
    provenance_label: str = "EXTERNAL_IMPORTED_MESH"
    source_path: Optional[str] = None
    raw_zone_ids: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.volume_cells is not None:
            self.volume_cells = np.asarray(self.volume_cells, dtype=np.int64)
        if not self.units or not isinstance(self.units, str):
            self.units = "UNKNOWN"

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0]) if self.vertices.ndim == 2 else 0

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0]) if self.faces.ndim == 2 else 0

    @property
    def volume_cell_count(self) -> int:
        if self.volume_cells is None or self.volume_cells.ndim != 2:
            return 0
        return int(self.volume_cells.shape[0])

    @property
    def representation_kind(self) -> str:
        return "volumetric_and_surface" if self.volume_cell_count > 0 else "surface_only"

    @property
    def bounding_box(self) -> Dict[str, Any]:
        if self.vertex_count == 0 or not np.all(np.isfinite(self.vertices)):
            return {"min": None, "max": None, "extent": None, "centroid": None}
        bmin = self.vertices.min(axis=0)
        bmax = self.vertices.max(axis=0)
        return {
            "min": bmin.tolist(),
            "max": bmax.tolist(),
            "extent": (bmax - bmin).tolist(),
            "centroid": ((bmin + bmax) * 0.5).tolist(),
        }

    def summary_dict(self) -> Dict[str, Any]:
        bb = self.bounding_box
        return {
            "geometry_id": self.geometry_id,
            "mesh_format": self.mesh_format,
            "representation_kind": self.representation_kind,
            "units": self.units,
            "is_synthetic": self.is_synthetic,
            "provenance_label": self.provenance_label,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "volume_cell_count": self.volume_cell_count,
            "volume_cell_type": self.volume_cell_type,
            "bounding_box": bb,
            "coordinate_ranges": (
                {
                    "x": [bb["min"][0], bb["max"][0]],
                    "y": [bb["min"][1], bb["max"][1]],
                    "z": [bb["min"][2], bb["max"][2]],
                }
                if bb["min"] is not None
                else None
            ),
        }


def _fan_triangulate(poly: List[int]) -> List[Tuple[int, int, int]]:
    if len(poly) < 3:
        return []
    return [(poly[0], poly[k], poly[k + 1]) for k in range(1, len(poly) - 1)]


def _read_stl(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    # Binary STL detection: 80-byte header + uint32 count, size == 84 + 50*n_tris
    is_binary = False
    if len(raw) >= 84:
        n_tris = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + 50 * n_tris:
            is_binary = True

    if is_binary:
        n_tris = struct.unpack("<I", raw[80:84])[0]
        verts = np.empty((n_tris * 3, 3), dtype=np.float64)
        for i in range(n_tris):
            off = 84 + i * 50
            vals = struct.unpack("<12fH", raw[off : off + 50])
            verts[i * 3 + 0] = vals[3:6]
            verts[i * 3 + 1] = vals[6:9]
            verts[i * 3 + 2] = vals[9:12]
        faces = np.arange(n_tris * 3, dtype=np.int64).reshape(n_tris, 3)
        return verts, faces

    # ASCII STL
    text = raw.decode("utf-8", errors="replace").splitlines()
    tri_verts: List[List[float]] = []
    for line in text:
        s = line.strip()
        if s.lower().startswith("vertex "):
            parts = s.split()
            tri_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(tri_verts) % 3 != 0:
        raise ValueError(f"Malformed ASCII STL vertex count {len(tri_verts)} in {path}")
    verts = np.asarray(tri_verts, dtype=np.float64) if tri_verts else np.empty((0, 3), dtype=np.float64)
    n_tris = len(tri_verts) // 3
    faces = np.arange(n_tris * 3, dtype=np.int64).reshape(n_tris, 3)
    return verts, faces


def _read_obj(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    verts: List[List[float]] = []
    tris: List[Tuple[int, int, int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            poly: List[int] = []
            for tok in parts[1:]:
                idx_str = tok.split("/")[0]
                idx = int(idx_str)
                poly.append(idx - 1 if idx > 0 else len(verts) + idx)
            tris.extend(_fan_triangulate(poly))
    v_arr = np.asarray(verts, dtype=np.float64) if verts else np.empty((0, 3), dtype=np.float64)
    f_arr = np.asarray(tris, dtype=np.int64) if tris else np.empty((0, 3), dtype=np.int64)
    return v_arr, f_arr


def _read_ply(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    header_end = raw.find(b"end_header")
    if header_end < 0:
        raise ValueError(f"Invalid PLY file missing 'end_header': {path}")
    # Skip newline(s) after end_header
    body_start = header_end + len(b"end_header")
    if raw[body_start : body_start + 2] == b"\r\n":
        body_start += 2
    elif raw[body_start : body_start + 1] in (b"\n", b"\r"):
        body_start += 1

    header_lines = raw[:header_end].decode("ascii", errors="replace").splitlines()
    fmt = "ascii"
    n_verts = 0
    n_faces = 0
    v_props: List[str] = []
    cur_elem = ""
    for line in header_lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            cur_elem = parts[1]
            if cur_elem == "vertex":
                n_verts = int(parts[2])
            elif cur_elem == "face":
                n_faces = int(parts[2])
        elif parts[0] == "property" and cur_elem == "vertex":
            v_props.append(parts[1])

    if fmt == "ascii":
        body_lines = raw[body_start:].decode("ascii", errors="replace").splitlines()
        verts = []
        tris = []
        for line in body_lines[:n_verts]:
            p = line.split()
            verts.append([float(p[0]), float(p[1]), float(p[2])])
        for line in body_lines[n_verts : n_verts + n_faces]:
            p = [int(x) for x in line.split()]
            cnt = p[0]
            tris.extend(_fan_triangulate(p[1 : 1 + cnt]))
        return (
            np.asarray(verts, dtype=np.float64) if verts else np.empty((0, 3), dtype=np.float64),
            np.asarray(tris, dtype=np.int64) if tris else np.empty((0, 3), dtype=np.int64),
        )

    if fmt == "binary_little_endian":
        # Support standard float/double xyz vertex rows and uchar count + int32 indices
        type_map = {"float": ("<f", 4), "float32": ("<f", 4), "double": ("<d", 8), "float64": ("<d", 8)}
        row_fmt = "<" + "".join(type_map[t][0][1:] for t in v_props[:3])
        row_size = sum(type_map[t][1] for t in v_props)
        off = body_start
        verts = np.empty((n_verts, 3), dtype=np.float64)
        coord_bytes = struct.calcsize(row_fmt)
        for i in range(n_verts):
            verts[i] = struct.unpack(row_fmt, raw[off : off + coord_bytes])
            off += row_size
        tris = []
        for _ in range(n_faces):
            cnt = raw[off]
            off += 1
            idxs = list(struct.unpack(f"<{cnt}i", raw[off : off + 4 * cnt]))
            off += 4 * cnt
            tris.extend(_fan_triangulate(idxs))
        return verts, np.asarray(tris, dtype=np.int64) if tris else np.empty((0, 3), dtype=np.int64)

    raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")


def _extract_boundary_faces_from_tets(tets: np.ndarray) -> np.ndarray:
    """Extract oriented boundary surface triangles from 3D tetrahedra (unique external faces)."""
    f0 = tets[:, [0, 2, 1]]
    f1 = tets[:, [0, 1, 3]]
    f2 = tets[:, [1, 2, 3]]
    f3 = tets[:, [2, 0, 3]]
    all_faces = np.vstack([f0, f1, f2, f3])
    sorted_faces = np.sort(all_faces, axis=1)
    _, idx, counts = np.unique(sorted_faces, axis=0, return_index=True, return_counts=True)
    return all_faces[idx[counts == 1]].astype(np.int64)


def _read_vtk_legacy(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    tokens: List[str] = []
    for line in lines[3:]:  # skip header, title, ASCII/BINARY tag handled below
        tokens.extend(line.strip().split())

    # Simple token stream parser for ASCII POINTS + POLYGONS/CELLS/CELL_TYPES
    n_pts = 0
    verts = np.empty((0, 3), dtype=np.float64)
    tris: List[Tuple[int, int, int]] = []
    tets: List[List[int]] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i].upper()
        if tok == "POINTS":
            n_pts = int(tokens[i + 1])
            i += 3  # skip POINTS, n_pts, dtype
            coords = [float(x) for x in tokens[i : i + 3 * n_pts]]
            verts = np.asarray(coords, dtype=np.float64).reshape(n_pts, 3)
            i += 3 * n_pts
        elif tok == "POLYGONS":
            n_polys = int(tokens[i + 1])
            i += 3
            for _ in range(n_polys):
                cnt = int(tokens[i])
                poly = [int(x) for x in tokens[i + 1 : i + 1 + cnt]]
                tris.extend(_fan_triangulate(poly))
                i += 1 + cnt
        elif tok == "CELLS":
            n_cells = int(tokens[i + 1])
            i += 3
            raw_cells: List[List[int]] = []
            for _ in range(n_cells):
                cnt = int(tokens[i])
                raw_cells.append([int(x) for x in tokens[i + 1 : i + 1 + cnt]])
                i += 1 + cnt
            # Look ahead for CELL_TYPES if present
            if i < len(tokens) and tokens[i].upper() == "CELL_TYPES":
                ct_n = int(tokens[i + 1])
                i += 2
                ctypes = [int(x) for x in tokens[i : i + ct_n]]
                i += ct_n
                for cell, ctype in zip(raw_cells, ctypes):
                    if ctype in (5, 9):  # VTK_TRIANGLE=5, VTK_QUAD=9
                        tris.extend(_fan_triangulate(cell))
                    elif ctype == 10 and len(cell) == 4:  # VTK_TETRA=10
                        tets.append(cell)
            else:
                for cell in raw_cells:
                    if len(cell) == 4:
                        tets.append(cell)
                    elif len(cell) >= 3:
                        tris.extend(_fan_triangulate(cell))
        else:
            i += 1

    vol_arr = np.asarray(tets, dtype=np.int64) if tets else None
    if not tris and vol_arr is not None:
        faces_arr = _extract_boundary_faces_from_tets(vol_arr)
    else:
        faces_arr = np.asarray(tris, dtype=np.int64) if tris else np.empty((0, 3), dtype=np.int64)
    return verts, faces_arr, vol_arr, ("tetra" if vol_arr is not None else None)


def _read_vtu_ascii(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[str]]:
    tree = ET.parse(path)
    root = tree.getroot()
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"Invalid VTU XML missing <Piece>: {path}")

    pts_da = piece.find("./Points/DataArray")
    if pts_da is None or pts_da.get("format", "ascii") != "ascii":
        raise ValueError("VTU requires ASCII format when optional meshio/vtk packages are uninstalled.")
    verts = np.fromstring(pts_da.text or "", sep=" ", dtype=np.float64).reshape(-1, 3)

    conn_da = piece.find("./Cells/DataArray[@Name='connectivity']")
    off_da = piece.find("./Cells/DataArray[@Name='offsets']")
    type_da = piece.find("./Cells/DataArray[@Name='types']")
    if conn_da is None or off_da is None or type_da is None:
        raise ValueError(f"VTU XML missing connectivity/offsets/types arrays: {path}")

    conn = np.fromstring(conn_da.text or "", sep=" ", dtype=np.int64)
    offsets = np.fromstring(off_da.text or "", sep=" ", dtype=np.int64)
    ctypes = np.fromstring(type_da.text or "", sep=" ", dtype=np.int64)

    tris: List[Tuple[int, int, int]] = []
    tets: List[List[int]] = []
    prev = 0
    for off, ct in zip(offsets, ctypes):
        nodes = conn[prev:off].tolist()
        prev = int(off)
        if ct in (5, 9):
            tris.extend(_fan_triangulate(nodes))
        elif ct == 10 and len(nodes) == 4:
            tets.append(nodes)

    vol_arr = np.asarray(tets, dtype=np.int64) if tets else None
    faces_arr = (
        np.asarray(tris, dtype=np.int64)
        if tris
        else (_extract_boundary_faces_from_tets(vol_arr) if vol_arr is not None else np.empty((0, 3), dtype=np.int64))
    )
    return verts, faces_arr, vol_arr, ("tetra" if vol_arr is not None else None)


def _read_gmsh_msh_ascii(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[str], Optional[np.ndarray]]:
    """Read Gmsh MSH 2.2 ASCII format (2=triangle, 4=tetrahedron) natively."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    node_map: Dict[int, int] = {}
    verts: List[List[float]] = []
    tris: List[Tuple[int, int, int]] = []
    tri_tags: List[int] = []
    tets: List[List[int]] = []

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$Nodes":
            n_nodes = int(lines[i + 1].strip())
            for k in range(n_nodes):
                parts = lines[i + 2 + k].split()
                nid = int(parts[0])
                node_map[nid] = len(verts)
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            i += 2 + n_nodes
        elif s == "$Elements":
            n_elem = int(lines[i + 1].strip())
            for k in range(n_elem):
                parts = [int(x) for x in lines[i + 2 + k].split()]
                etype = parts[1]
                ntags = parts[2]
                phys_tag = parts[3] if ntags >= 1 else -1
                conn = [node_map[nid] for nid in parts[3 + ntags :]]
                if etype == 2 and len(conn) == 3:
                    tris.append((conn[0], conn[1], conn[2]))
                    tri_tags.append(phys_tag)
                elif etype == 3 and len(conn) == 4:
                    for t_tri in _fan_triangulate(conn):
                        tris.append(t_tri)
                        tri_tags.append(phys_tag)
                elif etype == 4 and len(conn) == 4:
                    tets.append(conn)
            i += 2 + n_elem
        else:
            i += 1

    vol_arr = np.asarray(tets, dtype=np.int64) if tets else None
    faces_arr = (
        np.asarray(tris, dtype=np.int64)
        if tris
        else (_extract_boundary_faces_from_tets(vol_arr) if vol_arr is not None else np.empty((0, 3), dtype=np.int64))
    )
    tags_arr = np.asarray(tri_tags, dtype=np.int64) if tri_tags else None
    v_arr = np.asarray(verts, dtype=np.float64) if verts else np.empty((0, 3), dtype=np.float64)
    return v_arr, faces_arr, vol_arr, ("tetra" if vol_arr is not None else None), tags_arr


def load_mesh(
    path: str | Path,
    *,
    units: str = "UNKNOWN",
    geometry_id: Optional[str] = None,
    is_synthetic: bool = False,
    provenance_label: Optional[str] = None,
) -> MeshData:
    """Ingest a 3D mesh file cleanly into canonical MeshData without inferring unknown units."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mesh file not found: {p}")

    ext = p.suffix.lower().lstrip(".")
    gid = geometry_id or p.stem
    prov = provenance_label or (SYNTHETIC_GEOMETRY_LABEL if is_synthetic else "EXTERNAL_IMPORTED_MESH")

    vol_cells = None
    vol_type = None
    raw_zones = None

    if ext == "stl":
        verts, faces = _read_stl(p)
    elif ext == "obj":
        verts, faces = _read_obj(p)
    elif ext == "ply":
        verts, faces = _read_ply(p)
    elif ext == "vtk":
        verts, faces, vol_cells, vol_type = _read_vtk_legacy(p)
    elif ext == "vtu":
        try:
            verts, faces, vol_cells, vol_type = _read_vtu_ascii(p)
        except Exception as exc:
            try:
                import meshio  # type: ignore

                m = meshio.read(p)
                verts = np.asarray(m.points, dtype=np.float64)
                faces = np.asarray(m.cells_dict.get("triangle", np.empty((0, 3))), dtype=np.int64)
                if "tetra" in m.cells_dict:
                    vol_cells = np.asarray(m.cells_dict["tetra"], dtype=np.int64)
                    vol_type = "tetra"
            except Exception:
                raise ValueError(f"Failed to read VTU '{p}' natively and meshio is unavailable: {exc}") from exc
    elif ext == "msh":
        verts, faces, vol_cells, vol_type, raw_zones = _read_gmsh_msh_ascii(p)
    else:
        try:
            import meshio  # type: ignore

            m = meshio.read(p)
            verts = np.asarray(m.points, dtype=np.float64)
            faces = np.asarray(m.cells_dict.get("triangle", np.empty((0, 3))), dtype=np.int64)
        except Exception as exc:
            raise ValueError(f"Unsupported mesh format '.{ext}' (supported natively: {SUPPORTED_FORMATS}).") from exc

    return MeshData(
        vertices=verts,
        faces=faces,
        mesh_format=ext,
        geometry_id=gid,
        units=units if units else "UNKNOWN",
        volume_cells=vol_cells,
        volume_cell_type=vol_type,
        is_synthetic=is_synthetic,
        provenance_label=prov,
        source_path=str(p),
        raw_zone_ids=raw_zones,
    )


def save_mesh_stl_ascii(mesh: MeshData, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = mesh.vertices
    lines = [f"solid {mesh.geometry_id}"]
    for a, b, c in mesh.faces:
        p0, p1, p2 = v[a], v[b], v[c]
        n = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(n)
        n = n / ln if ln > 0 else np.array([0.0, 0.0, 1.0])
        lines.append(f"  facet normal {n[0]:.9e} {n[1]:.9e} {n[2]:.9e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {p0[0]:.12g} {p0[1]:.12g} {p0[2]:.12g}")
        lines.append(f"      vertex {p1[0]:.12g} {p1[1]:.12g} {p1[2]:.12g}")
        lines.append(f"      vertex {p2[0]:.12g} {p2[1]:.12g} {p2[2]:.12g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {mesh.geometry_id}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def save_mesh_obj(mesh: MeshData, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {mesh.provenance_label} ({mesh.geometry_id})", f"# units: {mesh.units}"]
    for x, y, z in mesh.vertices:
        lines.append(f"v {x:.12g} {y:.12g} {z:.12g}")
    for a, b, c in mesh.faces:
        lines.append(f"f {a + 1} {b + 1} {c + 1}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def save_mesh_ply_ascii(mesh: MeshData, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply",
        "format ascii 1.0",
        f"comment {mesh.provenance_label}",
        f"element vertex {mesh.vertex_count}",
        "property double x",
        "property double y",
        "property double z",
        f"element face {mesh.face_count}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for x, y, z in mesh.vertices:
        lines.append(f"{x:.12g} {y:.12g} {z:.12g}")
    for a, b, c in mesh.faces:
        lines.append(f"3 {a} {b} {c}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def save_mesh_vtk_legacy(mesh: MeshData, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# vtk DataFile Version 3.0",
        f"{mesh.provenance_label} ({mesh.geometry_id})",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {mesh.vertex_count} double",
    ]
    for x, y, z in mesh.vertices:
        lines.append(f"{x:.12g} {y:.12g} {z:.12g}")

    if mesh.volume_cells is not None and mesh.volume_cell_count > 0:
        nc = mesh.face_count + mesh.volume_cell_count
        total_ints = mesh.face_count * 4 + mesh.volume_cell_count * 5
        lines.append(f"CELLS {nc} {total_ints}")
        for a, b, c in mesh.faces:
            lines.append(f"3 {a} {b} {c}")
        for t in mesh.volume_cells:
            lines.append(f"4 {t[0]} {t[1]} {t[2]} {t[3]}")
        lines.append(f"CELL_TYPES {nc}")
        lines.extend(["5"] * mesh.face_count)
        lines.extend(["10"] * mesh.volume_cell_count)
    else:
        lines.append(f"CELLS {mesh.face_count} {mesh.face_count * 4}")
        for a, b, c in mesh.faces:
            lines.append(f"3 {a} {b} {c}")
        lines.append(f"CELL_TYPES {mesh.face_count}")
        lines.extend(["5"] * mesh.face_count)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
