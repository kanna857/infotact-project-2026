"""Read-only parser for ANSYS Fluent legacy ASCII/binary .cas and .dat files."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np


_CELL_SV_PATTERN = (
    r'\(0 "([^"]+),\s*domain\s+\d+,\s*cell\s+zone\s+{zone_id},\s*(\d+)\s+cells:"\)'
    r'\r?\n\(3300\s+\(([^\)]+)\)\r?\n\('
)

_FACE_SV_PATTERN = (
    r'\(0 "([^"]+),\s*domain\s+\d+,\s*[^\n]*zone\s+{zone_id},\s*(\d+)\s+faces:"\)'
    r'\r?\n\((3300|3314)\s+\(([^\)]+)\)\r?\n\('
)


def read_fluent_header(file_path: Path) -> Dict[str, object]:
    """Read solver version, dimensions, and grid counts from a Fluent .cas/.dat header."""
    with open(file_path, "rb") as f:
        head = f.read(4096)

    ver_match = re.search(rb'\(0 "([^"]+)"\)', head)
    cfg_match = re.search(rb'\(4 \(([^\)]+)\)\)', head)
    dim_match = re.search(rb'\(2 (\d+)\)', head)
    grid_match = re.search(rb'\(33 \(([^\)]+)\)\)', head)

    return {
        "version": ver_match.group(1).decode("latin1") if ver_match else None,
        "machine_config": cfg_match.group(1).decode("latin1") if cfg_match else None,
        "dimensions": int(dim_match.group(1)) if dim_match else None,
        "grid_size": [int(x) for x in grid_match.group(1).split()] if grid_match else None,
    }


def read_case_nodes_and_faces(cas_path: Path) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """Read 2D/3D node coordinates (section 3010) and face zones (section 3013) from a .cas file."""
    with open(cas_path, "rb") as f:
        cas = f.read()

    idx3010 = cas.find(b"(3010 ")
    if idx3010 == -1:
        raise ValueError(f"Double-precision binary node section (3010) not found in {cas_path}")

    paren = cas.find(b"\n(", idx3010)
    header_parts = re.findall(r"[0-9a-fA-F]+", cas[idx3010:paren].decode("latin1"))
    first_idx = int(header_parts[2], 16)
    last_idx = int(header_parts[3], 16)
    nd = int(header_parts[5])
    n_nodes = last_idx - first_idx + 1

    bin_start = paren + 2
    nodes = np.frombuffer(cas[bin_start : bin_start + 8 * nd * n_nodes], dtype="<f8").reshape(n_nodes, nd).copy()

    # Map zone ID -> (zone_type, zone_name) from section 39
    zone_names: Dict[int, Tuple[str, str]] = {}
    for m_z in re.finditer(rb"\(39 \((\d+)\s+(\S+)\s+(\S+)\s+\d+\)\(", cas):
        zone_names[int(m_z.group(1))] = (
            m_z.group(2).decode("latin1"),
            m_z.group(3).decode("latin1"),
        )

    face_zones: List[Dict[str, object]] = []
    face_pat = rb"\(3013\s+\(([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+(\d+)\s+(\d+)\)\r?\n\("
    for m in re.finditer(face_pat, cas):
        zid = int(m.group(1), 16)
        first_f = int(m.group(2), 16)
        last_f = int(m.group(3), 16)
        bc_type = int(m.group(4))
        face_type = int(m.group(5))
        n_faces = last_f - first_f + 1

        ztype, zname = zone_names.get(zid, ("unknown", f"zone_{zid}"))
        info: Dict[str, object] = {
            "zone_id": zid,
            "zone_type": ztype,
            "zone_name": zname,
            "bc_type": bc_type,
            "face_type": face_type,
            "first_index": first_f,
            "last_index": last_f,
            "face_count": n_faces,
        }
        if face_type == 2:  # 2-node linear edge in 2D: (n0, n1, c0, c1) as int32
            farr = np.frombuffer(cas[m.end() : m.end() + 16 * n_faces], dtype="<i4").reshape(n_faces, 4)
            unique_nodes = np.unique(farr[:, :2]) - 1
            pts = nodes[unique_nodes]
            info["node_count"] = int(len(unique_nodes))
            info["x_min"] = float(pts[:, 0].min())
            info["x_max"] = float(pts[:, 0].max())
            info["y_min"] = float(pts[:, 1].min())
            info["y_max"] = float(pts[:, 1].max())
        face_zones.append(info)

    return nodes, face_zones


def read_cell_zone_fields(dat_path: Path, zone_id: int = 10) -> Dict[str, np.ndarray]:
    """Read all double-precision binary cell-zone fields (section 3300) from a .dat file."""
    with open(dat_path, "rb") as f:
        dat = f.read()

    pattern = _CELL_SV_PATTERN.format(zone_id=zone_id).encode("ascii")
    fields: Dict[str, np.ndarray] = {}
    for m in re.finditer(pattern, dat):
        name = m.group(1).decode("latin1")
        ncells = int(m.group(2))
        meta = [int(x) for x in m.group(3).decode("latin1").split()]
        dim = meta[2]
        start = m.end()
        arr = np.frombuffer(dat[start : start + 8 * dim * ncells], dtype="<f8")
        if dim > 1:
            arr = arr.reshape(ncells, dim)
        fields[name] = arr.copy()

    return fields


def read_face_zone_fields(dat_path: Path, zone_id: int) -> Dict[str, np.ndarray]:
    """Read all double-precision binary face-zone fields (sections 3300/3314) for one zone."""
    with open(dat_path, "rb") as f:
        dat = f.read()

    pattern = _FACE_SV_PATTERN.format(zone_id=zone_id).encode("ascii")
    fields: Dict[str, np.ndarray] = {}
    for m in re.finditer(pattern, dat):
        name = m.group(1).decode("latin1")
        nfaces = int(m.group(2))
        meta = [int(x) for x in m.group(4).decode("latin1").split()]
        dim = meta[2]
        start = m.end()
        arr = np.frombuffer(dat[start : start + 8 * dim * nfaces], dtype="<f8")
        if dim > 1:
            arr = arr.reshape(nfaces, dim)
        fields[name] = arr.copy()

    return fields
