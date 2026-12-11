# AeroTwin M3 — 3D Geometry and Mesh Pipeline Methodology

**Module:** `src/geometry/`  
**Scope:** Reusable 3D mesh ingestion, validation, processing, coordinate transformation, zone tagging, collocation sampling, visualization, Thermal PINN input adaptation, and frontend export. Because no real turbine blade CAD file exists in the repository, validation uses a parametric **synthetic demonstration blade (`SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD`)** and a structured tetrahedral reference block.

---

## 1. Supported Mesh Formats & Ingestion (`mesh_loader.py`)

Native pure-Python/NumPy IEEE 754 `float64` readers (requiring zero external optional packages, while supporting `meshio` fallback where installed) parse:
- **STL** (`ASCII` and `binary` 50-byte triangle records) — always classified `surface_only` (`volume_cells = None`).
- **OBJ** (`v` vertices, `f` polygons with fan triangulation and negative/relative indexing) — `surface_only`.
- **PLY** (`ascii 1.0` and `binary_little_endian 1.0`) — `surface_only`.
- **VTK Legacy** (`DATASET UNSTRUCTURED_GRID` / `POLYDATA` ASCII supporting `POINTS`, `POLYGONS`, `CELLS`, `CELL_TYPES` 5/9 triangles/quads and 10 tetrahedra).
- **VTU** (XML ASCII `<UnstructuredGrid>` + `meshio` fallback for compressed binary VTU).
- **Gmsh MSH** (`$MeshFormat 2.2` ASCII nodes + surface triangles/quads with physical zone tags + volume tetrahedra).

**Strict Provenance & Units Rule:** Physical units are **never guessed** from coordinate magnitudes; imported meshes default strictly to `units = "UNKNOWN"` unless explicitly supplied. Surface STL/OBJ/PLY files are never mislabeled as volumetric meshes.

---

## 2. Synthetic Blade Construction (`synthetic_blade.py`)

`generate_synthetic_blade_mesh(SyntheticBladeConfig)` constructs a closed, watertight, manifold twisted airfoil blade along span $y \in [0, S]$ (`span_m = 2.5`, `root_chord_m = 1.0`, `tip_chord_m = 0.55`, `twist = 0° -> 28°`, `n_span = 28`, `n_chord = 44`, `1,278` vertices, `2,552` triangles) capped cleanly at root ($y = 0$) and tip ($y = S$) with outward-pointing right-handed winding (`enclosed_volume = 0.09501`, `total_surface_area = 4.12446`). Every output carries `is_synthetic = True` and `SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD`. A separate `create_synthetic_tetrahedral_box_mesh` generator (`320` positive-volume tetrahedra at `4×4×4`) exercises genuine volumetric mesh workflows.

---

## 3. Mesh Validation & Non-Destructive Processing (`mesh_validation.py`, `mesh_processing.py`)

- **Validation (`validate_mesh`):** Separates `fatal_errors` (`EMPTY_VERTICES`, `EMPTY_FACES`, `NON_FINITE_COORDS`, `INVALID_FACE_INDICES`, `DEGENERATE_INDEX_TRIANGLES`, `INVALID_VOLUME_INDICES`, `NON_POSITIVE_VOLUME_CELLS`) from `warnings` (`DEGENERATE_BBOX`, `DUPLICATE_VERTICES`, `ISOLATED_VERTICES`, `ZERO_AREA_FACES`, `NON_MANIFOLD_EDGES`, `OPEN_SURFACE_BOUNDARY_EDGES`) without silent auto-repair.
- **Non-Destructive Processing:** `deduplicate_vertices`, `extract_mesh_connectivity`, `compute_face_normals_and_areas`, `compute_vertex_normals`, `compute_mesh_volume` (verified strictly on watertight closed surfaces or valid tetrahedra; returns `None` for open surfaces), `compute_mesh_density_stats`, and `simplify_mesh_vertex_clustering` always return new `MeshData` copies.

---

## 4. Coordinate Transformations (`coordinate_transforms.py`)

Implements reversible `float64` `.forward()` / `.inverse()` maps verified to `< 1e-13`:
- `RigidTransform3D`: $y = s \odot (R x) + t$ with orthonormal rotation validation ($R^T R = I$).
- `DomainNormalization3D`: affine mapping to `[0, 1]^3` or `[-1, 1]^3`.
- `cartesian_to_blade_coords` / `blade_to_cartesian_coords`: explicit `(s_norm, c_norm, n_norm)` axis mapping supporting arbitrary span/chord orientations.

---

## 5. Surface-Zone Identification (`surface_zones.py`)

- **Synthetic Parametric Geometry:** Exact deterministic tags (`leading_edge`, `trailing_edge`, `suction_side`, `pressure_side`, `blade_root`, `blade_tip`) with `confidence = 1.0`.
- **Imported Meshes:** Uses explicit `raw_zone_ids` + `explicit_tag_map` only when provided; otherwise tags all faces `"UNKNOWN"` with `confidence = 0.0` (`unlabeled_external_mesh_marked_unknown`) rather than guessing physical boundaries.

---

## 6. Geometry-Aware Collocation & Compatibility (`collocation.py`, `visualization.py`)

- **Surface Sampling (`sample_surface_collocation`):** Area-weighted triangle barycentric sampling with exact outward unit normals and zone labels (`classification = "surface"`).
- **Volume Sampling (`sample_volume_interior_collocation`):** Strictly rejects surface-only meshes (`ValueError`); samples uniformly via Dirichlet(1,1,1,1) weights weighted by tetrahedral cell volume only when genuine `volume_cells` exist.
- **Thermal PINN Adapter (`GeometryThermalAdapter`):** Formats sampled `(N, 3)` spatial points + timestamps into `(N, 4)` `torch.float64` tensors matching `src/thermal/models/thermal_pinn.py` input contracts without modifying `src/thermal/`.
- **Visualization & Frontend Export:** Renders 8 diagnostic Matplotlib 3D PNGs (documented fallback with `pyvista`/`vtk`/`plotly` absent) and exports documented JSON geometry metadata carrying `frontend_placeholder_warning` for React + Three.js delivery.
