"""AeroTwin M3: 3D Geometry and Turbine Blade Mesh Processing Pipeline."""

from src.geometry.collocation import (
    GeometryThermalAdapter,
    sample_blade_zone_suite,
    sample_surface_collocation,
    sample_volume_interior_collocation,
)
from src.geometry.config import (
    ALLOWED_SURFACE_ZONES,
    SYNTHETIC_GEOMETRY_LABEL,
    SyntheticBladeConfig,
    inspect_geometry_dependencies,
)
from src.geometry.coordinate_transforms import (
    DomainNormalization3D,
    RigidTransform3D,
    apply_transform_to_mesh,
    blade_to_cartesian_coords,
    cartesian_to_blade_coords,
    rotation_matrix_xyz,
)
from src.geometry.geometry_metrics import compute_geometry_metrics
from src.geometry.mesh_loader import (
    SUPPORTED_FORMATS,
    MeshData,
    load_mesh,
    save_mesh_obj,
    save_mesh_ply_ascii,
    save_mesh_stl_ascii,
    save_mesh_vtk_legacy,
)
from src.geometry.mesh_processing import (
    compute_face_normals_and_areas,
    compute_mesh_density_stats,
    compute_mesh_volume,
    compute_surface_area,
    compute_vertex_normals,
    deduplicate_vertices,
    extract_mesh_connectivity,
    simplify_mesh_vertex_clustering,
)
from src.geometry.mesh_validation import MeshValidationReport, ValidationFinding, validate_mesh
from src.geometry.surface_zones import SurfaceZoneMap, identify_surface_zones
from src.geometry.synthetic_blade import (
    create_synthetic_tetrahedral_box_mesh,
    generate_synthetic_blade_mesh,
)
from src.geometry.visualization import export_frontend_geometry_json, generate_geometry_figures

__all__ = [
    "ALLOWED_SURFACE_ZONES",
    "DomainNormalization3D",
    "GeometryThermalAdapter",
    "MeshData",
    "MeshValidationReport",
    "RigidTransform3D",
    "SUPPORTED_FORMATS",
    "SYNTHETIC_GEOMETRY_LABEL",
    "SurfaceZoneMap",
    "SyntheticBladeConfig",
    "ValidationFinding",
    "apply_transform_to_mesh",
    "blade_to_cartesian_coords",
    "cartesian_to_blade_coords",
    "compute_face_normals_and_areas",
    "compute_geometry_metrics",
    "compute_mesh_density_stats",
    "compute_mesh_volume",
    "compute_surface_area",
    "compute_vertex_normals",
    "create_synthetic_tetrahedral_box_mesh",
    "deduplicate_vertices",
    "export_frontend_geometry_json",
    "extract_mesh_connectivity",
    "generate_geometry_figures",
    "generate_synthetic_blade_mesh",
    "identify_surface_zones",
    "inspect_geometry_dependencies",
    "load_mesh",
    "rotation_matrix_xyz",
    "sample_blade_zone_suite",
    "sample_surface_collocation",
    "sample_volume_interior_collocation",
    "save_mesh_obj",
    "save_mesh_ply_ascii",
    "save_mesh_stl_ascii",
    "save_mesh_vtk_legacy",
    "simplify_mesh_vertex_clustering",
    "validate_mesh",
]
