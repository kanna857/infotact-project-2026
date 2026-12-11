"""Data loading, CFD extraction, splitting, leakage checks, and baseline pipeline utilities."""

from src.data.baseline_pipeline import (
    BaselinePipelineBundle,
    build_baseline_pipeline,
    compute_exact_wall_distance_float64,
    evaluate_verified_physics_on_batch,
    load_and_validate_baseline_csv,
)
from src.data.condition_split import (
    AEROTWIN_CASE_MATRIX,
    ConditionSplitPlan,
    OperatingConditionCase,
    design_condition_split,
)
from src.data.fluent_reader import (
    read_case_nodes_and_faces,
    read_cell_zone_fields,
    read_face_zone_fields,
    read_fluent_header,
)
from src.data.spatial_split import (
    SPLIT_IDS,
    SPLIT_NAMES,
    SpatialSplitResult,
    build_baseline_spatial_split,
)

__all__ = [
    "AEROTWIN_CASE_MATRIX",
    "BaselinePipelineBundle",
    "ConditionSplitPlan",
    "OperatingConditionCase",
    "SPLIT_IDS",
    "SPLIT_NAMES",
    "SpatialSplitResult",
    "build_baseline_pipeline",
    "build_baseline_spatial_split",
    "compute_exact_wall_distance_float64",
    "design_condition_split",
    "evaluate_verified_physics_on_batch",
    "load_and_validate_baseline_csv",
    "read_case_nodes_and_faces",
    "read_cell_zone_fields",
    "read_face_zone_fields",
    "read_fluent_header",
]
