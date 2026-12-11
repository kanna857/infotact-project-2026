"""Reproducible split manifests, checksums, and frozen preprocessing specifications."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping

from src.data.spatial_split import SpatialSplitResult


def compute_file_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 checksum streaming in 4 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def compute_split_assignment_hash(split_result: SpatialSplitResult) -> str:
    """Compute SHA-256 digest of deterministic split label array for repeatability audits."""
    return hashlib.sha256(split_result.labels.tobytes()).hexdigest().upper()


def build_split_manifest(
    split_result: SpatialSplitResult,
    csv_path: Path,
    cas_path: Path,
    dat_path: Path,
    shared_edges: Mapping[str, int],
    min_centroid_gaps_m: Mapping[str, float],
    train_scaler: Mapping[str, Mapping[str, float]],
    duplicate_coords: int,
) -> Dict[str, object]:
    """Assemble an immutable manifest capturing split, scaler, and checksum metadata."""
    return {
        "case_id": "Baseline_NACA_0012_M03_AoA10",
        "operating_condition": {"mach": 0.3, "aoa_deg": 10.0, "re_c": 3039924.39},
        "source_checksums_sha256": {
            "csv": compute_file_sha256(csv_path),
            "cas": compute_file_sha256(cas_path),
            "dat": compute_file_sha256(dat_path),
        },
        "split_parameters": {
            "method": "physical_regime_spatial_blocks_with_mesh_hop_buffer",
            "seed": split_result.seed,
            "buffer_hops": split_result.buffer_hops,
            "total_cells": int(len(split_result.labels)),
            "counts": dict(split_result.counts),
            "percentages": dict(split_result.percentages),
            "regime_breakdown": dict(split_result.regime_counts),
            "labels_sha256": compute_split_assignment_hash(split_result),
        },
        "leakage_checks": {
            "duplicate_coordinates": duplicate_coords,
            "shared_mesh_edges": dict(shared_edges),
            "min_centroid_separation_m": dict(min_centroid_gaps_m),
        },
        "preprocessing_specification": {
            "physical_scales_fixed": True,
            "statistical_scaler_fit_scope": "train_only",
            "train_fitted_scaler": {k: dict(v) for k, v in train_scaler.items()},
        },
    }


def save_manifest_json(manifest: Mapping[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
