"""Isolated split data loaders, stratified physics collocation samplers, and boundary batch samplers.

Strict leakage prevention rules:
- Train, validation, and test partitions are kept strictly isolated.
- Empty sub-splits (e.g., validation wall_intrados = 0 faces) are handled gracefully.
- Difficult trailing-edge wake-seam cells are preserved, never dropped.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle, compute_exact_wall_distance_float64
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
from src.training.config import BatchSamplingConfig, CollocationSamplingConfig


SplitName = Literal["train", "val", "test"]
ALLOWED_EVAL_SPLITS: Tuple[str, ...] = ("train", "val", "test")


def points_inside_closed_segments(
    points_xy: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
) -> np.ndarray:
    """Ray-casting point-in-polygon check against closed mesh wall segments (seg_a, seg_b)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    ax = seg_a[:, 0][None, :]
    ay = seg_a[:, 1][None, :]
    bx = seg_b[:, 0][None, :]
    by = seg_b[:, 1][None, :]

    px = pts[:, 0][:, None]
    py = pts[:, 1][:, None]

    # Ray along +x; straddle check avoids double-counting horizontal vertices
    cond_y = (ay > py) != (by > py)
    denom = np.where(by != ay, by - ay, 1.0)
    x_intersect = ax + (py - ay) * (bx - ax) / denom
    crossings = cond_y & (px < x_intersect)
    return (np.sum(crossings, axis=1) % 2) == 1


class CollocationSampler:
    """Stratified nondimensional collocation sampler for boundary layer, wake, and far field."""

    ZONE_BOUNDARY_LAYER = 0
    ZONE_WAKE = 1
    ZONE_FAR_FIELD = 2

    def __init__(
        self,
        wall_seg_a: np.ndarray,
        wall_seg_b: np.ndarray,
        config: CollocationSamplingConfig = CollocationSamplingConfig(),
        ref: ReferenceConditions = BASELINE_NACA0012,
        seed: int = 1042,
    ) -> None:
        self.wall_seg_a = np.asarray(wall_seg_a, dtype=np.float64)
        self.wall_seg_b = np.asarray(wall_seg_b, dtype=np.float64)
        self.config = config
        self.ref = ref
        self.rng = np.random.default_rng(seed)

    def _filter_outside_airfoil(self, coords_nd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        coords_si = coords_nd * self.ref.c
        inside = points_inside_closed_segments(coords_si, self.wall_seg_a, self.wall_seg_b)
        wall_dist_si = compute_exact_wall_distance_float64(coords_si, self.wall_seg_a, self.wall_seg_b)
        wall_dist_nd = wall_dist_si / self.ref.c
        valid = (~inside) & (wall_dist_nd >= self.config.min_wall_dist_nd)
        return coords_nd[valid], wall_dist_nd[valid]

    def _draw_region(
        self,
        target_count: int,
        generator_fn,
    ) -> Tuple[np.ndarray, np.ndarray]:
        collected_coords: List[np.ndarray] = []
        collected_wd: List[np.ndarray] = []
        total = 0
        attempts = 0
        while total < target_count:
            attempts += 1
            if attempts > 40:
                raise RuntimeError(
                    f"Unable to sample {target_count} valid exterior collocation points after {attempts} attempts."
                )
            draw_n = max(64, int(np.ceil((target_count - total) * 1.5)))
            cand_nd = generator_fn(draw_n)
            valid_nd, valid_wd = self._filter_outside_airfoil(cand_nd)
            if len(valid_nd) > 0:
                collected_coords.append(valid_nd)
                collected_wd.append(valid_wd)
                total += len(valid_nd)

        coords_cat = np.concatenate(collected_coords, axis=0)[:target_count]
        wd_cat = np.concatenate(collected_wd, axis=0)[:target_count]
        return coords_cat, wd_cat

    def sample(
        self,
        n_points: Optional[int] = None,
        dtype: torch.dtype = torch.float64,
        requires_grad_coords: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Sample a deterministic stratified collocation batch outside the NACA 0012 airfoil."""
        total = int(n_points if n_points is not None else self.config.total_points)
        n_bl = int(round(total * self.config.boundary_layer_fraction))
        n_wake = int(round(total * self.config.wake_fraction))
        n_ff = max(0, total - n_bl - n_wake)

        def _gen_bl(k: int) -> np.ndarray:
            x = self.rng.uniform(*self.config.boundary_layer_x_range, size=k)
            y = self.rng.uniform(*self.config.boundary_layer_y_range, size=k)
            return np.column_stack([x, y])

        def _gen_wake(k: int) -> np.ndarray:
            x = self.rng.uniform(*self.config.wake_x_range, size=k)
            y = self.rng.uniform(*self.config.wake_y_range, size=k)
            return np.column_stack([x, y])

        def _gen_ff(k: int) -> np.ndarray:
            r_min, r_max = self.config.far_field_radius_range
            # Log-uniform radial distribution resolves near-to-far transitions smoothly
            u_r = self.rng.uniform(np.log(r_min), np.log(r_max), size=k)
            r = np.exp(u_r)
            theta = self.rng.uniform(0.0, 2.0 * np.pi, size=k)
            x = 0.25 + r * np.cos(theta)
            y = r * np.sin(theta)
            return np.column_stack([x, y])

        c_bl, wd_bl = self._draw_region(n_bl, _gen_bl) if n_bl > 0 else (np.empty((0, 2)), np.empty((0,)))
        c_wk, wd_wk = self._draw_region(n_wake, _gen_wake) if n_wake > 0 else (np.empty((0, 2)), np.empty((0,)))
        c_ff, wd_ff = self._draw_region(n_ff, _gen_ff) if n_ff > 0 else (np.empty((0, 2)), np.empty((0,)))

        coords_nd = np.concatenate([c_bl, c_wk, c_ff], axis=0)
        wall_dist_nd = np.concatenate([wd_bl, wd_wk, wd_ff], axis=0)
        zone_ids = np.concatenate(
            [
                np.full(len(c_bl), self.ZONE_BOUNDARY_LAYER, dtype=np.int64),
                np.full(len(c_wk), self.ZONE_WAKE, dtype=np.int64),
                np.full(len(c_ff), self.ZONE_FAR_FIELD, dtype=np.int64),
            ]
        )

        perm = self.rng.permutation(len(coords_nd))
        coords_nd = coords_nd[perm]
        wall_dist_nd = wall_dist_nd[perm]
        zone_ids = zone_ids[perm]

        coords_t = torch.tensor(coords_nd, dtype=dtype)
        if requires_grad_coords:
            coords_t = coords_t.requires_grad_(True)

        return {
            "coords_nd": coords_t,
            "coords_si": torch.tensor(coords_nd * self.ref.c, dtype=dtype),
            "wall_dist_nd": torch.tensor(wall_dist_nd[:, None], dtype=dtype),
            "wall_dist_si": torch.tensor((wall_dist_nd * self.ref.c)[:, None], dtype=dtype),
            "zone_ids": torch.tensor(zone_ids, dtype=torch.int64),
        }


def _slice_tensor_dict(tensor_dict: Dict[str, torch.Tensor], indices: np.ndarray, requires_grad_coords: bool) -> Dict[str, torch.Tensor]:
    idx_t = torch.tensor(indices, dtype=torch.long)
    out: Dict[str, torch.Tensor] = {}
    for k, v in tensor_dict.items():
        if k == "coords_nd":
            t = v[idx_t].clone().detach()
            if requires_grad_coords:
                t = t.requires_grad_(True)
            out[k] = t
        else:
            out[k] = v[idx_t].clone().detach()
    return out


class IsolatedSplitDataProvider:
    """Provides strictly isolated interior and boundary batch sampling per Tier 1 split."""

    def __init__(
        self,
        bundle: BaselinePipelineBundle,
        batch_config: BatchSamplingConfig = BatchSamplingConfig(),
        dtype: torch.dtype = torch.float64,
        seed: int = 42,
    ) -> None:
        self.bundle = bundle
        self.batch_config = batch_config
        self.dtype = dtype
        self._rngs: Dict[str, np.random.Generator] = {
            "train": np.random.default_rng(seed + 101),
            "val": np.random.default_rng(seed + 202),
            "test": np.random.default_rng(seed + 303),
        }
        self._interior_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        self._boundary_cache: Dict[Tuple[str, str], Dict[str, torch.Tensor]] = {}
        self._verify_zero_partition_overlap()

    def _verify_zero_partition_overlap(self) -> None:
        labels = self.bundle.split_result.labels
        train_ids = set(np.flatnonzero(labels == "train").tolist())
        val_ids = set(np.flatnonzero(labels == "val").tolist())
        test_ids = set(np.flatnonzero(labels == "test").tolist())
        buf_ids = set(np.flatnonzero(labels == "buffer").tolist())
        pairs = [
            ("train", "val", train_ids & val_ids),
            ("train", "test", train_ids & test_ids),
            ("val", "test", val_ids & test_ids),
            ("train", "buffer", train_ids & buf_ids),
            ("val", "buffer", val_ids & buf_ids),
            ("test", "buffer", test_ids & buf_ids),
        ]
        for a, b, inter in pairs:
            if inter:
                raise RuntimeError(f"Partition leakage detected between {a} and {b}: {len(inter)} overlapping cells.")

    def _get_interior_split(self, split_name: SplitName) -> Dict[str, torch.Tensor]:
        if split_name not in ALLOWED_EVAL_SPLITS:
            raise ValueError(f"split_name must be one of {ALLOWED_EVAL_SPLITS}, got {split_name!r}")
        if split_name not in self._interior_cache:
            self._interior_cache[split_name] = self.bundle.get_interior_tensors(
                split_name, dtype=self.dtype, requires_grad_coords=False
            )
        return self._interior_cache[split_name]

    def _get_boundary_split(self, boundary_type: str, split_name: SplitName) -> Dict[str, torch.Tensor]:
        if split_name not in ALLOWED_EVAL_SPLITS:
            raise ValueError(f"split_name must be one of {ALLOWED_EVAL_SPLITS}, got {split_name!r}")
        key = (boundary_type, split_name)
        if key not in self._boundary_cache:
            self._boundary_cache[key] = self.bundle.get_boundary_tensors(
                boundary_type, split_name, dtype=self.dtype, requires_grad_coords=False
            )
        return self._boundary_cache[key]

    def split_counts(self) -> Dict[str, Dict[str, int]]:
        """Return interior and boundary face counts across isolated train/val/test partitions."""
        summary: Dict[str, Dict[str, int]] = {}
        for sp in ALLOWED_EVAL_SPLITS:
            interior = self._get_interior_split(sp)  # type: ignore[arg-type]
            b_counts = {}
            for btype in ("wall_extrados", "wall_intrados", "far_field_inflow", "far_field_outflow"):
                b_counts[btype] = int(self._get_boundary_split(btype, sp)["coords_nd"].shape[0])  # type: ignore[arg-type]
            summary[sp] = {
                "interior_cells": int(interior["coords_nd"].shape[0]),
                **b_counts,
                "wall_total": b_counts["wall_extrados"] + b_counts["wall_intrados"],
            }
        return summary

    def sample_interior_batch(
        self,
        split_name: SplitName,
        batch_size: Optional[int] = None,
        requires_grad_coords: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Sample a deterministic minibatch from a single isolated interior split."""
        data = self._get_interior_split(split_name)
        n_total = int(data["coords_nd"].shape[0])
        if batch_size is None:
            if split_name == "train":
                batch_size = self.batch_config.train_data_batch_size
            elif split_name == "val":
                batch_size = self.batch_config.val_data_batch_size
            else:
                batch_size = self.batch_config.test_data_batch_size

        k = min(int(batch_size), n_total)
        idx = self._rngs[split_name].choice(n_total, size=k, replace=False)
        batch = _slice_tensor_dict(data, idx, requires_grad_coords=requires_grad_coords)
        batch["split_name_tag"] = torch.tensor([ALLOWED_EVAL_SPLITS.index(split_name)], dtype=torch.int64)
        return batch

    def sample_boundary_batches(
        self,
        split_name: SplitName,
        requires_grad_coords: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Sample wall (extrados+intrados), inflow, and outflow boundary batches for one split."""
        extrados = self._get_boundary_split("wall_extrados", split_name)
        intrados = self._get_boundary_split("wall_intrados", split_name)
        inflow = self._get_boundary_split("far_field_inflow", split_name)
        outflow = self._get_boundary_split("far_field_outflow", split_name)

        # Combine extrados and intrados gracefully; e.g., val has 50 extrados and 0 intrados faces.
        wall_merged: Dict[str, torch.Tensor] = {}
        for key in extrados:
            if extrados[key].shape[0] == 0 and intrados[key].shape[0] == 0:
                wall_merged[key] = extrados[key]
            elif intrados[key].shape[0] == 0:
                wall_merged[key] = extrados[key]
            elif extrados[key].shape[0] == 0:
                wall_merged[key] = intrados[key]
            else:
                wall_merged[key] = torch.cat([extrados[key], intrados[key]], dim=0)

        rng = self._rngs[split_name]

        def _sample_b(b_dict: Dict[str, torch.Tensor], max_k: int, req_grad: bool) -> Dict[str, torch.Tensor]:
            n_avail = int(b_dict["coords_nd"].shape[0])
            if n_avail == 0:
                return _slice_tensor_dict(b_dict, np.empty((0,), dtype=np.int64), requires_grad_coords=req_grad)
            k = min(int(max_k), n_avail)
            idx = rng.choice(n_avail, size=k, replace=False)
            return _slice_tensor_dict(b_dict, idx, requires_grad_coords=req_grad)

        return {
            "wall": _sample_b(wall_merged, self.batch_config.wall_batch_size, requires_grad_coords),
            "inflow": _sample_b(inflow, self.batch_config.inflow_batch_size, False),
            "outflow": _sample_b(outflow, self.batch_config.outflow_batch_size, requires_grad_coords),
        }
