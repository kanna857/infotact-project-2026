"""Thermal collocation sampling and synthetic analytical benchmark datasets."""

from src.thermal.data.collocation import BOUNDARY_FACES, sample_thermal_collocation
from src.thermal.data.synthetic_benchmarks import SeparableTransientBenchmark

__all__ = [
    "BOUNDARY_FACES",
    "SeparableTransientBenchmark",
    "sample_thermal_collocation",
]
