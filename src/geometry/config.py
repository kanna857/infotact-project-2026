"""Configuration, dependency inspection, and provenance constants for M3 3D geometry pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import sys
from typing import Any, Dict, Tuple


SYNTHETIC_GEOMETRY_LABEL: str = "SYNTHETIC_DEMONSTRATION_GEOMETRY_NOT_REAL_CAD"

ALLOWED_SURFACE_ZONES: Tuple[str, ...] = (
    "leading_edge",
    "trailing_edge",
    "pressure_side",
    "suction_side",
    "blade_root",
    "blade_tip",
    "cooling_channel",
    "UNKNOWN",
)


def inspect_geometry_dependencies() -> Dict[str, Any]:
    """Audit Python environment and optional 3D mesh/visualization libraries without mutating env."""
    report: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "packages": {},
    }
    for pkg in ("numpy", "scipy", "torch", "matplotlib", "vtk", "pyvista", "meshio", "trimesh", "plotly"):
        try:
            mod = __import__(pkg)
            report["packages"][pkg] = {
                "installed": True,
                "version": str(getattr(mod, "__version__", "installed")),
            }
        except Exception as exc:
            report["packages"][pkg] = {
                "installed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return report


@dataclass(frozen=True)
class SyntheticBladeConfig:
    """Configurable parametric specification for the synthetic demonstration blade (NOT real CAD)."""

    geometry_id: str = "synthetic_twisted_blade_demo_v1"
    span_m: float = 2.5
    root_chord_m: float = 1.0
    tip_chord_m: float = 0.55
    twist_root_deg: float = 0.0
    twist_tip_deg: float = 28.0
    max_thickness_ratio: float = 0.14
    camber_ratio: float = 0.08
    sweep_tip_chord_frac: float = 0.16
    n_span: int = 28
    n_chord: int = 44
    units: str = "synthetic_meters_demo"
    seed: int = 42
    label: str = SYNTHETIC_GEOMETRY_LABEL

    def __post_init__(self) -> None:
        if self.span_m <= 0.0 or self.root_chord_m <= 0.0 or self.tip_chord_m <= 0.0:
            raise ValueError("Span and chord dimensions must be strictly positive.")
        if self.n_span < 4 or self.n_chord < 12 or (self.n_chord % 2 != 0):
            raise ValueError("Require n_span >= 4 and even n_chord >= 12.")
        if not (0.02 <= self.max_thickness_ratio <= 0.45):
            raise ValueError("max_thickness_ratio out of reasonable smooth airfoil bounds [0.02, 0.45].")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
