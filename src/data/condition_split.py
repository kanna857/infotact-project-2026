"""Multi-condition operating-regime splitting rules (Tiers 1-4).

IMPORTANT: Only Baseline (M = 0.3, AoA = 10 deg) currently exists. Proposed Cases 2-6
and Reynolds extensions are explicitly flagged available=False and cannot be executed
until verified CFD simulations are completed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class OperatingConditionCase:
    """Metadata describing a complete CFD simulation operating condition."""

    case_id: str
    mach: float
    aoa_deg: float
    reynolds: Optional[float]
    available: bool
    dataset_path: Optional[str] = None
    notes: str = ""

    @property
    def condition_key(self) -> Tuple[float, float, Optional[float]]:
        return (self.mach, self.aoa_deg, self.reynolds)


AEROTWIN_CASE_MATRIX: Tuple[OperatingConditionCase, ...] = (
    OperatingConditionCase(
        case_id="Baseline",
        mach=0.3,
        aoa_deg=10.0,
        reynolds=3039924.39,
        available=True,
        dataset_path="datasets/processed/naca0012_cell_data.csv",
        notes="Existing Fluent 16.2 steady compressible RANS + SA baseline (593,208 cells)",
    ),
    OperatingConditionCase(
        case_id="Case_2",
        mach=0.3,
        aoa_deg=0.0,
        reynolds=None,
        available=False,
        notes="Proposed unseen zero-lift AoA case (not yet generated)",
    ),
    OperatingConditionCase(
        case_id="Case_3",
        mach=0.3,
        aoa_deg=5.0,
        reynolds=None,
        available=False,
        notes="Proposed unseen mid AoA interpolation case (not yet generated)",
    ),
    OperatingConditionCase(
        case_id="Case_4",
        mach=0.3,
        aoa_deg=15.0,
        reynolds=None,
        available=False,
        notes="Proposed unseen high AoA case (not yet generated)",
    ),
    OperatingConditionCase(
        case_id="Case_5",
        mach=0.2,
        aoa_deg=10.0,
        reynolds=None,
        available=False,
        notes="Proposed unseen low Mach case (not yet generated)",
    ),
    OperatingConditionCase(
        case_id="Case_6",
        mach=0.4,
        aoa_deg=10.0,
        reynolds=None,
        available=False,
        notes="Proposed unseen higher Mach case (not yet generated)",
    ),
)


@dataclass(frozen=True)
class ConditionSplitPlan:
    """Grouped split plan holding complete operating conditions as indivisible units."""

    tier_name: str
    train_cases: Tuple[OperatingConditionCase, ...]
    val_cases: Tuple[OperatingConditionCase, ...]
    test_cases: Tuple[OperatingConditionCase, ...]
    executable_now: bool


def design_condition_split(
    cases: Iterable[OperatingConditionCase],
    tier_name: str,
    test_case_ids: Iterable[str],
    val_case_ids: Iterable[str] = (),
    require_available: bool = True,
) -> ConditionSplitPlan:
    """Group complete operating conditions into disjoint Train / Val / Test splits.

    Enforces zero operating-condition overlap across splits and refuses execution
    when required CFD simulations do not yet exist (unless dry-run blueprint mode
    require_available=False is explicitly requested).
    """
    case_map: Dict[str, OperatingConditionCase] = {c.case_id: c for c in cases}
    test_set = list(test_case_ids)
    val_set = list(val_case_ids)

    for cid in test_set + val_set:
        if cid not in case_map:
            raise KeyError(f"Unknown operating condition case_id: {cid}")

    overlap_tv = set(test_set) & set(val_set)
    if overlap_tv:
        raise ValueError(f"Condition leakage detected between Val and Test: {sorted(overlap_tv)}")

    train_cases: List[OperatingConditionCase] = []
    val_cases: List[OperatingConditionCase] = [case_map[cid] for cid in val_set]
    test_cases: List[OperatingConditionCase] = [case_map[cid] for cid in test_set]
    held_out = set(test_set) | set(val_set)

    for c in cases:
        if c.case_id not in held_out:
            train_cases.append(c)

    if not train_cases or not test_cases:
        raise ValueError("Condition split requires at least one train case and one test case.")

    # Guard against condition duplication under distinct case IDs
    train_keys = {c.condition_key for c in train_cases}
    val_keys = {c.condition_key for c in val_cases}
    test_keys = {c.condition_key for c in test_cases}
    if (train_keys & test_keys) or (val_keys & test_keys) or (train_keys & val_keys):
        raise ValueError("Identical (Mach, AoA, Re) operating condition found across multiple splits.")

    all_used = train_cases + val_cases + test_cases
    executable_now = all(c.available for c in all_used)
    if require_available and not executable_now:
        missing = [c.case_id for c in all_used if not c.available]
        raise RuntimeError(
            f"{tier_name} split cannot be executed yet; missing CFD simulations: {missing}"
        )

    return ConditionSplitPlan(
        tier_name=tier_name,
        train_cases=tuple(train_cases),
        val_cases=tuple(val_cases),
        test_cases=tuple(test_cases),
        executable_now=executable_now,
    )
