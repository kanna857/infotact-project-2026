"""Shared session-scoped fixtures for Stage 1 training infrastructure dry-run tests."""

from __future__ import annotations

import pytest

from src.data.baseline_pipeline import BaselinePipelineBundle, build_baseline_pipeline


@pytest.fixture(scope="session")
def baseline_bundle() -> BaselinePipelineBundle:
    """Load the baseline CFD dataset + Tier 1 spatial split once per test session."""
    return build_baseline_pipeline()
