"""Pytest configuration for tests/mms adding local directory for oracle imports."""

from pathlib import Path
import sys

MMS_DIR = str(Path(__file__).resolve().parent)
if MMS_DIR not in sys.path:
    sys.path.insert(0, MMS_DIR)
