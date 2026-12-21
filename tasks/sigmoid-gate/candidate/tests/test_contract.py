"""Starter host test; replace it with tests of your emulation and plan."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kernel  # noqa: E402


def test_run_is_the_entry_point():
    assert callable(kernel.run)
