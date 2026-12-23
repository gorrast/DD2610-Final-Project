"""Test configuration: temporary files go under artifacts/ and no test reads the real datasets."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def pytest_configure(config):
    if not config.option.basetemp:
        config.option.basetemp = str(REPO / "artifacts" / "pytest")
    os.environ.setdefault("DUOS_NUM_WORKERS", "0")


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Point artifacts, configs, splits and results at a temporary folder."""
    for name in ("ARTIFACTS", "CONFIGS", "SPLITS", "RESULTS", "EXPORT"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setenv(f"DUOS_{name}", str(path))
    return tmp_path
