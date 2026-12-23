"""The committed notebooks are exactly what tools/build_notebooks.py generates, and they are valid."""

import json
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import build_notebooks as B  # noqa: E402


def test_notebooks_are_up_to_date_and_valid():
    assert B.main(["--check"]) == 0, "run `python tools/build_notebooks.py`"
    for env in B.ENVIRONMENTS:
        for stage in B.STAGES:
            nb = nbformat.read(REPO / "notebooks" / env / f"{stage}.ipynb", as_version=4)
            nbformat.validate(nb)
            tags = [c.metadata.get("tags", []) for c in nb.cells]
            assert ["parameters"] in tags and ["environment"] in tags
            assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code")


def test_stage_cells_are_shared_between_environments():
    for stage in B.STAGES:
        shared = None
        for env in B.ENVIRONMENTS:
            nb = json.loads((REPO / "notebooks" / env / f"{stage}.ipynb").read_text(encoding="utf-8"))
            cells = ["".join(c["source"]) for c in nb["cells"]
                     if c["cell_type"] == "code" and "environment" not in c["metadata"].get("tags", [])]
            shared = shared or cells
            assert cells == shared
