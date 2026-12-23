"""The committed notebooks are valid, and they ran the code that tools/build_notebooks.py generates."""

import sys
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import build_notebooks as B  # noqa: E402


def code(nb):
    """The code cells, without the parameters cell (chosen by hand for each run)."""
    return [c.source.strip() for c in nb.cells
            if c.cell_type == "code" and "parameters" not in c.metadata.get("tags", [])]


def test_notebooks_are_valid_and_ran_the_generated_code():
    for env in B.ENVIRONMENTS:
        for stage in B.STAGES:
            nb = nbformat.read(REPO / "notebooks" / env / f"{stage}.ipynb", as_version=4)
            nbformat.validate(nb)
            tags = [c.metadata.get("tags", []) for c in nb.cells]
            assert ["parameters"] in tags and ["environment"] in tags
            assert code(nb) == code(B.build(env, stage)), f"{env}/{stage}"
