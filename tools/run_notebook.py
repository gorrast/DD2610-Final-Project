"""Run a notebook's code cells in this Python process, without a Jupyter kernel.

    python tools/run_notebook.py notebooks/local_rtx3080/01_lpft.ipynb --set SMOKE=True --set MODELS="['resnet18']"

Values given with --set (Python literals) replace those of the cell tagged `parameters`.
`--skip-environment` skips the cell tagged `environment` (used to test the shared cells of the
Kaggle and Colab notebooks here, with the environment variables set by the caller). No system Jupyter
folders are read, since no kernel or Jupyter server is started. `display` prints its argument.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path


def _display(*objs):
    for obj in objs:
        print(obj)


def run(path: Path, overrides: dict | None = None, skip_environment: bool = False) -> dict:
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    namespace = {"__name__": "__notebook__", "display": _display}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        tags = cell.get("metadata", {}).get("tags", [])
        if skip_environment and "environment" in tags:
            namespace.setdefault("WAIT_FOR_GPU", False)
            import duos  # noqa: F401  (sets the cache variables, as the environment cell does)
            continue
        source = "".join(cell["source"])
        source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%")))
        exec(compile(source, f"{Path(path).name}[cell {i}]", "exec"), namespace)
        if "parameters" in tags and overrides:
            namespace.update(overrides)
    return namespace


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--skip-environment", action="store_true")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        name, _, value = item.partition("=")
        overrides[name.strip()] = ast.literal_eval(value)
    run(args.notebook, overrides, args.skip_environment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
