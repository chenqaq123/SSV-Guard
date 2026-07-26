#!/usr/bin/env python
"""Strip outputs, execution counts and environment metadata from notebooks.

Notebook outputs embed rendered images and printed results, which bloat the
repository and are experiment artifacts rather than code.  Kernel metadata also
leaks the interpreter path of whoever ran the notebook last.

    python tools/strip_notebook_outputs.py notebooks/*.ipynb
    python tools/strip_notebook_outputs.py --check .        # non-zero if dirty
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Keys that pin a notebook to one machine or one interpreter installation.
DROP_METADATA = {"kernelspec", "language_info", "interpreter", "vscode", "colab"}


def strip(notebook: dict) -> bool:
    """Remove outputs and machine-specific metadata; return True if changed."""

    changed = False

    for key in list(notebook.get("metadata", {})):
        if key in DROP_METADATA:
            del notebook["metadata"][key]
            changed = True

    for cell in notebook.get("cells", []):
        if cell.get("outputs"):
            cell["outputs"] = []
            changed = True
        elif "outputs" in cell and cell["outputs"] != []:
            cell["outputs"] = []
            changed = True
        if cell.get("execution_count") is not None:
            cell["execution_count"] = None
            changed = True
        for key in list(cell.get("metadata", {})):
            if key in DROP_METADATA or key == "execution":
                del cell["metadata"][key]
                changed = True
    return changed


def iter_notebooks(targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for target in targets:
        path = Path(target)
        paths.extend(sorted(path.rglob("*.ipynb")) if path.is_dir() else [path])
    return [p for p in paths if ".ipynb_checkpoints" not in p.parts]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", help="Notebook files or directories")
    parser.add_argument("--check", action="store_true", help="Report without writing")
    args = parser.parse_args()

    dirty: list[Path] = []
    for path in iter_notebooks(args.targets):
        with path.open("r", encoding="utf-8") as handle:
            notebook = json.load(handle)
        before = path.stat().st_size
        if not strip(notebook):
            continue
        dirty.append(path)
        if args.check:
            print(f"would strip {path}")
            continue
        with path.open("w", encoding="utf-8") as handle:
            json.dump(notebook, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        print(f"stripped {path}: {before / 1024:.0f} KiB -> {path.stat().st_size / 1024:.0f} KiB")

    if args.check and dirty:
        print(f"{len(dirty)} notebook(s) still carry outputs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
