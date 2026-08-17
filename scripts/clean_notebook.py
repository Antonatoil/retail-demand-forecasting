from __future__ import annotations
import argparse
from pathlib import Path
import nbformat

def clean_notebook(source: Path, target: Path) -> None:
    notebook = nbformat.read(source, as_version=4)
    removed_errors = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        new_outputs = []
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                removed_errors += 1
                continue
            new_outputs.append(output)
        cell["outputs"] = new_outputs
        cell["execution_count"] = None
    target.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, target)
    print(f"Saved cleaned notebook: {target}")
    print(f"Removed error outputs: {removed_errors}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    clean_notebook(args.source, args.target)
