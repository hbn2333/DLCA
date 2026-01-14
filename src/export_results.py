from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile as tiff

from paths import RUNS_DIR


def _find_latest_run_with(file_name: str) -> Optional[Path]:
    candidates = []
    for p in RUNS_DIR.iterdir():
        if not p.is_dir():
            continue
        f = p / file_name
        if f.exists():
            candidates.append((f.stat().st_mtime, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _write_vtk_structured_points(arr: np.ndarray, out_path: Path):
    """
    Minimal ASCII VTK (STRUCTURED_POINTS) writer, so we don't depend on vtk Python bindings.
    Assumes arr shape is (x, y, z) with values 0/1.
    """
    sx, sy, sz = arr.shape
    flat = arr.ravel(order="F")  # x fastest
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"{out_path.name}\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {sx} {sy} {sz}\n")
        f.write("ORIGIN 0 0 0\n")
        f.write("SPACING 1 1 1\n")
        f.write(f"POINT_DATA {flat.size}\n")
        f.write("SCALARS volume unsigned_char 1\n")
        f.write("LOOKUP_TABLE default\n")
        # Write 20 numbers per line for readability
        for i in range(0, flat.size, 20):
            chunk = flat[i : i + 20]
            f.write(" ".join(str(int(v)) for v in chunk) + "\n")


def export_run(run_dir: Path, grid_name: str = "step6_union.npy") -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    grid_path = run_dir / grid_name
    if not grid_path.exists():
        raise FileNotFoundError(f"{grid_path} not found.")

    arr = np.load(grid_path)
    arr = (arr > 0).astype(np.uint8)

    vtk_path = run_dir / (grid_path.stem + ".vtk")
    _write_vtk_structured_points(arr, vtk_path)

    tiff_path = run_dir / (grid_path.stem + ".tiff")
    tiff.imwrite(tiff_path, arr, photometric="minisblack")

    return vtk_path, tiff_path


def main():
    parser = argparse.ArgumentParser(description="Export final grid to VTK and 3D TIFF.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory containing step6_union.npy (default: latest one under @DS/runs).",
    )
    parser.add_argument(
        "--grid-name",
        type=str,
        default="step6_union.npy",
        help="Grid filename inside run_dir to export (default: step6_union.npy).",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if run_dir is None:
        run_dir = _find_latest_run_with(args.grid_name)
        if run_dir is None:
            raise SystemExit(f"No run directory with {args.grid_name} found under {RUNS_DIR}.")
        print(f"[export] use latest run_dir: {run_dir}")

    vtk_path, tiff_path = export_run(run_dir, grid_name=args.grid_name)
    print(f"[export] VTK written to : {vtk_path}")
    print(f"[export] 3D TIFF written to: {tiff_path}")


if __name__ == "__main__":
    main()
