# convert_runs_to_dat.py
"""
把 runs 目录里的 spheres.json + grid.npy
转换成 make_voxels_spheres.py 风格的 .dat + 体素副本。

目录结构约定：
@DS/
  runs/
    cl_2025xxxx/
      grid.npy
      spheres.json
      ...
  converted/
    cl_2025xxxx/
      vox_cl_2025xxxx.npy
      spheres_cl_2025xxxx.dat

.dat 头信息格式兼容：
  # format: cx cy cz r  (float, pixel units)
  # resolution: 256 256 256
  # n_spheres: 400
  # generated_at: yyyy-mm-dd HH:MM:SS
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from paths import DS


RUNS_ROOT = DS / "runs"
CONVERTED_ROOT = DS / "converted"


def convert_one_run(run_dir: Path) -> Path | None:
    """
    将单个 run 目录转换为：
      converted/<run_name>/vox_<run_name>.npy
      converted/<run_name>/spheres_<run_name>.dat
    """
    grid_path = run_dir / "grid.npy"
    spheres_json = run_dir / "spheres.json"

    if not grid_path.exists() or not spheres_json.exists():
        print(f"[skip] {run_dir.name}: missing grid.npy or spheres.json")
        return None

    # 读取体素
    grid = np.load(grid_path)
    if grid.ndim != 3:
        raise ValueError(f"grid.npy in {run_dir} is not 3D, shape={grid.shape}")
    sz = grid.shape[0]  # 默认立方体

    # 读取 spheres.json
    data = json.loads(spheres_json.read_text(encoding="utf-8"))
    spheres = data.get("spheres", [])
    if len(spheres) == 0:
        print(f"[warn] {run_dir.name}: spheres.json has no spheres")
        return None

    arr = np.array(spheres, dtype=float)  # 形状 (N, 4) [r, x, y, z]
    if arr.shape[1] != 4:
        raise ValueError(f"spheres.json in {run_dir} must be Nx4, got {arr.shape}")

    # 重新排序: [cx, cy, cz, r]
    cxcyczr = arr[:, [1, 2, 3, 0]]

    # 输出目录
    out_dir = CONVERTED_ROOT / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 保存体素副本
    vox_path = out_dir / f"vox_{run_dir.name}.npy"
    np.save(vox_path, grid.astype(np.uint8))  # 保持 0/1

    # 保存 .dat
    dat_path = out_dir / f"spheres_{run_dir.name}.dat"
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("# format: cx cy cz r  (float, pixel units)")
    lines.append(f"# resolution: {sz} {sz} {sz}")
    lines.append(f"# n_spheres: {cxcyczr.shape[0]}")
    lines.append(f"# from_run_dir: {run_dir.name}")
    lines.append(f"# generated_at: {timestamp}")

    for cx, cy, cz, r in cxcyczr:
        lines.append(f"{cx:.6f} {cy:.6f} {cz:.6f} {r:.6f}")

    dat_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] {run_dir.name} -> {dat_path}")
    return dat_path


def convert_all_runs(runs_root: Path = RUNS_ROOT):
    """
    遍历 runs_root 下所有子目录，逐个转换。
    """
    if not runs_root.exists():
        print(f"[error] runs_root not found: {runs_root}")
        return

    for sub in sorted(runs_root.iterdir()):
        if not sub.is_dir():
            continue
        convert_one_run(sub)


if __name__ == "__main__":
    print(f"RUNS_ROOT     = {RUNS_ROOT}")
    print(f"CONVERTED_ROOT= {CONVERTED_ROOT}")
    convert_all_runs()
    print("done.")
