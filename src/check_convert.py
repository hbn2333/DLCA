# check_convert.py
"""
检查 @DS/converted 下每个 case：
- vox_*.npy: 由 DLCA + Grid 保存的体素 (grid[x, y, z])
- spheres_*.dat: 我们从 spheres.json 转成的 (cx, cy, cz, r)

检查方式：
- 用同一套 DLCA mask (generate_sphere_mask_odd + get_odd_pos)
  重新从 spheres_*.dat 重建一个 volume_recon
- 和 vox_*.npy 做 XOR，对比体素差异

如果 json -> dat 转换正确，并且坐标 / 半径单位没改，
理论上 diff_voxels 应该是 0（或极少）。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from paths import DS
from particle import get_odd_pos

CONVERTED_ROOT = DS / "converted"


# ---------- 读取 spheres_*.dat ----------

def load_spheres_dat(path: str | Path):
    """
    读取我们生成的 spheres_*.dat：
      # format: cx cy cz r
      # resolution: 200 200 200
    返回：res(int), spheres[np.ndarray, shape (N,4)]
    """
    path = Path(path)
    res = None
    spheres = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                low = line.lower()
                if low.startswith("# resolution"):
                    # 例如: "# resolution: 200 200 200"
                    parts = line.split(":")[1].split()
                    res = int(parts[0])
                continue

            parts = line.split()
            if len(parts) == 4:
                spheres.append([float(x) for x in parts])

    if res is None:
        raise ValueError(f"[error] resolution not found in header: {path}")

    return res, np.array(spheres, dtype=np.float32)


# ---------- 用 DLCA 风格重建体素 ----------

def rebuild_volume_from_spheres(sz: int, spheres: np.ndarray) -> np.ndarray:
    """
    按照 DLCA / Grid 的离散逻辑，从 (cx,cy,cz,r) 重建 volume。
    约定：
    - volume[x, y, z]，与 Grid 一致
    - (cx,cy,cz,r) 先四舍五入为 int
    """
    vol = np.zeros((sz, sz, sz), dtype=np.uint8)

    for i, (cx, cy, cz, r) in enumerate(spheres):
        ix = int(round(cx))
        iy = int(round(cy))
        iz = int(round(cz))
        ir = int(round(r))

        if ir <= 0:
            continue

        # 利用我们自己的奇数半径球 mask
        idx = get_odd_pos((ix, iy, iz), ir)  # 返回 (xs, ys, zs)

        # 做一下边界裁剪，避免越界
        xs, ys, zs = idx
        mask = (
            (xs >= 0) & (xs < sz) &
            (ys >= 0) & (ys < sz) &
            (zs >= 0) & (zs < sz)
        )
        xs = xs[mask]
        ys = ys[mask]
        zs = zs[mask]

        vol[xs, ys, zs] = 1

    return vol


# ---------- 对比一个 pair ----------

def check_one_pair(vox_path: Path, dat_path: Path, verbose: bool = True):
    grid_ref = np.load(vox_path)
    if grid_ref.ndim != 3:
        raise ValueError(f"{vox_path} is not 3D, shape={grid_ref.shape}")
    sz = grid_ref.shape[0]

    res, spheres = load_spheres_dat(dat_path)
    if res != sz:
        print(f"[warn] res mismatch: grid sz={sz}, dat res={res}")

    if verbose:
        print(f"  vox shape = {grid_ref.shape}, n_spheres = {spheres.shape[0]}")

    vol_recon = rebuild_volume_from_spheres(sz, spheres)

    if grid_ref.shape != vol_recon.shape:
        raise ValueError(f"shape mismatch: grid={grid_ref.shape}, recon={vol_recon.shape}")

    diff = np.logical_xor(grid_ref.astype(bool), vol_recon.astype(bool))
    n_diff = int(diff.sum())
    total = int(grid_ref.size)
    frac = n_diff / total

    if verbose:
        print(f"  diff voxels = {n_diff} / {total}  ({frac:.6%})")

    return n_diff, frac


# ---------- 扫描整个 converted 目录 ----------

def check_all_converted(root: Path = CONVERTED_ROOT):
    if not root.exists():
        print(f"[error] converted root not found: {root}")
        return

    print(f"[info] checking converted root: {root}\n")

    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue

        vox_files = sorted(sub.glob("vox_*.npy"))
        dat_files = sorted(sub.glob("spheres_*.dat"))

        if not vox_files or not dat_files:
            print(f"[skip] {sub.name}: no vox_*.npy or spheres_*.dat")
            continue

        vox_path = vox_files[0]
        dat_path = dat_files[0]

        print(f"[run] {sub.name}")
        print(f"  vox: {vox_path.name}")
        print(f"  dat: {dat_path.name}")
        try:
            n_diff, frac = check_one_pair(vox_path, dat_path, verbose=True)
        except Exception as e:
            print(f"  [ERROR] {e}")
        print("")


if __name__ == "__main__":
    print(f"CONVERTED_ROOT = {CONVERTED_ROOT}")
    check_all_converted()
    print("done.")
