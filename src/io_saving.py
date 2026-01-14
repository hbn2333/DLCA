# io_saving.py
"""
运行结果保存：
- 使用时间戳 run_dir；
- 保存 config.json / grid.npy / spheres.json 等。
"""

from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from paths import new_run_dir
from config import RunConfig


def save_grid_npy(grid_array, out_path: Path) -> None:
    """
    简单的 numpy 保存封装。
    grid_array: numpy 或 cupy 数组（调用方提前 .get 也可以）
    """
    import numpy as np

    # 若是 CuPy 数组，转换到 CPU
    try:
        import cupy as cp
        if isinstance(grid_array, cp.ndarray):
            grid_array = grid_array.get()
    except Exception:
        # 没装 cupy 就当成普通 numpy 用
        pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, grid_array)


def save_spheres_json(radius_pos, out_path: Path, extra_meta: Optional[dict] = None) -> None:
    """
    保存球列表到 json。
    radius_pos: list/array of (r, x, y, z)
    """
    payload = {
        "spheres": [],
        "meta": extra_meta or {},
    }

    # 转成纯 Python 类型，避免 numpy.int 等 json 不兼容
    for item in radius_pos:
        # item 可能是 (r, x, y, z) 或 [r, x, y, z]
        payload["spheres"].append([int(v) for v in item])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def save_run(
    cfg: RunConfig,
    grid,
    radius_pos=None,
    prefix: str = "cl",
) -> Path:
    """
    高层入口：保存一次运行的所有主要信息。

    输入：
    - cfg: RunConfig
    - grid: Grid3D 实例，或直接是 3D 数组（numpy/cupy）
    - radius_pos: (可选) 球列表 [ (r,x,y,z), ... ]，若为 None 尝试从 grid.radius_pos 读取
    - prefix: run 目录前缀，例如 'cl'、'test'，最终目录类似 cl_20251121-143012

    返回：
    - run_dir: Path
    """
    from paths import DS  # 保留 DS 以兼容旧习惯

    run_dir = new_run_dir(prefix=prefix)

    # 1) 保存配置
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    # 2) 保存网格
    # 如果传进来的是 Grid3D/老Grid 对象，尝试取其 .grid
    grid_arr = getattr(grid, "grid", grid)
    grid_path = run_dir / "grid.npy"
    save_grid_npy(grid_arr, grid_path)

    # 3) 保存球列表（如果有）
    if radius_pos is None:
        radius_pos = getattr(grid, "radius_pos", None)

    if radius_pos is not None:
        spheres_path = run_dir / "spheres.json"
        meta = {
            "note": "spheres as [r, x, y, z]",
            "sz": int(grid_arr.shape[0]),
            "DS": str(DS),
        }
        save_spheres_json(radius_pos, spheres_path, extra_meta=meta)

    return run_dir
# 示例用法
if __name__ == "__main__":
    from config import RadiiSpec, DLCAClusterParams, CLGrowthParams, RunConfig
    import numpy as np

    # 构造示例配置
    radii_spec = RadiiSpec(radii=[5, 10, 15], weights=[0.2, 0.5, 0.3], n_total=10000)
    dlca_params = DLCAClusterParams(box_size=300, max_steps=5000, stop_clusters=10, seed=123)
    cl_params = CLGrowthParams(adhesion_radius=2.5, crop=15, target_phi=0.65, phi_tol=0.01, max_backoff=5, device="gpu")
    config = RunConfig(tag="example_run", radii_spec=radii_spec,
                       dlca_params=dlca_params, cl_params=cl_params)

    # 构造示例网格数据
    grid_data = np.random.randint(0, 2, size=(300, 300, 300), dtype=np.uint8)

    # 构造示例球列表
    spheres = [(5, 50, 50, 50), (10, 100, 100, 100), (15, 150, 150, 150)]

    # 保存运行结果
    run_directory = save_run(config, grid_data, radius_pos=spheres, prefix="test")
    print(f"Run data saved to: {run_directory}")
