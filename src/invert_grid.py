from __future__ import annotations

from pathlib import Path

from grid import Grid
from viz_vtk import png_grid


def invert_and_png(
    grid_path: str | Path,
    *,
    crop: int = 0,
    mode: str = "surface",
    out_grid_path: str | Path | None = None,
    out_png_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """
    加载体素 -> 反转孔隙/粒子 -> 可选裁剪 -> 保存体素与 PNG。
    返回 (out_grid_path, out_png_path)。
    """
    grid_path = Path(grid_path)
    if out_grid_path is None:
        out_grid_path = grid_path.with_name(grid_path.stem + "_invert.npy")
    if out_png_path is None:
        out_png_path = grid_path.with_name(grid_path.stem + "_invert.png")

    g = Grid.from_file(grid_path)
    g.invert_()  # 0/1 互换：孔隙 <-> 粒子

    if crop > 0:
        g_viz = g.crop(crop)
    else:
        g_viz = g

    out_grid_path = Path(out_grid_path)
    out_grid_path.parent.mkdir(parents=True, exist_ok=True)
    g.save(out_grid_path.name, folder=out_grid_path.parent)

    out_png_path = Path(out_png_path)
    png_grid(
        g_viz.grid,
        out_png_path,
        mode=mode,
        background=(1.0, 1.0, 1.0),
        box_color=(0.5, 0.5, 0.5),
        camera_preset="iso",
    )

    return out_grid_path, out_png_path


if __name__ == "__main__":
    # 简单用法示例
    invert_and_png(
        "grid_full.npy",
        crop=0,
        mode="surface",
    )
