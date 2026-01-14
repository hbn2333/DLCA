from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Dict

import numpy as np
from scipy.ndimage import distance_transform_edt

from config import RunConfig
from dlca_core import RadiusMix
from grid import Grid
from viz_vtk import png_grid
from main import run_once


@dataclass
class PipelineParams:
    """
    控制后处理的参数（步骤 2~6），与粒径分布无关。
    """
    shrink_vox: int = 2         # 第 3 步：向内收缩的体素距离
    crop_viz: int | None = None  # 可视化裁剪厚度；None 表示不裁剪
    mode: str = "surface"        # PNG 渲染模式："surface" 或 "volume"
    export_vtk: bool = False  # Save VTK for each step.


def _save_png(grid: Grid, path: Path, crop: int, mode: str):
    """
    渲染 PNG（白底等轴测），仅裁剪可视化，不影响数据。
    """
    if crop > 0:
        g_viz = grid.crop(crop)
    else:
        g_viz = grid
    png_grid(
        g_viz.grid,
        path,
        mode=mode,
        background=(1.0, 1.0, 1.0),
        box_color=(0.5, 0.5, 0.5),
        camera_preset="iso",
    )

def _write_vtk_structured_points(arr: np.ndarray, out_path: Path) -> None:
    """
    Minimal ASCII VTK (STRUCTURED_POINTS) writer.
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
        for i in range(0, flat.size, 20):
            chunk = flat[i : i + 20]
            f.write(" ".join(str(int(v)) for v in chunk) + "\n")


def _save_vtk(grid: Grid, out_path: Path) -> None:
    arr = grid.grid
    if hasattr(arr, "get"):
        arr = arr.get()
    arr = (arr > 0).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_vtk_structured_points(arr, out_path)

def step2_invert(grid_path: Path, out_dir: Path, crop_viz: int, mode: str) -> Dict[str, Path]:
    g = Grid.from_file(grid_path, device="cpu").invert_()
    out_grid = out_dir / "step2_invert.npy"
    g.save(out_grid.name, folder=out_grid.parent)
    out_png = out_dir / "step2_invert.png"
    _save_png(g, out_png, crop_viz, mode)
    return {"grid": out_grid, "png": out_png, "grid_obj": g}


def step3_shrink(g_inv: Grid, out_dir: Path, shrink_vox: int, crop_viz: int, mode: str) -> Dict[str, Path]:
    g_cpu = g_inv.copy().cpu_()
    # 反转后：1 表示原来的孔隙（现在当作实心骨架）；
    # 收缩针对这些 1（骨架），而不是原来的球。
    solid_mask = g_cpu.grid.astype(bool)
    dist = distance_transform_edt(solid_mask)
    core = (dist >= float(shrink_vox)).astype(np.uint8)
    g_core = Grid(core, device="cpu")
    out_grid = out_dir / "step3_shrink.npy"
    g_core.save(out_grid.name, folder=out_grid.parent)
    out_png = out_dir / "step3_shrink.png"
    _save_png(g_core, out_png, crop_viz, mode)
    return {"grid": out_grid, "png": out_png, "grid_obj": g_core}


def step4_surface(g_core: Grid, out_dir: Path, crop_viz: int, mode: str) -> Dict[str, Path]:
    g_surf = g_core.create_border_2()
    out_grid = out_dir / "step4_surface.npy"
    g_surf.save(out_grid.name, folder=out_grid.parent)
    out_png = out_dir / "step4_surface.png"
    _save_png(g_surf, out_png, crop_viz, mode)
    return {"grid": out_grid, "png": out_png, "grid_obj": g_surf}


def step5_add_particles(
    g_surface: Grid,
    out_dir: Path,
    cfg_surface: RunConfig,
    crop_viz: int,
    mode: str,
) -> Dict[str, Path]:
    """
    在表面上随机放置新粒子，半径/数量来自 cfg_surface。
    使用表面体素位置作为可选中心，防止越界。
    """
    mix = RadiusMix(
        radii=cfg_surface.radii_spec.radii,
        weights=cfg_surface.radii_spec.weights,
        n_total=cfg_surface.radii_spec.n_total,
    )
    radii_seq = mix.sample_radius_sequence(seed=cfg_surface.dlca_params.seed)
    max_r = int(radii_seq.max())

    positions = g_surface.get_idx(pore=False, limit=max_r)
    if positions.shape[0] == 0:
        raise RuntimeError("Surface has no solid voxels after limiting by radius.")

    rng = np.random.default_rng(cfg_surface.dlca_params.seed)
    g_new = Grid.from_zero_cube(g_surface.grid.shape[0], device="cpu")
    for r in radii_seq:
        ridx = rng.integers(0, positions.shape[0])
        center = tuple(int(v) for v in positions[ridx].tolist())
        g_new.place_sphere_odd_(center, int(r))

    out_grid = out_dir / "step5_surface_particles.npy"
    g_new.save(out_grid.name, folder=out_grid.parent)
    out_png = out_dir / "step5_surface_particles.png"
    _save_png(g_new, out_png, crop_viz, mode)
    return {"grid": out_grid, "png": out_png, "grid_obj": g_new}


def step6_union(g_inv: Grid, g_new: Grid, out_dir: Path, crop_viz: int, mode: str) -> Dict[str, Path]:
    g_union = Grid((g_inv.grid | g_new.grid).astype(np.uint8), device="cpu")
    out_grid = out_dir / "step6_union.npy"
    g_union.save(out_grid.name, folder=out_grid.parent)
    out_png = out_dir / "step6_union.png"
    _save_png(g_union, out_png, crop_viz, mode)
    return {"grid": out_grid, "png": out_png, "grid_obj": g_union}


def run_full_pipeline(
    cfg_step1: RunConfig,
    cfg_step5: RunConfig,
    params: PipelineParams,
    *,
    log_every: int = 50,
) -> Dict[str, Path]:
    """
    完整执行 1~6 步：
      1) DLCA 放球（cfg_step1），run_dir 由 run_once 生成
      2) 反转
      3) 收缩
      4) 提取外表面
      5) 按 cfg_step5 的粒径分布在表面撒粒子
      6) 并集
    所有体素与 PNG 都保存在 step1 的 run_dir 下。
    """
    # Step1
    g_final, radius_pos_final, run_dir, phi_meta = run_once(cfg_step1, log_every=log_every)
    crop_viz = int(params.crop_viz) if params.crop_viz is not None else int(cfg_step1.cl_params.crop)
    mode = params.mode

    # step1 产物
    step1_grid = run_dir / "grid.npy"
    step1_png = run_dir / "preview_cut.png"
    if not step1_png.exists():
        step1_png = run_dir / "preview_full.png"

    # Step2
    res2 = step2_invert(step1_grid, run_dir, crop_viz, mode)
    # Step3
    res3 = step3_shrink(res2["grid_obj"], run_dir, params.shrink_vox, crop_viz, mode)
    # Step4
    res4 = step4_surface(res3["grid_obj"], run_dir, crop_viz, mode)
    # Step5
    res5 = step5_add_particles(res4["grid_obj"], run_dir, cfg_step5, crop_viz, mode)
    # Step6
    res6 = step6_union(res2["grid_obj"], res5["grid_obj"], run_dir, crop_viz, mode)

    vtk_outputs: Dict[str, Path] = {}
    if params.export_vtk:
        for key, grid_obj, filename in (
            ("step1", g_final, "step1_grid.vtk"),
            ("step2", res2["grid_obj"], "step2_invert.vtk"),
            ("step3", res3["grid_obj"], "step3_shrink.vtk"),
            ("step4", res4["grid_obj"], "step4_surface.vtk"),
            ("step5", res5["grid_obj"], "step5_surface_particles.vtk"),
            ("step6", res6["grid_obj"], "step6_union.vtk"),
        ):
            out_path = run_dir / filename
            _save_vtk(grid_obj, out_path)
            vtk_outputs[f"{key}_vtk"] = out_path

    return dict(
        run_dir=run_dir,
        step1_grid=step1_grid,
        step1_png=step1_png,
        step2_grid=res2["grid"],
        step2_png=res2["png"],
        step3_grid=res3["grid"],
        step3_png=res3["png"],
        step4_grid=res4["grid"],
        step4_png=res4["png"],
        step5_grid=res5["grid"],
        step5_png=res5["png"],
        step6_grid=res6["grid"],
        step6_png=res6["png"],
        **vtk_outputs,
    )
