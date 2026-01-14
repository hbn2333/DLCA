# run_cl_geom.py
"""
正式版多粒径催化层几何生成脚本（路线 B）

功能：
1. 使用 config.RunConfig 中的:
   - RadiiSpec: 粒径+权重+总数
   - DLCAClusterParams: 用 box_size 当作本路线的 sz
   - CLGrowthParams: 用 adhesion_radius / crop / device 等控制生长和可视化
2. 调用 growth_geom_adp.grow_cluster_geom 做几何生长：
   - 得到 Grid 对象（体素）
   - 得到 radius_pos 列表（(r, x, y, z)）
   - 得到 phi_history（裁剪区域孔隙率随步数变化）
3. 若设置 target_phi，则根据 phi_history 找到最接近目标孔隙率的那一步，
   用前 N 个球重新构建一个“最佳”网格。
4. 使用 io_saving.save_run：
   - 自动创建带时间戳的 run 目录
   - 保存 config.json、grid.npy（体素）、spheres.json（球列表）
5. 使用 viz_vtk.png_grid:
   - 对最终结构做一次 crop（模拟“切掉一圈”样品边界）
   - 渲染 cut 后的 3D PNG 预览。

使用方法：
> python run_cl_geom.py

然后根据需要在 main() 里改 RunConfig 中的参数。
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import numpy as np

from config import RadiiSpec, DLCAClusterParams, CLGrowthParams, RunConfig
from dlca_core import (
    GrowthParams,
    RadiusMix,
    grow_cluster_geom,
    find_step_for_target_phi,
)
from grid import Grid
from io_saving import save_run
from viz_vtk import png_grid


# ----------------- 把 RunConfig 映射到 GrowthParams / RadiusMix -----------------


def build_growth_params(cfg: RunConfig) -> Tuple[GrowthParams, RadiusMix]:
    """
    从 RunConfig 中构造:
      - GrowthParams（几何生长参数）
      - RadiusMix（多粒径混合）
    """
    # 用 dlca_params.box_size 当作本路线的立方体边长 sz
    sz = cfg.dlca_params.box_size

    gp = GrowthParams(
        sz=sz,
        crop=cfg.cl_params.crop,
        d=cfg.cl_params.adhesion_radius,
        device=cfg.cl_params.device,
        margin=20,
        max_steps=None,  # 默认用完所有球；如需限制可改
    )

    mix = RadiusMix(
        radii=cfg.radii_spec.radii,
        weights=cfg.radii_spec.weights,
        n_total=cfg.radii_spec.n_total,
    )

    return gp, mix


# ----------------- 针对 target_phi 的重建辅助 -----------------


def rebuild_grid_for_phi(
    sz: int,
    device: str,
    radius_pos,
    phi_history,
    target_phi: float | None,
    crop: int,
):
    """
    根据目标孔隙率 target_phi，从 phi_history 中找到最接近的那一步，
    然后用前 N 个球重新构建一个新的 Grid。

    若 target_phi 为 None，则直接返回“完整结构”所需的信息（不截断）。
    """
    if (target_phi is None) or (len(phi_history) == 0):
        # 不做截断，全部使用
        n_spheres_final = len(radius_pos)
        print(f"[rebuild_grid_for_phi] target_phi is None, use all {n_spheres_final} spheres.")
        g = Grid.from_zero_cube(sz, device=device)
        for r, x, y, z in radius_pos:
            g.place_sphere_odd_((int(x), int(y), int(z)), int(r))
        # 重新计算一下 phi(crop)
        phi_final = float(g.crop(crop).fraction())
        return g, radius_pos, dict(
            n_spheres=n_spheres_final,
            phi_crop=phi_final,
            target_phi=None,
            mode="full",
        )

    # 有 target_phi，根据历史记录寻找最佳步
    step_idx, n_spheres, phi_best = find_step_for_target_phi(
        phi_history, phi_target=target_phi
    )
    print(
        f"[rebuild_grid_for_phi] target_phi={target_phi:.4f}, "
        f"best step={step_idx}, n_spheres={n_spheres}, phi(crop)≈{phi_best:.4f}"
    )

    # 用前 n_spheres 个球重建
    g = Grid.from_zero_cube(sz, device=device)
    selected = radius_pos[:n_spheres]
    for r, x, y, z in selected:
        g.place_sphere_odd_((int(x), int(y), int(z)), int(r))

    # 为了确认，重新算一次当前结构的 phi(crop)
    phi_check = float(g.crop(crop).fraction())
    print(f"  [rebuild] recomputed phi(crop)={phi_check:.4f}")

    meta = dict(
        n_spheres=n_spheres,
        phi_crop=phi_check,
        target_phi=target_phi,
        step_idx=step_idx,
        mode="target_phi",
    )
    return g, selected, meta

##=======----------------- 统一构造 RunConfig 的辅助 -----------------
def make_run_config(
    tag: str,
    *,
    # 粒径分布
    radii,
    weights,
    n_total: int,
    # 盒子 / 目标 φ / 粘结
    box_size: int,
    adhesion_radius: float,
    crop: int,
    target_phi: float | None,
    phi_tol: float = 0.005,
    device: str = "gpu",
    # DLCA 占位参数（现在路线 B 暂时不用，但 RunConfig 结构里有）
    max_steps: int = 0,
    stop_clusters: int = 0,
    seed: int = 42,
) -> RunConfig:
    """统一构造一个 RunConfig，方便正式 / 测试共用"""

    radii_spec = RadiiSpec(
        radii=list(radii),
        weights=list(weights),
        n_total=int(n_total),
    )

    dlca_params = DLCAClusterParams(
        box_size=int(box_size),
        max_steps=int(max_steps),
        stop_clusters=int(stop_clusters),
        seed=seed,
    )

    cl_params = CLGrowthParams(
        adhesion_radius=float(adhesion_radius),
        crop=int(crop),
        target_phi=float(target_phi) if target_phi is not None else None,
        phi_tol=float(phi_tol),
        max_backoff=3,
        device=device,
    )

    cfg = RunConfig(
        tag=tag,
        radii_spec=radii_spec,
        dlca_params=dlca_params,
        cl_params=cl_params,
    )
    return cfg


# ----------------- 主流程 -----------------


def run_once(cfg: RunConfig, *, log_every: int = 100):
    """
    用给定的 RunConfig 完成一次完整生成流程：
      1) build_growth_params
      2) grow_cluster_geom
      3) 按 target_phi 选择截断步（可选）
      4) 保存 run（config+grid+spheres）
      5) VTK PNG 预览（cut 边界）
    """
    print("========== RunConfig ==========")
    print(cfg)
    print("================================")

    # 1) 映射到 GrowthParams + RadiusMix
    gp, mix = build_growth_params(cfg)
    print(f"[run_once] GrowthParams: {gp}")
    print(f"[run_once] RadiusMix: radii={list(mix.radii)}, weights={list(mix.weights)}, n_total={mix.n_total}")

    # 2) 生长
    result = grow_cluster_geom(
        gp=gp,
        mix=mix,
        seed=cfg.dlca_params.seed,
        verbose=True,
        log_every=log_every,
    )

    # result 中已经包含：
    #   - "grid": Grid 实例（完整生长）
    #   - "radius_pos": [(r,x,y,z), ...]
    #   - "phi_history": [(step_idx, n_spheres, phi_crop), ...]
    #   - "params": asdict(gp)
    #   - "mix": asdict(mix)

    radius_pos = result["radius_pos"]
    phi_history = result["phi_history"]

    print(f"[run_once] raw result: n_spheres_used={len(radius_pos)}, "
          f"final phi(crop)={phi_history[-1][2]:.4f}")

    # 3) 如果设置了 target_phi，用重建方式得到“最佳结构”
    g_final, radius_pos_final, phi_meta = rebuild_grid_for_phi(
        sz=gp.sz,
        device=gp.device,
        radius_pos=radius_pos,
        phi_history=phi_history,
        target_phi=cfg.cl_params.target_phi,
        crop=cfg.cl_params.crop,
    )

    print(f"[run_once] final meta: {phi_meta}")

    # 4) 保存 run（config.json + grid.npy + spheres.json）
    run_dir = save_run(cfg, g_final, radius_pos=radius_pos_final, prefix="cl")
    print(f"[run_once] run saved to: {run_dir}")

    # 5) 生成 cut 后的 VTK 预览 PNG
    #    这里用 crop=crop_viz（就用同一个 cl_params.crop，也可以另设参数）
    crop_viz = cfg.cl_params.crop
    if crop_viz > 0:
        g_viz = g_final.crop(crop_viz)
        print(f"[run_once] VTK preview: crop={crop_viz}, shape={g_viz.grid.shape}")
        png_path = run_dir / "preview_cut.png"
        png_grid(g_viz.grid, png_path)
        print(f"[run_once] preview PNG saved to: {png_path}")
    else:
        # 不裁剪，直接画整个盒子
        print("[run_once] VTK preview: no crop, using full grid.")
        png_path = run_dir / "preview_full.png"
        png_grid(g_final.grid, png_path)
        print(f"[run_once] preview PNG saved to: {png_path}")

    print("[run_once] done.")
    
    return g_final, radius_pos_final, run_dir, phi_meta


# ----------------- 示例配置 -----------------

def build_example_config() -> RunConfig:
    return make_run_config(
        tag="PEMCL_example",
        radii=[1, 2, 3, 4, 5, 6],
        weights=[0.32, 0.10, 0.10, 0.20, 0.25, 0.03],
        n_total=15000,
        box_size=200,
        adhesion_radius=2.0,
        crop=10,
        target_phi=0.6,
        phi_tol=0.005,
        device="gpu",
        seed= 123,
    )

# ----------------- main -----------------

if __name__ == "__main__":
    config = build_example_config()
    run_once(config)
