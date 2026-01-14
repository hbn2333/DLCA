"""
测试脚本：
- 直接复用 run_cl_geom 里的 build_example_config + run_once
- 得到最终的 Grid / 球列表 / run 目录 / φ 信息
- 用 VTK 做交互式显示（可以旋转的窗口）
"""

from __future__ import annotations
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent / "src"))
from main import make_run_config, run_once
from viz_vtk import show_grid

if __name__ == "__main__":
    # 1) 构造一个示例配置
    cfg = make_run_config(
        tag="test_phi065_r1-6",
        box_size=512,
        n_total=100000,
        adhesion_radius=5,  
        crop=10,
        target_phi=0.40,
        phi_tol=0.01,
        device="gpu",
        radii = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
        weights=(35895, 43033, 45010, 54054, 43226, 33001, 21748, 14457, 6039, 3139, 1558, 633, 258, 251, 14, 2, 3, 2, 13),
        seed= 100,
    )


    # 2) 跑一次完整流水线：
    #    - 生成结构
    #    - 按 target_phi 重建
    #    - 保存到一个带时间戳的目录（config.json + grid.npy + spheres.json + preview PNG）
    g_final, radius_pos_final, run_dir, phi_meta = run_once(cfg)

    print("\n========== Test summary ==========")
    print(f"run_dir : {run_dir}")
    print(f"n_spheres_used : {len(radius_pos_final)}")
    print(f"phi_meta : {phi_meta}")
    print("==================================\n")

    # 3) 交互式 VTK 可视化
    #    这里我们再裁掉一圈边界（比如用 cfg.cl_params.crop），
    #    模拟实际 FIB-SEM / CT 样品切掉边缘的效果。
    crop_viz = cfg.cl_params.crop
    if crop_viz > 0:
        g_viz = g_final.crop(crop_viz)
        print(f"[test] interactive VTK: crop={crop_viz}, shape={g_viz.grid.shape}")
        show_grid(g_viz.grid, mode="volume")  # 打开可旋转的 3D 窗口
    else:
        print("[test] interactive VTK: no crop, use full box.")
        show_grid(g_final.grid, mode="volume")  # 打开可旋转的 3D 窗口
