from pathlib import Path
import sys

# 让 src 模块可见
sys.path.append(str(Path(__file__).parent / "src"))

from main import make_run_config
from process_pipeline import PipelineParams, run_full_pipeline


if __name__ == "__main__":
    # Step1：初次 DLCA 放球（适当减小 n_total 以便 CPU 也能跑）
    cfg_step1 = make_run_config(
        tag="pipeline_step1",
        box_size=100,
        n_total=1500,
        adhesion_radius=3,
        crop=1,
        target_phi=None,
        phi_tol=0.01,
        device="gpu",
        radii=(2, 3, 4, 5, 6, 7),
        weights=(0.2, 0.10, 0.10, 0.20, 0.25, 0.1),
        seed=100,
    )

    # Step5：表面再撒粒子，用第二套粒径分布
    cfg_step5 = make_run_config(
        tag="pipeline_step5",
        box_size=100,
        n_total=20000,
        adhesion_radius=2.0,
        crop=1,
        target_phi=None,
        phi_tol=0.01,
        device="gpu",
        radii=(1, 2),
        weights=(3, 1),
        seed=123,
    )

    # 后处理参数：volume 渲染；不裁剪，便于看到“挖空方块”整体
    crop_viz = 0
    params = PipelineParams(
        shrink_vox=1,
        crop_viz=crop_viz,
        mode="surface",
        export_vtk=True,
    )

    results = run_full_pipeline(cfg_step1, cfg_step5, params, log_every=50)

    print("\n========== Pipeline Outputs ==========")
    for k in (
        "step1_png",
        "step2_png",
        "step3_png",
        "step4_png",
        "step5_png",
        "step6_png",
    ):
        print(f"{k}: {results[k]}")

    if "step1_vtk" in results:
        for k in (
            "step1_vtk",
            "step2_vtk",
            "step3_vtk",
            "step4_vtk",
            "step5_vtk",
            "step6_vtk",
        ):
            print(f"{k}: {results[k]}")
    print("run_dir:", results["run_dir"])
    print("======================================\n")
