# debug_one_sphere_compare.py
"""
对比两条管线在“单个球体”上的行为差异：

A：make_voxels_spheres 思路（连续坐标 + 半径，直接写 .dat）
B：DLCA / Grid 思路（Grid.place_sphere_odd_ 放球，再转成 .dat）

两路都：
    dat -> SE_BSE_Simulator -> EHF / normal -> 预处理 -> 网络预测 SE/BSE

中间结果统一保存在：
    @DS/debug_one_sphere/
下面的子目录：
    A_make_vox/
    B_dlca/

会保存：
    - spheres_*.dat
    - EHF_*.npy
    - SE_*.npy / BSE_*.npy
    - EHF_*.png（最多 4 通道）
    - SE_*.png
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from neural_fib_se_bse.se_bse_simulator import SE_BSE_Simulator
from neural_fib_se_bse.data_representation import preprocess_to_neural
import sys
src_path = Path(__file__).parent / "src"
sys.path.append(str(src_path))

from paths import DS
from grid import Grid


# ===================== 通用工具 =====================

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_spheres_dat(path: Path, spheres: np.ndarray, res: int):
    """
    写成 make_voxels_spheres.py 一样的格式：
      # format: cx cy cz r
      # resolution: res res res
    """
    lines = []
    lines.append("# format: cx cy cz r  (float, pixel units)")
    lines.append(f"# resolution: {res} {res} {res}")
    lines.append(f"# n_spheres: {spheres.shape[0]}")
    for cx, cy, cz, r in spheres:
        lines.append(f"{cx:.6f} {cy:.6f} {cz:.6f} {r:.6f}")
    path.write_text("\n".join(lines), encoding="utf-8")


def load_spheres_dat(path: Path):
    """
    读取上面 save_spheres_dat 写出的 .dat。
    返回: res, spheres(np.ndarray(N,4))
    """
    res = None
    spheres = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.lower().startswith("# resolution"):
                    parts = line.split(":")[1].split()
                    res = int(parts[0])
                continue
            parts = line.split()
            if len(parts) == 4:
                spheres.append([float(x) for x in parts])
    if res is None:
        raise ValueError(f"[load_spheres_dat] resolution not found in {path}")
    return res, np.asarray(spheres, dtype=np.float32)


def run_dat_to_ehf_se(dat_path: Path, image_plane: float, out_dir: Path, tag: str):
    """
    从 .dat 走完整代理管线：
        dat -> spheres -> EHF/normal -> 网络前向 -> BSE/SE
    并把中间结果存到 out_dir 下。
    """
    ensure_dir(out_dir)

    res, spheres = load_spheres_dat(dat_path)
    print(f"\n[{tag}] dat = {dat_path}")
    print(f"  res      = {res}")
    print(f"  n_spheres= {len(spheres)}")

    cx, cy, cz, rr = spheres[:, 0], spheres[:, 1], spheres[:, 2], spheres[:, 3]
    print(f"  radius   : min={rr.min():.4f}, max={rr.max():.4f}, mean={rr.mean():.4f}")
    print(f"  cx range : [{cx.min():.2f}, {cx.max():.2f}]")
    print(f"  cy range : [{cy.min():.2f}, {cy.max():.2f}]")
    print(f"  cz range : [{cz.min():.2f}, {cz.max():.2f}]")

    # 1) 模拟器
    sim = SE_BSE_Simulator(output_size=(res, res))
    sim.preprocessor.add_spheres(spheres)

    # 2) 提取 EHF / normal
    ehf, normal = sim.preprocessor.extract_data_representation(image_plane)
    ehf = np.asarray(ehf, dtype=np.float32)

    print(f"  EHF shape  = {ehf.shape}")
    print(f"  EHF stats  : min={ehf.min():.6f}, max={ehf.max():.6f}, mean={ehf.mean():.6f}")
    p = np.percentile(ehf, [1, 50, 99])
    print(f"  EHF p[1,50,99] = {p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}")

    # 3) 转网络输入
    exthf_t, normal_t = preprocess_to_neural(ehf, normal)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exthf_t, normal_t = exthf_t.to(device), normal_t.to(device)

    # 4) 网络前向
    model = sim.neural_model
    model.to(device)
    model.eval()
    with torch.no_grad():
        bse_t, se_t = model.forward(exthf_t[:, 0:4, :, :], normal_t)

    bse = bse_t.detach().cpu().numpy().squeeze()
    se = se_t.detach().cpu().numpy().squeeze()

    print(f"  BSE stats  : min={bse.min():.6f}, max={bse.max():.6f}, mean={bse.mean():.6f}")
    print(f"  SE  stats  : min={se.min():.6f}, max={se.max():.6f}, mean={se.mean():.6f}")

    # 5) 保存 .npy
    np.save(out_dir / f"EHF_{tag}.npy", ehf)
    np.save(out_dir / f"Normal_{tag}.npy", normal)
    np.save(out_dir / f"BSE_{tag}.npy", bse)
    np.save(out_dir / f"SE_{tag}.npy", se)

    # 6) 画 EHF 四通道（若有）
    def plot_ehf_channels(ehf_arr, save_path: Path, title_prefix: str):
        arr = np.asarray(ehf_arr)
        if arr.ndim == 2:
            # 单通道
            fig, ax = plt.subplots(1, 1, figsize=(4, 4))
            im = ax.imshow(arr.T, cmap="viridis", origin="lower")
            ax.set_title(f"{title_prefix} (single channel)")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(save_path, dpi=200)
            plt.close(fig)
            return

        if arr.ndim == 3:
            # 可能是 (H, W, C) 或 (C, H, W)
            if arr.shape[0] <= 4 and arr.shape[1] > 16 and arr.shape[2] > 16:
                # (C,H,W)
                C, H, W = arr.shape
                channels = [arr[i] for i in range(min(4, C))]
            elif arr.shape[2] <= 4:
                # (H,W,C)
                H, W, C = arr.shape
                channels = [arr[..., i] for i in range(min(4, C))]
            else:
                # fallback: 当成单通道
                fig, ax = plt.subplots(1, 1, figsize=(4, 4))
                im = ax.imshow(arr.T, cmap="viridis", origin="lower")
                ax.set_title(f"{title_prefix} (raw)")
                ax.axis("off")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                plt.tight_layout()
                plt.savefig(save_path, dpi=200)
                plt.close(fig)
                return

            nC = len(channels)
            fig, axes = plt.subplots(1, nC, figsize=(4 * nC, 4), squeeze=False)
            ax_list = axes.ravel()
            for i, ch in enumerate(channels):
                im = ax_list[i].imshow(ch.T, cmap="viridis", origin="lower")
                ax_list[i].set_title(f"{title_prefix} ch{i}")
                ax_list[i].axis("off")
                plt.colorbar(im, ax=ax_list[i], fraction=0.046, pad=0.04)
            for j in range(i + 1, len(ax_list)):
                ax_list[j].axis("off")
            plt.tight_layout()
            plt.savefig(save_path, dpi=200)
            plt.close(fig)

    # EHF 图
    plot_ehf_channels(ehf, out_dir / f"EHF_{tag}.png", f"EHF {tag}")

    # SE 图
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    im = ax.imshow(se.T, cmap="gray", vmin=0, vmax=1, origin="lower")
    ax.set_title(f"SE {tag}")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_dir / f"SE_{tag}.png", dpi=200)
    plt.close(fig)

    return {
        "res": res,
        "spheres": spheres,
        "ehf": ehf,
        "se": se,
        "bse": bse,
    }


# ===================== 两条几何管线 =====================

def build_dat_make_vox_style(out_dir: Path, res: int, cx: float, cy: float, cz: float, r: float) -> Path:
    """
    A 路：完全按 make_voxels_spheres 的思路构造 dat：
    只放一个球 [cx, cy, cz, r]。
    """
    ensure_dir(out_dir)
    spheres = np.array([[cx, cy, cz, r]], dtype=np.float32)
    dat_path = out_dir / "spheres_make_vox.dat"
    save_spheres_dat(dat_path, spheres, res)
    return dat_path


def build_dat_dlca_style(out_dir: Path, res: int, cx: float, cy: float, cz: float, r: float) -> Path:
    """
    B 路：用 Grid + place_sphere_odd_ 放一个球，然后用
    我们理解的 (x,y,z,r) 直接写成 dat。
    注意：这里也只放一个球，所以不会涉及 DLCA 聚并，
          主要测试的是“Grid 上的半径 / 坐标语义”是否跟 make_vox 那边一致。
    """
    ensure_dir(out_dir)

    # 1) 建一个空 grid，放一个球（用整数中心和整数半径）
    g = Grid.from_zero_cube(res, device="cpu")  # 用 CPU 就够了
    cx_i, cy_i, cz_i = int(round(cx)), int(round(cy)), int(round(cz))
    r_i = int(round(r))
    g.place_sphere_odd_((cx_i, cy_i, cz_i), r_i)

    # 2) 从 g.radius_pos 里拿到 (radius, x, y, z)
    #    这里只有一个球
    if not hasattr(g, "radius_pos") or len(g.radius_pos) == 0:
        raise RuntimeError("[build_dat_dlca_style] g.radius_pos 为空，说明 place_sphere_odd_ 没记录球。")

    # radius_pos 元素形如 (radius, x, y, z)
    radius_pos = g.radius_pos[0]
    r_g, x_g, y_g, z_g = radius_pos

    # 3) 直接当成连续几何：坐标和半径都用 float
    spheres = np.array([[float(x_g), float(y_g), float(z_g), float(r_g)]], dtype=np.float32)
    dat_path = out_dir / "spheres_dlca.dat"
    save_spheres_dat(dat_path, spheres, res)

    # 也顺便把体素保存一份，方便你想看的时候用
    np.save(out_dir / "vox_dlca.npy", np.asarray(g.grid, dtype=np.uint8))

    return dat_path


# ===================== 主函数 =====================

def main():
    # ---- 统一参数 ----
    RES = 200
    CX = RES / 2.0
    CY = RES / 2.0
    CZ = RES / 2.0
    R = 10.0
    IMAGE_PLANE = CZ  # 就取中间切片

    # 根目录：@DS/debug_one_sphere
    DEBUG_ROOT = DS / "debug_one_sphere"
    A_DIR = DEBUG_ROOT / "A_make_vox"
    B_DIR = DEBUG_ROOT / "B_dlca"

    print(f"[debug] DEBUG_ROOT = {DEBUG_ROOT}")

    # ---- A 路：make_vox 风格 ----
    dat_A = build_dat_make_vox_style(A_DIR, RES, CX, CY, CZ, R)
    result_A = run_dat_to_ehf_se(dat_A, IMAGE_PLANE, A_DIR, tag="A_make_vox")

    # ---- B 路：DLCA / Grid 风格 ----
    dat_B = build_dat_dlca_style(B_DIR, RES, CX, CY, CZ, R)
    result_B = run_dat_to_ehf_se(dat_B, IMAGE_PLANE, B_DIR, tag="B_dlca")

    print("\n================= Summary =================")
    print(f"A_make_vox: EHF min/max = {result_A['ehf'].min():.6f} / {result_A['ehf'].max():.6f}")
    print(f"            SE  min/max = {result_A['se'].min():.6f} / {result_A['se'].max():.6f}")
    print(f"B_dlca   : EHF min/max = {result_B['ehf'].min():.6f} / {result_B['ehf'].max():.6f}")
    print(f"            SE  min/max = {result_B['se'].min():.6f} / {result_B['se'].max():.6f}")
    print("All intermediate files are saved under:", DEBUG_ROOT)
    print("==========================================\n")


if __name__ == "__main__":
    main()
