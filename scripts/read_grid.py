from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

'''

作用：加载一个 3D 网格的 .npy 文件，打印基本信息，并可视化三个中心截面。
其中，0为孔隙，1是实心骨架，宋老师，我们的目标就是把实心骨架转换成三角形描述

'''

def main():
    parser = argparse.ArgumentParser(description="Load a 3D grid .npy and print basic info.")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("D:\\code\\DLCA_catalyst\\@DS\\runs\\cl_20251201-193550\\step6_union.npy"),
        help="Path to .npy grid",
    )
    args = parser.parse_args()

    path = args.path
    arr = np.load(path)
    arr = np.asarray(arr)

    print(f"File     : {path}")
    print(f"Shape    : {arr.shape}")
    print(f"Dtype    : {arr.dtype}")
    uniq, counts = np.unique(arr, return_counts=True)
    print("Unique values (value: count):")
    for v, c in zip(uniq, counts):
        print(f"  {v}: {c}")
    frac_solid = counts[uniq != 0].sum() / counts.sum() if counts.size > 0 else 0
    print(f"Solid fraction (non-zero): {frac_solid:.4f}")

    if arr.ndim == 3:
        cx = arr.shape[0] // 2
        cy = arr.shape[1] // 2
        cz = arr.shape[2] // 2
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(arr[cx, :, :].T, origin="lower", cmap="gray")
        axes[0].set_title(f"XY @ x={cx}")
        axes[1].imshow(arr[:, cy, :].T, origin="lower", cmap="gray")
        axes[1].set_title(f"XZ @ y={cy}")
        axes[2].imshow(arr[:, :, cz].T, origin="lower", cmap="gray")
        axes[2].set_title(f"YZ @ z={cz}")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.show()
    else:
        print("Skip visualization: array is not 3D.")


if __name__ == "__main__":
    main()
