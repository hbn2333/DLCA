# Grid.py
"""
3D 体素网格封装，基于师兄的 Grid 做了整理与小修补。

功能：
- 从零构造 / 从文件 / 从图像序列构造 Grid
- 体素翻转、裁剪、膨胀、腐蚀、边界提取等形态学操作
- 简单可视化（调用 viz_vtk.show_grid / png_grid）
- 孔隙率统计、PSD 调用 ImageJ（与原实现兼容）
- 记录每个球的 (radius, x, y, z)，方便后续球列表重建/导出

使用习惯：
- device="gpu" 时，用 CuPy + cupyx.scipy.ndimage
- device="cpu" 时，用 NumPy + scipy.ndimage
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple, TYPE_CHECKING, Any

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None
import numpy as np
import tifffile as tiff
try:
    from natsort import natsorted  # type: ignore
except ImportError:
    natsorted = None

try:
    import cupy as cp  # type: ignore
    from cupyx.scipy.ndimage import (
        convolve as gpu_convolve,
        binary_erosion as gpu_binary_erosion,
        binary_dilation as gpu_binary_dilation,
    )
except ImportError:  # CPU-only fallback
    cp = None
    gpu_convolve = gpu_binary_erosion = gpu_binary_dilation = None
from scipy.ndimage import (
    convolve as cpu_convolve,
    binary_erosion as cpu_binary_erosion,
    binary_dilation as cpu_binary_dilation,
)

from particle import generate_sphere_mask_odd, get_odd_pos
from paths import DS
from plot import XY
from viz_vtk import show_grid as vtk_show_grid, png_grid as vtk_png_grid

if TYPE_CHECKING:
    import cupy  # type: ignore
    ArrayLike3D = np.ndarray | cupy.ndarray
else:
    ArrayLike3D = np.ndarray


class Grid:
    """
    3D 二值网格封装：
    - self.grid: 形状 (Sx, Sy, Sz) 的 0/1 数组（np 或 cp）
    - self.radius_pos: 记录所有放置的球 (radius, x, y, z)
    - self.device: "gpu" 或 "cpu"
    """

    # --------- 构造函数 & 工厂方法 ---------

    def __init__(self, grid: ArrayLike3D, device: str = "gpu"):
        self.grid: ArrayLike3D = grid
        self.device: str = device
        # 记录球：[(radius, x, y, z), ...]
        self.radius_pos: List[Tuple[float, int, int, int]] = []

    # 当前使用的数值库
    @property
    def xp(self):
        return cp if (self.device == "gpu" and cp is not None) else np

    @staticmethod
    def from_zero_cube(shape: int, device: str = "gpu") -> "Grid":
        xp = cp if (device == "gpu" and cp is not None) else np
        grid = xp.zeros((shape, shape, shape), dtype=xp.uint8)
        return Grid(grid, "gpu" if (device == "gpu" and cp is not None) else "cpu")

    @staticmethod
    def from_idxs(sz: int, idxs: np.ndarray, device: str = "gpu") -> "Grid":
        """
        根据一堆坐标 idxs[:,3] = (x,y,z) 构造一个网格。
        idxs 形状 (N, 3)
        """
        g = Grid.from_zero_cube(sz, device)
        xp = g.xp
        idxs = xp.asarray(idxs, dtype=int)
        g.grid[idxs[:, 0], idxs[:, 1], idxs[:, 2]] = 1
        return g

    @staticmethod
    def from_img_folder(folder: Path | str, device: str = "gpu") -> "Grid":
        """
        从一组 .tif 图像（按文件名排序）堆叠为 3D 网格。
        白色(255) -> 1，黑色(0) -> 0。
        """
        if natsorted is None:
            raise ImportError("natsort is required for from_img_folder but is not installed.")
        if cv2 is None:
            raise ImportError("cv2 is required for from_img_folder but is not installed.")
        if isinstance(folder, str):
            folder = Path(folder)

        arr = []
        for f in natsorted(folder.glob("*.tif")):
            print(f.name)
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            arr.append(img)

        arr = np.array(arr)
        arr[arr == 255] = 1

        if device == "gpu" and cp is not None:
            return Grid(cp.asarray(arr, dtype=cp.uint8), device)
        else:
            return Grid(arr.astype(np.uint8), "cpu")

    @staticmethod
    def from_file(filename: Path | str, device: str = "gpu") -> "Grid":
        """
        从 .npy 文件加载网格。
        """
        filename = Path(filename)
        if device == "gpu" and cp is not None:
            grid = cp.load(str(filename))
            return Grid(grid, device)
        else:
            grid = np.load(str(filename))
            return Grid(grid, device="cpu")

    # --------- 基本操作 ---------

    def copy(self) -> "Grid":
        return Grid(self.grid.copy(), self.device)

    def cpu_(self) -> "Grid":
        """
        就地转为 CPU numpy 数组。
        """
        if cp is not None and isinstance(self.grid, cp.ndarray):
            self.grid = self.grid.get()
        self.device = "cpu"
        return self

    def invert_(self) -> "Grid":
        """
        就地取反：1->0, 0->1
        """
        xp = self.xp
        self.grid = xp.logical_not(self.grid).astype(self.grid.dtype)
        return self

    def invert(self) -> "Grid":
        """
        返回取反后的新 Grid。
        """
        xp = self.xp
        return Grid(xp.logical_not(self.grid).astype(self.grid.dtype), self.device)

    def crop_(self, depth: int) -> "Grid":
        c = self.crop(depth)
        self.grid = c.grid
        return self

    def crop(self, depth: int) -> "Grid":
        """
        从每个方向裁掉 depth 层。
        """
        return Grid(self.grid[depth:-depth, depth:-depth, depth:-depth], self.device)

    def crop2_(self, xmax, xmin, ymax, ymin, zmax, zmin) -> "Grid":
        c = self.crop2(xmax, xmin, ymax, ymin, zmax, zmin)
        self.grid = c.grid
        return self

    def crop2(self, xmax, xmin, ymax, ymin, zmax, zmin) -> "Grid":
        """
        按显式坐标范围裁剪。
        """
        return Grid(
            self.grid[xmin : xmax + 1, ymin : ymax + 1, zmin : zmax + 1].copy(),
            self.device,
        )

    def set_(self, mmmm, value: ArrayLike3D) -> "Grid":
        """
        将 value 填入指定范围。
        mmmm = (xmax, xmin, ymax, ymin, zmax, zmin)
        """
        xmax, xmin, ymax, ymin, zmax, zmin = mmmm
        self.grid[xmin : xmax + 1, ymin : ymax + 1, zmin : zmax + 1] = value
        return self

    def wrap(self) -> "Grid":
        """
        外面包一圈 0，用于避免边界形态学操作崩。
        """
        xp = self.xp
        S1, S2, S3 = self.grid.shape
        grid2 = xp.zeros((S1 + 2, S2 + 2, S3 + 2), dtype=self.grid.dtype)
        grid2[1:-1, 1:-1, 1:-1] = self.grid
        return Grid(grid2, self.device)

    # --------- 统计 ---------

    def count(self, zero: bool = True) -> int:
        """
        统计 0 或 1 的数量：
        - zero=True  -> 返回 0 的数量（孔隙）
        - zero=False -> 返回 1 的数量（固相）
        """
        if self.device == "gpu" and cp is not None:
            nz = int(cp.count_nonzero(self.grid))
        else:
            nz = int(np.count_nonzero(self.grid))

        total = int(np.prod(self.grid.shape))
        return total - nz if zero else nz

    def fraction(self) -> float:
        """
        返回孔隙率 φ = N_zero / N_total。
        （与师兄代码定义一致：grid=1 是固相，所以 φ = 1 - solid_fraction）
        """
        zero_cnt = self.count(zero=True)
        total = int(np.prod(self.grid.shape))
        return zero_cnt / total

    # --------- 可视化 ---------

    def show(self, shadow: bool = False, fn=vtk_show_grid) -> None:
        """
        VTK 交互式可视化。
        默认调用 viz_vtk.show_grid。
        """
        grid = self.grid.get() if (cp is not None and isinstance(self.grid, cp.ndarray)) else self.grid
        fn(grid, shadow)

    def png(self, filename: str | Path, shadow: bool = False) -> None:
        """
        渲染成 png 存盘（非交互）。
        """
        if isinstance(filename, Path):
            filename.parent.mkdir(parents=True, exist_ok=True)
            filename = str(filename)
        vtk_png_grid(self.grid, filename, shadow)

    # --------- 卷积 / 形态学 ---------

    def convolve(self, mask: ArrayLike3D) -> "Grid":
        """
        二值卷积：卷完之后 >0 的位置置为 1。
        """
        if self.device == "gpu" and cp is not None and gpu_convolve is not None:
            mask = cp.asarray(mask)
            conv = gpu_convolve
        else:
            conv = cpu_convolve

        c = conv(self.grid, mask)
        if self.device == "gpu":
            c = (c > 0).astype(cp.uint8)
        else:
            c = (c > 0).astype(np.uint8)
        return Grid(c, self.device)

    def in_conv(self, mask: ArrayLike3D) -> "Grid":
        """
        对反相图像做卷积再反相，用于生成“缩进区域”等。
        """
        g_inv = self.invert()
        c = g_inv.convolve(mask)
        return c.invert_()

    # 原实现这里有 TODO，这里逻辑照搬
    def create_border(self, mask: ArrayLike3D) -> "Grid":
        """
        利用 in_conv + mask 生成边界层。
        """
        mask = cp.asarray(mask) if self.device == "gpu" else np.asarray(mask)
        g2 = self.in_conv(mask)
        return Grid(self.grid - g2.grid, self.device)

    def create_border_2(self) -> "Grid":
        """
        用 binary_erosion 得到简单边界：grid XOR eroded(grid)。
        """
        if self.device == "gpu":
            erosion = gpu_binary_erosion
        else:
            erosion = cpu_binary_erosion

        e = erosion(self.grid)
        xp = self.xp
        border = xp.logical_xor(self.grid.astype(bool), e.astype(bool)).astype(
            self.grid.dtype
        )
        return Grid(border, self.device)

    def maxmin(self, s: Sequence[int], offset: int = 0):
        """
        返回当前固相区域在给定盒子 s=(Sx,Sy,Sz) 内的包围盒（含 offset）：
        (xmax, xmin, ymax, ymin, zmax, zmin)
        """
        if self.device == "gpu":
            x, y, z = cp.where(self.grid)
            xmax = int(cp.minimum(x.max() + offset, cp.array(s[0])))
            xmin = int(cp.maximum(x.min() - offset, cp.array(0)))
            ymax = int(cp.minimum(y.max() + offset, cp.array(s[1])))
            ymin = int(cp.maximum(y.min() - offset, cp.array(0)))
            zmax = int(cp.minimum(z.max() + offset, cp.array(s[2])))
            zmin = int(cp.maximum(z.min() - offset, cp.array(0)))
        else:
            x, y, z = np.where(self.grid)
            xmax = int(min(x.max() + offset, s[0]))
            xmin = int(max(x.min() - offset, 0))
            ymax = int(min(y.max() + offset, s[1]))
            ymin = int(max(y.min() - offset, 0))
            zmax = int(min(z.max() + offset, s[2]))
            zmin = int(max(z.min() + offset, s[2]))

        return (xmax, xmin, ymax, ymin, zmax, zmin)

    def dilation(self, mask: ArrayLike3D) -> "Grid":
        """
        二值膨胀（用给定结构元素 mask）。
        """
        if self.device == "gpu":
            mask = cp.asarray(mask)
            bd = gpu_binary_dilation
        else:
            bd = cpu_binary_dilation

        dilated = bd(self.grid, structure=mask)
        return Grid(dilated, self.device)

    # --------- PSD 相关（沿用师兄逻辑） ---------

    def psd_v1(self) -> "Grid":
        """
        第一版简单 PSD，逻辑保持与原实现一致。
        """
        crop_grid_neg = self.invert().grid
        if self.device == "gpu":
            nz_total = cp.count_nonzero(crop_grid_neg)
            conv_func = gpu_convolve
            xp = cp
        else:
            nz_total = np.count_nonzero(crop_grid_neg)
            conv_func = cpu_convolve
            xp = np

        print("total pore fraction", nz_total / np.prod(crop_grid_neg.shape))

        for i in range(7):
            mask = generate_sphere_mask_odd((i + 1))
            mask = xp.asarray(mask)
            conv = conv_func(crop_grid_neg, mask)
            mmax = xp.count_nonzero(mask)
            conv[conv < mmax] = 0
            conv2 = conv_func(conv, mask)
            conv2[crop_grid_neg == 0] = 0
            r = xp.count_nonzero(conv2) / nz_total
            print(f"psd d={((i + 1) * 2 + 1) * 15}", r)
        return self

    def psd_v2(self, arr: list | None = None, r: int = 14) -> "Grid":
        """
        第二版 PSD，修复了原代码中 convolve 未定义的问题。
        """
        crop_grid_neg = self.invert().grid
        if self.device == "gpu":
            nz_total = cp.count_nonzero(crop_grid_neg)
            conv_func = gpu_convolve
            xp = cp
        else:
            nz_total = np.count_nonzero(crop_grid_neg)
            conv_func = cpu_convolve
            xp = np

        print("total pore fraction", nz_total / np.prod(crop_grid_neg.shape))

        xs = []
        ys = []

        for i in range(r):
            kernel_radius = (i + 1) / 2
            kernel_d = kernel_radius * 2 + 1
            mask = generate_sphere_mask_odd(kernel_radius)
            mask = xp.asarray(mask)

            conv = conv_func(crop_grid_neg, mask)
            mmax = xp.count_nonzero(mask)
            conv[conv < mmax] = 0

            conv_idx = xp.array(xp.where(conv == mmax)).T
            kernel_idx = xp.array(xp.where(mask == 1)).T
            rp = kernel_idx.shape[0]

            # 所有“球”所覆盖到的体素索引
            uni_idx = conv_idx[None, :, :].repeat(rp, axis=0) + kernel_idx[:, None, :]
            uni_idx_reshape = uni_idx.reshape(conv_idx.shape[0] * rp, 3)
            uni_idx_ravel = xp.ravel_multi_index(uni_idx_reshape.T, self.grid.shape)
            uni_idx = xp.unique(uni_idx_ravel)

            r_val = uni_idx.shape[0] / nz_total
            print(f"psd2 d={kernel_d * 15}", r_val)

            xs.append(kernel_d * 15)
            if self.device == "gpu":
                ys.append(float(r_val.get()) * 100.0)
            else:
                ys.append(float(r_val) * 100.0)

        if arr is not None:
            arr.append(xs)
            arr.append(ys)

        return self

    # --------- ImageJ 3D PSD（与原来兼容） ---------

    def pore_imagej(
        self,
        psd: str = "Continuous PSD",
        remove: bool = True,
        sz: int = 15,
    ) -> XY:
        """
        调用 ImageJ 的 3D PSD 插件（与师兄原版本一致）。
        注意：当前脚本路径与 ImageJ 路径是 Linux 格式，Windows 下需要自行替换。
        """
        tmp_dir = DS / "temp-pore-imagej"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        self.tif("temp-pore-imagej")

        if psd == "MIP simulation":
            fn = "xPoreSizeDistributionMIP3D_.txt"
        elif psd == "Continuous PSD":
            fn = "xPoreSizeDistributionContinuous3D_.txt"
        else:
            raise ValueError("psd must be 'MIP simulation' or 'Continuous PSD'.")

        ijm_txt = f"""
File.openSequence("{DS / 'temp-pore-imagej'}");
run("Pore Size Distribution", "entire psd=[{psd}] intrusion=[0 (xy, at low z)] border=none starting=none ending=none operation=[all connections from starting to ending face] display=none write=[PSD to text file] type=[blue to red] evaluation=[3D PSD] xsize={sz} ysize={sz} zsize={sz} pore=0:999 directory={DS} lower=0 upper=128 roi_low=[] roi_high=[] grid=1 maximal=-1.000000000 height=0 processes=1");
eval("script", "System.exit(0);");
        """.strip()

        ijm_f = DS / "ijm.ijm"
        ijm_f.write_text(ijm_txt)

        # 这里是 Linux 调用方式，Windows 需要替换成你本地的 ImageJ 路径
        os.system(
            f'PATH=/usr/lib/jvm/java-8-openjdk/bin:$PATH /usr/share/imagej2/ImageJ-linux64 -macro {ijm_f}'
        )
        f1 = DS / fn
        t = f1.read_text()
        if remove:
            os.remove(f1)

        t = re.sub(r" +", "", t)
        arr = []
        for line in t.split("\n")[:-1]:
            if not line.startswith("#"):
                arr.append([float(x) for x in line.split("\t")])
        a = np.array(arr)

        a0 = a[:, 0] * 2
        a1 = (a[:, 2] / a[:, 2].max()) * 100
        a0 = list(reversed(a0))
        a1 = list(reversed(a1))
        return XY(a0, a1, psd)

    # --------- 索引工具 ---------

    def get_idx(self, pore: bool = True, limit: int = 0) -> ArrayLike3D:
        """
        返回指定相（pore=True -> grid==0, pore=False -> grid==1）所有坐标。
        limit > 0 时，会丢弃距离边界 < limit 的点。
        """
        xp = self.xp
        val = 0 if pore else 1
        r = xp.array(xp.where(self.grid == val)).T

        if limit > 0:
            s = self.grid.shape[0]
            r = r[(limit < r[:, 0]), :]
            r = r[(limit < r[:, 1]), :]
            r = r[(limit < r[:, 2]), :]
            r = r[(r[:, 0] < (s - limit)), :]
            r = r[(r[:, 1] < (s - limit)), :]
            r = r[(r[:, 2] < (s - limit)), :]

        return r

    def get_idx_limit2(
        self,
        mmmm=None,
        offset: Tuple[int, int, int] = (0, 0, 0),
        pore: bool = True,
    ) -> ArrayLike3D:
        """
        带 offset / 有限包围盒筛选的索引获取函数，保持与原实现兼容。
        """
        xp = self.xp
        val = 0 if pore else 1
        r = xp.array(xp.where(self.grid == val)).T
        r += xp.array(offset)

        if mmmm is not None:
            r = r[(mmmm[1] < r[:, 0]), :]
            r = r[(mmmm[3] < r[:, 1]), :]
            r = r[(mmmm[5] < r[:, 2]), :]
            r = r[(r[:, 0] < mmmm[0]), :]
            r = r[(r[:, 1] < mmmm[2]), :]
            r = r[(r[:, 2] < mmmm[4]), :]

        r -= xp.array(offset)
        return r

    # --------- I/O ---------

    def tif(self, name: str, folder: Path | str = DS) -> "Grid":
        """
        将当前 grid 导出为一系列 .tif 切片。
        """
        folder = Path(folder)
        out_dir = folder / name
        out_dir.mkdir(exist_ok=True, parents=True)

        arr = self.grid.get() if (cp is not None and isinstance(self.grid, cp.ndarray)) else self.grid
        for i, row in enumerate(arr):
            tiff.imwrite(out_dir / f"{i}.tif", (row * 255).astype(np.uint8))
        return self

    def save(self, name: str | Path, folder: Path | None = None) -> "Grid":
        """
        保存当前 grid 为 .npy。
        """
        if folder is None:
            folder = DS
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / name
        path = path if str(path).endswith(".npy") else path.with_suffix(".npy")

        if cp is not None and isinstance(self.grid, cp.ndarray):
            cp.save(str(path), self.grid)
        else:
            np.save(str(path), self.grid)
        return self

    # --------- 球体放置 ---------

    def place_sphere_odd_(self, pos: tuple[int, int, int] | list, radius: int) -> "Grid":
        """
        在指定位置放置奇数尺寸模板球（generate_sphere_mask_odd）。
        - pos: 单个 center (x,y,z) 或多个 center 的 list
        - radius: 半径（体素）
        同时记录到 self.radius_pos。
        """
        # 记录半径与位置，用于后续导出球列表
        if isinstance(pos, tuple):
            self.radius_pos.append((float(radius), pos[0], pos[1], pos[2]))
        else:
            for pos0 in pos:
                self.radius_pos.append((float(radius), pos0[0], pos0[1], pos0[2]))

        # 将球体体素写入 grid
        idx = get_odd_pos(pos, radius)
        self.grid[idx] = 1
        return self

    def place_sphere_random_until_t(
        self,
        pos_list,
        count: int,
        radius: int,
        t: int,
    ) -> "Grid":
        """
        在候选位置 pos_list 中随机选 count 个中心放球，
        要求当前位置已有固相体素数量 < count * t，否则重试。
        若重试过多次仍失败，抛异常。
        """
        idxlen = pos_list.shape[0]
        for i in range(100000):
            if i > 0 and i % 1000 == 0 and i == 10000:
                raise Exception("empty")

            rid = np.random.randint(0, idxlen, (count,))
            place_pos_list = pos_list[rid].tolist()
            idx_pos = get_odd_pos(place_pos_list, radius)

            if self.device == "gpu":
                overlap = int(self.grid[idx_pos].sum())
            else:
                overlap = int(self.grid[idx_pos].sum())

            if overlap < count * t:
                self.place_sphere_odd_(place_pos_list, radius)
                return self

        raise RuntimeError("place_sphere_random_until_t: too many retries, no valid position found.")

    # --------- 其它小工具 ---------

    def pore_plot(self):
        """
        画出随裁剪深度变化的孔隙率剖面。
        """
        import matplotlib.pyplot as plt

        phi_arr = []
        S = self.grid.shape[0]
        for i in range(1, S // 2):
            phi = Grid(self.grid, self.device).crop(i).count()
            phi_arr.append(phi / ((S - 2 * i) ** 3))
        plt.plot(phi_arr)
        plt.xlabel("crop depth (voxel)")
        plt.ylabel("pore fraction in inner cube")
        plt.show()

    # --------- 索引语法糖 ---------

    def __getitem__(self, key) -> "Grid":
        """
        支持切片：g2 = g[10:50, 10:50, 10:50]
        """
        return Grid(self.grid[key], self.device)
