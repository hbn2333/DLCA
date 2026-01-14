# particle.py
"""
颗粒（球 / 立方体）几何模板与索引工具。

本模块提供：
- 球形体素 mask（奇数边长 / 偶数边长）
- 立方体体素 mask
- mask 对应的体素坐标索引（可平移到任意中心）
- 给定若干球心，返回这些球占据的所有体素索引

单位：radius 都是“体素半径”（voxel），可以是整数，也可以是浮点数。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def generate_sphere_mask_odd(
    radius: float,
    center: bool = False,
    size: float | None = None,
) -> np.ndarray:
    """
    生成一个“奇数边长”的球形 mask（3D 布尔数组）。

    参数
    ----
    radius : float
        球半径（单位：体素）。可为浮点数。
        若 radius < 1，会被强制设为 1。
    center : bool, default False
        若为 False，则几何中心取在整数网格中心，即 `size // 2`。
        若为 True，则中心取在 `size / 2`（更严格的几何中心）。
    size : float | None
        立方体边长，若为 None，则自动设为 `2 * floor(radius) + 1`（保证奇数）。

    返回
    ----
    sphere : np.ndarray, dtype=bool, shape=(size, size, size)
        其中 True 表示在球内（包括边界），False 表示在球外。
    """
    if radius < 1:
        radius = 1.0

    if size is None:
        size = 2 * np.floor(radius) + 1  # 保证奇数
    # mgrid 允许浮点 stop，但后面索引需要整数，所以这里取 int
    size_int = int(size)

    if center:
        c = size / 2.0
    else:
        c = size_int // 2

    x0, y0, z0 = (c, c, c)
    x, y, z = np.mgrid[0:size_int:1, 0:size_int:1, 0:size_int:1]

    # 距离场
    sphere = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)

    # 半径之外置 0，半径之内/上置 1
    sphere[sphere > radius] = 0
    sphere[sphere > 1] = 1  # 此处等价于 sphere <= radius -> 1, >radius -> 0

    # 保证中心 voxel 一定是 1
    sphere[int(c), int(c), int(c)] = 1

    sphere = sphere.astype(bool)
    return sphere


def generate_sphere_mask_even(radius: float) -> np.ndarray:
    """
    生成一个“偶数边长”的球形 mask（3D 布尔数组）。

    参数
    ----
    radius : float
        球半径（单位：体素）。这里通常为整数。

    返回
    ----
    sphere : np.ndarray, dtype=bool, shape=(2*radius, 2*radius, 2*radius)
    """
    size = int(radius * 2)
    # 球心放在 (radius - 0.5, radius - 0.5, radius - 0.5)，即单元格中心
    x0 = radius - 0.5
    y0 = radius - 0.5
    z0 = radius - 0.5

    x, y, z = np.mgrid[0:size:1, 0:size:1, 0:size:1]
    sphere = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)

    sphere[sphere > radius] = 0
    sphere[sphere > 1] = 1

    # 若 size 是奇数，强制中心点为 1（一般 radius 整数时 size 为偶数，这行基本不起作用）
    if size % 2 != 0:
        sphere[int(radius), int(radius), int(radius)] = 1

    return sphere.astype(bool)


def generate_cube_mask(radius: int) -> np.ndarray:
    """
    生成一个立方体 mask（全 1），边长为 radius。

    参数
    ----
    radius : int
        立方体边长（体素数）。

    返回
    ----
    cube : np.ndarray, dtype=int, shape=(radius, radius, radius)
    """
    return np.ones((radius, radius, radius), dtype=int)


def generate_sphere_index_odd_for_mat(
    radius: float,
    offset: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    基于奇数边长球 mask，返回球内所有体素的坐标，并平移到 offset 附近。

    参数
    ----
    radius : float
        球半径（体素）
    offset : (int, int, int)
        平移量，通常是球心附近的坐标。

    返回
    ----
    idx : np.ndarray, shape=(N, 3), dtype=int
        每一行是 (x, y, z)
    """
    mask = generate_sphere_mask_odd(radius)
    return np.array(np.where(mask == 1)).T + np.asarray(offset, dtype=int)


def generate_sphere_index_odd(
    radius: float,
    offset: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    同 generate_sphere_index_odd_for_mat，语义一致，只是命名略有差别。
    """
    mask = generate_sphere_mask_odd(radius)
    return np.array(np.where(mask == 1)).T + np.asarray(offset, dtype=int)


def generate_sphere_index_even(
    radius: float,
    offset: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    基于偶数边长球 mask，返回球内所有体素坐标，并平移到 offset 附近。
    """
    mask = generate_sphere_mask_even(radius)
    return np.array(np.where(mask == 1)).T + np.asarray(offset, dtype=int)


def get_odd_pos(
    pos: Tuple[int, int, int] | list,
    radius: int,
):
    """
    给定一个或多个球心，将“奇数边长球”平移到这些位置，
    返回所有球体素的索引（适合用于 grid[idx] = 1 的那种高级索引）。

    参数
    ----
    pos : tuple 或 list[tuple]
        单个中心 (x,y,z) 或多个中心 [(x1,y1,z1), (x2,y2,z2), ...]
    radius : int
        球半径（体素）

    返回
    ----
    idx_tuple : tuple(np.ndarray, np.ndarray, np.ndarray)
        三个 1D 数组 (xs, ys, zs)，可直接用于：
            grid[idx_tuple] = 1
    """
    mask = generate_sphere_mask_odd(radius)

    if isinstance(pos, list):
        # 多个中心：对每个中心平移一份同样的球 mask，然后拼接
        arr_list = []
        for t in pos:
            t = np.asarray(t, dtype=int)
            idx = np.array(np.where(mask)).astype(int) + np.array(
                [
                    [t[0] - radius],
                    [t[1] - radius],
                    [t[2] - radius],
                ]
            )
            arr_list.append(idx)
        idx = np.hstack(arr_list)  # shape: (3, N_total)
    else:
        # 单个中心
        t = np.asarray(pos, dtype=int)
        idx = np.array(np.where(mask)).astype(int) + np.array(
            [
                [t[0] - radius],
                [t[1] - radius],
                [t[2] - radius],
            ]
        )

    # 返回 tuple，方便直接用于 grid[idx_tuple]
    return tuple(idx)

#实例用法
if __name__ == "__main__":
    # 生成一个半径为 5 的奇数边长球 mask
    sphere_mask_odd = generate_sphere_mask_odd(radius=5)
    print("Odd Sphere Mask Shape:", sphere_mask_odd.shape)

    # 生成一个半径为 5 的偶数边长球 mask
    sphere_mask_even = generate_sphere_mask_even(radius=5)
    print("Even Sphere Mask Shape:", sphere_mask_even.shape)

    # 生成一个边长为 4 的立方体 mask
    cube_mask = generate_cube_mask(radius=4)
    print("Cube Mask Shape:", cube_mask.shape)

    # 获取半径为 5 的奇数边长球的体素索引，中心在 (10, 10, 10)
    sphere_indices = generate_sphere_index_odd(radius=5, offset=(10, 10, 10))
    print("Sphere Indices Shape:", sphere_indices.shape)

    # 获取多个球心位置的所有体素索引
    centers = [(10, 10, 10), (20, 20, 20)]
    all_indices = get_odd_pos(pos=centers, radius=5)
    print("All Indices Shapes:", [arr.shape for arr in all_indices])   