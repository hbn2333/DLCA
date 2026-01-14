# growth_geom_adp.py
"""
几何控制版 DLCA 生长（路线 B）：
- 支持多粒径混合（radii + weights + n_total）
- 用膨胀核半径 d 控制粘结程度（对应 adp）
- 生长过程中记录裁剪区域的孔隙率 phi_history
- 最终得到：Grid3D + radius_pos（球心+半径）

依赖：
- particle.generate_sphere_mask_odd
- grid3d.Grid3D
- paths.DS (可选，用于保存)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence, List, Tuple, Dict, Optional

import numpy as np
try:
    import cupy as cp  # type: ignore
except ImportError:  # fall back to CPU-only mode
    cp = None

from particle import generate_sphere_mask_odd
from grid import Grid
from paths import DS


# ----------------- 参数 dataclass -----------------

@dataclass
class GrowthParams:
    """几何生长的整体参数"""
    sz: int = 300          # 立方体边长（voxel）
    crop: int = 20         # 统计 phi 时的裁剪厚度
    d: float = 15.0        # 膨胀核半径（控制粘结程度）
    device: str = "gpu"    # "gpu" or "cpu"
    margin: int = 20       # 初始随机投点的安全边界
    max_steps: Optional[int] = None  # 最大生长步数（None -> 用完所有球）


@dataclass
class RadiusMix:
    """
    粒径混合分布：
    - radii: 半径列表（单位：voxel，如 [1,2,3,4,5,6]）
    - weights: 各半径的占比（会自动归一化）
    - n_total: 总球数
    """
    radii: Sequence[int]
    weights: Sequence[float]
    n_total: int

    def sample_radius_sequence(self, seed: Optional[int] = None) -> np.ndarray:
        """
        返回长度为 n_total 的半径序列（已经根据权重采样并打乱）。
        """
        rng = np.random.default_rng(seed)
        radii = np.asarray(self.radii, dtype=int)
        w = np.asarray(self.weights, dtype=float)
        if radii.shape[0] != w.shape[0]:
            raise ValueError("radii 与 weights 长度不一致")

        if np.any(w < 0):
            raise ValueError("weights 不能为负数")
        w = w / w.sum()

        seq = rng.choice(radii, size=self.n_total, p=w)
        rng.shuffle(seq)
        return seq


# ----------------- 几何生长主函数 -----------------

def grow_cluster_geom(
    gp: GrowthParams,
    mix: RadiusMix,
    seed: Optional[int] = 42,
    verbose: bool = True,
    log_every: int = 100,
) -> Dict:
    """
    用“膨胀核 d + 边界采样”的方式几何生长一个多粒径团簇。

    输入：
    - gp: GrowthParams
    - mix: RadiusMix （粒径混合）
    - seed: 随机种子（控制半径序列与随机边界采样）
    - verbose: 是否打印简单日志

    返回：
    - result: dict，包含：
        {
          "grid": Grid3D,
          "radius_pos": List[(radius, x, y, z)],
          "phi_history": List[Tuple[int, int, float]],  # (step_idx, n_spheres, phi_crop)
          "params": { ... },    # asdict(gp)
          "mix": { ... },       # asdict(mix)
        }
    """
    rng = np.random.default_rng(seed)
    log_every = max(1, int(log_every))

    # 1. 准备半径序列
    radius_seq = mix.sample_radius_sequence(seed=seed)
    max_r = int(radius_seq.max())

    if verbose:
        print(
            f"[grow_cluster_geom] sz={gp.sz}, n_total={mix.n_total}, "
            f"r_min={radius_seq.min()}, r_max={radius_seq.max()}, d={gp.d}",
            flush=True,
        )

    # 2. 初始化 Grid3D
    g = Grid.from_zero_cube(gp.sz, device=gp.device)

    # 3. 构造膨胀核（控制粘结）
    mask_d = generate_sphere_mask_odd(gp.d)
    if gp.device == "gpu":
        if cp is None:
            raise RuntimeError("cupy is required for gpu mode but not installed.")
        mask_d = cp.asarray(mask_d)
    # else: 仍然是 numpy

    # 4. 放置第一个球：盒子中心
    cx = cy = cz = gp.sz // 2
    r0 = int(radius_seq[0])
    g.place_sphere_odd_((cx, cy, cz), r0)

    phi_history: List[Tuple[int, int, float]] = []
    phi0 = g.crop(gp.crop).fraction()
    phi_history.append((0, 1, float(phi0)))
    if verbose:
        print(f"  step=0, n_spheres=1, phi(crop)={phi0:.4f}", flush=True)

    # 5. 迭代生长
    n_used = 1
    n_total = mix.n_total if gp.max_steps is None else min(mix.n_total, gp.max_steps)

    while n_used < n_total:
        # 5.1 膨胀 + 边界
        gc = g.dilation(mask_d)
        border = gc.create_border_2()

        # 5.2 在边界上找固相（dilation 后的“壳”）
        idxs = border.get_idx(pore=False, limit= 1)
        if cp is not None and isinstance(idxs, cp.ndarray):
            n_candidates = int(idxs.shape[0])
        else:
            n_candidates = idxs.shape[0]

        if n_candidates == 0:
            if verbose:
                print(f"  no more boundary candidates, stop at n_used={n_used}")
            break

        # 5.3 随机挑一个边界点放下一个球
        r_next = int(radius_seq[n_used])
        # 这里简单直接：从所有候选点中采样一个
        rid = rng.integers(0, n_candidates)
        if cp is not None and isinstance(idxs, cp.ndarray):
            center = tuple(int(v) for v in idxs[rid].get().tolist())
        else:
            center = tuple(int(v) for v in idxs[rid].tolist())

        g.place_sphere_odd_(center, r_next)
        n_used += 1

        # 5.4 记录 phi(crop)
        phi = g.crop(gp.crop).fraction()
        phi_history.append((len(phi_history), n_used, float(phi)))

        if verbose and (n_used % log_every == 0 or n_used == n_total):
            print(
                f"  step={len(phi_history)-1}, n_spheres={n_used}, phi(crop)={phi:.4f}",
                flush=True,
            )

    if verbose:
        print(
            f"[grow_cluster_geom] done, n_used={n_used}, "
            f"final phi(crop)={phi_history[-1][2]:.4f}",
            flush=True,
        )

    # 6. 打包结果
    result = dict(
        grid=g,
        radius_pos=g.radius_pos.copy(),  # list[(r,x,y,z)]
        phi_history=phi_history,
        params=asdict(gp),
        mix=asdict(mix),
    )
    return result


# ----------------- 一个简单的“按 φ 截断”辅助函数 -----------------

def find_step_for_target_phi(
    phi_history: List[Tuple[int, int, float]],
    phi_target: float,
) -> Tuple[int, int, float]:
    """
    在 phi_history 中找到最接近目标 φ 的那一步。

    phi_history: [(step_idx, n_spheres, phi), ...]
    phi_target: 目标孔隙率（裁剪区域）

    返回：
      (best_step_idx, n_spheres, phi_best)
    """
    arr = np.array(phi_history, dtype=float)  # shape (N,3)
    phi_arr = arr[:, 2]
    k = int(np.argmin(np.abs(phi_arr - phi_target)))
    step_idx = int(arr[k, 0])
    n_spheres = int(arr[k, 1])
    phi_best = float(arr[k, 2])
    return step_idx, n_spheres, phi_best


# ----------------- 可选：保存/加载球列表 -----------------

def save_radius_pos(radius_pos: List[Tuple[float, int, int, int]], name: str | Path):
    """
    将 (radius, x, y, z) 列表保存为 .npy，方便以后重建。
    """
    path = DS / "runs" / name
    path = path if str(path).endswith(".npy") else path.with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(radius_pos, dtype=float)
    np.save(path, arr)
    return path


def load_radius_pos(path: str | Path) -> np.ndarray:
    """
    读取保存好的球列表。
    """
    path = Path(path)
    return np.load(path)
