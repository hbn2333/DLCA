# particle_dist.py
"""
粒径分布工具：
- 权重归一化；
- 根据 RadiiSpec 生成长度为 n_total 的半径序列。
"""

from __future__ import annotations
import numpy as np
from typing import Sequence, Optional

from config import RadiiSpec


def normalize_weights(weights: Sequence[float]) -> np.ndarray:
    """
    将一组权重归一化为和为 1 的概率分布。
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1:
        raise ValueError("weights must be a 1D sequence.")
    if (w <= 0).any():
        raise ValueError("All weights must be > 0.")
    s = w.sum()
    if s <= 0:
        raise ValueError("Sum of weights must be > 0.")
    return w / s


def sample_radii_sequence(
    spec: RadiiSpec,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    给定 RadiiSpec，生成一个长度为 n_total 的半径序列。

    - radii: 例如 [1,2,3,4,5,6]
    - weights: 例如 [0.32,0.1,0.1,0.2,0.25,0.03] （本函数内部会自动归一化）
    - n_total: 例如 15000

    返回：
    - np.ndarray，形状 (n_total,)，每个元素是一个半径（int）
    """
    radii = np.asarray(spec.radii, dtype=int)
    weights = normalize_weights(spec.weights)

    if radii.shape[0] != weights.shape[0]:
        raise ValueError(
            f"radii and weights must have the same length, "
            f"got {radii.shape[0]} vs {weights.shape[0]}."
        )

    if spec.n_total <= 0:
        raise ValueError("n_total must be > 0.")

    rng = np.random.default_rng(seed)
    seq = rng.choice(
        radii,
        size=spec.n_total,
        replace=True,
        p=weights,
    )
    return seq

# 示例用法
if __name__ == "__main__":
    spec = RadiiSpec(radii=[1, 2, 3, 4, 5], weights=[0.1, 0.2, 0.3, 0.25, 0.15], n_total=1000)
    radii_sequence = sample_radii_sequence(spec, seed=42)
    print(f"Generated radii sequence of length {len(radii_sequence)}")
    print(f"First 10 radii: {radii_sequence[:10]}")
    unique, counts = np.unique(radii_sequence, return_counts=True)
    print("Radii distribution:")
    for r, c in zip(unique, counts):
        print(f"Radius {r}: {c} particles ({c / spec.n_total:.2%})")
        