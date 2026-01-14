# config.py
"""
配置定义：用 dataclass 管理所有可调参数。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Optional


@dataclass
class RadiiSpec:
    """
    粒径分布设定：
    - radii: 各类球的半径（以体素为单位）
    - weights: 各半径对应的相对比例（会在使用时自动归一化）
    - n_total: 总球数（所有半径加起来的总数）
    """
    radii: Sequence[int]
    weights: Sequence[float]
    n_total: int


@dataclass
class DLCAClusterParams:
    """
    Stage A: 基于师兄 DLCA 的多簇聚并阶段参数。
    目标：在整个体积内先生成一个空间分布较均匀的“骨架”结构。
    """
    box_size: int = 300          # 模拟盒子边长（体素）
    max_steps: int = 10000       # DLCA 最大迭代步数（防止死循环）
    stop_clusters: int = 20      # 簇数 <= 该值时提前停止
    seed: Optional[int] = 42     # 随机种子


@dataclass
class CLGrowthParams:
    """
    Stage B: 在 DLCA 骨架基础上继续生长，控制粘结程度和孔隙率。
    """
    adhesion_radius: float = 2.0 # 膨胀核半径 d（控制粘结/颈缩程度）
    crop: int = 10               # 计算 φ 时裁掉的边界厚度
    target_phi: Optional[float] = 0.6  # 目标孔隙率（固相体积分数为 1-φ）
    phi_tol: float = 0.005       # 目标 φ 的容差
    max_backoff: int = 3         # 每次 hit 不到边界时允许临时放大 d 的次数
    device: str = "gpu"          # "gpu" 或 "cpu"


@dataclass
class RunConfig:
    """
    一次完整运行的配置打包。
    - tag: 备注标签（比如 'PEMCL_demo'、'r5-15k-phi06'）
    - radii_spec: 粒径分布设定
    - dlca_params: Stage A 参数
    - cl_params: Stage B 参数
    """
    tag: str
    radii_spec: RadiiSpec
    dlca_params: DLCAClusterParams
    cl_params: CLGrowthParams
    
# 示例用法
if __name__ == "__main__":
    radii_spec = RadiiSpec(radii=[5, 10, 15], weights=[0.2, 0.5, 0.3], n_total=10000)
    dlca_params = DLCAClusterParams(box_size=300, max_steps=5000, stop_clusters=10, seed=123)
    cl_params = CLGrowthParams(adhesion_radius=2.5, crop=15, target_phi=0.65, phi_tol=0.01, max_backoff=5, device="gpu")
    config = RunConfig(tag="example_run", radii_spec=radii_spec,
                       dlca_params=dlca_params, cl_params=cl_params)
    print(config)
