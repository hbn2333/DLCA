# paths.py
"""
路径与运行目录管理。

设计理念：
- 保留师兄代码中的 DS / DOC 概念，避免你切换心智负担；
- 新增 RUNS_DIR，用于按时间戳记录每次生成的结构；
- 所有路径都相对于项目根目录 ROOT，方便在不同机器上迁移。
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime

# === 项目根目录 ===
# 假设本文件位于 D:/code/DLCA_catalyst/src/paths.py
# ROOT 会指向 D:/code/DLCA_catalyst
ROOT = Path(__file__).resolve().parent.parent

# === 基础目录（延续师兄命名） ===
BASE = ROOT                    # 保留 BASE 名称以兼容旧思路
DS   = BASE / "@DS"            # Data Store：所有中间/最终数据
DOC  = BASE / "doc"            # 文档 / 图片等

# 新增：统一的运行记录目录
RUNS_DIR = DS / "runs"

for d in (DS, DOC, RUNS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def timestamp_str() -> str:
    """返回当前时间的字符串，例如 '20251121-143012'。"""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def new_run_dir(prefix: str = "cl") -> Path:
    """
    创建一个新运行目录，并返回其路径。

    例如：
        prefix="cl" -> @DS/runs/cl_20251121-143012/
    """
    run_id = f"{prefix}_{timestamp_str()}"
    rd = RUNS_DIR / run_id
    rd.mkdir(parents=True, exist_ok=True)
    return rd
# 示例用法
if __name__ == "__main__":
    new_dir = new_run_dir("test")   
    print(f"Created new run directory: {new_dir}")