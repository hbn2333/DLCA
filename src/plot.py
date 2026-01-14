# plot.py
"""
简单的 XY 曲线封装 + 通用 Plotter。

目标：
- 提供 XY(x, y, lab) 数据结构，支持保存/加载、下采样等；
- 提供 Plotter.plot(...)，兼容师兄原先的用法：
    pt = Plotter(XY([], []))
    pt.plot([xy1, xy2], [[0,5],[0,1]], ['N', 'phi'], ['title'])
- 提供一个顶层函数 plot(xys, ...) 方便快速调用。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt


@dataclass
class XY:
    x: List[float]
    y: List[float]
    lab: str = ""

    # --------- 小工具 ---------

    def part(self, step: int) -> "XY":
        """
        下采样：每 step 取一个点，用于画图时减小点数。
        """
        if step <= 1:
            return XY(list(self.x), list(self.y), self.lab)
        return XY(self.x[::step], self.y[::step], self.lab)

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "lab": self.lab}

    @classmethod
    def from_dict(cls, d: dict) -> "XY":
        return cls(x=d.get("x", []), y=d.get("y", []), lab=d.get("lab", ""))

    def save(self, path: str | Path):
        """
        保存为 json（师兄代码中有 xy.save('xxx.xy.json') 的用法）。
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "XY":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)


class Plotter:
    """
    简单封装的画图器。

    常用用法：
        p = Plotter()
        p.plot([xy1, xy2])

    或者：
        p = Plotter()
        p.plot(
            [xy1, xy2],
            ax_ranges=[[0, 10], [0, 1]],  # x,y 范围
            labels=["R (nm)", "phi"],     # 轴标签
            titles=["PSD of sample"]      # 可选标题
        )
    """

    def __init__(self, base_xy: Optional[XY] = None, dpi: int = 300, figsize=(6, 6)):
        self.base_xy = base_xy
        self.dpi = dpi
        self.figsize = figsize

    def plot(
        self,
        xys: Iterable[XY],
        ax_ranges: list | None = None,
        labels: list | None = None,
        titles: list | None = None,
        show: bool = True,
        save_path: str | Path | None = None,
        legend: bool = True,
    ):
        """
        :param xys: 多条曲线 XY 列表
        :param ax_ranges: [[xmin, xmax], [ymin, ymax]] 或 None
        :param labels:    ['xlabel', 'ylabel'] 或 None
        :param titles:    ['title'] 或 None
        :param show:      是否直接 plt.show()
        :param save_path: 若给出，则保存到此路径
        :param legend:    是否显示图例（使用 xy.lab）
        """
        xys = list(xys)

        fig, ax = plt.subplots(dpi=self.dpi, figsize=self.figsize)

        for xy in xys:
            lab = xy.lab if xy.lab else None
            ax.plot(xy.x, xy.y, label=lab)

        if ax_ranges is not None and len(ax_ranges) == 2:
            (xmin, xmax), (ymin, ymax) = ax_ranges
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

        if labels is not None:
            if len(labels) >= 1:
                ax.set_xlabel(labels[0])
            if len(labels) >= 2:
                ax.set_ylabel(labels[1])

        if titles is not None and len(titles) > 0:
            ax.set_title(titles[0])

        if legend:
            ax.legend()

        fig.tight_layout()

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi)

        if show:
            plt.show()
        else:
            plt.close(fig)


def plot(
    xys: Iterable[XY],
    ax_ranges: list | None = None,
    labels: list | None = None,
    titles: list | None = None,
    show: bool = True,
    save_path: str | Path | None = None,
    legend: bool = True,
):
    """
    顶层快捷函数：直接 plot([xy1, xy2], ...)
    """
    p = Plotter()
    return p.plot(
        xys,
        ax_ranges=ax_ranges,
        labels=labels,
        titles=titles,
        show=show,
        save_path=save_path,
        legend=legend,
    )


if __name__ == "__main__":
    # 简单自测
    xy1 = XY(x=list(range(10)), y=[i for i in range(10)], lab="line1")
    xy2 = XY(x=list(range(10)), y=[i**0.5 for i in range(10)], lab="sqrt")
    plot([xy1, xy2], labels=["x", "y"], titles=["demo"])
