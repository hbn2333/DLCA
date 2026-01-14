# viz_vtk.py
"""
基于 VTK 的 3D 体素可视化工具。

提供两个主要接口：
- show_grid(grid, shadow=False, mode="surface"|"volume"): 交互式窗口，可旋转查看结构
- png_grid(grid, filename, shadow=False, mode="surface"|"volume"): 渲染一帧 PNG 存盘

这里 grid 默认是 0/1 的三维数组（np 或 cupy）：
- surface 模式：用 MarchingCubes 在值=0.5 处提取等值面 + wireframe 立方体
- volume 模式：体渲染，看起来是“实心”的多孔结构 + wireframe 立方体
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

# VTK 相关
try:
    import vtkmodules.vtkInteractionStyle  # noqa: F401
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    import vtkmodules.vtkRenderingVolumeOpenGL2  # noqa: F401
    from vtkmodules.util import numpy_support
    from vtkmodules.vtkCommonCore import VTK_FLOAT
    from vtkmodules.vtkCommonDataModel import (
        vtkImageData,
        vtkPiecewiseFunction,
    )
    from vtkmodules.vtkFiltersCore import vtkMarchingCubes
    from vtkmodules.vtkFiltersSources import vtkCubeSource
    from vtkmodules.vtkIOImage import vtkPNGWriter
    from vtkmodules.vtkRenderingCore import (
        vtkActor,
        vtkPolyDataMapper,
        vtkRenderWindow,
        vtkRenderWindowInteractor,
        vtkRenderer,
        vtkWindowToImageFilter,
        vtkColorTransferFunction,
        vtkVolume,
        vtkVolumeProperty,
    )
    from vtkmodules.vtkRenderingVolume import vtkFixedPointVolumeRayCastMapper
    _HAS_VTK = True
except ImportError:
    _HAS_VTK = False


ArrayLike3D = Union[np.ndarray, "cp.ndarray"]


def _apply_camera_preset(
    renderer: vtkRenderer,
    preset: str | None,
    *,
    shape=None,
):
    """
    Optionally nudge the active camera to a nicer angle.
    """
    if preset is None:
        return

    preset = preset.lower()
    cam = renderer.GetActiveCamera()
    bounds = renderer.ComputeVisiblePropBounds()
    cx = (bounds[1] + bounds[0]) * 0.5
    cy = (bounds[3] + bounds[2]) * 0.5
    cz = (bounds[5] + bounds[4]) * 0.5
    max_len = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    if max_len <= 0 and shape is not None:
        max_len = max(shape)

    if preset in ("iso", "isometric", "diag", "diagonal"):
        # 取盒子对角方向的远一点的视角，保证整盒子都在视野内
        dist = max_len * 2.2 if max_len else 1.0
        cam.SetFocalPoint(cx, cy, cz)
        cam.SetPosition(cx + dist, cy + dist, cz + dist)
        cam.SetViewUp(0, 0, 1)
    elif preset in ("top", "topdown"):
        dist = max_len * 2.2 if max_len else 1.0
        cam.SetFocalPoint(cx, cy, cz)
        cam.SetPosition(cx, cy, cz + dist)
        cam.SetViewUp(0, 1, 0)
    renderer.ResetCameraClippingRange()


def _fallback_png(grid: ArrayLike3D, filename: str, background):
    """
    简易 matplotlib 备选渲染：输出三个方向的最大投影，白底。
    仅在未安装 VTK 时使用。
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("VTK is not installed and matplotlib fallback is unavailable.") from e

    arr = _to_numpy(grid)
    arr = arr.astype(np.uint8)

    proj_xy = arr.max(axis=2)
    proj_xz = arr.max(axis=1)
    proj_yz = arr.max(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, proj, title in zip(
        axes,
        [proj_xy, proj_xz, proj_yz],
        ["XY (max)", "XZ (max)", "YZ (max)"],
    ):
        ax.imshow(proj.T, origin="lower", cmap="gray", interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
        ax.set_facecolor(background)

    fig.patch.set_facecolor(background)
    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor=background)
    plt.close(fig)


def _to_numpy(grid: ArrayLike3D) -> np.ndarray:
    """
    把 grid 统一转成 numpy 数组。
    """
    if cp is not None and isinstance(grid, cp.ndarray):
        return grid.get()
    return np.asarray(grid)


# --------- 共用：从 grid 构造 vtkImageData ---------

def _vtk_image_from_grid(grid: ArrayLike3D):
    arr = _to_numpy(grid).astype(np.float32)
    sx, sy, sz = arr.shape

    image = vtkImageData()
    image.SetDimensions(sx, sy, sz)
    image.SetSpacing(1.0, 1.0, 1.0)

    # VTK 的体素顺序是 Fortran 风格
    flat = arr.ravel(order="F")
    vtk_arr = numpy_support.numpy_to_vtk(flat, deep=True, array_type=VTK_FLOAT)
    vtk_arr.SetName("values")
    image.GetPointData().SetScalars(vtk_arr)
    return image, (sx, sy, sz)


# --------- surface 模式（等值面） ---------

def _surface_mapper_from_grid(grid: ArrayLike3D):
    """
    将三维 0/1 体素数据转成 VTK polydata 的 mapper。
    返回值：(mapper, (sx, sy, sz))
    """
    image, shape = _vtk_image_from_grid(grid)

    mc = vtkMarchingCubes()
    mc.SetInputData(image)
    mc.SetValue(0, 0.5)  # 0/1 的中间等值面
    mc.ComputeNormalsOn()

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(mc.GetOutputPort())
    mapper.ScalarVisibilityOff()
    return mapper, shape


# --------- volume 模式（体渲染，看起来“实心”） ---------

def _volume_from_grid(grid: ArrayLike3D):
    """
    构造体渲染用的 vtkVolume。
    返回值：(volume, (sx, sy, sz))
    """
    image, shape = _vtk_image_from_grid(grid)

    # 用更兼容的体渲染 mapper（大部分 VTK 版本都有）
    mapper = vtkFixedPointVolumeRayCastMapper()
    mapper.SetInputData(image)

    # 不透明度：0 -> 完全透明；1 -> 完全不透明
    opacity = vtkPiecewiseFunction()
    opacity.AddPoint(0.0, 0.0)
    opacity.AddPoint(0.5, 0.0)
    opacity.AddPoint(1.0, 1.0)

    color = vtkColorTransferFunction()
    color.AddRGBPoint(0.0, 0.0, 0.0, 0.0)
    color.AddRGBPoint(1.0, 0.9, 0.9, 0.9)

    prop = vtkVolumeProperty()
    prop.SetScalarOpacity(opacity)
    prop.SetColor(color)
    prop.ShadeOn()
    prop.SetInterpolationTypeToLinear()

    volume = vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)
    return volume, shape


# --------- 盒子 wireframe ---------

def _make_box_actor(
    sx: int,
    sy: int,
    sz: int,
    *,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    opacity: float = 0.5,
) -> vtkActor:
    """
    生成一个 wireframe 立方体 actor，用来表示整个仿真盒子 [0,sx]×[0,sy]×[0,sz]。
    """
    cube = vtkCubeSource()
    cube.SetBounds(0.0, float(sx), 0.0, float(sy), 0.0, float(sz))

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(cube.GetOutputPort())

    actor = vtkActor()
    actor.SetMapper(mapper)

    prop = actor.GetProperty()
    prop.SetRepresentationToWireframe()  # 只画边线
    prop.SetColor(*color)
    prop.SetOpacity(opacity)

    return actor


def _make_renderer_for_surface(
    mapper: vtkPolyDataMapper,
    shape,
    *,
    background: tuple[float, float, float] = (0.1, 0.1, 0.1),
    box_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    camera_preset: str | None = None,
) -> vtkRenderer:
    """
    创建 renderer，把 surface + box 都加进去。
    """
    sx, sy, sz = shape

    # 数据表面 actor
    data_actor = vtkActor()
    data_actor.SetMapper(mapper)
    data_actor.GetProperty().SetColor(0.9, 0.9, 0.9)

    # 边界盒 actor（wireframe）
    box_actor = _make_box_actor(sx, sy, sz, color=box_color)

    renderer = vtkRenderer()
    renderer.AddActor(data_actor)
    renderer.AddActor(box_actor)

    renderer.SetBackground(*background)
    renderer.ResetCamera()
    _apply_camera_preset(renderer, camera_preset, shape=shape)
    return renderer


def _make_renderer_for_volume(
    volume: vtkVolume,
    shape,
    *,
    background: tuple[float, float, float] = (0.1, 0.1, 0.1),
    box_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    camera_preset: str | None = None,
) -> vtkRenderer:
    """
    创建 renderer，把 volume + box 都加进去。
    """
    sx, sy, sz = shape
    box_actor = _make_box_actor(sx, sy, sz, color=box_color)

    renderer = vtkRenderer()
    renderer.AddVolume(volume)
    renderer.AddActor(box_actor)
    renderer.SetBackground(*background)
    renderer.ResetCamera()
    _apply_camera_preset(renderer, camera_preset, shape=shape)
    return renderer


# --------- 对外接口 ---------

def show_grid(
    grid: ArrayLike3D,
    shadow: bool = False,
    mode: str = "surface",
    *,
    background: tuple[float, float, float] = (0.1, 0.1, 0.1),
    box_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    camera_preset: str | None = None,
):
    """
    交互式显示三维结构。

    参数
    ----
    grid : 3D 0/1 数组（np 或 cupy）
    mode : "surface" 或 "volume"
        - "surface": MarchingCubes 等值面（你之前的效果，会看起来像壳）
        - "volume" : 体渲染，看起来是“实心体”，crop 之后切面也不会空心
    background : 背景颜色 (r,g,b)，默认深灰
    box_color : 盒子 wireframe 颜色
    camera_preset : 可选 "iso" 等预设视角
    """
    if not _HAS_VTK:
        raise ImportError("VTK is not installed; png_grid has a matplotlib fallback.")

    mode = mode.lower()
    if mode not in ("surface", "volume"):
        raise ValueError(f"mode must be 'surface' or 'volume', got {mode!r}")

    if mode == "volume":
        volume, shape = _volume_from_grid(grid)
        renderer = _make_renderer_for_volume(
            volume,
            shape,
            background=background,
            box_color=box_color,
            camera_preset=camera_preset,
        )
    else:
        mapper, shape = _surface_mapper_from_grid(grid)
        renderer = _make_renderer_for_surface(
            mapper,
            shape,
            background=background,
            box_color=box_color,
            camera_preset=camera_preset,
        )

    renWin = vtkRenderWindow()
    renWin.AddRenderer(renderer)
    renWin.SetSize(800, 800)
    renWin.SetWindowName(f"DLCA structure ({mode})")

    iren = vtkRenderWindowInteractor()
    iren.SetRenderWindow(renWin)

    renWin.Render()
    iren.Initialize()
    iren.Start()


def png_grid(
    grid: ArrayLike3D,
    filename: str,
    shadow: bool = False,
    mode: str = "surface",
    *,
    background: tuple[float, float, float] = (0.1, 0.1, 0.1),
    box_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    camera_preset: str | None = None,
):
    """
    渲染一帧 PNG 到 filename。

    mode 同 show_grid，可以选 "surface" 或 "volume"。
    background / box_color / camera_preset 同 show_grid。
    """
    if not _HAS_VTK:
        _fallback_png(grid, filename, background)
        return

    mode = mode.lower()
    if mode not in ("surface", "volume"):
        raise ValueError(f"mode must be 'surface' or 'volume', got {mode!r}")

    if mode == "volume":
        volume, shape = _volume_from_grid(grid)
        renderer = _make_renderer_for_volume(
            volume,
            shape,
            background=background,
            box_color=box_color,
            camera_preset=camera_preset,
        )
    else:
        mapper, shape = _surface_mapper_from_grid(grid)
        renderer = _make_renderer_for_surface(
            mapper,
            shape,
            background=background,
            box_color=box_color,
            camera_preset=camera_preset,
        )

    renWin = vtkRenderWindow()
    renWin.AddRenderer(renderer)
    renWin.SetOffScreenRendering(True)
    renWin.SetSize(1200, 1200)

    renWin.Render()

    w2i = vtkWindowToImageFilter()
    w2i.SetInput(renWin)
    # 用 RGB 直接写入，避免 PNG 出现透明背景
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.Update()

    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = vtkPNGWriter()
    writer.SetFileName(str(out_path))
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.Write()


if __name__ == "__main__":
    # 简单自测：画一个立方体里的小球，并带 box
    import numpy as np

    sz = 64
    x, y, z = np.mgrid[0:sz, 0:sz, 0:sz]
    cx = cy = cz = sz // 2
    r = 15
    sphere = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r**2
    grid = sphere.astype(np.uint8)

    print("Test png_grid with box (surface)...")
    png_grid(grid, "vtk_test_sphere_surface_with_box.png", mode="surface")

    print("Test png_grid with box (volume)...")
    png_grid(grid, "vtk_test_sphere_volume_with_box.png", mode="volume")
    print("Done.")
