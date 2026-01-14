# DLCA_catalyst 项目文档（路线 B：几何生长版）

## 1. 总体结构与数据约定

### 1.1 目录结构（`src/`）

```
src/
  config.py        # 参数 dataclass 定义
  dlca_core.py     # 核心几何生长逻辑（多粒径 + 粘结控制 + φ 轨迹）
  grid.py          # 3D 体素网格类 Grid（含球记录、形态学操作、PSD 等）
  io_saving.py     # 运行结果保存：config / grid / spheres / 预览PNG
  main.py          # 高层封装：从 RunConfig 一键 run_once
  particle_dist.py # 粒径分布采样工具（radii + weights -> 半径序列）
  particle.py      # 球/立方体 mask 与索引工具
  paths.py         # 路径管理：项目根目录 DS、new_run_dir
  plot.py          # 简单绘图/XY 数据结构（主要给 PSD 用）
  viz_vtk.py       # VTK 体素可视化（交互式 + PNG 预览）
  test.py          # 示例脚本：构造配置、运行一次、VTK 交互可视化
```

### 1.2 数据约定

- **体素网格 `Grid.grid`**

  - 类型：`numpy` 或 `cupy` 的 3D 数组。
  - 形状：`(sx, sy, sz)`。
  - 取值：`0 = 孔隙`，`1 = 固体（碳+Pt）`。
- **球列表 `radius_pos`**

  ```
  [(r, x, y, z), ...]
  ```
- **运行目录结构**

  ```
  @DS/
    runs/
      cl_20251121-060610/
        config.json
        grid.npy
        spheres.json
        preview_cut.png
  ```

---

## 2. 模块说明（精简）

### 2.1 config.py

- `RadiiSpec`
- `DLCAClusterParams`
- `CLGrowthParams`
- `RunConfig`
- `make_run_config(...)`

---

### 2.2 paths.py

- 主目录 `DS`（自动创建）
- `new_run_dir(prefix)` 创建带时间戳的运行目录

---

### 2.3 particle.py

生成球/立方体 mask，体素索引，供 Grid 放置球使用

---

### 2.4 particle_dist.py

粒径分布采样工具

```
radii=[...], weights=[...] -> 半径序列
```

---

### 2.5 grid.py

Grid 类支持：

- 创建 `from_zero_cube`
- `place_sphere_odd_` 放球
- 裁剪 crop
- 膨胀
- 统计 φ
- 导出、VTK 渲染

---

### 2.6 dlca_core.py

几何版 DLCA（路线 B）核心逻辑：

- 生成球序列
- 粘结半径 d 控制生长
- 每步放置球并更新 φ
- `find_step_for_target_phi`
- 重建网格到目标 φ

---

### 2.7 io_saving.py

保存：

- grid.npy
- spheres.json
- config.json
- preview_cut.png

---

### 2.8 viz_vtk.py

基于 VTK 的体素可视化：

- `show_grid()` 交互窗口
- `png_grid()` 离线 PNG

---

### 2.9 main.py

顶层封装：

- `run_once()` 完整 pipeline
  - 生长
  - 重建
  - 保存
  - 预览

---

### 2.10 test.py

示例脚本：

- 构造 RunConfig
- 调用 run_once
- VTK 交互式渲染

---

## 3. 与 SEM 模型联动

DLCA 输出的 `spheres.json` 数据格式等价于：

```
cx cy cz r
```

因此可直接用于：

- `make_voxels_spheres.py`
- `run_from_sphere_dat_zslice.py`

形成 pipeline：

```
DLCA → SEM 模拟图 → 下采样 → 超分辨率模型
```
