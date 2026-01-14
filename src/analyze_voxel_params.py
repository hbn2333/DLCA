"""
Voxel parameter inference helper.

Given a voxelized solid grid (npy), estimate:
- overall/cropped porosity
- particle size distribution (PSD) via distance transform peak picking
- particle count (peak count)
- adhesion/neck scale via pairwise gap/overlap statistics

The logic mirrors how DLCA grids are built: spheres on a lattice with an
adhesion radius d that allows overlap. This script works even when original
config/spheres are missing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree


@dataclass
class AnalysisParams:
    crop: int = 10            # thickness for phi(crop)
    peak_window: int = 3      # local max window for peak picking
    min_dt: float = 2.0       # ignore peaks smaller than this radius
    search_pad: float = 5.0   # extra distance when searching neighbors for overlap
    max_pairs: int = 200_000  # cap neighbor pairs (None = no cap)


@dataclass
class AnalysisResult:
    phi_full: float
    phi_crop: float | None
    n_particles: int
    psd_counts: Dict[int, int]
    psd_weights: Dict[int, float]
    gap_stats: Dict[str, float]
    overlap_stats: Dict[str, float]
    params: Dict
    coords: np.ndarray | None = None
    radii: np.ndarray | None = None


def analyze_grid(grid: np.ndarray, p: AnalysisParams, include_peaks: bool = False) -> AnalysisResult:
    # Treat value==0 as the "solid" to analyze (e.g., pore space inversion)
    solid = (grid == 0)

    phi_full = float(solid.mean())
    phi_crop = None
    if p.crop > 0:
        cropped = solid[p.crop : -p.crop, p.crop : -p.crop, p.crop : -p.crop]
        phi_crop = float(cropped.mean())

    # Distance transform + peak picking for PSD
    dt = distance_transform_edt(solid)
    mf = maximum_filter(dt, size=p.peak_window)
    peaks = (dt == mf) & (dt >= p.min_dt)
    coords = np.argwhere(peaks)
    radii = dt[peaks]
    n_particles = int(len(radii))

    bins = np.arange(0.5, radii.max() + 1.5, 1.0)
    hist, edges = np.histogram(radii, bins=bins)
    psd_counts = {int(round(r)): int(c) for r, c in zip(edges[:-1] + 0.5, hist) if c > 0}
    psd_weights = {r: c / n_particles for r, c in psd_counts.items()}

    # Neighbor-based gap/overlap statistics (estimate adhesion scale)
    gap_stats = {"min": np.nan, "p10": np.nan, "median": np.nan, "p90": np.nan, "max": np.nan}
    overlap_stats = {"count": 0, "median": np.nan, "mean": np.nan}
    if n_particles > 1:
        r_search = float(radii.max() + p.search_pad)
        pairs = np.array(list(cKDTree(coords).query_pairs(r=r_search)))
        if p.max_pairs is not None and pairs.shape[0] > p.max_pairs:
            # Randomly subsample to keep runtime reasonable
            rng = np.random.default_rng(0)
            idx = rng.choice(pairs.shape[0], size=p.max_pairs, replace=False)
            pairs = pairs[idx]

        if pairs.size > 0:
            dists = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
            rsum = radii[pairs[:, 0]] + radii[pairs[:, 1]]
            gap = dists - rsum
            gap_stats = {
                "min": float(gap.min()),
                "p10": float(np.percentile(gap, 10)),
                "median": float(np.percentile(gap, 50)),
                "p90": float(np.percentile(gap, 90)),
                "max": float(gap.max()),
            }
            overlap = -gap[gap < 0]
            if overlap.size > 0:
                overlap_stats = {
                    "count": int(overlap.size),
                    "median": float(np.median(overlap)),
                    "mean": float(overlap.mean()),
                }

    return AnalysisResult(
        phi_full=phi_full,
        phi_crop=phi_crop,
        n_particles=n_particles,
        psd_counts=psd_counts,
        psd_weights=psd_weights,
        gap_stats=gap_stats,
        overlap_stats=overlap_stats,
        params=asdict(p),
        coords=coords if include_peaks else None,
        radii=radii if include_peaks else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Infer PSD and adhesion scale from voxel grid.")
    ap.add_argument("grid", type=Path, help="Path to grid.npy (0=void,1=solid)")
    ap.add_argument("--crop", type=int, default=10, help="Crop thickness for phi(crop)")
    ap.add_argument("--peak-window", type=int, default=3, help="Window size for local-max filtering")
    ap.add_argument("--min-dt", type=float, default=2.0, help="Minimum DT radius to accept as particle")
    ap.add_argument("--search-pad", type=float, default=5.0, help="Neighbor search padding over max radius")
    ap.add_argument("--max-pairs", type=int, default=200_000, help="Cap neighbor pairs (<=0 to disable)")
    ap.add_argument("--save-psd", type=Path, help="Optional path to save PSD bar chart (matplotlib PNG)")
    ap.add_argument("--save-slices", type=Path, help="Optional path to save slice overlays (matplotlib PNG)")
    ap.add_argument("--num-slices", type=int, default=3, help="How many z-slices to visualize when saving overlays")
    ap.add_argument("--save-vtk", type=Path, help="Optional path to save spheres as VTK PolyData (.vtp/.vtk)")
    ap.add_argument(
        "--save-tiff",
        type=Path,
        help="Optional path to save a TIFF volume with sphere centers labeled by radius (pore=0, centers=r)",
    )
    ap.add_argument(
        "--save-voxel-spheres",
        type=Path,
        help="Optional path to save voxelized spheres (pore=0, sphere interior=1). Can be slow for very large counts.",
    )
    args = ap.parse_args()

    if args.max_pairs <= 0:
        max_pairs = None
    else:
        max_pairs = args.max_pairs

    params = AnalysisParams(
        crop=args.crop,
        peak_window=args.peak_window,
        min_dt=args.min_dt,
        search_pad=args.search_pad,
        max_pairs=max_pairs,
    )

    # Load grid (supports .npy or .tif/.tiff)
    if args.grid.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile
        except Exception as e:  # pragma: no cover
            raise RuntimeError("tifffile is required to read TIFF volumes") from e
        grid = tifffile.imread(args.grid)
    else:
        grid = np.load(args.grid)
    need_peaks = bool(
        args.save_psd
        or args.save_slices
        or args.save_vtk
        or args.save_tiff
        or args.save_voxel_spheres
    )
    res = analyze_grid(grid, params, include_peaks=need_peaks)

    print(f"grid: {args.grid} shape={grid.shape}")
    print(f"phi_full={res.phi_full:.4f}")
    if res.phi_crop is not None:
        print(f"phi_crop={res.phi_crop:.4f} (crop={params.crop})")
    print(f"n_particles={res.n_particles}")
    print("PSD counts:")
    for r, c in sorted(res.psd_counts.items()):
        print(f"  r={r:2d}: {c}")
    print("PSD weights (fraction):")
    for r, w in sorted(res.psd_weights.items()):
        print(f"  r={r:2d}: {w:.4f}")
    print("gap stats (center_dist - r_sum):", res.gap_stats)
    print("overlap stats (where gap<0):", res.overlap_stats)

    # Optional visualizations
    if args.save_psd:
        try:
            import matplotlib.pyplot as plt

            radii_list: List[int] = []
            counts_list: List[int] = []
            for r, c in sorted(res.psd_counts.items()):
                radii_list.append(r)
                counts_list.append(c)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(radii_list, counts_list, width=0.9, color="#4c72b0")
            ax.set_xlabel("Radius (voxel)")
            ax.set_ylabel("Count")
            ax.set_title("PSD (peak-based)")
            fig.tight_layout()
            fig.savefig(args.save_psd, dpi=150)
            plt.close(fig)
            print(f"saved PSD chart to {args.save_psd}")
        except Exception as e:  # pragma: no cover
            print(f"failed to save PSD chart: {e}")

    if args.save_slices:
        if res.coords is None or res.radii is None:
            print("skip slice overlays: coords/radii not available")
        else:
            try:
                import matplotlib.pyplot as plt

                vol = grid
                z_count = vol.shape[0]
                num = max(1, args.num_slices)
                zs = np.linspace(0, z_count - 1, num=num, dtype=int)

                fig, axes = plt.subplots(1, num, figsize=(4 * num, 4), squeeze=False)
                for ax, z in zip(axes[0], zs):
                    ax.imshow(vol[z], cmap="gray", interpolation="nearest")
                    # show balls that intersect this slice (|dz| <= r)
                    dz = np.abs(res.coords[:, 0] - z)
                    sel = dz <= res.radii
                    if sel.any():
                        r_proj = np.sqrt(np.clip(res.radii[sel] ** 2 - dz[sel] ** 2, 0.0, None))
                        ax.scatter(
                            res.coords[sel, 2],
                            res.coords[sel, 1],
                            s=(r_proj * 2) ** 2 * 0.25,
                            c=res.radii[sel],
                            cmap="viridis",
                            alpha=0.5,
                            linewidths=0.2,
                            edgecolors="k",
                        )
                    ax.set_title(f"z={z}")
                    ax.axis("off")

                fig.suptitle("Slice overlays (gray=original, dots=center with radius color)")
                fig.tight_layout()
                fig.savefig(args.save_slices, dpi=150)
                plt.close(fig)
                print(f"saved slice overlays to {args.save_slices}")
            except Exception as e:  # pragma: no cover
                print(f"failed to save slice overlays: {e}")

    if args.save_vtk:
        if res.coords is None or res.radii is None:
            print("skip VTK export: coords/radii not available")
        else:
            try:
                import vtk

                points = vtk.vtkPoints()
                radii_arr = vtk.vtkFloatArray()
                radii_arr.SetName("radius")
                for (z, y, x), r in zip(res.coords, res.radii):
                    points.InsertNextPoint(float(x), float(y), float(z))
                    radii_arr.InsertNextValue(float(r))
                poly = vtk.vtkPolyData()
                poly.SetPoints(points)
                poly.GetPointData().AddArray(radii_arr)

                if args.save_vtk.suffix.lower() == ".vtp":
                    writer = vtk.vtkXMLPolyDataWriter()
                else:
                    writer = vtk.vtkPolyDataWriter()
                writer.SetFileName(str(args.save_vtk))
                writer.SetInputData(poly)
                writer.Write()
                print(f"saved VTK polydata to {args.save_vtk}")
            except Exception as e:  # pragma: no cover
                print(f"failed to save VTK: {e}")

    if args.save_tiff:
        if res.coords is None or res.radii is None:
            print("skip TIFF export: coords/radii not available")
        else:
            try:
                import tifffile

                vol = np.zeros_like(grid, dtype=np.uint16)
                # label centers by radius (clipped to uint16)
                coords_int = res.coords.astype(int)
                radii_int = np.clip(res.radii.astype(int), 0, np.iinfo(np.uint16).max)
                for (z, y, x), r in zip(coords_int, radii_int):
                    if 0 <= z < vol.shape[0] and 0 <= y < vol.shape[1] and 0 <= x < vol.shape[2]:
                        vol[z, y, x] = r
                tifffile.imwrite(args.save_tiff, vol, compression="zlib")
                print(f"saved sphere-center TIFF to {args.save_tiff}")
            except Exception as e:  # pragma: no cover
                print(f"failed to save TIFF: {e}")

    if args.save_voxel_spheres:
        if res.coords is None or res.radii is None:
            print("skip voxel sphere export: coords/radii not available")
        else:
            try:
                from particle import generate_sphere_mask_odd
                import tifffile

                vol = np.zeros_like(grid, dtype=np.uint8)
                mask_cache: Dict[int, np.ndarray] = {}

                coords_int = res.coords.astype(int)
                radii_int = np.maximum(1, np.rint(res.radii).astype(int))

                for (z, y, x), r in zip(coords_int, radii_int):
                    if r not in mask_cache:
                        mask_cache[r] = generate_sphere_mask_odd(r)
                    mask = mask_cache[r]
                    h = mask.shape[0] // 2
                    z0 = max(0, z - h)
                    z1 = min(vol.shape[0], z + h + 1)
                    y0 = max(0, y - h)
                    y1 = min(vol.shape[1], y + h + 1)
                    x0 = max(0, x - h)
                    x1 = min(vol.shape[2], x + h + 1)

                    mz0 = h - (z - z0)
                    mz1 = mz0 + (z1 - z0)
                    my0 = h - (y - y0)
                    my1 = my0 + (y1 - y0)
                    mx0 = h - (x - x0)
                    mx1 = mx0 + (x1 - x0)

                    vol[z0:z1, y0:y1, x0:x1] |= mask[mz0:mz1, my0:my1, mx0:mx1].astype(np.uint8)

                tifffile.imwrite(args.save_voxel_spheres, vol, compression="zlib")
                print(f"saved voxelized spheres TIFF to {args.save_voxel_spheres}")
            except Exception as e:  # pragma: no cover
                print(f"failed to save voxelized spheres TIFF: {e}")


if __name__ == "__main__":
    main()
