"""Quantitative evaluation metrics from arXiv:2612.07444 (Sec. 4 & B.2).

Implements:
  - 3D volume IoU & 2D footprint IoU via 0.5m roof-height maps
  - Per-building shape diversity D_b = exp(H(p_b)) with delta=0.2m principal-axis quantization
  - Set-level shape diversity gamma = exp(H(p_bar)) (Jost 2007)
  - Articulation success rate (closed geometry, finite non-zero joint range)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from bsdk_v4.building import Building


def _part_shape_signature(mesh_vertices: np.ndarray, delta: float = 0.2) -> tuple[int, int, int]:
    """Principal-axis extents sorted descending and quantized to multiples of delta=0.2m (Eq. 4)."""
    if len(mesh_vertices) < 3:
        return (0, 0, 0)
    centered = mesh_vertices - mesh_vertices.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(len(centered), 1)
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    extents = np.sort(proj.max(axis=0) - proj.min(axis=0))[::-1]
    return (
        int(round(float(extents[0]) / delta)),
        int(round(float(extents[1]) / delta)),
        int(round(float(extents[2]) / delta)),
    )


def building_shape_distribution(building: Building, *, delta: float = 0.2) -> dict[tuple[int, int, int], float]:
    """Compute part shape distribution p_b(s) (Eq. 5)."""
    building.build_shells()
    counts: Counter[tuple[int, int, int]] = Counter()
    total = 0
    for name, part in building.parts.items():
        if name == building.root_part or len(part.mesh.vertices) < 3:
            continue
        sig = _part_shape_signature(part.mesh.vertices, delta=delta)
        counts[sig] += 1
        total += 1
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def shannon_hill_number(dist: dict[tuple[int, int, int], float]) -> float:
    """Effective number of distinct part shapes exp(H(p)) (Eq. 6 & 8)."""
    if not dist:
        return 0.0
    h = -sum(p * math.log(p) for p in dist.values() if p > 0.0)
    return float(math.exp(h))


def shape_diversity_building(building: Building, *, delta: float = 0.2) -> float:
    """Per-building shape diversity D_b."""
    return shannon_hill_number(building_shape_distribution(building, delta=delta))


def shape_diversity_set(buildings: Sequence[Building], *, delta: float = 0.2) -> float:
    """Set-level shape diversity gamma across N buildings with equal weights (Eq. 7-8)."""
    if not buildings:
        return 0.0
    pooled: dict[tuple[int, int, int], float] = {}
    w = 1.0 / len(buildings)
    for b in buildings:
        dist = building_shape_distribution(b, delta=delta)
        for sig, prob in dist.items():
            pooled[sig] = pooled.get(sig, 0.0) + w * prob
    return shannon_hill_number(pooled)


def _roof_height_map(building: Building, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample maximum mesh height on a 2D (xs, ys) grid."""
    building.build_shells()
    grid = np.zeros((len(ys), len(xs)), dtype=np.float64)
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    dy = float(ys[1] - ys[0]) if len(ys) > 1 else 0.5
    x0, y0 = float(xs[0]), float(ys[0])
    nx, ny = len(xs), len(ys)

    for name, part in building.parts.items():
        if name == building.root_part or len(part.mesh.vertices) == 0:
            continue
        lo, hi = part.mesh.bounds
        if hi[2] <= 0.05:
            continue
        ix0 = max(0, int(math.floor((lo[0] - x0) / dx)))
        ix1 = min(nx - 1, int(math.ceil((hi[0] - x0) / dx)))
        iy0 = max(0, int(math.floor((lo[1] - y0) / dy)))
        iy1 = min(ny - 1, int(math.ceil((hi[1] - y0) / dy)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        grid[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(grid[iy0 : iy1 + 1, ix0 : ix1 + 1], float(hi[2]))
    return grid


def compute_2d_3d_iou(pred: Building, gt: Building, *, grid_res: float = 0.5) -> dict[str, float]:
    """Compare roof-height maps on a 0.5m grid for 3D volume IoU and 2D footprint IoU."""
    pred.build_shells()
    gt.build_shells()
    p_poly = pred.spec.site.polygon()
    g_poly = gt.spec.site.polygon()
    union_bounds = p_poly.union(g_poly).buffer(2.0).bounds
    minx, miny, maxx, maxy = union_bounds
    xs = np.arange(minx, maxx + grid_res, grid_res)
    ys = np.arange(miny, maxy + grid_res, grid_res)
    hp = _roof_height_map(pred, xs, ys)
    hg = _roof_height_map(gt, xs, ys)

    inter_3d = float(np.minimum(hp, hg).sum())
    union_3d = float(np.maximum(hp, hg).sum())
    iou_3d = inter_3d / union_3d if union_3d > 1e-6 else 0.0

    fp = hp > 0.1
    fg = hg > 0.1
    inter_2d = float(np.logical_and(fp, fg).sum())
    union_2d = float(np.logical_or(fp, fg).sum())
    iou_2d = inter_2d / union_2d if union_2d > 1e-6 else 0.0
    return {"iou_3d": round(iou_3d, 4), "iou_2d": round(iou_2d, 4)}


def articulation_success_rate(building: Building) -> float:
    """Fraction of movable joints with finite non-zero range and non-degenerate geometry."""
    joints = building.movable_joints()
    if not joints:
        return 1.0
    ok = 0
    for j in joints:
        part = building.parts.get(j.child)
        if part is None or len(part.mesh.faces) < 4:
            continue
        if math.isfinite(j.lower) and math.isfinite(j.upper) and abs(j.upper - j.lower) > 1e-4:
            ok += 1
    return round(ok / len(joints), 4)
