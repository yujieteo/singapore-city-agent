"""Headless 3D geometry kernel for bsdk_v4.

Implements the complete set of primitives, transforms, booleans, 2D profiles, classical
moldings, spline paths, mesh generators, modifiers, and deformations described in
"Building New York City with Agents" (arXiv:2612.07444, Sec. A.3), using only
trimesh, manifold3d, shapely, and numpy.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import manifold3d
import numpy as np
import shapely.geometry as sg
import trimesh

Mesh = trimesh.Trimesh
Point2D = tuple[float, float]
Point3D = tuple[float, float, float]


def _ensure_mesh(mesh: Mesh) -> Mesh:
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected trimesh.Trimesh, got {type(mesh).__name__}")
    return mesh.copy()


def _to_manifold(mesh: Mesh) -> manifold3d.Manifold:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    m_mesh = manifold3d.Mesh(vert_properties=verts, tri_verts=faces)
    return manifold3d.Manifold(m_mesh)


def _from_manifold(man: manifold3d.Manifold) -> Mesh:
    m_mesh = man.to_mesh()
    verts = np.asarray(m_mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(m_mesh.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(out)
    return out


# ---------------------------------------------------------------------------
# Solid primitives
# ---------------------------------------------------------------------------


def box(width: float, depth: float, height: float, *, center: bool = True) -> Mesh:
    """Create a solid axis-aligned box (x=width, y=depth, z=height)."""
    m = trimesh.creation.box(extents=(float(width), float(depth), float(height)))
    if not center:
        m.apply_translation((width * 0.5, depth * 0.5, height * 0.5))
    return m


def cylinder(radius: float, height: float, *, sections: int = 24, center: bool = True) -> Mesh:
    """Create a solid cylinder aligned along the Z axis."""
    m = trimesh.creation.cylinder(radius=float(radius), height=float(height), sections=int(sections))
    if not center:
        m.apply_translation((0.0, 0.0, height * 0.5))
    return m


def icosphere(radius: float = 1.0, *, subdivisions: int = 2) -> Mesh:
    return trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=float(radius))


def uv_sphere(radius: float = 1.0, *, count: tuple[int, int] = (16, 24)) -> Mesh:
    return trimesh.creation.uv_sphere(radius=float(radius), count=count)


def cone(radius: float, height: float, *, sections: int = 24, center: bool = False) -> Mesh:
    m = trimesh.creation.cone(radius=float(radius), height=float(height), sections=int(sections))
    if center:
        m.apply_translation((0.0, 0.0, -height * 0.5))
    return m


def frustum(
    radius_bottom: float,
    radius_top: float,
    height: float,
    *,
    sections: int = 24,
    center: bool = False,
) -> Mesh:
    """Create a truncated cone / frustum along Z from z=0 to z=height (or centered)."""
    z0 = -height * 0.5 if center else 0.0
    z1 = z0 + height
    profile = [(float(radius_bottom), z0), (float(radius_top), z1)]
    return revolve(profile, sections=sections, cap_ends=True)


def pyramid(
    width: float,
    depth: float,
    height: float,
    *,
    top_scale: float = 0.0,
    center: bool = False,
) -> Mesh:
    """Create a rectangular pyramid (or truncated pyramid when top_scale > 0)."""
    hw, hd = width * 0.5, depth * 0.5
    z0 = -height * 0.5 if center else 0.0
    z1 = z0 + height
    if top_scale <= 1e-6:
        verts = np.array(
            [
                [-hw, -hd, z0],
                [hw, -hd, z0],
                [hw, hd, z0],
                [-hw, hd, z0],
                [0.0, 0.0, z1],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 3, 2],
                [0, 2, 1],
                [0, 1, 4],
                [1, 2, 4],
                [2, 3, 4],
                [3, 0, 4],
            ],
            dtype=np.int64,
        )
        m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        trimesh.repair.fix_normals(m)
        return m
    tw, td = hw * top_scale, hd * top_scale
    verts = np.array(
        [
            [-hw, -hd, z0],
            [hw, -hd, z0],
            [hw, hd, z0],
            [-hw, hd, z0],
            [-tw, -td, z1],
            [tw, -td, z1],
            [tw, td, z1],
            [-tw, td, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(m)
    return m


def capsule(radius: float, height: float, *, count: tuple[int, int] = (12, 16)) -> Mesh:
    return trimesh.creation.capsule(height=float(height), radius=float(radius), count=count)


def torus(
    major_radius: float,
    minor_radius: float,
    *,
    major_sections: int = 32,
    minor_sections: int = 16,
) -> Mesh:
    return trimesh.creation.torus(
        major_radius=float(major_radius),
        minor_radius=float(minor_radius),
        major_sections=int(major_sections),
        minor_sections=int(minor_sections),
    )


def dome(
    radius: float,
    height: float | None = None,
    *,
    sections: int = 24,
    rings: int = 12,
    onion_factor: float = 0.0,
) -> Mesh:
    """Create a solid hemisphere, elliptical dome, or bulbous onion dome (for mosques/heritage)."""
    h = float(radius if height is None else height)
    profile: list[Point2D] = []
    for i in range(rings + 1):
        t = i / rings
        theta = t * (math.pi * 0.5)
        r = radius * math.cos(theta)
        z = h * math.sin(theta)
        if onion_factor > 0.0:
            # Bulbous inflection near base and pointed finial at top
            bulge = 1.0 + onion_factor * math.sin(t * math.pi) * (1.0 - 0.55 * t)
            r = radius * math.pow(max(0.0, math.cos(theta)), 0.85) * bulge
            z = h * (t ** 0.92)
            if i == rings:
                r = 0.0
                z = h * (1.0 + 0.12 * onion_factor)
        profile.append((max(0.0, r), z))
    return revolve(profile, sections=sections, cap_ends=True)


# ---------------------------------------------------------------------------
# Flat primitives & raw mesh
# ---------------------------------------------------------------------------


def plane(width: float, depth: float, *, thickness: float = 0.004) -> Mesh:
    return box(width, depth, thickness, center=True)


def grid(width: float, depth: float, nx: int = 4, ny: int = 4) -> Mesh:
    xs = np.linspace(-width * 0.5, width * 0.5, nx + 1)
    ys = np.linspace(-depth * 0.5, depth * 0.5, ny + 1)
    verts = []
    for y in ys:
        for x in xs:
            verts.append([x, y, 0.0])
    faces = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces.append([a, b, c])
            faces.append([a, c, d])
    return trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)


def disc(radius: float, *, sections: int = 24, thickness: float = 0.004) -> Mesh:
    return cylinder(radius, thickness, sections=sections, center=True)


def from_vertices_faces(vertices: Sequence[Point3D], faces: Sequence[tuple[int, int, int]]) -> Mesh:
    m = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )
    trimesh.repair.fix_normals(m)
    return m


# ---------------------------------------------------------------------------
# Transforms & composition
# ---------------------------------------------------------------------------


def clone(mesh: Mesh) -> Mesh:
    return _ensure_mesh(mesh)


def translate(mesh: Mesh, offset: Sequence[float]) -> Mesh:
    m = _ensure_mesh(mesh)
    m.apply_translation(np.asarray(offset, dtype=np.float64))
    return m


def scale(mesh: Mesh, factor: float | Sequence[float]) -> Mesh:
    m = _ensure_mesh(mesh)
    if isinstance(factor, (int, float)):
        mat = np.diag([float(factor), float(factor), float(factor), 1.0])
    else:
        fx, fy, fz = [float(v) for v in factor]
        mat = np.diag([fx, fy, fz, 1.0])
    m.apply_transform(mat)
    return m


def rotate(mesh: Mesh, angle_rad: float, axis: Sequence[float], *, point: Sequence[float] = (0.0, 0.0, 0.0)) -> Mesh:
    m = _ensure_mesh(mesh)
    mat = trimesh.transformations.rotation_matrix(float(angle_rad), np.asarray(axis, dtype=np.float64), np.asarray(point, dtype=np.float64))
    m.apply_transform(mat)
    return m


def rotate_x(mesh: Mesh, angle_rad: float) -> Mesh:
    return rotate(mesh, angle_rad, (1.0, 0.0, 0.0))


def rotate_y(mesh: Mesh, angle_rad: float) -> Mesh:
    return rotate(mesh, angle_rad, (0.0, 1.0, 0.0))


def rotate_z(mesh: Mesh, angle_rad: float) -> Mesh:
    return rotate(mesh, angle_rad, (0.0, 0.0, 1.0))


def transform(mesh: Mesh, matrix: np.ndarray) -> Mesh:
    m = _ensure_mesh(mesh)
    m.apply_transform(np.asarray(matrix, dtype=np.float64))
    return m


def merge(*meshes: Mesh | Iterable[Mesh]) -> Mesh:
    flat: list[Mesh] = []
    for item in meshes:
        if item is None:
            continue
        if isinstance(item, trimesh.Trimesh):
            if len(item.faces) > 0:
                flat.append(item)
        else:
            for sub in item:
                if sub is not None and len(sub.faces) > 0:
                    flat.append(sub)
    if not flat:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    if len(flat) == 1:
        return flat[0].copy()
    return trimesh.util.concatenate(flat)


def bounds(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    return mesh.bounds[0].copy(), mesh.bounds[1].copy()


def center_mesh(mesh: Mesh, *, axes: tuple[bool, bool, bool] = (True, True, True)) -> Mesh:
    m = _ensure_mesh(mesh)
    lo, hi = m.bounds
    mid = (lo + hi) * 0.5
    shift = np.array([(-mid[i] if axes[i] else 0.0) for i in range(3)], dtype=np.float64)
    m.apply_translation(shift)
    return m


# ---------------------------------------------------------------------------
# Booleans (manifold3d)
# ---------------------------------------------------------------------------


def union(*meshes: Mesh) -> Mesh:
    valid = [m for m in meshes if m is not None and len(m.faces) > 0]
    if not valid:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    if len(valid) == 1:
        return valid[0].copy()
    try:
        acc = _to_manifold(valid[0])
        for nxt in valid[1:]:
            acc = acc + _to_manifold(nxt)
        res = _from_manifold(acc)
        if len(res.faces) > 0:
            return res
    except Exception:
        pass
    return merge(*valid)


def difference(base: Mesh, *cutters: Mesh) -> Mesh:
    valid_cutters = [c for c in cutters if c is not None and len(c.faces) > 0]
    if not valid_cutters or len(base.faces) == 0:
        return _ensure_mesh(base)
    try:
        acc = _to_manifold(base)
        for c in valid_cutters:
            acc = acc - _to_manifold(c)
        res = _from_manifold(acc)
        if len(res.faces) > 0:
            return res
    except Exception:
        pass
    return _ensure_mesh(base)


def intersection(a: Mesh, b: Mesh) -> Mesh:
    if len(a.faces) == 0 or len(b.faces) == 0:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    try:
        res = _from_manifold(_to_manifold(a) ^ _to_manifold(b))
        return res
    except Exception:
        return _ensure_mesh(a)


# ---------------------------------------------------------------------------
# 2D Profiles
# ---------------------------------------------------------------------------


def rect_profile(width: float, height: float) -> list[Point2D]:
    hw, hh = width * 0.5, height * 0.5
    return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]


def rounded_rect_profile(width: float, height: float, radius: float, *, arc_steps: int = 5) -> list[Point2D]:
    r = min(float(radius), width * 0.49, height * 0.49)
    hw, hh = width * 0.5 - r, height * 0.5 - r
    corners = [(hw, hh, 0.0), (-hw, hh, math.pi * 0.5), (-hw, -hh, math.pi), (hw, -hh, math.pi * 1.5)]
    pts: list[Point2D] = []
    for cx, cy, start in corners:
        for i in range(arc_steps + 1):
            ang = start + (math.pi * 0.5) * (i / arc_steps)
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def super_ellipse_profile(rx: float, ry: float, *, n: float = 4.0, sections: int = 32) -> list[Point2D]:
    pts: list[Point2D] = []
    exp = 2.0 / float(n)
    for i in range(sections):
        t = 2.0 * math.pi * i / sections
        ct, st = math.cos(t), math.sin(t)
        x = math.copysign(abs(ct) ** exp, ct) * rx
        y = math.copysign(abs(st) ** exp, st) * ry
        pts.append((x, y))
    return pts


def regular_polygon_profile(radius: float, sides: int = 6, *, phase: float = 0.0) -> list[Point2D]:
    return [
        (radius * math.cos(phase + 2.0 * math.pi * i / sides), radius * math.sin(phase + 2.0 * math.pi * i / sides))
        for i in range(sides)
    ]


def star_profile(outer_radius: float, inner_radius: float, points: int = 5) -> list[Point2D]:
    pts: list[Point2D] = []
    for i in range(points * 2):
        r = outer_radius if i % 2 == 0 else inner_radius
        ang = math.pi * i / points
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return pts


def circle_profile(radius: float, *, sections: int = 24) -> list[Point2D]:
    return regular_polygon_profile(radius, sides=sections)


def arc_profile(radius: float, start_angle: float, end_angle: float, *, steps: int = 12) -> list[Point2D]:
    return [
        (
            radius * math.cos(start_angle + (end_angle - start_angle) * i / steps),
            radius * math.sin(start_angle + (end_angle - start_angle) * i / steps),
        )
        for i in range(steps + 1)
    ]


# ---------------------------------------------------------------------------
# Classical & Tropical Moldings
# ---------------------------------------------------------------------------


def molding_profile(elements: Sequence[tuple[str, float, float]], *, curve_steps: int = 6) -> list[Point2D]:
    """Compose a closed 2D cross-section (outward_x, height_z) from classical molding elements.

    Supported elements: fillet, corona, ovolo, cavetto, cyma_recta, cyma_reversa, bead.
    Each tuple is (kind, dx_projection, dz_height).
    """
    pts: list[Point2D] = [(0.0, 0.0)]
    x, z = 0.0, 0.0
    for kind, dx, dz in elements:
        if kind in ("fillet", "corona"):
            pts.append((x + dx, z))
            pts.append((x + dx, z + dz))
            x += dx
            z += dz
        elif kind == "ovolo":
            for i in range(1, curve_steps + 1):
                t = i / curve_steps
                ang = (1.0 - t) * math.pi * 0.5
                pts.append((x + dx * math.cos(ang), z + dz * (1.0 - math.sin(ang))))
            x += dx
            z += dz
        elif kind == "cavetto":
            for i in range(1, curve_steps + 1):
                t = i / curve_steps
                ang = t * math.pi * 0.5
                pts.append((x + dx * (1.0 - math.cos(ang)), z + dz * math.sin(ang)))
            x += dx
            z += dz
        elif kind == "cyma_recta":
            for i in range(1, curve_steps + 1):
                t = i / curve_steps
                s = 0.5 - 0.5 * math.cos(t * math.pi)
                pts.append((x + dx * s, z + dz * t))
            x += dx
            z += dz
        elif kind == "cyma_reversa":
            for i in range(1, curve_steps + 1):
                t = i / curve_steps
                s = t + 0.16 * math.sin(2.0 * math.pi * t)
                pts.append((x + dx * s, z + dz * t))
            x += dx
            z += dz
        elif kind == "bead":
            r = dz * 0.5
            for i in range(1, curve_steps + 1):
                t = i / curve_steps
                ang = -math.pi * 0.5 + t * math.pi
                pts.append((x + dx + r * math.cos(ang), z + r + r * math.sin(ang)))
            x += dx
            z += dz
        else:
            raise ValueError(f"Unknown molding element: {kind}")
    pts.append((0.0, z))
    return pts


def molding_preset(name: str, *, scale_x: float = 1.0, scale_z: float = 1.0) -> list[Point2D]:
    presets: dict[str, list[tuple[str, float, float]]] = {
        "ogee": [("fillet", 0.04, 0.04), ("cyma_recta", 0.14, 0.16), ("fillet", 0.04, 0.04)],
        "cornice_crown": [
            ("fillet", 0.06, 0.06),
            ("cavetto", 0.10, 0.12),
            ("corona", 0.24, 0.14),
            ("cyma_recta", 0.12, 0.14),
            ("fillet", 0.04, 0.05),
        ],
        "tropical_drip": [
            ("fillet", 0.05, 0.04),
            ("corona", 0.35, 0.08),
            ("ovolo", 0.06, 0.08),
            ("fillet", 0.03, 0.04),
        ],
        "shophouse_stringcourse": [
            ("fillet", 0.04, 0.04),
            ("ovolo", 0.08, 0.07),
            ("bead", 0.03, 0.05),
            ("fillet", 0.05, 0.06),
        ],
    }
    if name not in presets:
        raise ValueError(f"Unknown molding preset '{name}'. Available: {sorted(presets)}")
    scaled = [(k, dx * scale_x, dz * scale_z) for k, dx, dz in presets[name]]
    return molding_profile(scaled)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def helix_path(radius: float, height: float, turns: float = 2.0, *, steps: int = 48) -> list[Point3D]:
    return [
        (
            radius * math.cos(2.0 * math.pi * turns * i / steps),
            radius * math.sin(2.0 * math.pi * turns * i / steps),
            height * i / steps,
        )
        for i in range(steps + 1)
    ]


def bezier_path(control_points: Sequence[Point3D], *, steps: int = 24) -> list[Point3D]:
    pts = np.asarray(control_points, dtype=np.float64)
    n = len(pts) - 1
    out: list[Point3D] = []
    for k in range(steps + 1):
        t = k / steps
        p = np.zeros(3, dtype=np.float64)
        for i in range(n + 1):
            coeff = math.comb(n, i) * ((1.0 - t) ** (n - i)) * (t**i)
            p += coeff * pts[i]
        out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


def catmull_rom_path(points: Sequence[Point3D], *, samples_per_segment: int = 8) -> list[Point3D]:
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    if len(pts) < 2:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    padded = [pts[0]] + pts + [pts[-1]]
    out: list[Point3D] = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for j in range(samples_per_segment):
            t = j / samples_per_segment
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append((float(pos[0]), float(pos[1]), float(pos[2])))
    out.append((float(pts[-1][0]), float(pts[-1][1]), float(pts[-1][2])))
    return out


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------


def extrude(
    profile: Sequence[Point2D] | sg.Polygon | sg.MultiPolygon,
    height: float,
    *,
    center: bool = False,
    holes: Sequence[Sequence[Point2D]] | None = None,
) -> Mesh:
    """Extrude a 2D polygon (or MultiPolygon) along +Z."""
    if isinstance(profile, (sg.Polygon, sg.MultiPolygon)):
        poly = profile
    else:
        poly = sg.Polygon(profile, holes=holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, sg.MultiPolygon):
        parts = [extrude(p, height, center=center) for p in poly.geoms if p.area > 1e-8]
        return merge(*parts)
    m = trimesh.creation.extrude_polygon(poly, float(height))
    if center:
        m.apply_translation((0.0, 0.0, -height * 0.5))
    trimesh.repair.fix_normals(m)
    return m


def revolve(
    profile_rz: Sequence[Point2D],
    *,
    sections: int = 24,
    angle: float = 2.0 * math.pi,
    cap_ends: bool = True,
) -> Mesh:
    """Revolve a 2D (radius, z) profile around the Z axis."""
    pts = [(max(0.0, float(r)), float(z)) for r, z in profile_rz]
    if len(pts) < 2:
        raise ValueError("revolve requires at least 2 (r, z) profile points")
    full = abs(angle - 2.0 * math.pi) < 1e-6
    n_rings = sections if full else sections + 1
    angles = np.linspace(0.0, angle, n_rings, endpoint=not full)
    n_prof = len(pts)

    verts: list[list[float]] = []
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        for r, z in pts:
            verts.append([r * ca, r * sa, z])

    faces: list[list[int]] = []
    for s in range(sections):
        s_next = (s + 1) % n_rings
        base0 = s * n_prof
        base1 = s_next * n_prof
        for k in range(n_prof - 1):
            a0, b0 = base0 + k, base0 + k + 1
            a1, b1 = base1 + k, base1 + k + 1
            faces.append([a0, a1, b1])
            faces.append([a0, b1, b0])

    if cap_ends and full:
        if pts[0][0] > 1e-6:
            c_bot = len(verts)
            verts.append([0.0, 0.0, pts[0][1]])
            for s in range(sections):
                s_next = (s + 1) % n_rings
                faces.append([c_bot, s_next * n_prof, s * n_prof])
        if pts[-1][0] > 1e-6:
            c_top = len(verts)
            verts.append([0.0, 0.0, pts[-1][1]])
            for s in range(sections):
                s_next = (s + 1) % n_rings
                faces.append([c_top, s * n_prof + (n_prof - 1), s_next * n_prof + (n_prof - 1)])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(m)
    return m


def loft(rings_3d: Sequence[Sequence[Point3D]], *, closed_rings: bool = True, cap_ends: bool = True) -> Mesh:
    """Loft a smooth surface through a sequence of equal-length 3D rings."""
    if len(rings_3d) < 2:
        raise ValueError("loft requires at least 2 rings")
    n_pts = len(rings_3d[0])
    verts: list[Point3D] = []
    for ring in rings_3d:
        if len(ring) != n_pts:
            raise ValueError("All loft rings must have the same vertex count")
        verts.extend((float(p[0]), float(p[1]), float(p[2])) for p in ring)

    faces: list[list[int]] = []
    seg_count = n_pts if closed_rings else n_pts - 1
    for r in range(len(rings_3d) - 1):
        b0 = r * n_pts
        b1 = (r + 1) * n_pts
        for i in range(seg_count):
            j = (i + 1) % n_pts
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])

    if cap_ends and closed_rings and n_pts >= 3:
        bot_center = np.mean(np.asarray(rings_3d[0], dtype=np.float64), axis=0)
        cb = len(verts)
        verts.append((float(bot_center[0]), float(bot_center[1]), float(bot_center[2])))
        for i in range(n_pts):
            j = (i + 1) % n_pts
            faces.append([cb, j, i])

        top_center = np.mean(np.asarray(rings_3d[-1], dtype=np.float64), axis=0)
        ct = len(verts)
        verts.append((float(top_center[0]), float(top_center[1]), float(top_center[2])))
        top_off = (len(rings_3d) - 1) * n_pts
        for i in range(n_pts):
            j = (i + 1) % n_pts
            faces.append([ct, top_off + i, top_off + j])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(m)
    return m


def sweep(profile_2d: Sequence[Point2D], path_3d: Sequence[Point3D], *, closed_path: bool = False) -> Mesh:
    """Sweep a 2D cross-section along a 3D polyline using parallel-transport frames."""
    pts = [np.asarray(p, dtype=np.float64) for p in path_3d]
    if len(pts) < 2:
        raise ValueError("sweep requires at least 2 path points")
    prof = [np.asarray([float(x), float(y)], dtype=np.float64) for x, y in profile_2d]

    rings: list[list[Point3D]] = []
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_path = len(pts)
    for i, p in enumerate(pts):
        if closed_path:
            t_vec = pts[(i + 1) % n_path] - pts[(i - 1) % n_path]
        elif i == 0:
            t_vec = pts[1] - pts[0]
        elif i == n_path - 1:
            t_vec = pts[-1] - pts[-2]
        else:
            t_vec = pts[i + 1] - pts[i - 1]
        norm = float(np.linalg.norm(t_vec))
        t_hat = t_vec / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        ref = up_hint if abs(float(np.dot(t_hat, up_hint))) < 0.95 else np.array([1.0, 0.0, 0.0])
        side = np.cross(t_hat, ref)
        side /= max(float(np.linalg.norm(side)), 1e-9)
        up = np.cross(side, t_hat)
        up /= max(float(np.linalg.norm(up)), 1e-9)
        ring = []
        for px, py in prof:
            v = p + side * px + up * py
            ring.append((float(v[0]), float(v[1]), float(v[2])))
        rings.append(ring)

    if closed_path:
        rings.append(rings[0])
        return loft(rings, closed_rings=True, cap_ends=False)
    return loft(rings, closed_rings=True, cap_ends=True)


def molding_sweep(outline_2d: Sequence[Point2D], section_xz: Sequence[Point2D], *, z: float = 0.0, closed: bool = True) -> Mesh:
    """Sweep a molding cross-section (outward_x, height_z) around a 2D plan outline (CCW)."""
    pts = [np.asarray([float(x), float(y)], dtype=np.float64) for x, y in outline_2d]
    if len(pts) < 2:
        raise ValueError("molding_sweep requires at least 2 outline points")
    if closed and np.linalg.norm(pts[0] - pts[-1]) < 1e-7:
        pts = pts[:-1]
    n = len(pts)
    sec = [(float(px), float(pz)) for px, pz in section_xz]

    rings: list[list[Point3D]] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n] if closed else pts[min(n - 1, i + 1)]
        e1 = p_curr - p_prev
        e2 = p_next - p_curr
        l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
        n1 = np.array([e1[1], -e1[0]]) / l1 if l1 > 1e-9 else np.zeros(2)
        n2 = np.array([e2[1], -e2[0]]) / l2 if l2 > 1e-9 else np.zeros(2)
        if not closed and i == 0:
            out_dir, miter = n2, 1.0
        elif not closed and i == n - 1:
            out_dir, miter = n1, 1.0
        else:
            bis = n1 + n2
            bn = float(np.linalg.norm(bis))
            if bn < 1e-6:
                out_dir, miter = n2, 1.0
            else:
                out_dir = bis / bn
                denom = max(float(np.dot(out_dir, n2)), 0.35)
                miter = min(1.0 / denom, 2.2)
        ring: list[Point3D] = []
        for px, pz in sec:
            xy = p_curr + out_dir * (px * miter)
            ring.append((float(xy[0]), float(xy[1]), float(z + pz)))
        rings.append(ring)

    if closed:
        rings.append(rings[0])
        return loft(rings, closed_rings=True, cap_ends=False)
    return loft(rings, closed_rings=True, cap_ends=True)


def screw(profile_rz: Sequence[Point2D], *, pitch: float, turns: float = 2.0, sections_per_turn: int = 24) -> Mesh:
    total_steps = max(4, int(round(turns * sections_per_turn)))
    rings: list[list[Point3D]] = []
    for s in range(total_steps + 1):
        frac = s / total_steps
        ang = 2.0 * math.pi * turns * frac
        dz = pitch * turns * frac
        ca, sa = math.cos(ang), math.sin(ang)
        rings.append([(r * ca, r * sa, z + dz) for r, z in profile_rz])
    return loft(rings, closed_rings=True, cap_ends=True)


def tube(path_3d: Sequence[Point3D], radius: float, *, sections: int = 12, closed: bool = False) -> Mesh:
    return sweep(circle_profile(radius, sections=sections), path_3d, closed_path=closed)


# ---------------------------------------------------------------------------
# Mesh Modifiers
# ---------------------------------------------------------------------------


def array(mesh: Mesh, count: int, offset: Sequence[float]) -> Mesh:
    off = np.asarray(offset, dtype=np.float64)
    return merge(*[translate(mesh, off * i) for i in range(int(count))])


def radial_array(mesh: Mesh, count: int, *, axis: Sequence[float] = (0.0, 0.0, 1.0), point: Sequence[float] = (0.0, 0.0, 0.0)) -> Mesh:
    return merge(*[rotate(mesh, 2.0 * math.pi * i / int(count), axis, point=point) for i in range(int(count))])


def mirror(mesh: Mesh, *, axis: str = "x", plane_offset: float = 0.0) -> Mesh:
    m = _ensure_mesh(mesh)
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    verts = m.vertices.copy()
    verts[:, idx] = 2.0 * plane_offset - verts[:, idx]
    faces = m.faces[:, ::-1].copy()
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(out)
    return out


def symmetrize(mesh: Mesh, *, axis: str = "x", plane_offset: float = 0.0) -> Mesh:
    return merge(mesh, mirror(mesh, axis=axis, plane_offset=plane_offset))


def solidify(mesh: Mesh, thickness: float) -> Mesh:
    """Offset a surface along vertex normals to give it solid thickness."""
    m = _ensure_mesh(mesh)
    v_top = m.vertices + m.vertex_normals * (thickness * 0.5)
    v_bot = m.vertices - m.vertex_normals * (thickness * 0.5)
    n = len(m.vertices)
    verts = np.vstack([v_top, v_bot])
    f_top = m.faces
    f_bot = m.faces[:, ::-1] + n
    # stitch boundary edges
    edges = m.edges_sorted
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique_edges[counts == 1]
    side_faces: list[list[int]] = []
    for a, b in boundary:
        side_faces.append([int(a), int(b), int(b + n)])
        side_faces.append([int(a), int(b + n), int(a + n)])
    faces = np.vstack([f_top, f_bot] + ([np.asarray(side_faces, dtype=np.int64)] if side_faces else []))
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(out)
    return out


def offset_surface(mesh: Mesh, distance: float) -> Mesh:
    m = _ensure_mesh(mesh)
    m.vertices = m.vertices + m.vertex_normals * float(distance)
    return m


def subdivide(mesh: Mesh, iterations: int = 1) -> Mesh:
    m = _ensure_mesh(mesh)
    for _ in range(int(iterations)):
        m = m.subdivide()
    return m


def smooth(mesh: Mesh, iterations: int = 2, lamb: float = 0.5) -> Mesh:
    m = _ensure_mesh(mesh)
    trimesh.smoothing.filter_laplacian(m, lamb=float(lamb), iterations=int(iterations))
    return m


def decimate(mesh: Mesh, target_faces: int) -> Mesh:
    m = _ensure_mesh(mesh)
    if len(m.faces) <= target_faces:
        return m
    try:
        return m.simplify_quadric_decimation(face_count=int(target_faces))
    except Exception:
        return m


def weld(mesh: Mesh, tolerance: float = 1e-5) -> Mesh:
    m = _ensure_mesh(mesh)
    m.merge_vertices(digits_vertex=max(1, int(-math.log10(max(tolerance, 1e-9)))))
    return m


def wireframe(mesh: Mesh, radius: float = 0.025, *, sections: int = 6) -> Mesh:
    m = _ensure_mesh(mesh)
    parts: list[Mesh] = []
    for a, b in m.edges_unique:
        p0, p1 = m.vertices[a], m.vertices[b]
        if float(np.linalg.norm(p1 - p0)) > 1e-6:
            parts.append(tube([(float(p0[0]), float(p0[1]), float(p0[2])), (float(p1[0]), float(p1[1]), float(p1[2]))], radius, sections=sections))
    return merge(*parts)


def convex_hull(mesh: Mesh) -> Mesh:
    return _ensure_mesh(mesh).convex_hull


def plane_cut(mesh: Mesh, plane_origin: Sequence[float], plane_normal: Sequence[float], *, cap: bool = True) -> Mesh:
    m = _ensure_mesh(mesh)
    res = m.slice_plane(np.asarray(plane_origin, dtype=np.float64), np.asarray(plane_normal, dtype=np.float64), cap=cap)
    if res is None or len(res.faces) == 0:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    return res


# ---------------------------------------------------------------------------
# Deformations
# ---------------------------------------------------------------------------


def twist(mesh: Mesh, angle_rad: float, *, axis: str = "z") -> Mesh:
    m = _ensure_mesh(mesh)
    v = m.vertices.copy()
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    a, b = [i for i in range(3) if i != idx]
    lo, hi = float(v[:, idx].min()), float(v[:, idx].max())
    span = max(hi - lo, 1e-9)
    t = (v[:, idx] - lo) / span
    ang = t * float(angle_rad)
    ca, sa = np.cos(ang), np.sin(ang)
    va, vb = v[:, a].copy(), v[:, b].copy()
    v[:, a] = va * ca - vb * sa
    v[:, b] = va * sa + vb * ca
    m.vertices = v
    trimesh.repair.fix_normals(m)
    return m


def bend(mesh: Mesh, angle_rad: float, *, axis: str = "z", bend_axis: str = "x") -> Mesh:
    m = _ensure_mesh(mesh)
    if abs(angle_rad) < 1e-7:
        return m
    v = m.vertices.copy()
    i_along = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    i_bend = {"x": 0, "y": 1, "z": 2}[bend_axis.lower()]
    lo, hi = float(v[:, i_along].min()), float(v[:, i_along].max())
    span = max(hi - lo, 1e-9)
    r = span / float(angle_rad)
    theta = ((v[:, i_along] - lo) / span) * float(angle_rad)
    radial = r - v[:, i_bend]
    v[:, i_along] = lo + radial * np.sin(theta)
    v[:, i_bend] = r - radial * np.cos(theta)
    m.vertices = v
    trimesh.repair.fix_normals(m)
    return m


def taper(mesh: Mesh, top_scale: float, *, axis: str = "z") -> Mesh:
    m = _ensure_mesh(mesh)
    v = m.vertices.copy()
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    others = [i for i in range(3) if i != idx]
    lo, hi = float(v[:, idx].min()), float(v[:, idx].max())
    span = max(hi - lo, 1e-9)
    t = (v[:, idx] - lo) / span
    s = 1.0 + (float(top_scale) - 1.0) * t
    for o in others:
        mid = 0.5 * (float(v[:, o].min()) + float(v[:, o].max()))
        v[:, o] = mid + (v[:, o] - mid) * s
    m.vertices = v
    return m


def stretch(mesh: Mesh, factor: float, *, axis: str = "z") -> Mesh:
    f = float(factor)
    inv = 1.0 / math.sqrt(max(f, 1e-6))
    scales = [inv, inv, inv]
    scales[{"x": 0, "y": 1, "z": 2}[axis.lower()]] = f
    return scale(mesh, scales)


def shear(mesh: Mesh, factor: float, *, axis: str = "x", along: str = "z") -> Mesh:
    m = _ensure_mesh(mesh)
    v = m.vertices.copy()
    ia = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    ib = {"x": 0, "y": 1, "z": 2}[along.lower()]
    v[:, ia] = v[:, ia] + float(factor) * v[:, ib]
    m.vertices = v
    return m


def displace(mesh: Mesh, fn: Callable[[np.ndarray], np.ndarray]) -> Mesh:
    m = _ensure_mesh(mesh)
    offsets = np.asarray(fn(m.vertices), dtype=np.float64)
    if offsets.ndim == 1:
        m.vertices = m.vertices + m.vertex_normals * offsets[:, None]
    else:
        m.vertices = m.vertices + offsets
    trimesh.repair.fix_normals(m)
    return m
