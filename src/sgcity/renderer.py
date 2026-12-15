"""Headless pure-Python multi-view renderer for closed-loop VLM visual verification.

Renders shaded 3D orthographic/perspective views (street left, street centre, street right,
aerial) directly from a bsdk_v4 Building to PNG using only numpy + PIL (no GPU/Blender
required), enabling closed-loop visual feedback, VLM Critic/Judge refinement, and
harness-evolving replay side-by-sides.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bsdk_v4.building import Building


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= max(float(np.linalg.norm(f)), 1e-9)
    s = np.cross(f, up)
    sn = float(np.linalg.norm(s))
    if sn < 1e-6:
        s = np.cross(f, np.array([1.0, 0.0, 0.0]))
        sn = max(float(np.linalg.norm(s)), 1e-9)
    s /= sn
    u = np.cross(s, f)
    mat = np.eye(4, dtype=np.float64)
    mat[0, :3] = s
    mat[1, :3] = u
    mat[2, :3] = -f
    mat[:3, 3] = -mat[:3, :3] @ eye
    return mat


def render_view(
    building: Building,
    *,
    azimuth_deg: float = -35.0,
    elevation_deg: float = 24.0,
    size: int = 512,
    background: tuple[int, int, int] = (246, 247, 249),
) -> Image.Image:
    """Render a clean painter-shaded architectural preview of `building` to a PIL Image."""
    building.build_shells()
    all_verts = [p.mesh.vertices for p in building.parts.values() if len(p.mesh.vertices) > 0]
    if not all_verts:
        return Image.new("RGB", (size, size), background)

    stacked = np.vstack(all_verts)
    bmin = stacked.min(axis=0)
    bmax = stacked.max(axis=0)
    center = 0.5 * (bmin + bmax)
    radius = max(float(np.linalg.norm(bmax - bmin)) * 0.55, 2.0)

    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    dist = radius * 2.45
    eye = center + np.array(
        [
            dist * math.cos(el) * math.sin(az),
            -dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        ],
        dtype=np.float64,
    )
    view = _look_at(eye, center, np.array([0.0, 0.0, 1.0]))
    light_dir = np.array([0.45, -0.55, 0.70], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    fov_scale = (size * 0.46) / max(radius * 0.92, 1.0)
    half = size * 0.5

    # Collect visible triangles sorted back-to-front (painter's algorithm)
    tri_records: list[tuple[float, list[tuple[float, float]], tuple[int, int, int]]] = []
    for part in building.parts.values():
        verts = part.mesh.vertices
        faces = part.mesh.faces
        if len(faces) == 0:
            continue
        # Subsample only if enormous for fast feedback preview
        step = max(1, len(faces) // 4500)
        sub_faces = faces[::step]
        v_hom = np.hstack([verts, np.ones((len(verts), 1))])
        v_cam = (v_hom @ view.T)[:, :3]

        p0 = v_cam[sub_faces[:, 0]]
        p1 = v_cam[sub_faces[:, 1]]
        p2 = v_cam[sub_faces[:, 2]]
        # World face normals for lighting
        w0 = verts[sub_faces[:, 0]]
        w1 = verts[sub_faces[:, 1]]
        w2 = verts[sub_faces[:, 2]]
        fn = np.cross(w1 - w0, w2 - w0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(fn_len, 1e-9)

        # Backface cull in camera space
        cn = np.cross(p1 - p0, p2 - p0)
        vis_mask = cn[:, 2] > 0
        if not np.any(vis_mask):
            continue
        p0, p1, p2, fn = p0[vis_mask], p1[vis_mask], p2[vis_mask], fn[vis_mask]

        depth = (p0[:, 2] + p1[:, 2] + p2[:, 2]) / 3.0
        # Orthographic-perspective hybrid projection
        persp = dist / np.maximum(-depth, 0.5)
        scale_arr = fov_scale * np.clip(persp, 0.5, 2.0)

        x0 = half + p0[:, 0] * scale_arr
        y0 = half - p0[:, 1] * scale_arr
        x1 = half + p1[:, 0] * scale_arr
        y1 = half - p1[:, 1] * scale_arr
        x2 = half + p2[:, 0] * scale_arr
        y2 = half - p2[:, 1] * scale_arr

        ndotl = np.clip(fn @ light_dir, 0.0, 1.0)
        hemi = 0.42 + 0.16 * np.clip(fn[:, 2], -1.0, 1.0) + 0.48 * ndotl
        base_rgb = np.array(part.material.rgb, dtype=np.float64) * 255.0

        for i in range(len(depth)):
            col = np.clip(base_rgb * hemi[i], 0, 255).astype(np.int32)
            tri_records.append(
                (
                    float(depth[i]),
                    [(float(x0[i]), float(y0[i])), (float(x1[i]), float(y1[i])), (float(x2[i]), float(y2[i]))],
                    (int(col[0]), int(col[1]), int(col[2])),
                )
            )

    tri_records.sort(key=lambda r: r[0])
    img = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(img)
    for _, poly, col in tri_records:
        draw.polygon(poly, fill=col)
    return img


def render_verification_sheet(building: Building, out_path: str | Path, *, size: int = 384) -> Path:
    """Render a 2x2 verification sheet (street left, centre, right, aerial) for VLM feedback."""
    views = [
        ("Street Left", -40.0, 16.0),
        ("Street Front", 0.0, 14.0),
        ("Street Right", 40.0, 16.0),
        ("Aerial 3/4", -35.0, 52.0),
    ]
    sheet = Image.new("RGB", (size * 2, size * 2), (246, 247, 249))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, az, el) in enumerate(views):
        im = render_view(building, azimuth_deg=az, elevation_deg=el, size=size)
        ox = (idx % 2) * size
        oy = (idx // 2) * size
        sheet.paste(im, (ox, oy))
        draw.rectangle([ox + 8, oy + 8, ox + 118, oy + 28], fill=(255, 255, 255))
        draw.text((ox + 14, oy + 12), label, fill=(33, 32, 28))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(p)
    return p
