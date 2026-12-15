"""URDF + OBJ exporter and compact WebGL 2-draw-call SkinnedMesh bundle exporter.

Matches the two export targets of "Building New York City with Agents":
1. Simulation-ready URDF + OBJ meshes (`export_urdf`), preserving every named link
   and kinematic joint (fixed, revolute, prismatic with limits).
2. Compact gzipped WebGL payload (`export_webgl_bundle`) encoding:
   - int16-quantized geometry per part (shared bounding box scale/offset)
   - URDF bone hierarchy + joint type/origin/axis/limits for 2-draw-call SkinnedMesh
   - Per-part semantic class, hierarchy level (L0-L5), RGB color, opacity, PBR tex_id
"""

from __future__ import annotations

import base64
import gzip
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from bsdk_v4.building import Building, Part
from bsdk_v4.kernel import geometry as gm
from bsdk_v4.materials import SEMANTIC_CLASSES, SEMANTIC_COLORS, TEXTURE_IDS


def export_urdf(building: Building, out_dir: str | Path) -> Path:
    """Export articulated Building as URDF + per-part OBJ meshes."""
    building.build_shells()
    out = Path(out_dir)
    mesh_dir = out / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    robot = ET.Element("robot", {"name": building.spec.site.building_id})

    for part in building.parts.values():
        obj_path = mesh_dir / f"{part.name}.obj"
        part.mesh.export(obj_path)

        link_el = ET.SubElement(robot, "link", {"name": part.name})
        vis_el = ET.SubElement(link_el, "visual")
        geom_el = ET.SubElement(vis_el, "geometry")
        ET.SubElement(geom_el, "mesh", {"filename": f"meshes/{part.name}.obj"})
        mat_el = ET.SubElement(vis_el, "material", {"name": part.material.name})
        r, g, b = part.material.rgb
        ET.SubElement(mat_el, "color", {"rgba": f"{r:.4f} {g:.4f} {b:.4f} {part.material.opacity:.3f}"})

        col_el = ET.SubElement(link_el, "collision")
        cgeom_el = ET.SubElement(col_el, "geometry")
        ET.SubElement(cgeom_el, "mesh", {"filename": f"meshes/{part.name}.obj"})

    for joint in building.joints:
        j_el = ET.SubElement(
            robot,
            "joint",
            {"name": joint.name, "type": joint.joint_type.value},
        )
        ET.SubElement(j_el, "parent", {"link": joint.parent})
        ET.SubElement(j_el, "child", {"link": joint.child})
        ox, oy, oz = joint.origin
        ET.SubElement(j_el, "origin", {"xyz": f"{ox:.5f} {oy:.5f} {oz:.5f}", "rpy": "0 0 0"})
        if joint.is_movable:
            ax, ay, az = joint.axis
            ET.SubElement(j_el, "axis", {"xyz": f"{ax:.5f} {ay:.5f} {az:.5f}"})
            ET.SubElement(
                j_el,
                "limit",
                {
                    "lower": f"{joint.lower:.5f}",
                    "upper": f"{joint.upper:.5f}",
                    "effort": "50.0",
                    "velocity": "1.0",
                },
            )

    ET.indent(robot, space="  ")
    urdf_path = out / "building.urdf"
    urdf_path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(robot, encoding="unicode") + "\n", encoding="utf-8")

    # Also save semantic/material manifest
    manifest = {
        "building_id": building.spec.site.building_id,
        "name": building.spec.site.name,
        "district": building.spec.site.district,
        "parts": len(building.parts),
        "movable_joints": len(building.movable_joints()),
        "triangles": building.total_triangles(),
        "part_semantics": {p.name: p.semantic_class for p in building.parts.values()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return urdf_path


def _part_to_quantized_record(part: Part, bone_index: int) -> dict[str, Any]:
    """Quantize a part's mesh vertices to int16 relative to its AABB for compact WebGL transfer."""
    mesh = part.mesh
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    # Transform from Z-up (architectural) to Y-up (Three.js): (x, y, z) -> (x, z, -y)
    verts_yup = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]).astype(np.float32)

    vmin = verts_yup.min(axis=0)
    vmax = verts_yup.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    normed = (verts_yup - vmin) / span
    q_verts = np.clip(np.round(normed * 65534.0 - 32767.0), -32767, 32767).astype(np.int16)

    # Compact index encoding: uint16 when vertex count < 65535 else uint32
    idx_dtype = "u16" if len(verts_yup) < 65535 else "u32"
    idx_bytes = faces.astype(np.uint16 if idx_dtype == "u16" else np.uint32).tobytes()

    return {
        "name": part.name,
        "sem": part.semantic_class,
        "lvl": int(part.level),
        "bone": int(bone_index),
        "rgb": [round(c, 3) for c in part.material.rgb],
        "op": round(part.material.opacity, 3),
        "glass": part.material.is_glass,
        "tex": part.material.texture_index,
        "rough": round(part.material.roughness, 2),
        "metal": round(part.material.metalness, 2),
        "vmin": [round(float(x), 4) for x in vmin],
        "vmax": [round(float(x), 4) for x in vmax],
        "nv": int(len(verts_yup)),
        "nf": int(len(faces)),
        "vb64": base64.b64encode(q_verts.tobytes()).decode("ascii"),
        "ib64": base64.b64encode(idx_bytes).decode("ascii"),
        "itype": idx_dtype,
    }


def _to_yup(vec: tuple[float, float, float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[2]), 4), round(float(-vec[1]), 4)]


def build_webgl_payload(
    building: Building,
    *,
    max_level: int | None = None,
    massing_only_level: int | None = None,
) -> dict[str, Any]:
    """Create the compact WebGL skinned-mesh dictionary for a Building (or an L0-L5 slice).

    When `massing_only_level == 1`, synthesizes the L1 solid massing zones for the
    Six-Level Hierarchy viewer.
    """
    building.build_shells()

    selected_parts: list[Part] = []
    if massing_only_level == 1:
        # L0 site + L1 extruded massing zone solids
        if building.root_part in building.parts:
            selected_parts.append(building.parts[building.root_part])
        from bsdk_v4.materials import SG_MATERIALS

        for idx, z in enumerate(building.spec.zones):
            poly = z.shapely_polygon()
            m = gm.translate(gm.extrude(poly, z.z_max - z.z_min, center=False), (0.0, 0.0, z.z_min))
            selected_parts.append(
                Part(
                    name=f"mass_zone_{idx}_{z.name}",
                    mesh=m,
                    material=SG_MATERIALS["limestone"],
                    level=1,
                    semantic_class="wall",
                    parent=building.root_part,
                )
            )
    else:
        for part in building.parts.values():
            if max_level is not None and part.level > max_level:
                continue
            selected_parts.append(part)

    # Build bone table: bone 0 is static root; each movable joint adds a bone
    bones: list[dict[str, Any]] = [
        {"name": "root", "type": "fixed", "origin": [0.0, 0.0, 0.0], "axis": [0.0, 1.0, 0.0], "lower": 0.0, "upper": 0.0}
    ]
    part_bone_map: dict[str, int] = {}
    selected_names = {p.name for p in selected_parts}
    for part in selected_parts:
        if part.joint is not None and part.joint.is_movable:
            b_idx = len(bones)
            bones.append(
                {
                    "name": part.joint.name,
                    "part": part.name,
                    "type": part.joint.joint_type.value,
                    "origin": _to_yup(part.joint.origin),
                    "axis": _to_yup(part.joint.axis),
                    "lower": round(float(part.joint.lower), 4),
                    "upper": round(float(part.joint.upper), 4),
                }
            )
            part_bone_map[part.name] = b_idx

    # Propagate movable parent bone to fixed child parts (e.g. glass pane attached to moving door frame)
    for part in selected_parts:
        if part.name not in part_bone_map and part.parent in part_bone_map and part.parent in selected_names:
            part_bone_map[part.name] = part_bone_map[part.parent]

    part_records = [_part_to_quantized_record(p, part_bone_map.get(p.name, 0)) for p in selected_parts]

    # Overall bounding box in Y-up for camera framing
    if part_records:
        all_min = np.min([r["vmin"] for r in part_records], axis=0)
        all_max = np.max([r["vmax"] for r in part_records], axis=0)
    else:
        all_min = np.zeros(3)
        all_max = np.ones(3)

    present_semantics = sorted(
        {r["sem"] for r in part_records},
        key=lambda c: SEMANTIC_CLASSES.index(c) if c in SEMANTIC_CLASSES else 999,
    )

    return {
        "v": 1,
        "id": building.spec.site.building_id,
        "name": building.spec.site.name,
        "district": building.spec.site.district,
        "address": building.spec.site.address,
        "lat": building.spec.site.lat,
        "lon": building.spec.site.lon,
        "osm_id": building.spec.site.osm_id,
        "height_m": round(float(building.total_height), 2),
        "storeys": len(building.storeys),
        "footprint_m2": round(float(building.spec.site.area), 1),
        "stats": {
            "parts": len(part_records),
            "joints": len(bones) - 1,
            "triangles": sum(r["nf"] for r in part_records),
        },
        "bounds": {
            "min": [round(float(x), 3) for x in all_min],
            "max": [round(float(x), 3) for x in all_max],
        },
        "semantics": present_semantics,
        "semantic_colors": {c: [round(x, 3) for x in SEMANTIC_COLORS[c]] for c in present_semantics},
        "textures": list(TEXTURE_IDS),
        "bones": bones,
        "parts": part_records,
    }


def export_webgl_bundle(
    building: Building,
    out_path: str | Path,
    *,
    max_level: int | None = None,
    massing_only_level: int | None = None,
) -> dict[str, Any]:
    """Write gzipped WebGL payload (.bld.json.gz) and return its summary metadata."""
    payload = build_webgl_payload(
        building,
        max_level=max_level,
        massing_only_level=massing_only_level,
    )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if p.suffix == ".gz":
        p.write_bytes(gzip.compress(raw, compresslevel=9))
    else:
        p.write_bytes(raw)
    return {
        "id": payload["id"],
        "name": payload["name"],
        "district": payload["district"],
        "parts": payload["stats"]["parts"],
        "joints": payload["stats"]["joints"],
        "triangles": payload["stats"]["triangles"],
        "bytes_gz": p.stat().st_size,
    }
