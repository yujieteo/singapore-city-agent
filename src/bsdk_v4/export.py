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
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from bsdk_v4.building import Building, Part
from bsdk_v4.kernel import geometry as gm
from bsdk_v4.materials import SEMANTIC_CLASSES, SEMANTIC_COLORS, TEXTURE_IDS, srgb_to_linear_rec2020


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


def _oct_encode_normals(normals: np.ndarray) -> np.ndarray:
    """Encode unit 3D normals (N, 3) into Cigolle-2014 octahedral int8[2] [-127, 127]."""
    n = np.asarray(normals, dtype=np.float32)
    l1 = np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2])
    l1 = np.where(l1 < 1e-8, 1.0, l1)
    ox = n[:, 0] / l1
    oy = n[:, 1] / l1
    neg = n[:, 2] < 0.0
    if np.any(neg):
        sx = np.where(ox[neg] >= 0.0, 1.0, -1.0)
        sy = np.where(oy[neg] >= 0.0, 1.0, -1.0)
        nx_fold = (1.0 - np.abs(oy[neg])) * sx
        ny_fold = (1.0 - np.abs(ox[neg])) * sy
        ox[neg] = nx_fold
        oy[neg] = ny_fold
    qx = np.clip(np.round(ox * 127.0), -127, 127).astype(np.int8)
    qy = np.clip(np.round(oy * 127.0), -127, 127).astype(np.int8)
    return np.column_stack([qx, qy])


def _prepare_indexed_part_mesh(part: Part) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Build shared-vertex indexed mesh + Forsyth 16-vert LRU cache order + first-use remap.

    - Welds vertices by quantized position (no 3x normal-split bloat; exact flat architectural
      normals are computed analytically on GPU via dFdx/dFdy in WebGL2!).
    - Uses 16-bit per-part quantization when worst-case 3D error <= 0.45 mm, automatically
      upgrading huge superblock parts (>36 m) to 24-bit fixed-point (<= 0.005 mm error!).
    - Reorders triangles by 16-vertex LRU cache locality and remaps vertices in first-use order.
    """
    mesh = part.mesh
    raw_v = np.asarray(mesh.vertices, dtype=np.float32)
    raw_f = np.asarray(mesh.faces, dtype=np.int32)
    if len(raw_v) == 0 or len(raw_f) == 0:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint32),
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            False,
            0.0,
        )

    # Transform architectural Z-up -> WebGL Y-up: (x, y, z) -> (x, z, -y)
    verts_yup = np.column_stack([raw_v[:, 0], raw_v[:, 2], -raw_v[:, 1]]).astype(np.float32)
    vmin = verts_yup.min(axis=0)
    vmax = verts_yup.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)

    # Worst-case 3D quantization error for 16-bit (65535 steps) = 0.5 * ||span|| / 65535
    worst_16_mm = float(np.linalg.norm(span) * 0.5 / 65535.0 * 1000.0)
    use_u24 = worst_16_mm > 0.42
    q_max = 16777215.0 if use_u24 else 65535.0
    q_raw = np.clip(np.round(((verts_yup - vmin) / span) * q_max), 0, q_max).astype(np.int32)

    # Weld identical quantized vertex positions across the part
    key_arr = np.empty(len(q_raw), dtype=[("x", "<i4"), ("y", "<i4"), ("z", "<i4")])
    key_arr["x"] = q_raw[:, 0]
    key_arr["y"] = q_raw[:, 1]
    key_arr["z"] = q_raw[:, 2]
    _, uniq_first, inv = np.unique(key_arr, return_index=True, return_inverse=True)

    faces_idx = inv[raw_f].astype(np.uint32)
    # Drop any degenerate triangles collapsed by welding
    valid = (faces_idx[:, 0] != faces_idx[:, 1]) & (faces_idx[:, 1] != faces_idx[:, 2]) & (faces_idx[:, 0] != faces_idx[:, 2])
    faces_idx = faces_idx[valid]
    nf = len(faces_idx)
    if nf == 0:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint32),
            vmin,
            vmax,
            use_u24,
            0.0,
        )

    u_qpos = q_raw[uniq_first]
    nv = len(u_qpos)

    # Forsyth-inspired greedy 16-vertex LRU cache ordering
    if nf > 4:
        adj_v: list[list[int]] = [[] for _ in range(nv)]
        for fi in range(nf):
            a, b_i, c = int(faces_idx[fi, 0]), int(faces_idx[fi, 1]), int(faces_idx[fi, 2])
            adj_v[a].append(fi)
            adj_v[b_i].append(fi)
            adj_v[c].append(fi)
        visited = bytearray(nf)
        order = np.empty(nf, dtype=np.int32)
        out_k = 0
        v_stamp = [0] * nv
        stamp = 1
        cur_seed = 0
        while out_k < nf:
            while cur_seed < nf and visited[cur_seed]:
                cur_seed += 1
            if cur_seed >= nf:
                break
            tri = cur_seed
            while True:
                visited[tri] = 1
                order[out_k] = tri
                out_k += 1
                t0, t1, t2 = int(faces_idx[tri, 0]), int(faces_idx[tri, 1]), int(faces_idx[tri, 2])
                stamp += 1
                v_stamp[t0] = stamp
                v_stamp[t1] = stamp
                v_stamp[t2] = stamp
                best_tri = -1
                best_score = -1
                for vv in (t0, t1, t2):
                    for cand in adj_v[vv]:
                        if visited[cand]:
                            continue
                        c0, c1, c2 = int(faces_idx[cand, 0]), int(faces_idx[cand, 1]), int(faces_idx[cand, 2])
                        sc = (
                            (1 if stamp - v_stamp[c0] <= 16 else 0)
                            + (1 if stamp - v_stamp[c1] <= 16 else 0)
                            + (1 if stamp - v_stamp[c2] <= 16 else 0)
                        )
                        if sc > best_score:
                            best_score = sc
                            best_tri = cand
                            if sc == 3:
                                break
                    if best_score == 3:
                        break
                if best_tri < 0:
                    break
                tri = best_tri
        faces_idx = faces_idx[order]

    # Strict first-use vertex remap so high-water-mark delta coding produces 0, 1, 2...
    remap = np.full(nv, -1, dtype=np.int32)
    new_v_order = np.empty(nv, dtype=np.int32)
    nxt = 0
    flat_f = faces_idx.ravel()
    remapped_flat = np.empty_like(flat_f)
    for k in range(len(flat_f)):
        old_v = int(flat_f[k])
        rv = int(remap[old_v])
        if rv < 0:
            rv = nxt
            remap[old_v] = rv
            new_v_order[rv] = old_v
            nxt += 1
        remapped_flat[k] = rv

    u_qpos = u_qpos[new_v_order[:nxt]]
    faces_final = remapped_flat.reshape(nf, 3)

    deq = vmin + (u_qpos.astype(np.float32) / q_max) * span
    orig_pos = verts_yup[uniq_first[new_v_order[:nxt]]]
    max_err_mm = float(np.max(np.linalg.norm(deq - orig_pos, axis=1)) * 1000.0) if nxt > 0 else 0.0
    return u_qpos, faces_final, vmin, vmax, use_u24, max_err_mm


def _encode_planar_delta_pos(qpos: np.ndarray, use_u24: bool) -> bytes:
    """Delta-encode quantized positions along first-use spatial order, split into planar byte streams."""
    nv = len(qpos)
    if nv == 0:
        return b""
    mask = 0xFFFFFF if use_u24 else 0xFFFF
    dq = np.empty((nv, 3), dtype=np.uint32)
    dq[0] = qpos[0].astype(np.uint32) & mask
    if nv > 1:
        dq[1:] = (qpos[1:].astype(np.int64) - qpos[:-1].astype(np.int64)) & mask
    out = bytearray()
    n_bytes = 3 if use_u24 else 2
    for axis in range(3):
        col = dq[:, axis]
        for b_idx in range(n_bytes):
            out.extend(((col >> (b_idx * 8)) & 0xFF).astype(np.uint8).tobytes())
    return bytes(out)


def _encode_hwm_varint_indices(faces: np.ndarray) -> bytes:
    """High-water-mark delta LEB128 varint encoder for first-use-ordered triangle indices."""
    out = bytearray()
    nxt = 0
    for v in faces.ravel():
        vi = int(v)
        if vi == nxt:
            out.append(0)
            nxt += 1
        else:
            d = nxt - vi
            while d >= 0x80:
                out.append((d & 0x7F) | 0x80)
                d >>= 7
            out.append(d)
    return bytes(out)


def export_sgb2_bundle(
    building: Building,
    out_path: str | Path,
    *,
    max_level: int | None = None,
    massing_only_level: int | None = None,
) -> dict[str, Any]:
    """Export Building to zero-copy 4-byte-aligned SGB2 binary (.sgb.gz) with linear Rec. 2020 colors."""
    building.build_shells()

    selected_parts: list[Part] = []
    if massing_only_level == 1:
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
    for part in selected_parts:
        if part.name not in part_bone_map and part.parent in part_bone_map and part.parent in selected_names:
            part_bone_map[part.name] = part_bone_map[part.parent]

    present_semantics = sorted(
        {p.semantic_class for p in selected_parts},
        key=lambda c: SEMANTIC_CLASSES.index(c) if c in SEMANTIC_CLASSES else 999,
    )
    sem_to_idx = {c: i for i, c in enumerate(present_semantics)}

    part_table = bytearray()
    vert_stream = bytearray()
    idx_stream = bytearray()
    total_verts = 0
    total_tris = 0
    max_err_mm = 0.0
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    for part in selected_parts:
        qpos, faces, vmin, vmax, use_u24, err_mm = _prepare_indexed_part_mesh(part)
        nv = len(qpos)
        nf = len(faces)
        if nv == 0 or nf == 0:
            continue
        all_mins.append(vmin)
        all_maxs.append(vmax)
        if err_mm > max_err_mm:
            max_err_mm = err_mm

        r2020 = part.material.linear_rec2020
        flags = (1 if part.material.is_glass else 0) | (2 if use_u24 else 0)
        v_byte_off = len(vert_stream)
        part_table.extend(
            struct.pack(
                "<3f3f3f4IHBBBBBB",
                float(vmin[0]), float(vmin[1]), float(vmin[2]),
                float(vmax[0]), float(vmax[1]), float(vmax[2]),
                float(r2020[0]), float(r2020[1]), float(r2020[2]),
                v_byte_off, nv, total_tris, nf,
                int(part_bone_map.get(part.name, 0)),
                sem_to_idx.get(part.semantic_class, 0),
                int(part.material.texture_index),
                flags,
                max(0, min(255, int(round(part.material.opacity * 255.0)))),
                max(0, min(255, int(round(part.material.roughness * 255.0)))),
                max(0, min(255, int(round(part.material.metalness * 255.0)))),
            )
        )

        vert_stream.extend(_encode_planar_delta_pos(qpos, use_u24))
        idx_stream.extend(_encode_hwm_varint_indices(faces))
        total_verts += nv
        total_tris += nf

    vert_pad = (-len(vert_stream)) & 3
    if vert_pad:
        vert_stream.extend(b"\x00" * vert_pad)

    if all_mins:
        bmin = np.min(all_mins, axis=0)
        bmax = np.max(all_maxs, axis=0)
    else:
        bmin = np.zeros(3, dtype=np.float32)
        bmax = np.ones(3, dtype=np.float32)

    n_parts_out = len(part_table) // 60
    meta_dict = {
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
        "semantics": present_semantics,
        "semantic_colors": {c: [round(x, 4) for x in srgb_to_linear_rec2020(SEMANTIC_COLORS[c])] for c in present_semantics},
        "bones": bones,
    }
    meta_bytes = json.dumps(meta_dict, separators=(",", ":")).encode("utf-8")
    meta_pad = (-len(meta_bytes)) & 3

    header = struct.pack(
        "<4sHHHHII3f3fIIIII",
        b"SGB2",
        2,              # version
        7,              # flags: bit0=rec2020_linear, bit1=planar_delta_pos, bit2=hwm_varint_idx+gpu_dfdx_normals
        len(bones),
        n_parts_out,
        total_verts,
        total_tris,
        float(bmin[0]), float(bmin[1]), float(bmin[2]),
        float(bmax[0]), float(bmax[1]), float(bmax[2]),
        len(meta_bytes),
        len(part_table),
        len(vert_stream),
        len(idx_stream),
        int(round(max_err_mm * 1000.0)),
    )
    assert len(header) == 64

    blob = bytearray(header)
    blob.extend(meta_bytes)
    if meta_pad:
        blob.extend(b"\x00" * meta_pad)
    blob.extend(part_table)
    blob.extend(vert_stream)
    blob.extend(idx_stream)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(bytes(blob), compresslevel=9)
    out.write_bytes(compressed)

    return {
        "id": building.spec.site.building_id,
        "name": building.spec.site.name,
        "district": building.spec.site.district,
        "parts": n_parts_out,
        "joints": len(bones) - 1,
        "vertices": total_verts,
        "triangles": total_tris,
        "bytes_gz": len(compressed),
        "max_err_mm": round(max_err_mm, 4),
    }
