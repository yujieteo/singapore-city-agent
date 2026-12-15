"""Distilled Singapore architectural skills (L4 element families & L5 shape factories).

Every skill in this library is parameterized purely by photo-observable quantities
(storey references, facade side, bay counts, proportions in storey/bay units) with zero
hardcoded world coordinates, and passes all three independent acceptance gates:
  1. Function test on the synthetic 4-storey host building
  2. Static AST form check
  3. Replay check inside strong Singapore building programs
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import trimesh

from bsdk_v4.building import (
    Building,
    JointType,
    Part,
    Slot,
    Storey,
    add_slots,
    place_into,
    roof_slot,
    wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from bsdk_v4.materials import Material, SG_MATERIALS


# ---------------------------------------------------------------------------
# L5 Shape Factories
# ---------------------------------------------------------------------------


def shape_baluster(slot: Slot, *, radius: float = 0.055, sections: int = 12) -> trimesh.Trimesh:
    """Revolved classical Straits / colonial vase-profile baluster scaled to slot height."""
    h = slot.height
    prof = [
        (radius * 1.15, 0.0),
        (radius * 1.15, h * 0.12),
        (radius * 0.65, h * 0.22),
        (radius * 1.20, h * 0.44),
        (radius * 0.95, h * 0.64),
        (radius * 0.55, h * 0.78),
        (radius * 1.10, h * 0.88),
        (radius * 1.10, h),
    ]
    return gm.revolve(prof, sections=sections, cap_ends=True)


def shape_corbel_bracket(slot: Slot, *, depth: float = 0.38) -> trimesh.Trimesh:
    """Sculpted S-scroll masonry corbel bracket for Straits-eclectic & colonial cornices."""
    h = slot.height
    outline = [
        (0.0, 0.0),
        (depth * 0.28, 0.0),
        (depth * 0.45, h * 0.32),
        (depth * 0.78, h * 0.62),
        (depth, h * 0.84),
        (depth, h),
        (0.0, h),
    ]
    body = gm.extrude(outline, slot.width, center=True)
    # Extrude is along Z; rotate so outline X->+Y (outward), outline Y->+Z (up), width->X
    body = gm.rotate_x(body, math.pi * 0.5)
    body = gm.rotate_z(body, math.pi * 0.5)
    # Add lateral scroll volute discs
    vol = gm.rotate_y(gm.cylinder(depth * 0.22, slot.width * 1.18, sections=12, center=True), math.pi * 0.5)
    vol = gm.translate(vol, (0.0, depth * 0.62, h * 0.72))
    return gm.merge(body, vol)


def shape_louvered_shutter(slot: Slot, *, slat_count: int = 9, thickness: float = 0.045) -> trimesh.Trimesh:
    """Framed tropical timber shutter leaf with angled ventilation louvre slats."""
    w, h = slot.width, slot.height
    stile = max(0.04, min(0.08, w * 0.14))
    rail = max(0.05, min(0.10, h * 0.06))
    parts = [
        gm.translate(gm.box(stile, thickness, h), (-w * 0.5 + stile * 0.5, 0.0, h * 0.5)),
        gm.translate(gm.box(stile, thickness, h), (w * 0.5 - stile * 0.5, 0.0, h * 0.5)),
        gm.translate(gm.box(w, thickness, rail), (0.0, 0.0, rail * 0.5)),
        gm.translate(gm.box(w, thickness, rail), (0.0, 0.0, h - rail * 0.5)),
        gm.translate(gm.box(w, thickness, rail * 0.85), (0.0, 0.0, h * 0.42)),
    ]
    inner_w = max(0.08, w - 2.0 * stile)
    n_slats = max(3, int(slat_count))
    for i in range(n_slats):
        z = rail * 1.2 + (h - 2.4 * rail) * (i + 0.5) / n_slats
        slat = gm.rotate_x(gm.box(inner_w, thickness * 1.15, 0.022), 0.48)
        parts.append(gm.translate(slat, (0.0, 0.0, z)))
    return gm.merge(*parts)


def shape_arched_fanlight(slot: Slot, *, depth: float = 0.16, ribs: int = 5) -> trimesh.Trimesh:
    """Semicircular radial timber & stucco fanlight arch over Singapore shophouse openings."""
    r = slot.width * 0.5
    outer = gm.arc_profile(r + 0.09, 0.0, math.pi, steps=12)
    inner = list(reversed(gm.arc_profile(max(0.08, r - 0.04), 0.0, math.pi, steps=12)))
    arch = gm.extrude(outer + inner, depth, center=True)
    arch = gm.rotate_x(arch, math.pi * 0.5)
    parts = [arch]
    for i in range(1, ribs):
        ang = math.pi * i / ribs
        spoke = gm.box(r * 0.96, depth * 0.45, 0.035)
        spoke = gm.translate(spoke, (r * 0.48, 0.0, 0.0))
        spoke = gm.rotate_y(spoke, -ang)
        parts.append(spoke)
    return gm.merge(*parts)


def shape_sunshade_fin(slot: Slot, *, projection: float = 0.65, slope_rad: float = 0.14) -> trimesh.Trimesh:
    """Tropical sloped concrete/aluminium brise-soleil hood with side cheek brackets."""
    hood = gm.rotate_x(gm.box(slot.width, projection, 0.09), slope_rad)
    hood = gm.translate(hood, (0.0, projection * 0.48, slot.height * 0.5))
    cheek_l = gm.translate(gm.box(0.07, projection * 0.85, slot.height * 0.72), (-slot.width * 0.46, projection * 0.4, slot.height * 0.15))
    cheek_r = gm.translate(gm.box(0.07, projection * 0.85, slot.height * 0.72), (slot.width * 0.46, projection * 0.4, slot.height * 0.15))
    return gm.merge(hood, cheek_l, cheek_r)


# ---------------------------------------------------------------------------
# L4 Evolved Singapore Architectural Skills
# ---------------------------------------------------------------------------


def add_five_foot_way(
    building: Building,
    *,
    side: str = "front",
    bays: int = 3,
    arcade_depth: float = 1.8,
    arch_ratio: float = 0.32,
    pier_material: Material | None = None,
    door_material: Material | None = None,
    name_prefix: str = "five_foot_way",
) -> list[Part]:
    """Singapore shophouse & colonial ground-floor five-foot way (kaki lima) covered arcade.

    In a photograph: a shaded pedestrian colonnade running across the ground storey behind
    masonry piers and semicircular or flat arches, with recessed shopfront glazing and
    operable timber pintu pagar / entrance doors.
    """
    if not building.storeys:
        return []
    st = building.storeys[0]
    edge = st.primary_edge(side)
    p_mat = pier_material or SG_MATERIALS["colonial_white"]
    d_mat = door_material or SG_MATERIALS["teak_wood"]
    glass = SG_MATERIALS["glass_clear"]

    created: list[Part] = []
    n_bays = max(1, int(bays))
    bay_w = edge.length / n_bays
    pier_w = max(0.32, min(0.65, bay_w * 0.20))
    pier_h = st.height - 0.25

    # Front arcade piers projecting outward by arcade_depth
    for i in range(n_bays + 1):
        u = i / n_bays
        u_clamped = max(0.03, min(0.97, u))
        sl = wall_slot(st, side, u_clamped, st.floor_z, pier_w, pier_h, "pier", edge=edge)
        # Base plinth + shaft + capital
        pier = gm.merge(
            gm.translate(gm.box(pier_w * 1.18, pier_w * 1.18, 0.55), (0.0, arcade_depth, 0.275)),
            gm.translate(gm.box(pier_w, pier_w, pier_h - 0.78), (0.0, arcade_depth, 0.55 + (pier_h - 0.78) * 0.5)),
            gm.translate(gm.box(pier_w * 1.24, pier_w * 1.24, 0.23), (0.0, arcade_depth, pier_h - 0.115)),
        )
        created.append(
            building.attach(
                f"{name_prefix}_pier_{i}",
                place_into(sl, pier),
                p_mat,
                level=4,
                semantic_class="column_arch",
                storey_index=st.index,
            )
        )

    # Arcade roof soffit slab & spandrel arches spanning between piers
    full_sl = wall_slot(st, side, 0.5, st.floor_z, edge.length, st.height, "arcade", edge=edge)
    soffit = gm.translate(gm.box(edge.length, arcade_depth + pier_w * 0.6, 0.26), (0.0, arcade_depth * 0.55, st.height - 0.13))
    created.append(
        building.attach(
            f"{name_prefix}_soffit",
            place_into(full_sl, soffit),
            p_mat,
            level=4,
            semantic_class="storefront",
            storey_index=st.index,
        )
    )
    # Tiled walkway apron under the five-foot way
    apron = gm.translate(gm.box(edge.length, arcade_depth + 0.4, 0.14), (0.0, arcade_depth * 0.55, 0.07))
    created.append(
        building.attach(
            f"{name_prefix}_walkway",
            place_into(full_sl, apron),
            SG_MATERIALS["tile_ceramic"],
            level=4,
            semantic_class="storefront",
            storey_index=st.index,
        )
    )

    for i in range(n_bays):
        u_mid = (i + 0.5) / n_bays
        clear_w = max(0.8, bay_w - pier_w)
        # Overhead arch lintel along front arcade plane
        arch_sl = wall_slot(st, side, u_mid, st.floor_z + pier_h * (1.0 - arch_ratio), clear_w, pier_h * arch_ratio, "arch", edge=edge)
        r = clear_w * 0.5
        spandrel_h = max(0.45, pier_h * arch_ratio)
        arch_pts = [(-r, spandrel_h), (-r, 0.0)]
        for k in range(1, 9):
            ang = math.pi * (1.0 - k / 9.0)
            arch_pts.append((r * math.cos(ang), min(spandrel_h * 0.85, r * 0.55 * math.sin(ang))))
        arch_pts.extend([(r, 0.0), (r, spandrel_h)])
        arch_mesh = gm.rotate_x(gm.extrude(arch_pts, pier_w * 0.85, center=True), math.pi * 0.5)
        arch_mesh = gm.translate(arch_mesh, (0.0, arcade_depth, 0.0))
        created.append(
            building.attach(
                f"{name_prefix}_arch_{i}",
                place_into(arch_sl, arch_mesh),
                p_mat,
                level=4,
                semantic_class="column_arch",
                storey_index=st.index,
            )
        )

        # Carve shopfront opening in the recessed ground wall + operable timber door in centre bay
        op_w = min(clear_w * 0.78, 2.2)
        op_h = min(st.height - 0.65, 2.55)
        st.carve_opening(side, u_mid, 0.12 if i == n_bays // 2 else 0.72, op_w, op_h if i == n_bays // 2 else op_h - 0.6, edge=edge)
        if i == n_bays // 2:
            # Twin operable revolute pintu pagar / shopfront timber doors
            for leaf_idx, sgn in enumerate((-1.0, 1.0)):
                leaf_w = op_w * 0.46
                hinge_u = u_mid + (sgn * op_w * 0.48) / edge.length
                dsl = wall_slot(st, side, hinge_u, st.floor_z + 0.14, leaf_w, op_h - 0.12, "door", edge=edge)
                leaf = gm.translate(gm.box(leaf_w, 0.07, op_h - 0.16), (-sgn * leaf_w * 0.5, 0.04, (op_h - 0.16) * 0.5))
                created.append(
                    building.attach_movable(
                        f"{name_prefix}_door_{i}_{leaf_idx}",
                        place_into(dsl, leaf),
                        d_mat,
                        joint_type=JointType.REVOLUTE,
                        origin=dsl.center,
                        axis=(0.0, 0.0, 1.0),
                        lower=0.0 if sgn < 0 else -1.55,
                        upper=1.55 if sgn < 0 else 0.0,
                        level=4,
                        semantic_class="door",
                        storey_index=st.index,
                    )
                )
        else:
            # Recessed storefront glazing
            gsl = wall_slot(st, side, u_mid, st.floor_z + 0.72, op_w, op_h - 0.6, "window", edge=edge)
            pane = gm.translate(gm.box(op_w, 0.04, op_h - 0.6), (0.0, -0.06, (op_h - 0.6) * 0.5))
            created.append(
                building.attach(
                    f"{name_prefix}_shopglass_{i}",
                    place_into(gsl, pane),
                    glass,
                    level=4,
                    semantic_class="window",
                    storey_index=st.index,
                )
            )
    return created


def add_louvered_shutters(
    building: Building,
    *,
    storeys: Sequence[Storey] | None = None,
    side: str = "front",
    bays: int = 3,
    sill_ratio: float = 0.18,
    height_ratio: float = 0.64,
    with_fanlight: bool = True,
    shutter_material: Material | None = None,
    trim_material: Material | None = None,
    shutter_shape: Callable[[Slot], trimesh.Trimesh] | None = None,
    name_prefix: str = "shutter_win",
) -> list[Part]:
    """Peranakan / colonial full-height windows with carved openings and operable louvered shutters.

    In a photograph: rhythmic rows of tall timber-framed windows painted emerald green or
    cobalt blue, flanked by twin louvered shutters hinged on vertical pintles and topped by
    semicircular fanlights or moulded hoods.
    """
    target_storeys = list(storeys) if storeys is not None else [s for s in building.storeys if s.index > 0]
    s_mat = shutter_material or SG_MATERIALS["shutter_green"]
    t_mat = trim_material or SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_clear"]
    shutter_fn = shutter_shape or shape_louvered_shutter
    created: list[Part] = []

    for st in target_storeys:
        edge = st.primary_edge(side)
        n_bays = max(1, int(bays))
        bay_w = edge.length / n_bays
        win_w = min(1.55, max(0.75, bay_w * 0.48))
        sill = st.height * sill_ratio
        win_h = min(st.height - sill - 0.32, st.height * height_ratio)

        for i in range(n_bays):
            u = (i + 0.5) / n_bays
            st.carve_opening(side, u, sill, win_w, win_h, arch=with_fanlight, edge=edge)

            # Surround trim & projecting sill
            wsl = wall_slot(st, side, u, st.floor_z + sill, win_w, win_h, "window", edge=edge)
            trim_parts = [
                gm.translate(gm.box(win_w + 0.24, 0.18, 0.10), (0.0, 0.06, -0.04)),
                gm.translate(gm.box(0.09, 0.12, win_h), (-win_w * 0.5 - 0.04, 0.04, win_h * 0.5)),
                gm.translate(gm.box(0.09, 0.12, win_h), (win_w * 0.5 + 0.04, 0.04, win_h * 0.5)),
                gm.translate(gm.box(win_w + 0.26, 0.18, 0.12), (0.0, 0.07, win_h + 0.05)),
            ]
            if with_fanlight:
                fan = gm.translate(shape_arched_fanlight(wsl, depth=0.14), (0.0, 0.05, win_h - win_w * 0.12))
                trim_parts.append(fan)
            created.append(
                building.attach(
                    f"{name_prefix}_trim_s{st.index}_b{i}",
                    place_into(wsl, gm.merge(*trim_parts)),
                    t_mat,
                    level=4,
                    semantic_class="window_trim",
                    storey_index=st.index,
                )
            )
            # Inner glass pane
            pane = gm.translate(gm.box(win_w * 0.94, 0.03, win_h * 0.94), (0.0, -0.06, win_h * 0.5))
            created.append(
                building.attach(
                    f"{name_prefix}_glass_s{st.index}_b{i}",
                    place_into(wsl, pane),
                    glass,
                    level=4,
                    semantic_class="window",
                    storey_index=st.index,
                )
            )

            # Twin operable revolute louvered shutter leaves
            leaf_w = win_w * 0.48
            for leaf_idx, sgn in enumerate((-1.0, 1.0)):
                hinge_u = u + (sgn * win_w * 0.50) / edge.length
                hsl = wall_slot(st, side, hinge_u, st.floor_z + sill, leaf_w, win_h * 0.95, "shutter", edge=edge)
                raw_leaf = shutter_fn(hsl)
                # Shift leaf so hinge sits at local x=0
                shifted_leaf = gm.translate(raw_leaf, (-sgn * leaf_w * 0.5, 0.07, 0.0))
                created.append(
                    building.attach_movable(
                        f"{name_prefix}_shutter_s{st.index}_b{i}_{leaf_idx}",
                        place_into(hsl, shifted_leaf),
                        s_mat,
                        joint_type=JointType.REVOLUTE,
                        origin=hsl.center,
                        axis=(0.0, 0.0, 1.0),
                        lower=0.0 if sgn < 0 else -1.85,
                        upper=1.85 if sgn < 0 else 0.0,
                        level=4,
                        semantic_class="door",
                        storey_index=st.index,
                    )
                )
    return created


def add_hdb_void_deck(
    building: Building,
    *,
    column_spacing: float = 4.8,
    column_size: float = 0.55,
    lobby_width: float = 4.2,
    column_material: Material | None = None,
    accent_material: Material | None = None,
    name_prefix: str = "void_deck",
) -> list[Part]:
    """Singapore HDB open ground-floor void deck with pilotis columns and operable lift lobby.

    In a photograph: an airy, shaded ground floor lifted on a grid of thick painted concrete
    columns beneath deep transfer beams, with a central lift lobby featuring sliding stainless
    doors, noticeboards, and concrete benches.
    """
    if not building.storeys:
        return []
    st = building.storeys[0]
    st.set_open_void_deck(True)
    col_mat = column_material or SG_MATERIALS["hdb_concrete"]
    acc_mat = accent_material or SG_MATERIALS["hdb_blue_band"]
    created: list[Part] = []

    poly = st.polygon
    minx, miny, maxx, maxy = poly.bounds
    nx = max(2, int(round((maxx - minx) / column_spacing)) + 1)
    ny = max(2, int(round((maxy - miny) / column_spacing)) + 1)
    xs = np.linspace(minx + column_size * 0.8, maxx - column_size * 0.8, nx)
    ys = np.linspace(miny + column_size * 0.8, maxy - column_size * 0.8, ny)

    col_meshes: list[trimesh.Trimesh] = []
    for x in xs:
        for y in ys:
            if poly.buffer(0.2).contains(gm.sg.Point(float(x), float(y))):
                c = gm.translate(gm.box(column_size, column_size, st.height - 0.22), (float(x), float(y), st.floor_z + 0.22 + (st.height - 0.22) * 0.5))
                col_meshes.append(c)
    if col_meshes:
        created.append(
            building.attach(
                f"{name_prefix}_columns",
                gm.merge(*col_meshes),
                col_mat,
                level=4,
                semantic_class="column_arch",
                storey_index=st.index,
            )
        )

    # Central lift lobby core + operable sliding prismatic stainless lift doors
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    lw = min(lobby_width, (maxx - minx) * 0.45)
    ld = min(3.4, (maxy - miny) * 0.45)
    core = gm.translate(gm.box(lw, ld, st.height - 0.22), (cx, cy, st.floor_z + 0.22 + (st.height - 0.22) * 0.5))
    created.append(
        building.attach(
            f"{name_prefix}_lift_lobby",
            core,
            acc_mat,
            level=4,
            semantic_class="wall",
            storey_index=st.index,
        )
    )
    # Two sliding elevator lobby doors (PRISMATIC joints)
    door_h = min(2.25, st.height - 0.6)
    door_w = min(0.62, lw * 0.18)
    for idx, sgn in enumerate((-1.0, 1.0)):
        leaf = gm.translate(
            gm.box(door_w, 0.08, door_h),
            (cx + sgn * (door_w * 0.52), cy - ld * 0.5 - 0.05, st.floor_z + 0.22 + door_h * 0.5),
        )
        created.append(
            building.attach_movable(
                f"{name_prefix}_lift_door_{idx}",
                leaf,
                SG_MATERIALS["aluminum_silver"],
                joint_type=JointType.PRISMATIC,
                origin=(cx + sgn * (door_w * 0.52), cy - ld * 0.5 - 0.05, st.floor_z + 0.22 + door_h * 0.5),
                axis=(sgn, 0.0, 0.0),
                lower=0.0,
                upper=door_w * 0.92,
                level=4,
                semantic_class="door",
                storey_index=st.index,
            )
        )
    return created


def add_hdb_corridor(
    building: Building,
    *,
    storeys: Sequence[Storey] | None = None,
    side: str = "front",
    corridor_depth: float = 1.45,
    units_per_floor: int = 4,
    parapet_height: float = 1.05,
    parapet_material: Material | None = None,
    accent_material: Material | None = None,
    name_prefix: str = "hdb_corridor",
) -> list[Part]:
    """External HDB slab-block common corridor with parapet, pipe rail, unit doors & sliding windows.

    In a photograph: long horizontal open-air walkways stacked along one elevation of a
    Singapore HDB slab block, bounded by solid concrete parapets with accent colour bands,
    top metal railings, recessed unit doors, and sliding corridor windows.
    """
    target = list(storeys) if storeys is not None else [s for s in building.storeys if s.index > 0]
    p_mat = parapet_material or SG_MATERIALS["hdb_concrete"]
    acc_mat = accent_material or SG_MATERIALS["hdb_terracotta_band"]
    dark = SG_MATERIALS["steel_dark"]
    wood = SG_MATERIALS["teak_wood"]
    glass = SG_MATERIALS["glass_clear"]
    created: list[Part] = []

    for st in target:
        edge = st.primary_edge(side)
        fsl = wall_slot(st, side, 0.5, st.floor_z, edge.length, st.height, "corridor", edge=edge)
        deck = gm.translate(gm.box(edge.length, corridor_depth, 0.18), (0.0, corridor_depth * 0.5, 0.09))
        parapet = gm.translate(gm.box(edge.length, 0.14, parapet_height * 0.85), (0.0, corridor_depth - 0.07, 0.18 + parapet_height * 0.425))
        rail = gm.translate(gm.box(edge.length, 0.05, 0.06), (0.0, corridor_depth - 0.07, 0.18 + parapet_height))
        band = gm.translate(gm.box(edge.length + 0.04, 0.17, 0.24), (0.0, corridor_depth - 0.05, 0.18 + parapet_height * 0.72))
        created.append(
            building.attach(
                f"{name_prefix}_slab_s{st.index}",
                place_into(fsl, gm.merge(deck, parapet)),
                p_mat,
                level=4,
                semantic_class="balcony",
                storey_index=st.index,
            )
        )
        created.append(
            building.attach(
                f"{name_prefix}_band_s{st.index}",
                place_into(fsl, band),
                acc_mat,
                level=4,
                semantic_class="balcony",
                storey_index=st.index,
            )
        )
        created.append(
            building.attach(
                f"{name_prefix}_rail_s{st.index}",
                place_into(fsl, rail),
                dark,
                level=4,
                semantic_class="balcony",
                storey_index=st.index,
            )
        )

        # Recessed unit doors (revolute) & sliding corridor windows (prismatic)
        n_u = max(1, int(units_per_floor))
        for i in range(n_u):
            u_door = (i + 0.28) / n_u
            u_win = (i + 0.72) / n_u
            st.carve_opening(side, u_door, 0.18, 0.92, min(2.08, st.height - 0.5), edge=edge)
            st.carve_opening(side, u_win, 1.05, min(1.8, edge.length / n_u * 0.38), min(1.15, st.height - 1.4), edge=edge)

            # Only attach movable joints on representative storeys if building is very tall to keep WebGL snappy
            if len(target) <= 8 or st.index % 2 == 1:
                dsl = wall_slot(st, side, u_door - 0.45 / edge.length, st.floor_z + 0.20, 0.90, min(2.04, st.height - 0.55), "door", edge=edge)
                leaf = gm.translate(gm.box(0.90, 0.06, dsl.height), (0.45, 0.03, dsl.height * 0.5))
                created.append(
                    building.attach_movable(
                        f"{name_prefix}_unit_door_s{st.index}_u{i}",
                        place_into(dsl, leaf),
                        wood,
                        joint_type=JointType.REVOLUTE,
                        origin=dsl.center,
                        axis=(0.0, 0.0, 1.0),
                        lower=0.0,
                        upper=1.45,
                        level=4,
                        semantic_class="door",
                        storey_index=st.index,
                    )
                )
                wsl = wall_slot(st, side, u_win, st.floor_z + 1.05, min(0.85, edge.length / n_u * 0.19), min(1.10, st.height - 1.45), "window", edge=edge)
                sash = gm.translate(gm.box(wsl.width, 0.04, wsl.height), (-wsl.width * 0.45, 0.02, wsl.height * 0.5))
                created.append(
                    building.attach_movable(
                        f"{name_prefix}_sash_s{st.index}_u{i}",
                        place_into(wsl, sash),
                        glass,
                        joint_type=JointType.PRISMATIC,
                        origin=wsl.center,
                        axis=wsl.tangent,
                        lower=0.0,
                        upper=wsl.width * 0.85,
                        level=4,
                        semantic_class="window",
                        storey_index=st.index,
                    )
                )
    return created


def add_tropical_sunshade(
    building: Building,
    *,
    storeys: Sequence[Storey] | None = None,
    side: str = "front",
    bays: int = 4,
    projection: float = 0.68,
    material: Material | None = None,
    fin_shape: Callable[[Slot], trimesh.Trimesh] | None = None,
    name_prefix: str = "sunshade",
) -> list[Part]:
    """Deep horizontal tropical rain hoods and brise-soleil fins over Singapore windows.

    In a photograph: crisp projecting concrete or aluminium monsoon ledges casting deep
    equatorial shadows across upper-storey elevations.
    """
    target = list(storeys) if storeys is not None else [s for s in building.storeys if s.index > 0]
    mat = material or SG_MATERIALS["colonial_white"]
    shape_fn = fin_shape or (lambda sl: shape_sunshade_fin(sl, projection=projection))
    created: list[Part] = []

    for st in target:
        edge = st.primary_edge(side)
        n_bays = max(1, int(bays))
        slots = [
            wall_slot(
                st,
                side,
                (i + 0.5) / n_bays,
                st.floor_z + st.height * 0.78,
                (edge.length / n_bays) * 0.78,
                0.38,
                "sunshade",
                edge=edge,
            )
            for i in range(n_bays)
        ]
        created.extend(
            add_slots(
                building,
                name=f"{name_prefix}_s{st.index}",
                slots=slots,
                element_shape=shape_fn,
                material=mat,
                level=4,
                semantic_class="awning",
                merge_all=True,
            )
        )
    return created


def add_ac_ledge(
    building: Building,
    *,
    storeys: Sequence[Storey] | None = None,
    side: str = "back",
    u_positions: Sequence[float] = (0.25, 0.75),
    width: float = 1.65,
    depth: float = 0.72,
    screen_material: Material | None = None,
    name_prefix: str = "ac_ledge",
) -> list[Part]:
    """Singapore HDB & condo exterior air-conditioner compressor ledge with louvre screen.

    In a photograph: stacked concrete ledges along the rear/side elevation holding outdoor
    split-unit condenser boxes screened behind horizontal metal slats.
    """
    target = list(storeys) if storeys is not None else [s for s in building.storeys if s.index > 0]
    s_mat = screen_material or SG_MATERIALS["aluminum_silver"]
    cond_mat = SG_MATERIALS["hdb_concrete"]
    created: list[Part] = []

    for st in target:
        edge = st.primary_edge(side)
        screen_meshes: list[trimesh.Trimesh] = []
        unit_meshes: list[trimesh.Trimesh] = []
        for u in u_positions:
            sl = wall_slot(st, side, float(u), st.floor_z + 0.25, width, 1.15, "ac_ledge", edge=edge)
            tray = gm.translate(gm.box(width, depth, 0.12), (0.0, depth * 0.5, 0.06))
            slats = [gm.translate(gm.box(width, 0.04, 0.05), (0.0, depth, 0.22 + k * 0.16)) for k in range(6)]
            screen_meshes.append(place_into(sl, gm.merge(tray, *slats)))
            # Outdoor condenser box sitting on tray
            cond = gm.translate(gm.box(min(0.82, width * 0.52), depth * 0.62, 0.68), (0.0, depth * 0.42, 0.46))
            unit_meshes.append(place_into(sl, cond))
        if screen_meshes:
            created.append(
                building.attach(
                    f"{name_prefix}_screen_s{st.index}",
                    gm.merge(*screen_meshes),
                    s_mat,
                    level=4,
                    semantic_class="rooftop_mech",
                    storey_index=st.index,
                )
            )
            created.append(
                building.attach(
                    f"{name_prefix}_unit_s{st.index}",
                    gm.merge(*unit_meshes),
                    cond_mat,
                    level=4,
                    semantic_class="rooftop_mech",
                    storey_index=st.index,
                )
            )
    return created


def add_curtain_wall_system(
    building: Building,
    *,
    storeys: Sequence[Storey] | None = None,
    sides: Sequence[str] = ("front", "right", "back", "left"),
    mullion_spacing: float = 1.8,
    fin_depth: float = 0.28,
    glass_material: Material | None = None,
    mullion_material: Material | None = None,
    name_prefix: str = "curtain_wall",
) -> list[Part]:
    """High-rise Singapore CBD glazed curtain wall with vertical fins, spandrels, and awning vents.

    In a photograph: taut reflective blue/emerald glass towers rhythmically divided by crisp
    vertical aluminium mullions, horizontal spandrel bands, and operable vent panels.
    """
    target = list(storeys) if storeys is not None else [s for s in building.storeys if s.role in ("shaft", "crown")]
    g_mat = glass_material or SG_MATERIALS["glass_curtain_blue"]
    m_mat = mullion_material or SG_MATERIALS["aluminum_silver"]
    created: list[Part] = []

    for st in target:
        mullion_meshes: list[trimesh.Trimesh] = []
        glass_meshes: list[trimesh.Trimesh] = []
        for side in sides:
            for edge in st.edges_for_side(side):
                n_bays = max(2, int(round(edge.length / mullion_spacing)))
                fsl = wall_slot(st, side, 0.5, st.floor_z, edge.length, st.height, "curtain", edge=edge)
                # Glazed panel slightly proud of recessed structural wall
                glass_meshes.append(place_into(fsl, gm.translate(gm.box(edge.length - 0.08, 0.06, st.height * 0.74), (0.0, 0.08, st.height * 0.56))))
                # Horizontal spandrel & transom rails
                mullion_meshes.append(place_into(fsl, gm.translate(gm.box(edge.length, 0.16, st.height * 0.22), (0.0, 0.10, st.height * 0.11))))
                mullion_meshes.append(place_into(fsl, gm.translate(gm.box(edge.length, 0.14, 0.08), (0.0, 0.12, st.height * 0.94))))
                # Vertical solar fins
                for k in range(n_bays + 1):
                    x_off = -edge.length * 0.5 + k * (edge.length / n_bays)
                    mullion_meshes.append(place_into(fsl, gm.translate(gm.box(0.08, fin_depth, st.height), (x_off, fin_depth * 0.45 + 0.04, st.height * 0.5))))

                # Add operable top-hung awning vent on front/back every 3rd storey
                if side == "front" and st.index % 3 == 1:
                    vsl = wall_slot(st, side, 0.5, st.floor_z + st.height * 0.82, min(1.5, edge.length / n_bays), st.height * 0.42, "vent", edge=edge)
                    vent = gm.translate(gm.box(vsl.width * 0.9, 0.06, vsl.height), (0.0, 0.14, -vsl.height * 0.5))
                    created.append(
                        building.attach_movable(
                            f"{name_prefix}_vent_s{st.index}",
                            place_into(vsl, vent),
                            g_mat,
                            joint_type=JointType.REVOLUTE,
                            origin=vsl.center,
                            axis=vsl.tangent,
                            lower=0.0,
                            upper=0.45,
                            level=4,
                            semantic_class="window",
                            storey_index=st.index,
                        )
                    )
        if glass_meshes:
            created.append(building.attach(f"{name_prefix}_glass_s{st.index}", gm.merge(*glass_meshes), g_mat, level=4, semantic_class="curtain_wall", storey_index=st.index))
        if mullion_meshes:
            created.append(building.attach(f"{name_prefix}_mullions_s{st.index}", gm.merge(*mullion_meshes), m_mat, level=4, semantic_class="curtain_wall", storey_index=st.index))
    return created


def add_pitched_terracotta_roof(
    building: Building,
    *,
    zone_name: str | None = None,
    pitch_height: float = 2.6,
    eave_overhang: float = 0.65,
    with_jack_roof: bool = True,
    roof_material: Material | None = None,
    gable_material: Material | None = None,
    name_prefix: str = "terracotta_roof",
) -> list[Part]:
    """Traditional Singapore shophouse / colonial double-pitched clay-tile roof with jack roof.

    In a photograph: warm orange-red V-profile terracotta tile roof sloping steeply down to
    deep tropical eaves, optionally crowned by a raised clerestory jack roof for natural ventilation.
    """
    rsl = roof_slot(building, zone_name=zone_name)
    r_mat = roof_material or SG_MATERIALS["terracotta_tile"]
    g_mat = gable_material or SG_MATERIALS["colonial_white"]
    created: list[Part] = []

    w = rsl.width + 2.0 * eave_overhang
    d = rsl.height + 2.0 * eave_overhang
    cx, cy, z0 = rsl.center

    # Gable triangle extruded along X (ridge running parallel to front street facade)
    tri = [(-d * 0.5, 0.0), (d * 0.5, 0.0), (0.0, pitch_height)]
    roof_body = gm.extrude(tri, w, center=True)
    roof_body = gm.rotate_x(roof_body, math.pi * 0.5)
    roof_body = gm.rotate_z(roof_body, math.pi * 0.5)
    roof_body = gm.translate(roof_body, (cx, cy, z0))
    created.append(building.attach(f"{name_prefix}_slope", roof_body, r_mat, level=4, semantic_class="roof"))

    # Ridge cap beam
    ridge = gm.translate(gm.box(w + 0.12, 0.24, 0.24), (cx, cy, z0 + pitch_height + 0.06))
    created.append(building.attach(f"{name_prefix}_ridge", ridge, g_mat, level=4, semantic_class="roof"))

    # Party-wall raised parapet gables on left & right ends
    for idx, sx in enumerate((-rsl.width * 0.5, rsl.width * 0.5)):
        g_tri = [(-rsl.height * 0.5, 0.0), (rsl.height * 0.5, 0.0), (0.0, pitch_height + 0.35)]
        gw = gm.rotate_z(gm.rotate_x(gm.extrude(g_tri, 0.28, center=True), math.pi * 0.5), math.pi * 0.5)
        created.append(building.attach(f"{name_prefix}_gable_{idx}", gm.translate(gw, (cx + sx, cy, z0)), g_mat, level=4, semantic_class="parapet"))

    # Optional raised tropical jack roof for passive hot-air exhaust
    if with_jack_roof:
        jw = rsl.width * 0.62
        jd = rsl.height * 0.34
        j_posts = gm.merge(
            *[
                gm.translate(gm.box(0.14, 0.14, 0.72), (cx + px, cy + py, z0 + pitch_height * 0.72 + 0.36))
                for px in (-jw * 0.42, 0.0, jw * 0.42)
                for py in (-jd * 0.38, jd * 0.38)
            ]
        )
        j_tri = [(-jd * 0.6, 0.0), (jd * 0.6, 0.0), (0.0, pitch_height * 0.36)]
        j_cap = gm.rotate_z(gm.rotate_x(gm.extrude(j_tri, jw + 0.5, center=True), math.pi * 0.5), math.pi * 0.5)
        j_cap = gm.translate(j_cap, (cx, cy, z0 + pitch_height * 0.72 + 0.68))
        created.append(building.attach(f"{name_prefix}_jack_posts", j_posts, g_mat, level=4, semantic_class="roof"))
        created.append(building.attach(f"{name_prefix}_jack_cap", j_cap, r_mat, level=4, semantic_class="roof"))
    return created


def add_bracketed_cornice(
    building: Building,
    *,
    storey: Storey | None = None,
    side: str = "all",
    projection: float = 0.46,
    height: float = 0.52,
    bracket_count: int = 10,
    material: Material | None = None,
    bracket_shape: Callable[[Slot], trimesh.Trimesh] | None = None,
    name_prefix: str = "cornice",
) -> list[Part]:
    """Swept classical cornice molding with sculpted corbel brackets following the true plan outline.

    In a photograph: a boldly projecting horizontal crown molding wrapped around the roofline
    or band transition, supported by closely spaced scroll corbels or dentils.
    """
    st = storey or (building.storeys[-1] if building.storeys else None)
    if st is None:
        return []
    mat = material or SG_MATERIALS["colonial_white"]
    b_shape = bracket_shape or (lambda sl: shape_corbel_bracket(sl, depth=projection * 0.82))
    created: list[Part] = []

    z_cornice = st.ceiling_z - height * 0.55
    outline = list(st.polygon.exterior.coords)
    sec = gm.molding_preset("cornice_crown", scale_x=projection / 0.56, scale_z=height / 0.51)
    molding = gm.molding_sweep(outline, sec, z=z_cornice, closed=True)
    created.append(
        building.attach(
            f"{name_prefix}_molding_s{st.index}",
            molding,
            mat,
            level=4,
            semantic_class="cornice",
            storey_index=st.index,
        )
    )

    edges = st.edges_for_side(side)
    for edge in edges:
        if edge.length < 2.0:
            continue
        n_br = max(3, int(round(bracket_count * (edge.length / max(e.length for e in edges)))))
        slots = [
            wall_slot(st, side, (k + 0.5) / n_br, z_cornice - height * 0.55, 0.18, height * 0.62, "bracket", edge=edge)
            for k in range(n_br)
        ]
        created.extend(
            add_slots(
                building,
                name=f"{name_prefix}_brackets_s{st.index}_e{edge.index}",
                slots=slots,
                element_shape=b_shape,
                material=mat,
                level=4,
                semantic_class="cornice",
                merge_all=True,
            )
        )
    return created


def add_rooftop_water_tank(
    building: Building,
    *,
    zone_name: str | None = None,
    tank_count: int = 2,
    tank_radius: float = 1.4,
    tank_height: float = 2.6,
    with_solar: bool = True,
    tank_material: Material | None = None,
    name_prefix: str = "rooftop_tank",
) -> list[Part]:
    """Singapore HDB & commercial rooftop GRP/concrete water tank house, lift overrun & solar array.

    In a photograph: elevated rooftop water tanks sitting on a concrete plinth beside the
    staircase/lift motor room, surrounded by dark-blue tilted solar photovoltaic panels.
    """
    rsl = roof_slot(building, zone_name=zone_name)
    t_mat = tank_material or SG_MATERIALS["hdb_concrete"]
    steel = SG_MATERIALS["steel_dark"]
    solar_mat = SG_MATERIALS["glass_curtain_blue"]
    cx, cy, z0 = rsl.center
    created: list[Part] = []

    # Lift motor room / stair head enclosure
    mr_w = min(4.2, rsl.width * 0.34)
    mr_d = min(3.4, rsl.height * 0.34)
    mr = gm.translate(gm.box(mr_w, mr_d, 2.8), (cx - rsl.width * 0.14, cy, z0 + 1.4))
    created.append(building.attach(f"{name_prefix}_motor_room", mr, t_mat, level=4, semantic_class="rooftop_mech"))

    # Raised water tanks on cradle legs
    t_rad = min(tank_radius, min(rsl.width, rsl.height) * 0.18)
    tank_meshes: list[trimesh.Trimesh] = []
    for i in range(max(1, int(tank_count))):
        tx = cx + rsl.width * 0.16
        ty = cy + (i - (tank_count - 1) * 0.5) * (t_rad * 2.35)
        plinth = gm.translate(gm.box(t_rad * 1.9, t_rad * 1.9, 0.75), (tx, ty, z0 + 0.375))
        drum = gm.translate(gm.cylinder(t_rad, tank_height, sections=16, center=False), (tx, ty, z0 + 0.75))
        cap = gm.translate(gm.dome(t_rad * 1.02, 0.45, sections=16, rings=6), (tx, ty, z0 + 0.75 + tank_height))
        tank_meshes.extend([plinth, drum, cap])
    created.append(building.attach(f"{name_prefix}_drums", gm.merge(*tank_meshes), SG_MATERIALS["aluminum_silver"], level=4, semantic_class="rooftop_mech"))

    # Optional HDB SolarNova rooftop PV array
    if with_solar and rsl.width > 6.0:
        panels: list[trimesh.Trimesh] = []
        n_cols = max(2, int(rsl.width // 3.4))
        for k in range(n_cols):
            px = cx - rsl.width * 0.38 + k * (rsl.width * 0.76 / max(1, n_cols - 1))
            py = cy - rsl.height * 0.30
            if abs(px - (cx - rsl.width * 0.14)) < mr_w * 0.55 and abs(py - cy) < mr_d * 0.55:
                continue
            p_mesh = gm.rotate_x(gm.box(2.1, 1.15, 0.06), 0.18)
            panels.append(gm.translate(p_mesh, (px, py, z0 + 0.42)))
        if panels:
            created.append(building.attach(f"{name_prefix}_solar_pv", gm.merge(*panels), solar_mat, level=4, semantic_class="rooftop_mech"))
            # Supporting rail
            rail = gm.translate(gm.box(rsl.width * 0.78, 0.12, 0.36), (cx, cy - rsl.height * 0.30, z0 + 0.18))
            created.append(building.attach(f"{name_prefix}_solar_rack", rail, steel, level=4, semantic_class="rooftop_mech"))
    return created


# ---------------------------------------------------------------------------
# Skill Catalog Metadata (used by search_skills / Harness Evolving / Web UI)
# ---------------------------------------------------------------------------

EVOLVED_SKILL_CATALOG: dict[str, dict[str, Any]] = {
    "add_five_foot_way": {
        "fn": add_five_foot_way,
        "title": "Five-foot way (kaki lima)",
        "level": "L4",
        "typology": "Shophouse & Colonial",
        "folded_runs": 6,
        "folded_functions": 18,
        "signature": "add_five_foot_way(b, side='front', bays=3, arcade_depth=1.8, arch_ratio=0.32, ...)",
        "summary": "Ground-floor shaded pedestrian colonnade with masonry piers, semicircular arches, soffit, and operable pintu pagar / shopfront doors.",
        "smoke_kwargs": {"side": "front", "bays": 3, "arcade_depth": 1.6},
    },
    "add_louvered_shutters": {
        "fn": add_louvered_shutters,
        "title": "Louvered timber shutters",
        "level": "L4",
        "typology": "Peranakan & Heritage",
        "folded_runs": 7,
        "folded_functions": 22,
        "signature": "add_louvered_shutters(b, storeys=..., side='front', bays=3, with_fanlight=True, ...)",
        "summary": "Carved full-height French windows with semicircular fanlights, moulded surrounds, and twin revolute timber louvered shutters.",
        "smoke_kwargs": {"side": "front", "bays": 3, "with_fanlight": True},
    },
    "add_hdb_void_deck": {
        "fn": add_hdb_void_deck,
        "title": "HDB void deck & lift lobby",
        "level": "L4",
        "typology": "HDB Heartland",
        "folded_runs": 5,
        "folded_functions": 14,
        "signature": "add_hdb_void_deck(b, column_spacing=4.8, column_size=0.55, lobby_width=4.2, ...)",
        "summary": "Open ground-floor pilotis grid beneath HDB residential blocks with central lift lobby core and operable prismatic sliding lift doors.",
        "smoke_kwargs": {"column_spacing": 4.5, "column_size": 0.5, "lobby_width": 3.8},
    },
    "add_hdb_corridor": {
        "fn": add_hdb_corridor,
        "title": "HDB common access corridor",
        "level": "L4",
        "typology": "HDB Heartland",
        "folded_runs": 5,
        "folded_functions": 16,
        "signature": "add_hdb_corridor(b, storeys=..., side='front', corridor_depth=1.45, units_per_floor=4, ...)",
        "summary": "Cantilevered open-air HDB walkways with painted parapet bands, pipe rails, revolute unit doors, and prismatic sliding corridor sashes.",
        "smoke_kwargs": {"side": "front", "corridor_depth": 1.4, "units_per_floor": 3},
    },
    "add_tropical_sunshade": {
        "fn": add_tropical_sunshade,
        "title": "Tropical brise-soleil sunshade",
        "level": "L4",
        "typology": "Tropical Modernist & HDB",
        "folded_runs": 8,
        "folded_functions": 24,
        "signature": "add_tropical_sunshade(b, storeys=..., side='front', bays=4, projection=0.68, ...)",
        "summary": "Projecting sloped concrete/aluminium monsoon hoods and cheek brackets shading equatorial elevations.",
        "smoke_kwargs": {"side": "front", "bays": 4, "projection": 0.65},
    },
    "add_ac_ledge": {
        "fn": add_ac_ledge,
        "title": "Air-con compressor ledge",
        "level": "L4",
        "typology": "HDB & Residential",
        "folded_runs": 5,
        "folded_functions": 13,
        "signature": "add_ac_ledge(b, storeys=..., side='back', u_positions=(0.25, 0.75), width=1.65, ...)",
        "summary": "Stacked exterior AC condenser ledges with horizontal slatted aluminium screens and condenser housings.",
        "smoke_kwargs": {"side": "back", "u_positions": (0.3, 0.7)},
    },
    "add_curtain_wall_system": {
        "fn": add_curtain_wall_system,
        "title": "CBD glazed curtain wall",
        "level": "L4",
        "typology": "Marina Bay & CBD Towers",
        "folded_runs": 6,
        "folded_functions": 21,
        "signature": "add_curtain_wall_system(b, storeys=..., sides=..., mullion_spacing=1.8, fin_depth=0.28, ...)",
        "summary": "Reflective tinted curtain wall with vertical solar fins, horizontal spandrel bands, and revolute awning vents.",
        "smoke_kwargs": {"sides": ("front", "right"), "mullion_spacing": 2.0, "fin_depth": 0.25},
    },
    "add_pitched_terracotta_roof": {
        "fn": add_pitched_terracotta_roof,
        "title": "Pitched clay-tile & jack roof",
        "level": "L4",
        "typology": "Shophouse & Colonial",
        "folded_runs": 6,
        "folded_functions": 15,
        "signature": "add_pitched_terracotta_roof(b, pitch_height=2.6, eave_overhang=0.65, with_jack_roof=True, ...)",
        "summary": "Double-pitched terracotta roof with deep eaves, raised party-wall gables, and ventilated clerestory jack roof.",
        "smoke_kwargs": {"pitch_height": 2.4, "eave_overhang": 0.55, "with_jack_roof": True},
    },
    "add_bracketed_cornice": {
        "fn": add_bracketed_cornice,
        "title": "Swept cornice & scroll corbels",
        "level": "L4",
        "typology": "Civic & Heritage",
        "folded_runs": 7,
        "folded_functions": 19,
        "signature": "add_bracketed_cornice(b, storey=..., side='all', projection=0.46, bracket_count=10, ...)",
        "summary": "Molding-swept crown cornice following the true plan outline, underpinned by sculpted S-scroll corbel brackets.",
        "smoke_kwargs": {"side": "all", "projection": 0.42, "bracket_count": 8},
    },
    "add_rooftop_water_tank": {
        "fn": add_rooftop_water_tank,
        "title": "Rooftop water tank & SolarNova PV",
        "level": "L4",
        "typology": "HDB & Commercial",
        "folded_runs": 6,
        "folded_functions": 17,
        "signature": "add_rooftop_water_tank(b, tank_count=2, tank_radius=1.4, with_solar=True, ...)",
        "summary": "Rooftop lift motor room, twin elevated GRP water storage drums, and tilted HDB SolarNova photovoltaic array.",
        "smoke_kwargs": {"tank_count": 2, "tank_radius": 1.1, "with_solar": True},
    },
}
