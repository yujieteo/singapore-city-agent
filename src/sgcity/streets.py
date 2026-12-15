"""City-scale deployment street layers for Singapore (Sec. 3.4 & A.8).

1. Deterministic Road Layer (`build_road_layer`):
   Builds merged carriageways (z=-0.15m), kerbs, raised sidewalks (z=0.0m), dashed lane
   markings stopping short of junctions, and Singapore zebra crossings from road polylines.
2. Parametric Singapore Street-Furniture Library (`STREET_OBJECT_GENERATORS`):
   16 Singapore-specific parametric street object categories authored with bsdk_v4.kernel.geometry
   (SG Bus Stop, ERP Gantry, MRT Exit Totem, Covered Linkway, Traffic Signal, Street Lamp,
   Bloobin Recycling Bin, Waste Bin, SCDF Fire Hydrant, HDB Letterbox Bank, NParks Bench,
   Pedestrian Bollard, LTA Road Sign, Taxi Stand, EV Charger, Angsana Rain Tree).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import shapely.geometry as sg
import shapely.ops as sops

from bsdk_v4.building import Building, Part
from bsdk_v4.kernel import geometry as gm
from bsdk_v4.materials import Material, SG_MATERIALS
from bsdk_v4.spec import BuildingSpec, MassZone, SiteSpec, StoreyBand


# ---------------------------------------------------------------------------
# 1. Deterministic Road Layer (Sec. A.8)
# ---------------------------------------------------------------------------

ROAD_CLASS_WIDTHS: dict[str, tuple[float, int, bool]] = {
    # class: (default_width_m, lanes, has_sidewalk)
    "primary": (12.0, 4, True),
    "secondary": (9.5, 3, True),
    "tertiary": (7.5, 2, True),
    "residential": (6.2, 2, True),
    "service": (4.5, 1, False),
    "pedestrian": (4.2, 0, False),
    "footway": (2.2, 0, False),
}


@dataclass
class RoadSegment:
    points: list[tuple[float, float]]
    highway: str = "residential"
    width: float | None = None
    lanes: int | None = None
    name: str = ""


def build_road_layer(
    building: Building,
    roads: Sequence[RoadSegment],
    *,
    kerb_height: float = 0.14,
    sidewalk_width: float = 2.0,
) -> list[Part]:
    """Attach merged carriageways, kerbs, sidewalks, and dashed lane markings to `building`."""
    carriage_polys: list[sg.base.BaseGeometry] = []
    sidewalk_polys: list[sg.base.BaseGeometry] = []
    ped_polys: list[sg.base.BaseGeometry] = []
    markings: list[Any] = []

    for seg in roads:
        if len(seg.points) < 2:
            continue
        line = sg.LineString(seg.points)
        def_w, def_lanes, has_sw = ROAD_CLASS_WIDTHS.get(seg.highway, (6.5, 2, True))
        lanes = seg.lanes if seg.lanes is not None else def_lanes
        width = seg.width if seg.width is not None else (max(def_w, lanes * 3.2) if lanes > 0 else def_w)

        if lanes == 0:
            ped_polys.append(line.buffer(width * 0.5, cap_style=2, join_style=2))
            continue

        c_poly = line.buffer(width * 0.5, cap_style=2, join_style=2)
        carriage_polys.append(c_poly)
        if has_sw:
            sidewalk_polys.append(line.buffer(width * 0.5 + sidewalk_width, cap_style=2, join_style=2))

        # Dashed centreline markings stopping 4m short of endpoints (junctions)
        if lanes >= 2 and line.length > 10.0:
            s_cur = 4.0
            while s_cur + 2.4 < line.length - 4.0:
                p0 = line.interpolate(s_cur)
                p1 = line.interpolate(s_cur + 2.2)
                dx, dy = p1.x - p0.x, p1.y - p0.y
                ang = math.atan2(dy, dx)
                dash = gm.box(2.2, 0.16, 0.02, center=True)
                dash = gm.rotate_z(dash, ang)
                dash = gm.translate(dash, (0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y), -kerb_height + 0.015))
                markings.append(dash)
                s_cur += 5.0

    created: list[Part] = []
    union_carriage = sops.unary_union(carriage_polys) if carriage_polys else sg.Polygon()
    if not union_carriage.is_empty:
        c_mesh = gm.translate(gm.extrude(union_carriage, 0.16, center=False), (0.0, 0.0, -kerb_height - 0.16))
        created.append(building.attach("road_carriageway", c_mesh, SG_MATERIALS["asphalt"], level=0, semantic_class="slab"))

    if sidewalk_polys:
        union_sw = sops.unary_union(sidewalk_polys).difference(union_carriage)
        if not union_sw.is_empty:
            sw_mesh = gm.translate(gm.extrude(union_sw, kerb_height + 0.14, center=False), (0.0, 0.0, -kerb_height - 0.14))
            created.append(building.attach("road_sidewalk", sw_mesh, SG_MATERIALS["sidewalk"], level=0, semantic_class="slab"))

    if ped_polys:
        union_ped = sops.unary_union(ped_polys).difference(union_carriage)
        if not union_ped.is_empty:
            p_mesh = gm.translate(gm.extrude(union_ped, 0.14, center=False), (0.0, 0.0, -0.14))
            created.append(building.attach("road_footway", p_mesh, SG_MATERIALS["granite_base"], level=0, semantic_class="slab"))

    if markings:
        created.append(building.attach("road_markings", gm.merge(*markings), SG_MATERIALS["road_marking"], level=0, semantic_class="slab"))

    return created


# ---------------------------------------------------------------------------
# 2. Parametric Singapore Street-Furniture Generators (16 categories)
# ---------------------------------------------------------------------------

PartMeshList = list[tuple[str, Any, Material, str]]


def gen_sg_bus_stop(
    *,
    length: float = 6.0,
    roof_style: str = "curved",  # curved | cantilevered | pitched
    accent: str = "green",
) -> PartMeshList:
    """Singapore LTA Bus Stop shelter with cantilevered roof, route board, stainless bench, and totem."""
    parts: PartMeshList = []
    dark = SG_MATERIALS["steel_dark"]
    silver = SG_MATERIALS["aluminum_silver"]
    glass = SG_MATERIALS["glass_clear"]
    accent_mat = {"green": SG_MATERIALS["sign_green"], "blue": SG_MATERIALS["sign_blue"], "red": SG_MATERIALS["sign_red"]}.get(accent, SG_MATERIALS["sign_green"])

    # Concrete apron slab
    parts.append(("bus_stop_slab", gm.translate(gm.box(length + 0.6, 2.4, 0.12), (0, 0, 0.06)), SG_MATERIALS["sidewalk"], "slab"))
    # Rear structural steel columns
    for x in (-length * 0.36, 0.0, length * 0.36):
        parts.append((f"bus_stop_col_{x:.1f}", gm.translate(gm.cylinder(0.08, 2.75, sections=12, center=False), (x, 0.72, 0.12)), dark, "column_arch"))
        # Cantilever roof arm
        arm = gm.translate(gm.box(0.10, 2.1, 0.12), (x, -0.05, 2.86))
        parts.append((f"bus_stop_arm_{x:.1f}", arm, dark, "awning"))

    # Roof canopy
    if roof_style == "curved":
        curve_pts = [(-1.25 + 2.5 * i / 8, 2.86 + 0.32 * math.sin(math.pi * i / 8)) for i in range(9)]
        roof_prof = curve_pts + [(x, z + 0.07) for x, z in reversed(curve_pts)]
        roof = gm.rotate_z(gm.rotate_x(gm.extrude(roof_prof, length + 0.4, center=True), math.pi * 0.5), math.pi * 0.5)
        parts.append(("bus_stop_roof", roof, silver, "awning"))
    elif roof_style == "pitched":
        roof = gm.translate(gm.rotate_x(gm.box(length + 0.4, 2.4, 0.10), -0.14), (0, 0.0, 2.98))
        parts.append(("bus_stop_roof", roof, silver, "awning"))
    else:
        parts.append(("bus_stop_roof", gm.translate(gm.box(length + 0.5, 2.4, 0.14), (0, -0.05, 2.94)), silver, "awning"))

    # Illuminated route signboard & glass windbreak
    parts.append(("bus_stop_glass", gm.translate(gm.box(length * 0.65, 0.04, 1.85), (0.3, 0.72, 1.35)), glass, "window"))
    parts.append(("bus_stop_board", gm.translate(gm.box(1.1, 0.16, 1.65), (-length * 0.34, 0.65, 1.45)), dark, "sign"))
    parts.append(("bus_stop_header", gm.translate(gm.box(1.14, 0.18, 0.28), (-length * 0.34, 0.65, 2.22)), accent_mat, "sign"))

    # Stainless steel perforated bench
    parts.append(("bus_stop_seat", gm.translate(gm.box(length * 0.48, 0.46, 0.06), (0.5, 0.32, 0.48)), silver, "balcony"))
    for lx in (0.5 - length * 0.2, 0.5 + length * 0.2):
        parts.append((f"bus_stop_leg_{lx:.1f}", gm.translate(gm.box(0.08, 0.40, 0.42), (lx, 0.32, 0.27)), dark, "balcony"))

    # Standing bus stop pole totem on right edge
    parts.append(("bus_stop_pole", gm.translate(gm.cylinder(0.06, 3.1, sections=12, center=False), (length * 0.48, -0.75, 0.12)), silver, "sign"))
    parts.append(("bus_stop_flag", gm.translate(gm.box(0.52, 0.08, 0.62), (length * 0.48, -0.75, 2.85)), accent_mat, "sign"))
    return parts


def gen_sg_erp_gantry(*, span: float = 11.5, clearance: float = 5.4) -> PartMeshList:
    """Singapore Electronic Road Pricing (ERP) twin-portal blue gantry with overhead IU scanners."""
    parts: PartMeshList = []
    blue = SG_MATERIALS["sign_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    dark = SG_MATERIALS["steel_dark"]
    yellow = SG_MATERIALS["sign_yellow"]

    for side_idx, sx in enumerate((-span * 0.5, span * 0.5)):
        # Twin vertical legs per side (front & rear gantry portals)
        for py in (-1.2, 1.2):
            parts.append((f"erp_leg_{side_idx}_{py:.1f}", gm.translate(gm.box(0.45, 0.45, clearance + 1.2), (sx, py, (clearance + 1.2) * 0.5)), blue, "column_arch"))
        parts.append((f"erp_brace_{side_idx}", gm.translate(gm.box(0.32, 2.6, 0.36), (sx, 0.0, clearance + 0.4)), silver, "column_arch"))

    # Twin overhead blue beams
    for py in (-1.2, 1.2):
        parts.append((f"erp_beam_{py:.1f}", gm.translate(gm.box(span + 0.8, 0.55, 1.05), (0.0, py, clearance + 0.65)), blue, "sign"))
    # Yellow ERP LED signboard
    parts.append(("erp_led_sign", gm.translate(gm.box(2.4, 0.16, 0.72), (0.0, -1.52, clearance + 0.68)), yellow, "sign"))
    # Lane DSRC / camera pods
    n_lanes = max(2, int(span // 3.4))
    for i in range(n_lanes):
        lx = -span * 0.36 + i * (span * 0.72 / max(1, n_lanes - 1))
        parts.append((f"erp_sensor_{i}", gm.translate(gm.box(0.32, 0.55, 0.32), (lx, -1.35, clearance + 0.02)), dark, "rooftop_mech"))
    return parts


def gen_sg_mrt_totem(*, line_color: str = "green", height: float = 3.8) -> PartMeshList:
    """Singapore MRT Exit entrance totem with coloured line band and illuminated MRT logo."""
    parts: PartMeshList = []
    dark = SG_MATERIALS["steel_dark"]
    silver = SG_MATERIALS["aluminum_silver"]
    col_mat = {
        "green": SG_MATERIALS["sign_green"],
        "red": SG_MATERIALS["sign_red"],
        "blue": SG_MATERIALS["sign_blue"],
        "yellow": SG_MATERIALS["sign_yellow"],
    }.get(line_color, SG_MATERIALS["sign_green"])
    parts.append(("mrt_plinth", gm.translate(gm.box(0.95, 0.45, 0.16), (0, 0, 0.08)), SG_MATERIALS["granite_base"], "slab"))
    parts.append(("mrt_body", gm.translate(gm.box(0.76, 0.24, height - 0.16), (0, 0, 0.16 + (height - 0.16) * 0.5)), dark, "sign"))
    parts.append(("mrt_trim", gm.translate(gm.box(0.82, 0.26, 0.14), (0, 0, height)), silver, "cornice"))
    parts.append(("mrt_line_band", gm.translate(gm.box(0.78, 0.27, 0.52), (0, 0, height - 0.42)), col_mat, "sign"))
    parts.append(("mrt_exit_plate", gm.translate(gm.box(0.62, 0.27, 0.72), (0, 0, height - 1.25)), SG_MATERIALS["colonial_white"], "sign"))
    return parts


def gen_sg_covered_linkway(*, length: float = 8.0, width: float = 2.6, height: float = 2.9) -> PartMeshList:
    """Singapore LTA/HDB tropical sheltered walkway module with V-strut steel columns and pitched roof."""
    parts: PartMeshList = []
    dark = SG_MATERIALS["steel_dark"]
    roof_mat = SG_MATERIALS["roof_metal"]
    parts.append(("linkway_path", gm.translate(gm.box(length, width + 0.4, 0.12), (0, 0, 0.06)), SG_MATERIALS["sidewalk"], "slab"))
    for sx in (-length * 0.36, length * 0.36):
        parts.append((f"linkway_post_{sx:.1f}", gm.translate(gm.cylinder(0.09, height - 0.4, sections=12, center=False), (sx, 0.0, 0.12)), dark, "column_arch"))
        for side in (-1, 1):
            strut = gm.rotate_x(gm.box(0.08, 0.08, 0.95), side * 0.65)
            parts.append((f"linkway_v_{sx:.1f}_{side}", gm.translate(strut, (sx, side * 0.32, height - 0.32)), dark, "column_arch"))
    # Pitched gull-wing roof panels
    for side in (-1, 1):
        panel = gm.rotate_x(gm.box(length + 0.3, width * 0.55, 0.08), side * 0.16)
        parts.append((f"linkway_roof_{side}", gm.translate(panel, (0, side * width * 0.26, height + 0.12)), roof_mat, "awning"))
    return parts


def gen_sg_traffic_signal(*, mast_height: float = 5.6, arm_length: float = 3.2) -> PartMeshList:
    """Singapore LTA traffic signal mast with red/amber/green head and pedestrian crossing box."""
    parts: PartMeshList = []
    silver = SG_MATERIALS["aluminum_silver"]
    dark = SG_MATERIALS["steel_dark"]
    parts.append(("signal_mast", gm.translate(gm.cylinder(0.085, mast_height, sections=12, center=False), (0, 0, 0)), silver, "sign"))
    parts.append(("signal_arm", gm.translate(gm.box(arm_length, 0.12, 0.12), (arm_length * 0.5, 0, mast_height - 0.25)), silver, "sign"))
    for hx, hz in ((arm_length * 0.85, mast_height - 0.72), (0.18, 3.1)):
        parts.append((f"signal_head_{hx:.1f}", gm.translate(gm.box(0.32, 0.28, 0.95), (hx, 0, hz)), dark, "sign"))
        for dz, col in ((0.26, SG_MATERIALS["sign_red"]), (0.0, SG_MATERIALS["sign_yellow"]), (-0.26, SG_MATERIALS["sign_green"])):
            parts.append((f"signal_lamp_{hx:.1f}_{dz:.2f}", gm.translate(gm.cylinder(0.09, 0.06, sections=10), (hx, -0.15, hz + dz)), col, "sign"))
    # Pedestrian button box
    parts.append(("signal_ped_box", gm.translate(gm.box(0.16, 0.14, 0.28), (0.0, -0.12, 1.15)), SG_MATERIALS["sign_yellow"], "sign"))
    return parts


def gen_sg_street_lamp(*, height: float = 8.5, double_arm: bool = True) -> PartMeshList:
    """Singapore sleek tapered LED street lamp post (single or double-arm)."""
    parts: PartMeshList = []
    silver = SG_MATERIALS["aluminum_silver"]
    dark = SG_MATERIALS["steel_dark"]
    parts.append(("lamp_pole", gm.frustum(0.11, 0.06, height, sections=12, center=False), silver, "ornament"))
    arms = (-1, 1) if double_arm else (1,)
    for side in arms:
        arm = gm.rotate_y(gm.box(1.5, 0.07, 0.07), -side * 0.16)
        parts.append((f"lamp_arm_{side}", gm.translate(arm, (side * 0.72, 0, height + 0.08)), silver, "ornament"))
        parts.append((f"lamp_head_{side}", gm.translate(gm.box(0.52, 0.22, 0.09), (side * 1.48, 0, height + 0.18)), dark, "rooftop_mech"))
    return parts


def gen_sg_recycling_bin(*, width: float = 0.72, height: float = 1.15) -> PartMeshList:
    """NEA Singapore iconic blue Bloobin recycling bin with angled lid and slot."""
    blue = SG_MATERIALS["sign_blue"]
    white = SG_MATERIALS["colonial_white"]
    dark = SG_MATERIALS["steel_dark"]
    return [
        ("bloobin_base", gm.translate(gm.box(width, 0.56, height * 0.78), (0, 0, height * 0.39)), blue, "other"),
        ("bloobin_hood", gm.translate(gm.pyramid(width * 1.02, 0.58, height * 0.28, top_scale=0.68), (0, 0, height * 0.78)), blue, "other"),
        ("bloobin_label", gm.translate(gm.box(width * 0.72, 0.03, height * 0.34), (0, -0.29, height * 0.44)), white, "sign"),
        ("bloobin_slot", gm.translate(gm.box(width * 0.52, 0.06, 0.12), (0, -0.24, height * 0.88)), dark, "other"),
    ]


def gen_sg_waste_bin(*, height: float = 1.05) -> PartMeshList:
    """Singapore hooded public litter bin in NParks green and stainless steel."""
    return [
        ("bin_body", gm.cylinder(0.24, height * 0.72, sections=16, center=False), SG_MATERIALS["sign_green"], "other"),
        ("bin_collar", gm.translate(gm.cylinder(0.26, 0.14, sections=16, center=False), (0, 0, height * 0.72)), SG_MATERIALS["aluminum_silver"], "other"),
        ("bin_dome", gm.translate(gm.dome(0.26, 0.22, sections=16, rings=8), (0, 0, height * 0.84)), SG_MATERIALS["sign_green"], "other"),
    ]


def gen_sg_fire_hydrant(*, height: float = 0.92) -> PartMeshList:
    """SCDF Singapore yellow pillar fire hydrant with dual side nozzles and domed cap."""
    yellow = SG_MATERIALS["sign_yellow"]
    dark = SG_MATERIALS["steel_dark"]
    return [
        ("hydrant_flange", gm.cylinder(0.18, 0.08, sections=14, center=False), dark, "rooftop_mech"),
        ("hydrant_barrel", gm.translate(gm.cylinder(0.12, height * 0.72, sections=14, center=False), (0, 0, 0.08)), yellow, "rooftop_mech"),
        ("hydrant_band", gm.translate(gm.cylinder(0.13, 0.10, sections=14, center=False), (0, 0, 0.22)), dark, "rooftop_mech"),
        ("hydrant_nozzles", gm.translate(gm.rotate_y(gm.cylinder(0.055, 0.38, sections=10), math.pi * 0.5), (0, 0, height * 0.64)), yellow, "rooftop_mech"),
        ("hydrant_cap", gm.translate(gm.dome(0.135, 0.16, sections=14, rings=6), (0, 0, height * 0.78)), yellow, "rooftop_mech"),
    ]


def gen_sg_hdb_letterbox(*, width: float = 2.4, height: float = 1.65) -> PartMeshList:
    """HDB void-deck brushed stainless-steel letterbox bank with pigeonhole matrix."""
    silver = SG_MATERIALS["aluminum_silver"]
    dark = SG_MATERIALS["steel_dark"]
    parts: PartMeshList = [
        ("lbox_plinth", gm.translate(gm.box(width + 0.12, 0.48, 0.16), (0, 0, 0.08)), SG_MATERIALS["granite_base"], "slab"),
        ("lbox_cabinet", gm.translate(gm.box(width, 0.42, height - 0.16), (0, 0, 0.16 + (height - 0.16) * 0.5)), silver, "storefront"),
        ("lbox_header", gm.translate(gm.box(width + 0.04, 0.44, 0.18), (0, 0, height + 0.05)), SG_MATERIALS["sign_blue"], "sign"),
    ]
    # Grid of individual mailbox slots
    for r in range(5):
        z = 0.34 + r * 0.26
        parts.append((f"lbox_row_{r}", gm.translate(gm.box(width - 0.18, 0.02, 0.03), (0, -0.22, z)), dark, "storefront"))
    return parts


def gen_sg_bench(*, length: float = 1.9) -> PartMeshList:
    """NParks Singapore hardwood timber-slat and powder-coated dark steel bench."""
    wood = SG_MATERIALS["teak_wood"]
    dark = SG_MATERIALS["steel_dark"]
    parts: PartMeshList = []
    for i in range(4):
        parts.append((f"bench_seat_{i}", gm.translate(gm.box(length, 0.09, 0.04), (0, -0.15 + i * 0.11, 0.46)), wood, "balcony"))
    for i in range(3):
        parts.append((f"bench_back_{i}", gm.translate(gm.rotate_x(gm.box(length, 0.09, 0.04), 0.25), (0, 0.26 + i * 0.03, 0.66 + i * 0.12)), wood, "balcony"))
    for lx in (-length * 0.4, length * 0.4):
        parts.append((f"bench_leg_{lx:.1f}", gm.translate(gm.box(0.08, 0.52, 0.46), (lx, 0.02, 0.23)), dark, "balcony"))
        parts.append((f"bench_arm_{lx:.1f}", gm.translate(gm.box(0.07, 0.10, 0.52), (lx, 0.26, 0.68)), dark, "balcony"))
    return parts


def gen_sg_bollard(*, height: float = 0.88) -> PartMeshList:
    """Singapore LTA yellow-and-black high-visibility pedestrian bollard."""
    return [
        ("bollard_body", gm.cylinder(0.08, height, sections=14, center=False), SG_MATERIALS["steel_dark"], "other"),
        ("bollard_band1", gm.translate(gm.cylinder(0.084, 0.12, sections=14, center=False), (0, 0, height * 0.62)), SG_MATERIALS["sign_yellow"], "sign"),
        ("bollard_band2", gm.translate(gm.cylinder(0.084, 0.10, sections=14, center=False), (0, 0, height * 0.82)), SG_MATERIALS["sign_yellow"], "sign"),
        ("bollard_cap", gm.translate(gm.dome(0.08, 0.06, sections=14, rings=6), (0, 0, height)), SG_MATERIALS["steel_dark"], "other"),
    ]


def gen_sg_road_sign(*, height: float = 2.6, shape: str = "circle") -> PartMeshList:
    """LTA Singapore directional or speed-limit road sign post."""
    parts: PartMeshList = [
        ("sign_post", gm.cylinder(0.04, height, sections=10, center=False), SG_MATERIALS["aluminum_silver"], "sign"),
    ]
    if shape == "circle":
        parts.append(("sign_disc", gm.translate(gm.rotate_x(gm.cylinder(0.32, 0.04, sections=20), math.pi * 0.5), (0, -0.04, height - 0.1)), SG_MATERIALS["sign_red"], "sign"))
        parts.append(("sign_inner", gm.translate(gm.rotate_x(gm.cylinder(0.24, 0.05, sections=20), math.pi * 0.5), (0, -0.04, height - 0.1)), SG_MATERIALS["colonial_white"], "sign"))
    else:
        parts.append(("sign_board", gm.translate(gm.box(0.95, 0.05, 0.45), (0, -0.04, height - 0.12)), SG_MATERIALS["sign_green"], "sign"))
    return parts


def gen_sg_taxi_stand(*, length: float = 3.2) -> PartMeshList:
    """Singapore LTA Taxi Stand shelter with blue-and-yellow signboard."""
    parts: PartMeshList = [
        ("taxi_slab", gm.translate(gm.box(length + 0.4, 1.8, 0.10), (0, 0, 0.05)), SG_MATERIALS["sidewalk"], "slab"),
        ("taxi_col_l", gm.translate(gm.cylinder(0.07, 2.6, sections=12, center=False), (-length * 0.35, 0.4, 0.10)), SG_MATERIALS["sign_blue"], "column_arch"),
        ("taxi_col_r", gm.translate(gm.cylinder(0.07, 2.6, sections=12, center=False), (length * 0.35, 0.4, 0.10)), SG_MATERIALS["sign_blue"], "column_arch"),
        ("taxi_roof", gm.translate(gm.box(length + 0.3, 1.9, 0.12), (0, 0.0, 2.74)), SG_MATERIALS["aluminum_silver"], "awning"),
        ("taxi_sign", gm.translate(gm.box(1.1, 0.16, 0.36), (0, -0.92, 2.82)), SG_MATERIALS["sign_yellow"], "sign"),
    ]
    return parts


def gen_sg_ev_charger(*, height: float = 1.75) -> PartMeshList:
    """Singapore SP Mobility / Charge+ public EV fast-charging pedestal."""
    return [
        ("ev_plinth", gm.translate(gm.box(0.68, 0.52, 0.14), (0, 0, 0.07)), SG_MATERIALS["granite_base"], "slab"),
        ("ev_body", gm.translate(gm.box(0.56, 0.38, height - 0.14), (0, 0, 0.14 + (height - 0.14) * 0.5)), SG_MATERIALS["colonial_white"], "rooftop_mech"),
        ("ev_stripe", gm.translate(gm.box(0.58, 0.40, 0.24), (0, 0, height - 0.16)), SG_MATERIALS["sign_green"], "sign"),
        ("ev_screen", gm.translate(gm.box(0.32, 0.04, 0.24), (0, -0.20, height * 0.64)), SG_MATERIALS["steel_dark"], "sign"),
    ]


def gen_sg_rain_tree(*, height: float = 7.5, canopy_radius: float = 3.8) -> PartMeshList:
    """Iconic Singapore roadside Rain Tree / Angsana with umbrella-shaped spreading canopy."""
    trunk_h = height * 0.48
    wood = SG_MATERIALS["teak_wood"]
    foliage = SG_MATERIALS["foliage_green"]
    parts: PartMeshList = [
        ("tree_trunk", gm.frustum(0.34, 0.22, trunk_h, sections=10, center=False), wood, "ornament"),
        ("tree_canopy_main", gm.translate(gm.scale(gm.icosphere(canopy_radius, subdivisions=2), (1.0, 1.0, 0.46)), (0, 0, trunk_h + canopy_radius * 0.34)), foliage, "ornament"),
    ]
    for i in range(4):
        ang = i * math.pi * 0.5 + 0.4
        ox, oy = math.cos(ang) * canopy_radius * 0.55, math.sin(ang) * canopy_radius * 0.55
        parts.append((f"tree_lobe_{i}", gm.translate(gm.scale(gm.icosphere(canopy_radius * 0.58, subdivisions=1), (1.0, 1.0, 0.5)), (ox, oy, trunk_h + canopy_radius * 0.24)), foliage, "ornament"))
    return parts


STREET_OBJECT_GENERATORS: dict[str, tuple[str, Callable[..., PartMeshList], list[dict[str, Any]]]] = {
    "sg_bus_stop": ("SG Bus Stop", gen_sg_bus_stop, [{"roof_style": "curved", "accent": "green"}, {"roof_style": "pitched", "accent": "blue"}, {"roof_style": "cantilevered", "accent": "red"}]),
    "sg_erp_gantry": ("ERP Gantry", gen_sg_erp_gantry, [{"span": 11.5, "clearance": 5.4}, {"span": 8.5, "clearance": 5.0}]),
    "sg_mrt_totem": ("MRT Exit Totem", gen_sg_mrt_totem, [{"line_color": "green"}, {"line_color": "red"}, {"line_color": "blue"}, {"line_color": "yellow"}]),
    "sg_covered_linkway": ("Covered Linkway", gen_sg_covered_linkway, [{"length": 8.0, "width": 2.6}, {"length": 6.0, "width": 3.0}]),
    "sg_traffic_signal": ("Traffic Signal", gen_sg_traffic_signal, [{"mast_height": 5.6, "arm_length": 3.2}, {"mast_height": 4.8, "arm_length": 2.4}]),
    "sg_street_lamp": ("Street Lamp", gen_sg_street_lamp, [{"height": 8.5, "double_arm": True}, {"height": 7.0, "double_arm": False}]),
    "sg_recycling_bin": ("Bloobin Recycling Bin", gen_sg_recycling_bin, [{"width": 0.72, "height": 1.15}]),
    "sg_waste_bin": ("Public Litter Bin", gen_sg_waste_bin, [{"height": 1.05}]),
    "sg_fire_hydrant": ("SCDF Fire Hydrant", gen_sg_fire_hydrant, [{"height": 0.92}]),
    "sg_hdb_letterbox": ("HDB Letterbox Bank", gen_sg_hdb_letterbox, [{"width": 2.4, "height": 1.65}, {"width": 1.8, "height": 1.5}]),
    "sg_bench": ("NParks Bench", gen_sg_bench, [{"length": 1.9}, {"length": 2.4}]),
    "sg_bollard": ("Safety Bollard", gen_sg_bollard, [{"height": 0.88}]),
    "sg_road_sign": ("LTA Road Sign", gen_sg_road_sign, [{"shape": "circle"}, {"shape": "rect"}]),
    "sg_taxi_stand": ("LTA Taxi Stand", gen_sg_taxi_stand, [{"length": 3.2}]),
    "sg_ev_charger": ("EV Fast Charger", gen_sg_ev_charger, [{"height": 1.75}]),
    "sg_rain_tree": ("Angsana Rain Tree", gen_sg_rain_tree, [{"height": 7.5, "canopy_radius": 3.8}, {"height": 6.2, "canopy_radius": 3.1}]),
}


def build_street_object_asset(category: str, variant_index: int = 0) -> Building:
    """Wrap a single Singapore street-object category into a bsdk_v4 Building for WebGL export."""
    title, fn, variants = STREET_OBJECT_GENERATORS[category]
    params = variants[variant_index % len(variants)]
    fp = [[-2.5, -2.5], [2.5, -2.5], [2.5, 2.5], [-2.5, 2.5]]
    spec = BuildingSpec(
        site=SiteSpec(
            building_id=f"{category}_v{variant_index}",
            name=title,
            district="Singapore Street Furniture",
            address="Public Streetscape",
            lat=1.2834,
            lon=103.8515,
            footprint=fp,
        ),
        zones=[MassZone(name="main", polygon=fp, z_min=0.0, z_max=3.0)],
        bands=[StoreyBand(role="base", count=1, height=3.0, zone="main")],
    )
    b = Building(spec)
    # Minimal subtle circular display disc as root
    b.attach("site_base", gm.translate(gm.cylinder(0.15, 0.04, sections=12), (0, 0, -0.02)), SG_MATERIALS["sidewalk"], level=0, semantic_class="slab", parent="site_base")
    b._shells_built = True
    for pname, mesh, mat, sem in fn(**params):
        b.attach(pname, mesh, mat, level=4, semantic_class=sem)
    return b
