"""Our Tampines Hub — DP Architects' Flagship Integrated Hub, Central FIFA Stadium & Rooftop Aquatic Complex."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank, add_tropical_sunshade

HERE = Path(__file__).parent


def add_central_town_square_stadium(b: Building) -> None:
    """5,000-seat sunken open-air FIFA football stadium bowl (Town Square) right in the heart of Our Tampines Hub."""
    turf_a = SG_MATERIALS["stadium_turf"]
    turf_b = SG_MATERIALS["stadium_turf_alt"]
    line = SG_MATERIALS["white_line"]
    concrete = SG_MATERIALS["colonial_white"]
    seat_blue = SG_MATERIALS["sign_blue"]
    seat_orange = SG_MATERIALS["hdb_terracotta_band"]
    silver = SG_MATERIALS["aluminum_silver"]
    dark = SG_MATERIALS["steel_dark"]

    # Central stadium bowl Level-1 elevated deck + mowed-stripe FIFA football pitch (26 m x 38 m in URDF -> 78 m x 114 m real!)
    b.attach("oth_stadium_base", gm.translate(gm.box(36.0, 44.0, 2.50), (0.0, 0.0, 1.25)), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")
    strips_a = []
    strips_b = []
    for k in range(10):
        sy = -17.1 + k * 3.8
        strip = gm.translate(gm.box(25.2, 3.8, 0.24), (0.0, sy, 2.62))
        (strips_a if k % 2 == 0 else strips_b).append(strip)
    b.attach("oth_fifa_pitch_a", gm.merge(*strips_a), turf_a, level=4, semantic_class="slab")
    b.attach("oth_fifa_pitch_b", gm.merge(*strips_b), turf_b, level=4, semantic_class="slab")

    # Crisp white FIFA pitch markings (touchlines, halfway line, centre circle, penalty boxes & goals)
    lines = [
        gm.translate(gm.box(24.0, 0.26, 0.10), (0.0, -18.2, 2.78)),
        gm.translate(gm.box(24.0, 0.26, 0.10), (0.0, 18.2, 2.78)),
        gm.translate(gm.box(0.26, 36.6, 0.10), (-12.0, 0.0, 2.78)),
        gm.translate(gm.box(0.26, 36.6, 0.10), (12.0, 0.0, 2.78)),
        gm.translate(gm.box(24.0, 0.26, 0.10), (0.0, 0.0, 2.78)),
        gm.translate(gm.torus(3.4, 0.14, major_sections=24, minor_sections=6), (0.0, 0.0, 2.78)),
        # Penalty boxes
        gm.translate(gm.box(12.4, 0.24, 0.10), (0.0, -12.6, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (-6.2, -15.4, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (6.2, -15.4, 2.78)),
        gm.translate(gm.box(12.4, 0.24, 0.10), (0.0, 12.6, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (-6.2, 15.4, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (6.2, 15.4, 2.78)),
        # Twin football goals
        gm.translate(gm.box(4.6, 0.18, 1.55), (0.0, -18.8, 3.56)),
        gm.translate(gm.box(4.6, 0.18, 1.55), (0.0, 18.8, 3.56)),
    ]
    b.attach("oth_pitch_markings", gm.merge(*lines), line, level=5, semantic_class="sign")

    # Tiered stepped East & West spectator grandstands facing the central FIFA pitch (5,000 seats!)
    tiers_concrete = []
    seats_blue = []
    seats_orange = []
    for side_sgn in (-1.0, 1.0):
        for t in range(6):
            tx = side_sgn * (13.4 + t * 0.82)
            tz = 3.0 + t * 1.15
            tiers_concrete.append(gm.translate(gm.box(0.90, 35.0, 1.15), (tx, 0.0, tz)))
            seat = gm.translate(gm.box(0.45, 33.8, 0.38), (tx - side_sgn * 0.18, 0.0, tz + 0.74))
            (seats_blue if t % 2 == 0 else seats_orange).append(seat)
    b.attach("oth_grandstand_tiers", gm.merge(*tiers_concrete), concrete, level=4, semantic_class="slab")
    b.attach("oth_grandstand_seats_blue", gm.merge(*seats_blue), seat_blue, level=5, semantic_class="balcony")
    b.attach("oth_grandstand_seats_orange", gm.merge(*seats_orange), seat_orange, level=5, semantic_class="balcony")

    # Dramatic cantilevered stadium roof canopies sheltering the East & West grandstands + South LED Jumbotron
    canopy_w = gm.translate(gm.rotate_y(gm.box(9.5, 42.0, 0.55), 0.14), (-16.2, 0.0, 22.8))
    canopy_e = gm.translate(gm.rotate_y(gm.box(9.5, 42.0, 0.55), -0.14), (16.2, 0.0, 19.6))
    struts = [
        gm.translate(gm.cylinder(0.30, 5.2, sections=8, center=False), (sx, sy, sz))
        for sx, sz in ((-18.2, 18.2), (18.2, 15.0))
        for sy in (-16.0, -5.5, 5.5, 16.0)
    ]
    b.attach("oth_stadium_canopy", gm.merge(canopy_w, canopy_e, *struts), silver, level=4, semantic_class="awning")

    # Giant South-end stadium LED Jumbotron scoreboard overlooking Town Square
    b.attach("oth_stadium_jumbotron", gm.translate(gm.box(16.0, 0.65, 6.2), (0.0, 21.4, 14.5)), dark, level=5, semantic_class="sign")
    b.attach("oth_jumbotron_screen", gm.translate(gm.box(14.8, 0.22, 5.2), (0.0, 21.0, 14.5)), SG_MATERIALS["glass_curtain_blue"], level=5, semantic_class="sign")


def add_rooftop_aquatic_complex_and_track(b: Building) -> None:
    """Level 6 sheltered Rooftop Swimming Complex (6 pools!), terracotta elevated jogging track & sky-gardens."""
    pool_mat = SG_MATERIALS["pool_azure"]
    track_mat = SG_MATERIALS["track_red"]
    etfe = SG_MATERIALS["etfe_canopy"]
    silver = SG_MATERIALS["aluminum_silver"]
    foliage = SG_MATERIALS["foliage_green"]
    white = SG_MATERIALS["white_line"]

    # West Wing Roof (z=22.0): Sheltered 50m Olympic competition pool + training pool + kids' splash pool!
    z_w = 22.0
    b.attach("oth_olympic_pool", gm.translate(gm.box(8.4, 24.0, 0.35), (-26.0, -4.5, z_w + 0.18)), pool_mat, level=5, semantic_class="window")
    b.attach("oth_teaching_pool", gm.translate(gm.box(8.4, 11.0, 0.35), (-26.0, 14.5, z_w + 0.18)), pool_mat, level=5, semantic_class="window")
    lane_lines = [gm.translate(gm.box(0.14, 23.4, 0.10), (-29.0 + i * 1.5, -4.5, z_w + 0.38)) for i in range(5)]
    b.attach("oth_pool_lanes", gm.merge(*lane_lines), white, level=5, semantic_class="sign")
    # Undulating translucent ETFE + aluminum aquatic roof shelter arching over the rooftop swimming complex
    aq_canopy = gm.merge(
        gm.translate(gm.rotate_y(gm.box(13.5, 39.0, 0.42), -0.08), (-26.0, 2.0, z_w + 4.8)),
        *[gm.translate(gm.cylinder(0.28, 4.7, sections=8, center=False), (-31.8 if k % 2 == 0 else -20.2, -14.0 + (k // 2) * 10.5, z_w)) for k in range(8)],
    )
    b.attach("oth_aquatic_canopy", aq_canopy, etfe, level=4, semantic_class="awning")

    # Continuous terracotta-red elevated rooftop jogging track wrapping South, East & North terraces!
    track_segs = [
        gm.translate(gm.box(64.0, 3.4, 0.24), (0.0, 29.5, 22.12)),
        gm.translate(gm.box(3.4, 42.0, 0.24), (29.0, 0.0, 18.12)),
        gm.translate(gm.box(62.0, 3.4, 0.24), (0.0, -32.0, 18.12)),
    ]
    b.attach("oth_rooftop_jogging_track", gm.merge(*track_segs), track_mat, level=4, semantic_class="slab")

    # Eco-community rooftop gardens & cascading lush green sky-terraces around the 4 wings
    gardens = [
        gm.translate(gm.box(24.0, 8.2, 0.55), (16.0, 29.5, 22.28)),
        gm.translate(gm.box(22.0, 7.6, 0.55), (-18.0, 29.5, 22.28)),
        gm.translate(gm.box(8.8, 36.0, 0.55), (22.5, 0.0, 18.28)),
        gm.translate(gm.box(48.0, 5.2, 0.55), (0.0, -25.0, 18.28)),
    ]
    trees = []
    for tx, ty, tz in (
        (-24.0, 29.5, 23.6), (-12.0, 29.5, 23.6), (12.0, 29.5, 23.6), (24.0, 29.5, 23.6),
        (23.0, -12.0, 19.6), (23.0, 0.0, 19.6), (23.0, 12.0, 19.6),
        (-16.0, -25.0, 19.6), (0.0, -25.0, 19.6), (16.0, -25.0, 19.6),
    ):
        trees.append(gm.translate(gm.scale(gm.icosphere(2.4, subdivisions=1), (1.0, 1.0, 0.55)), (tx, ty, tz)))
    b.attach("oth_green_terraces", gm.merge(*gardens, *trees), foliage, level=4, semantic_class="ornament")


def add_tropical_louvres_and_festive_plaza(b: Building) -> None:
    """Signature warm-timber vertical brise-soleil louvre fins & North Festive Plaza ETFE entry canopy."""
    timber = SG_MATERIALS["teak_wood"]
    etfe = SG_MATERIALS["etfe_canopy"]
    silver = SG_MATERIALS["aluminum_silver"]

    # Vertical warm-timber tropical louvre screens on North Festive Walk & East Sports facade
    for zn, side, count in (("north_festive", "front", 32), ("east_sports", "right", 22)):
        for st in b.storeys_by_zone(zn)[1:]:
            edge = st.primary_edge(side)
            fins = []
            for i in range(count):
                u = 0.03 + 0.94 * (i / max(1, count - 1))
                sl = wall_slot(st, side, u, st.floor_z, 0.16, st.height, "fin", edge=edge)
                fins.append(place_into(sl, gm.translate(gm.box(0.14, 0.72, st.height - 0.08), (0, 0.40, st.height * 0.5))))
            b.attach(f"oth_timber_fins_{zn}_s{st.index}", gm.merge(*fins), timber, level=4, semantic_class="curtain_wall", storey_index=st.index)

    # Grand North Festive Plaza vaulted ETFE entrance canopy welcoming Tampines Walk pedestrians
    plaza_canopy = gm.merge(
        gm.translate(gm.rotate_x(gm.box(32.0, 7.5, 0.35), 0.12), (0.0, -40.2, 6.4)),
        *[gm.translate(gm.cylinder(0.32, 6.2, sections=10, center=False), (px, -43.2, 0.0)) for px in (-14.0, -4.8, 4.8, 14.0)],
    )
    b.attach("oth_festive_plaza_canopy", plaza_canopy, etfe, level=4, semantic_class="awning")
    b.attach("oth_sign_fascia", gm.translate(gm.box(16.0, 0.35, 1.4), (0.0, -37.2, 6.8)), SG_MATERIALS["sign_red"], level=5, semantic_class="sign")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_curtain_wall_system(b, storeys=b.storeys_by_zone("south_library"), sides=("back", "left", "right"), mullion_spacing=3.2, fin_depth=0.38, glass_material=SG_MATERIALS["glass_curtain_emerald"], name_prefix="lib_cw")
    add_curtain_wall_system(b, storeys=b.storeys_by_zone("west_aquatic"), sides=("left",), mullion_spacing=3.2, fin_depth=0.38, glass_material=SG_MATERIALS["glass_curtain_blue"], name_prefix="aq_cw")
    add_tropical_sunshade(b, storeys=b.storeys_by_zone("south_library")[1:], side="back", bays=8, projection=1.2, material=SG_MATERIALS["aluminum_silver"], name_prefix="lib_hood")
    add_central_town_square_stadium(b)
    add_rooftop_aquatic_complex_and_track(b)
    add_tropical_louvres_and_festive_plaza(b)
    add_rooftop_water_tank(b, zone_name="south_library", tank_count=1, tank_radius=1.4, with_solar=True)
    # Grand Festive Plaza operable double glass doors (6 leaves)
    st_n0 = b.storeys_by_zone("north_festive")[0]
    for idx, u in enumerate((0.38, 0.43, 0.48, 0.52, 0.57, 0.62)):
        dsl = wall_slot(st_n0, "front", u, 0.15, 1.6, 3.8, "door")
        b.attach_movable(
            f"oth_plaza_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.6, 0.08, 3.8), (0.8, 0.12, 1.9))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0, upper=1.5, level=4, semantic_class="door", storey_index=st_n0.index,
        )
    b.add_elevator(xy=(0.0, 29.5), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(18)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("oth_stadium_canopy")
    ctx.expect_part_pattern("oth_fifa_pitch")
    ctx.expect_part_pattern("oth_olympic_pool")
    ctx.expect_part_pattern("oth_rooftop_jogging_track")
    return ctx.report()
