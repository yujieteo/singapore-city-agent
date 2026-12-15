"""Marina Bay Sands (Marina Bay, Singapore)."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system

HERE = Path(__file__).parent


def add_curved_tower_legs(b: Building) -> None:
    """Iconic sloping outer curved leg silhouettes on all three Marina Bay Sands towers."""
    concrete = SG_MATERIALS["hdb_concrete"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    for idx, tx in enumerate((-21.0, 0.0, 21.0)):
        # Two angled sweeping legs leaning inward from base y=+-11.5 to merge at z=30
        for side_idx, sy in enumerate((-1.0, 1.0)):
            leg = gm.box(10.6, 4.2, 24.0)
            leg = gm.shear(leg, -sy * 0.22, axis="y", along="z")
            leg = gm.translate(leg, (tx, sy * 7.8, 20.0))
            b.attach(f"mbs_sloped_leg_{idx}_{side_idx}", leg, concrete, level=4, semantic_class="wall")
            # Glazed stepped atrium infill along sloped face
            g_infill = gm.box(9.6, 0.25, 22.0)
            g_infill = gm.shear(g_infill, -sy * 0.22, axis="y", along="z")
            g_infill = gm.translate(g_infill, (tx, sy * 9.95, 20.0))
            b.attach(f"mbs_leg_glass_{idx}_{side_idx}", g_infill, glass, level=4, semantic_class="curtain_wall")


def add_sands_skypark(b: Building) -> None:
    """Iconic cantilevered boat-shaped Sands SkyPark deck, infinity pool & viewing bow."""
    hull_mat = SG_MATERIALS["aluminum_silver"]
    deck_mat = SG_MATERIALS["teak_wood"]
    pool_mat = SG_MATERIALS["glass_curtain_blue"]
    foliage = SG_MATERIALS["foliage_green"]
    z_sky = 52.2

    # Boat-shaped hull profile (cantilevered dramatic prow extending toward -X)
    pts = [
        (-42.0, 0.0), (-34.0, 5.4), (-18.0, 8.8), (18.0, 8.6), (31.0, 5.8), (34.0, 0.0),
        (31.0, -5.8), (18.0, -8.6), (-18.0, -8.8), (-34.0, -5.4),
    ]
    hull_lower = gm.translate(gm.taper(gm.extrude(pts, 2.2, center=False), 1.06, axis="z"), (0, 0, z_sky))
    hull_deck = gm.translate(gm.extrude(pts, 0.65, center=False), (0, 0, z_sky + 2.2))
    b.attach("skypark_hull", hull_lower, hull_mat, level=4, semantic_class="roof")
    b.attach("skypark_deck", hull_deck, deck_mat, level=4, semantic_class="balcony")
    # 150m-style infinity pool along the bay side
    pool = gm.translate(gm.box(46.0, 4.6, 0.28), (0.0, -3.4, z_sky + 2.95))
    b.attach("skypark_infinity_pool", pool, pool_mat, level=5, semantic_class="window")
    # Rooftop SkyPark tropical palm trees
    trees = []
    for x in (-28.0, -14.0, 0.0, 14.0, 26.0):
        trees.append(gm.translate(gm.cylinder(0.25, 3.2, sections=8, center=False), (x, 3.6, z_sky + 2.85)))
        trees.append(gm.translate(gm.scale(gm.icosphere(2.0, subdivisions=1), (1.0, 1.0, 0.5)), (x, 3.6, z_sky + 6.3)))
    b.attach("skypark_palms", gm.merge(*trees), foliage, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_curved_tower_legs(b)
    add_curtain_wall_system(b, storeys=[s for s in b.storeys if s.role == "shaft"], sides=("front", "back"), mullion_spacing=2.4, fin_depth=0.35, glass_material=SG_MATERIALS["glass_curtain_blue"])
    add_sands_skypark(b)
    # Operable podium main hotel entrance doors
    for idx, tx in enumerate((-21.0, 0.0, 21.0)):
        u = (tx + 31.0) / 62.0
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 2.2, 3.2, "door")
        b.attach_movable(
            f"mbs_lobby_door_{idx}",
            place_into(dsl, gm.translate(gm.box(2.2, 0.10, 3.2), (1.1, 0.08, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0,
            upper=1.5,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(35)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("skypark_hull")
    ctx.expect_part_pattern("skypark_infinity_pool")
    return ctx.report()
