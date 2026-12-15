"""Marina Bay Sands — Moshe Safdie's 3 Asymmetric Twin-Leg Towers & 340 m Sands SkyPark."""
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


def add_asymmetric_twin_legs_and_balconies(b: Building) -> None:
    """Signature asymmetric splayed twin legs (vertical East leg + 26-deg curved sloping West leg) + horizontal balcony fins."""
    concrete = SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    for idx, tx in enumerate((-22.5, 0.0, 22.5)):
        # Sweeping curved/sloping West leg leaning up to 26 deg inward from y=-11.5 at base to fuse at z=38
        # Built from 6 stepped sloped segments so the concave curve & hollow triangular atrium void read unmistakably!
        west_segs = []
        west_glass = []
        for s in range(6):
            t0 = s / 6.0
            t1 = (s + 1) / 6.0
            tm = 0.5 * (t0 + t1)
            z_mid = 7.6 + tm * 31.0
            h_seg = 31.0 / 6.0 + 0.35
            # Quadratic inward curve from y = -11.2 to y = -2.2
            y_mid = -11.2 + 9.0 * (tm ** 0.85)
            slope_dy = 9.0 * 0.85 * (max(0.08, tm) ** -0.15) / 31.0
            seg = gm.shear(gm.box(10.8, 3.8, h_seg), slope_dy, axis="y", along="z")
            west_segs.append(gm.translate(seg, (tx, y_mid, z_mid)))
            gseg = gm.shear(gm.box(9.8, 0.28, h_seg - 0.15), slope_dy, axis="y", along="z")
            west_glass.append(gm.translate(gseg, (tx, y_mid - 1.95, z_mid)))
        b.attach(f"mbs_curved_west_leg_{idx}", gm.merge(*west_segs), concrete, level=4, semantic_class="wall")
        b.attach(f"mbs_curved_leg_glass_{idx}", gm.merge(*west_glass), glass, level=4, semantic_class="curtain_wall")

        # Dense horizontal cantilevered hotel balcony bands wrapping upper merged tower & atrium link
        bands = []
        for lvl in range(12):
            bz = 12.0 + lvl * 4.4
            bands.append(gm.translate(gm.box(11.6, 11.4, 0.38), (tx, 2.5, bz)))
        # Sculpted triangular glazed atrium roof skylight linking the twin legs at podium height
        atr_roof = gm.translate(gm.rotate_x(gm.box(10.4, 6.2, 0.25), 0.25), (tx, -5.2, 8.2))
        b.attach(f"mbs_balcony_bands_{idx}", gm.merge(*bands), silver, level=4, semantic_class="balcony")
        b.attach(f"mbs_atrium_skylight_{idx}", atr_roof, glass, level=4, semantic_class="window")


def add_sands_skypark(b: Building) -> None:
    """Iconic 340 m-proportion boat-shaped Sands SkyPark with 66.5 m cantilevered prow, infinity pool & CÉ LA VI pavilion."""
    hull_mat = SG_MATERIALS["aluminum_silver"]
    deck_mat = SG_MATERIALS["teak_wood"]
    pool_mat = SG_MATERIALS["pool_azure"]
    foliage = SG_MATERIALS["foliage_green"]
    glass = SG_MATERIALS["glass_clear"]
    z_sky = 62.6

    # Sweeping asymmetric boat hull with dramatic cantilevered observation prow extending toward -X
    pts = [
        (-49.0, 0.0), (-41.0, 4.6), (-26.0, 8.2), (18.0, 8.4), (32.0, 6.0), (36.5, 0.0),
        (32.0, -6.0), (18.0, -8.4), (-26.0, -8.2), (-41.0, -4.6),
    ]
    hull_lower = gm.translate(gm.taper(gm.extrude(pts, 2.8, center=False), 1.07, axis="z"), (0, 1.5, z_sky))
    hull_deck = gm.translate(gm.extrude(pts, 0.72, center=False), (0, 1.5, z_sky + 2.8))
    # Ribbed under-hull steel trusses between towers
    ribs = [gm.translate(gm.box(1.1, 13.5, 1.8), (rx, 1.5, z_sky - 0.5)) for rx in (-34.0, -11.2, 11.2)]
    b.attach("skypark_hull", gm.merge(hull_lower, *ribs), hull_mat, level=4, semantic_class="roof")
    b.attach("skypark_deck", hull_deck, deck_mat, level=4, semantic_class="balcony")

    # 150 m-proportion azure infinity pool along the bay edge + glass observation deck railing
    pool = gm.translate(gm.box(50.0, 4.4, 0.34), (-2.0, -2.2, z_sky + 3.65))
    b.attach("skypark_infinity_pool", pool, pool_mat, level=5, semantic_class="window")
    # CÉ LA VI cantilevered white/silver sky-pavilion near the observation prow
    celavi = gm.merge(
        gm.translate(gm.box(10.5, 6.2, 3.2), (-25.0, 2.4, z_sky + 5.1)),
        gm.translate(gm.box(13.2, 8.2, 0.45), (-25.0, 2.4, z_sky + 6.9)),
    )
    b.attach("skypark_celavi_pavilion", celavi, hull_mat, level=4, semantic_class="awning")
    b.attach("skypark_prow_glass", gm.translate(gm.box(16.0, 6.8, 1.4), (-39.0, 1.5, z_sky + 4.2)), glass, level=5, semantic_class="balcony")

    # Lush rooftop tropical palm grove
    trunks = []
    crowns = []
    for x in (-14.0, -4.0, 6.0, 16.0, 25.0, 31.0):
        trunks.append(gm.translate(gm.cylinder(0.24, 3.8, sections=8, center=False), (x, 5.2, z_sky + 3.5)))
        crowns.append(gm.translate(gm.scale(gm.icosphere(2.2, subdivisions=1), (1.0, 1.0, 0.48)), (x, 5.2, z_sky + 7.5)))
    b.attach("skypark_palm_trunks", gm.merge(*trunks), SG_MATERIALS["teak_wood"], level=5, semantic_class="ornament")
    b.attach("skypark_palms", gm.merge(*crowns), foliage, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_asymmetric_twin_legs_and_balconies(b)
    add_curtain_wall_system(b, storeys=[s for s in b.storeys if s.role == "shaft"], sides=("front", "back"), mullion_spacing=2.4, fin_depth=0.38, glass_material=SG_MATERIALS["glass_curtain_blue"])
    add_sands_skypark(b)
    for idx, tx in enumerate((-22.5, 0.0, 22.5)):
        u = (tx + 33.0) / 66.0
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 2.2, 3.2, "door")
        b.attach_movable(
            f"mbs_lobby_door_{idx}",
            place_into(dsl, gm.translate(gm.box(2.2, 0.10, 3.2), (1.1, 0.08, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0, upper=1.5, level=4, semantic_class="door", storey_index=0,
        )
    b.add_elevator(xy=(0.0, 2.5), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(35)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("skypark_hull")
    ctx.expect_part_pattern("skypark_infinity_pool")
    ctx.expect_part_pattern("mbs_curved_west_leg", min_count=3)
    return ctx.report()
