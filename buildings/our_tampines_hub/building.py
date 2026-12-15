"""Our Tampines Hub — Integrated Community & Lifestyle Hub (Tampines, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank, add_tropical_sunshade

HERE = Path(__file__).parent


def add_tropical_louvre_facade(b: Building) -> None:
    """Signature vertical timber-tone tropical brise-soleil louvre blades & sky-terrace greenery."""
    timber = SG_MATERIALS["teak_wood"]
    foliage = SG_MATERIALS["foliage_green"]
    for st in b.storeys_by_zone("podium"):
        edge = st.primary_edge("front")
        fins = []
        for i in range(28):
            u = 0.03 + 0.94 * (i / 27.0)
            sl = wall_slot(st, "front", u, st.floor_z, 0.14, st.height, "fin", edge=edge)
            fins.append(place_into(sl, gm.translate(gm.box(0.12, 0.65, st.height - 0.1), (0, 0.38, st.height * 0.5))))
        b.attach(f"oth_timber_fins_s{st.index}", gm.merge(*fins), timber, level=4, semantic_class="curtain_wall", storey_index=st.index)
    # Green landscaped terrace strips at z=13.6
    planters = [
        gm.translate(gm.box(38.0, 2.2, 0.85), (0.0, -14.2, 14.0)),
        gm.translate(gm.box(2.4, 26.0, 0.85), (-20.0, 0.0, 14.0)),
        gm.translate(gm.box(2.4, 26.0, 0.85), (20.0, 0.0, 14.0)),
    ]
    b.attach("oth_green_terraces", gm.merge(*planters), foliage, level=4, semantic_class="ornament")
    # Rooftop community stadium canopy arch & eco-track
    rsl = roof_slot(b, zone_name="upper_terrace")
    cx, cy, z0 = rsl.center
    canopy = gm.translate(gm.rotate_x(gm.box(30.0, 8.5, 0.45), -0.18), (cx, cy + 6.5, z0 + 4.8))
    struts = [gm.translate(gm.cylinder(0.28, 4.8, sections=10, center=False), (cx + x, cy + 9.2, z0)) for x in (-12.0, -4.0, 4.0, 12.0)]
    b.attach("oth_stadium_canopy", gm.merge(canopy, *struts), SG_MATERIALS["aluminum_silver"], level=4, semantic_class="awning")
    b.attach("oth_rooftop_pitch", gm.translate(gm.box(24.0, 12.0, 0.16), (cx, cy - 2.0, z0 + 0.08)), foliage, level=4, semantic_class="slab")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_curtain_wall_system(b, storeys=b.storeys, sides=("right", "left", "back"), mullion_spacing=2.6, fin_depth=0.35, glass_material=SG_MATERIALS["glass_curtain_emerald"])
    add_tropical_sunshade(b, storeys=b.storeys_by_zone("upper_terrace"), side="front", bays=8, projection=1.1, material=SG_MATERIALS["aluminum_silver"])
    add_tropical_louvre_facade(b)
    add_rooftop_water_tank(b, zone_name="upper_terrace", tank_count=1, tank_radius=1.3, with_solar=True)
    # Grand Festive Plaza operable double glass doors (6 leaves)
    for idx, u in enumerate((0.36, 0.42, 0.48, 0.54, 0.60, 0.66)):
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 1.5, 3.6, "door")
        b.attach_movable(
            f"oth_plaza_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.5, 0.08, 3.6), (0.75, 0.12, 1.8))),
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
    b.add_elevator(xy=(0.0, 2.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(5)
    ctx.expect_articulated(min_count=5)
    ctx.expect_part_pattern("oth_stadium_canopy")
    return ctx.report()
