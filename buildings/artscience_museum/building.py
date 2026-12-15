"""ArtScience Museum — Moshe Safdie's 10-Petal Lotus & Central Rainwater Oculus."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm

HERE = Path(__file__).parent


def add_lotus_petals(b: Building) -> None:
    """Ten wide cupped white FRP lotus petals radiating around a central oculus over a lily reflecting pond."""
    white = SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    pond = SG_MATERIALS["glass_curtain_emerald"]
    dark = SG_MATERIALS["granite_base"]
    steel = SG_MATERIALS["steel_dark"]

    # Circular water-lily reflecting pond with granite rim, floating emerald lily pads & entry footbridge
    b.attach("lily_pond_rim", gm.translate(gm.cylinder(17.5, 0.85, sections=40, center=False), (0, 0, 0.0)), dark, level=4, semantic_class="slab")
    b.attach("lily_pond_water", gm.translate(gm.cylinder(16.6, 0.90, sections=40, center=False), (0, 0, 0.02)), pond, level=4, semantic_class="window")
    pads = []
    for k in range(18):
        a = 2.0 * math.pi * k / 18.0 + 0.12
        r = 12.2 + 2.8 * ((k % 3) / 2.0)
        pads.append(gm.translate(gm.cylinder(0.85 + 0.25 * (k % 2), 0.10, sections=10, center=False), (r * math.cos(a), r * math.sin(a), 0.90)))
    b.attach("lily_pads", gm.merge(*pads), SG_MATERIALS["water_lily_green"], level=5, semantic_class="ornament")
    b.attach("entry_footbridge", gm.translate(gm.box(6.4, 10.5, 0.55), (0.0, -13.5, 0.95)), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")

    # Sculpted curved floating lotus dish + 10 diagonal structural steel struts + recessed rainwater oculus
    bowl = gm.translate(gm.frustum(6.8, 12.2, 6.8, sections=28, center=False), (0, 0, 1.6))
    b.attach("lotus_core_bowl", bowl, white, level=4, semantic_class="wall")
    b.attach("lotus_rainwater_oculus", gm.translate(gm.cylinder(3.2, 0.45, sections=20, center=False), (0, 0, 8.3)), glass, level=5, semantic_class="window")
    struts = []
    for i in range(10):
        ang = 2.0 * math.pi * i / 10.0
        st_m = gm.rotate_z(gm.rotate_x(gm.cylinder(0.32, 6.2, sections=8, center=False), 0.42), ang)
        struts.append(gm.translate(st_m, (7.4 * math.cos(ang), 7.4 * math.sin(ang), 0.85)))
    b.attach("lotus_steel_struts", gm.merge(*struts), steel, level=4, semantic_class="column_arch")

    # 10 wide asymmetric cupped white FRP petals (alternating tall/short fingers like Moshe Safdie's iconic hand)
    petal_heights = [16.5, 22.8, 18.2, 24.5, 20.0, 23.6, 17.4, 21.8, 19.0, 15.8]
    for i, ph in enumerate(petal_heights):
        ang = 2.0 * math.pi * i / 10.0
        rings = []
        for s in range(6):
            t = s / 5.0
            # Cupped outward sweep that curves upward near the tip
            r_out = 5.6 + 10.2 * math.sin(t * math.pi * 0.54)
            z = 4.6 + ph * (t ** 0.94)
            rx = 3.1 * (1.0 - 0.56 * (t ** 1.1))
            ry = 2.0 * (1.0 - 0.48 * t)
            ring = []
            for k in range(10):
                a = 2.0 * math.pi * k / 10.0
                lx = rx * math.cos(a)
                # Slightly flattened/cupped inner face
                ly = r_out + ry * math.sin(a) * (0.45 if math.sin(a) < 0 else 0.72)
                lz = z + ry * math.sin(a) * 0.48
                wx = lx * math.cos(ang) - ly * math.sin(ang)
                wy = lx * math.sin(ang) + ly * math.cos(ang)
                ring.append((wx, wy, lz))
            rings.append(ring)
        b.attach(f"lotus_petal_{i}", gm.loft(rings, closed_rings=True, cap_ends=True), white, level=4, semantic_class="roof")

        tip_r = 5.6 + 10.2 * math.sin(math.pi * 0.54)
        tx = -tip_r * math.sin(ang)
        ty = tip_r * math.cos(ang)
        skylight = gm.rotate_z(gm.rotate_x(gm.box(2.5, 1.9, 0.16), 0.52), ang)
        b.attach(f"lotus_skylight_{i}", gm.translate(skylight, (tx, ty, 4.6 + ph + 0.12)), glass, level=5, semantic_class="window")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_lotus_petals(b)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.08, 0.85, 1.4, 3.0, "door")
        b.attach_movable(
            f"museum_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.08, 3.0), (-sgn * 0.7, 0.12, 1.5))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("lotus_petal", min_count=10)
    return ctx.report()
