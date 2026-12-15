"""ArtScience Museum (Marina Bay, Singapore)."""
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
    """Ten sculpted radiating lotus-petal shells with glazed skylight tips."""
    white = SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    pond = SG_MATERIALS["glass_curtain_emerald"]
    dark = SG_MATERIALS["granite_base"]

    # Circular lily pond plinth
    b.attach("lily_pond_rim", gm.translate(gm.cylinder(16.5, 0.8, sections=36, center=False), (0, 0, 0.0)), dark, level=4, semantic_class="slab")
    b.attach("lily_pond_water", gm.translate(gm.cylinder(15.6, 0.85, sections=36, center=False), (0, 0, 0.02)), pond, level=4, semantic_class="window")

    # Central bowl base rising from pond
    bowl = gm.translate(gm.frustum(7.2, 11.4, 7.0, sections=24, center=False), (0, 0, 0.8))
    b.attach("lotus_core_bowl", bowl, white, level=4, semantic_class="wall")

    # 10 asymmetric radiating lotus petals (varying heights & flare angles like Moshe Safdie's design)
    petal_heights = [16.5, 21.0, 18.0, 23.0, 19.5, 22.0, 17.0, 20.5, 18.5, 16.0]
    for i, ph in enumerate(petal_heights):
        ang = 2.0 * math.pi * i / 10.0
        # Curved tapered finger built by lofting 4 elliptical rings curving outward & upward
        rings = []
        for s in range(5):
            t = s / 4.0
            r_out = 5.4 + 9.2 * (t ** 1.15)
            z = 4.2 + ph * (t ** 0.88)
            rx = 2.6 * (1.0 - 0.55 * t)
            ry = 2.1 * (1.0 - 0.52 * t)
            ring = []
            for k in range(10):
                a = 2.0 * math.pi * k / 10.0
                lx = rx * math.cos(a)
                ly = r_out + ry * math.sin(a) * 0.65
                lz = z + ry * math.sin(a) * 0.55
                # rotate around Z by ang
                wx = lx * math.cos(ang) - ly * math.sin(ang)
                wy = lx * math.sin(ang) + ly * math.cos(ang)
                ring.append((wx, wy, lz))
            rings.append(ring)
        petal_mesh = gm.loft(rings, closed_rings=True, cap_ends=True)
        b.attach(f"lotus_petal_{i}", petal_mesh, white, level=4, semantic_class="roof")

        # Glazed skylight tip at top of each petal
        tip_r = 5.4 + 9.4
        tx = -tip_r * math.sin(ang)
        ty = tip_r * math.cos(ang)
        skylight = gm.rotate_z(gm.rotate_x(gm.box(2.2, 1.8, 0.14), 0.55), ang)
        b.attach(f"lotus_skylight_{i}", gm.translate(skylight, (tx, ty, 4.2 + ph + 0.1)), glass, level=5, semantic_class="window")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_lotus_petals(b)
    # Operable glazed gallery entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.08, 0.85, 1.4, 3.0, "door")
        b.attach_movable(
            f"museum_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.08, 3.0), (-sgn * 0.7, 0.12, 1.5))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("lotus_petal", min_count=10)
    return ctx.report()
