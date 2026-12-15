"""OCBC Centre — I.M. Pei's Brutalist 'Calculator Building' (Downtown Core, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank

HERE = Path(__file__).parent


def add_semicircular_cores(b: Building) -> None:
    """Twin monumental rounded-end Brutalist concrete structural cores supporting the 3 mega-blocks."""
    concrete = SG_MATERIALS["sandstone"]
    dark = SG_MATERIALS["steel_dark"]
    for idx, sx in enumerate((-15.0, 15.0)):
        core = gm.translate(gm.cylinder(6.4, 56.0, sections=24, center=False), (sx, 0.0, 0.0))
        b.attach(f"ocbc_end_core_{idx}", core, concrete, level=4, semantic_class="wall")
    # Recessed dark structural transfer beams between the 3 cantilevered mega-blocks
    for idx, gz in enumerate((7.6, 22.8, 38.4)):
        gap = gm.translate(gm.box(22.0, 9.6, 2.4), (0.0, 0.0, gz + 1.2))
        b.attach(f"ocbc_transfer_truss_{idx}", gap, dark, level=4, semantic_class="wall")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["sandstone"])
    add_semicircular_cores(b)
    add_curtain_wall_system(
        b,
        storeys=[s for s in b.storeys if s.role in ("shaft", "crown")],
        sides=("front", "back"),
        mullion_spacing=2.2,
        fin_depth=0.42,
        glass_material=SG_MATERIALS["glass_curtain_blue"],
        mullion_material=SG_MATERIALS["sandstone"],
    )
    add_rooftop_water_tank(b, zone_name="block_3", tank_count=2, tank_radius=1.4, with_solar=False)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.05, 0.15, 1.6, 3.0, "door")
        b.attach_movable(
            f"ocbc_lobby_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.6, 0.10, 3.0), (-sgn * 0.8, 0.10, 1.5))),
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
    b.add_elevator(xy=(0.0, 0.0), width=2.6, depth=2.6)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(14)
    ctx.expect_articulated(min_count=4)
    ctx.expect_part_pattern("ocbc_end_core", min_count=2)
    return ctx.report()
