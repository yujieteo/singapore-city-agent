"""OCBC Centre — I.M. Pei's 52-Storey Brutalist 'Calculator Building' (Downtown Core, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank

HERE = Path(__file__).parent


def add_semicircular_cores_and_waffle_grid(b: Building) -> None:
    """Twin full-height semicircular granite end-cores, recessed X-braced transfer trusses & deep precast waffle fins."""
    granite = SG_MATERIALS["sandstone"]
    dark = SG_MATERIALS["steel_dark"]
    for idx, sx in enumerate((-15.8, 15.8)):
        core = gm.translate(gm.cylinder(6.8, 63.5, sections=24, center=False), (sx, 0.0, 0.0))
        b.attach(f"ocbc_end_core_{idx}", core, granite, level=4, semantic_class="wall")
    # Recessed dark steel structural transfer sky-gaps between the 3 cantilevered 14-storey mega-blocks
    for idx, gz in enumerate((8.0, 25.6, 43.4)):
        gap = gm.translate(gm.box(24.5, 9.6, 2.8), (0.0, 0.0, gz + 1.4))
        braces = []
        for bx in (-8.0, 0.0, 8.0):
            braces.append(gm.translate(gm.rotate_y(gm.box(0.55, 10.6, 3.6), 0.78), (bx, 0.0, gz + 1.4)))
            braces.append(gm.translate(gm.rotate_y(gm.box(0.55, 10.6, 3.6), -0.78), (bx, 0.0, gz + 1.4)))
        b.attach(f"ocbc_transfer_truss_{idx}", gm.merge(gap, *braces), dark, level=4, semantic_class="wall")
    # Deep horizontal precast granite spandrel ledges creating the famous 'Calculator' button grid
    spandrels = []
    for st in b.storeys:
        if st.role in ("shaft", "crown"):
            spandrels.append(gm.translate(gm.box(28.6, 14.3, 0.58), (0.0, 0.0, st.floor_z + 0.3)))
    b.attach("ocbc_waffle_spandrels", gm.merge(*spandrels), granite, level=4, semantic_class="cornice")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["sandstone"])
    add_semicircular_cores_and_waffle_grid(b)
    add_curtain_wall_system(
        b,
        storeys=[s for s in b.storeys if s.role in ("shaft", "crown")],
        sides=("front", "back"),
        mullion_spacing=2.2,
        fin_depth=0.48,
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
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.6, depth=2.6)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(14)
    ctx.expect_articulated(min_count=4)
    ctx.expect_part_pattern("ocbc_end_core", min_count=2)
    return ctx.report()
