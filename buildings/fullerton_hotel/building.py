"""The Fullerton Hotel Singapore — Monumental Palladian Landmark & Fullerton Lighthouse."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters, shape_baluster

HERE = Path(__file__).parent


def add_doric_colonnade_and_lighthouse(b: Building) -> None:
    """Giant-order fluted Doric colonnade, riverfront pediment, rooftop balustrade, atrium vault & historic Lighthouse."""
    stone = SG_MATERIALS["limestone"]
    copper = SG_MATERIALS["copper_patina"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    z0 = b.storeys[1].floor_z
    z1 = b.storeys[-2].ceiling_z
    col_h = z1 - z0
    for side, count in (("front", 13), ("back", 13), ("right", 7), ("left", 7)):
        edge = b.storeys[1].primary_edge(side)
        cols = []
        for i in range(count):
            u = 0.03 + 0.94 * (i / max(1, count - 1))
            sl = wall_slot(b.storeys[1], side, u, z0, 0.95, col_h, "doric", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(1.08, 1.08, 0.58), (0, 0.72, 0.29)),
                gm.translate(gm.frustum(0.43, 0.36, col_h - 1.18, sections=14, center=False), (0, 0.72, 0.58)),
                gm.translate(gm.box(1.12, 1.12, 0.56), (0, 0.72, col_h - 0.28)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"doric_colonnade_{side}", gm.merge(*cols), stone, level=4, semantic_class="column_arch")

    # Grand riverfront pediment + continuous rooftop classical balustrade
    z_roof = b.storeys[-1].ceiling_z
    sl = wall_slot(b.storeys[-1], "front", 0.5, z_roof, 16.5, 4.0, "pediment")
    ped = gm.rotate_x(gm.extrude([(-8.2, 0.0), (8.2, 0.0), (0.0, 3.8)], 1.4, center=True), 1.5708)
    b.attach("fullerton_pediment", place_into(sl, gm.translate(ped, (0, 0.65, 0.1))), stone, level=4, semantic_class="cornice")

    rsl = roof_slot(b)
    cx, cy, rz = rsl.center
    # Rooftop classical parapet balustrade around perimeter
    parapets = [
        gm.translate(gm.box(44.2, 0.65, 1.35), (cx, cy - 11.7, rz + 0.68)),
        gm.translate(gm.box(44.2, 0.65, 1.35), (cx, cy + 11.7, rz + 0.68)),
        gm.translate(gm.box(0.65, 24.0, 1.35), (cx - 21.7, cy, rz + 0.68)),
        gm.translate(gm.box(0.65, 24.0, 1.35), (cx + 21.7, cy, rz + 0.68)),
    ]
    b.attach("fullerton_roof_balustrade", gm.merge(*parapets), stone, level=4, semantic_class="parapet")

    # Glazed barrel-vaulted central atrium skylight roof
    vault = gm.rotate_y(gm.cylinder(5.2, 22.0, sections=18, center=True), 1.5708)
    b.attach("fullerton_atrium_vault", gm.translate(vault, (cx, cy, rz + 0.4)), glass, level=4, semantic_class="roof")

    # Historic octagonal Fullerton Lighthouse cupola overlooking Marina Bay
    lh_drum = gm.translate(gm.cylinder(3.4, 3.8, sections=8, center=False), (cx, cy - 5.2, rz))
    lh_lantern = gm.translate(gm.cylinder(2.2, 2.2, sections=8, center=False), (cx, cy - 5.2, rz + 3.8))
    lh_dome = gm.translate(gm.dome(2.4, 2.8, sections=16, rings=8), (cx, cy - 5.2, rz + 6.0))
    b.attach("fullerton_lighthouse_drum", lh_drum, stone, level=4, semantic_class="roof")
    b.attach("fullerton_lighthouse_glass", lh_lantern, glass, level=5, semantic_class="window")
    b.attach("fullerton_lighthouse_cupola", lh_dome, copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    b.storeys[0].set_wall_material(SG_MATERIALS["granite_base"])
    for st in b.storeys[1:]:
        st.set_wall_material(SG_MATERIALS["limestone"])
    add_doric_colonnade_and_lighthouse(b)
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="front", bays=11, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"])
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="right", bays=6, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.76, height=0.68, bracket_count=18, material=SG_MATERIALS["limestone"])
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.035, 0.2, 1.4, 3.4, "door")
        b.attach_movable(
            f"fullerton_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.12, 3.4), (-sgn * 0.7, 0.06, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(6)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("doric_colonnade")
    ctx.expect_part_pattern("fullerton_lighthouse")
    return ctx.report()
