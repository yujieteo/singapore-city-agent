"""The Fullerton Hotel Singapore (Marina Bay / Singapore River)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters, shape_baluster

HERE = Path(__file__).parent


def add_doric_colonnade(b: Building) -> None:
    """Giant-order fluted Doric colonnade wrapping the upper shaft storeys."""
    stone = SG_MATERIALS["limestone"]
    z0 = b.storeys[1].floor_z
    z1 = b.storeys[-2].ceiling_z
    col_h = z1 - z0
    for side, count in (("front", 11), ("back", 11), ("right", 7), ("left", 7)):
        edge = b.storeys[1].primary_edge(side)
        cols = []
        for i in range(count):
            u = 0.04 + 0.92 * (i / max(1, count - 1))
            sl = wall_slot(b.storeys[1], side, u, z0, 0.95, col_h, "doric", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(1.05, 1.05, 0.55), (0, 0.65, 0.275)),
                gm.translate(gm.frustum(0.42, 0.36, col_h - 1.15, sections=14, center=False), (0, 0.65, 0.55)),
                gm.translate(gm.box(1.08, 1.08, 0.55), (0, 0.65, col_h - 0.30)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"doric_colonnade_{side}", gm.merge(*cols), stone, level=4, semantic_class="column_arch")
    # Grand riverfront pediment over central 5 bays
    sl = wall_slot(b.storeys[-1], "front", 0.5, b.storeys[-1].ceiling_z, 15.0, 3.6, "pediment")
    ped = gm.rotate_x(gm.extrude([(-7.5, 0.0), (7.5, 0.0), (0.0, 3.4)], 1.2, center=True), 1.5708)
    b.attach("fullerton_pediment", place_into(sl, gm.translate(ped, (0, 0.55, 0.1))), stone, level=4, semantic_class="cornice")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    b.storeys[0].set_wall_material(SG_MATERIALS["granite_base"])
    for st in b.storeys[1:]:
        st.set_wall_material(SG_MATERIALS["limestone"])
    add_doric_colonnade(b)
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="front", bays=10, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"])
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="right", bays=6, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.72, height=0.68, bracket_count=18, material=SG_MATERIALS["limestone"])
    # Revolving / grand entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.035, 0.2, 1.4, 3.4, "door")
        b.attach_movable(
            f"fullerton_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.12, 3.4), (-sgn * 0.7, 0.06, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(6)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("doric_colonnade")
    return ctx.report()
