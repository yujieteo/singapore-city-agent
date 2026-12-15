"""National Gallery Singapore — Former Supreme Court (Civic District)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_corinthian_portico(b: Building) -> None:
    """Monumental 8-column Corinthian portico and triangular tympanum pediment."""
    stone = SG_MATERIALS["limestone"]
    granite = SG_MATERIALS["granite_base"]
    z_top = b.storeys[-1].ceiling_z
    sl = wall_slot(b.storeys[0], "front", 0.5, 0.0, 18.0, z_top, "portico")
    # Grand stepped podium stairs
    steps = [gm.translate(gm.box(19.0 - k * 0.5, 5.2 - k * 0.45, 0.35), (0, 2.6, 0.175 + k * 0.35)) for k in range(5)]
    b.attach("portico_steps", place_into(sl, gm.merge(*steps)), granite, level=4, semantic_class="slab", storey_index=0)
    # 8 giant-order Corinthian columns
    col_h = z_top - 2.6
    cols = []
    for i in range(8):
        x = -7.7 + i * (15.4 / 7.0)
        col = gm.merge(
            gm.translate(gm.box(1.15, 1.15, 0.65), (x, 4.2, 1.75 + 0.325)),
            gm.translate(gm.frustum(0.46, 0.39, col_h - 1.5, sections=16, center=False), (x, 4.2, 2.4)),
            gm.translate(gm.frustum(0.42, 0.64, 0.95, sections=16, center=False), (x, 4.2, 2.4 + col_h - 1.5)),
        )
        cols.append(col)
    b.attach("corinthian_columns", place_into(sl, gm.merge(*cols)), stone, level=4, semantic_class="column_arch")
    # Entablature + triangular pediment with recessed tympanum relief
    ent = gm.translate(gm.box(18.6, 5.0, 1.35), (0, 2.4, z_top - 0.4))
    ped_tri = [(-9.5, 0.0), (9.5, 0.0), (0.0, 4.4)]
    ped = gm.rotate_x(gm.extrude(ped_tri, 4.6, center=True), 1.5708)
    ped = gm.translate(ped, (0, 2.4, z_top + 0.25))
    b.attach("portico_pediment", place_into(sl, gm.merge(ent, ped)), stone, level=4, semantic_class="cornice")
    # Operable grand bronze entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.036, 1.75, 1.5, 3.6, "door")
        leaf = gm.translate(gm.box(1.5, 0.14, 3.6), (-sgn * 0.75, 0.08, 1.8))
        b.attach_movable(
            f"supreme_court_door_{idx}",
            place_into(dsl, leaf),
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


def add_rotunda_dome(b: Building) -> None:
    """Iconic green copper-patina rotunda dome on colonnaded drum with lantern cupola."""
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center
    stone = SG_MATERIALS["limestone"]
    copper = SG_MATERIALS["copper_patina"]
    # Square attic plinth + cylindrical drum with ring of pilasters
    plinth = gm.translate(gm.box(15.5, 15.5, 2.8), (cx, cy, z0 + 1.4))
    drum = gm.translate(gm.cylinder(6.6, 4.8, sections=24, center=False), (cx, cy, z0 + 2.8))
    drum_cols = gm.radial_array(gm.translate(gm.cylinder(0.28, 4.6, sections=10, center=False), (6.85, 0, z0 + 2.9)), 16, point=(cx, cy, 0))
    drum_cols = gm.translate(drum_cols, (cx, cy, 0)) if abs(cx) > 1e-4 or abs(cy) > 1e-4 else drum_cols
    b.attach("rotunda_drum", gm.merge(plinth, drum, drum_cols), stone, level=4, semantic_class="roof")
    # Ribbed copper dome + lantern cupola
    dome = gm.translate(gm.dome(6.7, 6.4, sections=28, rings=14), (cx, cy, z0 + 7.5))
    lantern = gm.merge(
        gm.translate(gm.cylinder(1.5, 2.0, sections=16, center=False), (cx, cy, z0 + 13.7)),
        gm.translate(gm.dome(1.55, 1.6, sections=16, rings=8), (cx, cy, z0 + 15.7)),
    )
    b.attach("rotunda_copper_dome", gm.merge(dome, lantern), copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    b.storeys[0].set_wall_material(SG_MATERIALS["granite_base"])
    for st in b.storeys[1:]:
        st.set_wall_material(SG_MATERIALS["limestone"])
    add_corinthian_portico(b)
    add_rotunda_dome(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=9, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="right", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="east_win")
    add_louvered_shutters(b, storeys=b.storeys[1:], side="left", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="west_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.65, height=0.62, bracket_count=18, material=SG_MATERIALS["limestone"])
    b.add_elevator(xy=(0.0, 4.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(4)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("rotunda_copper_dome")
    ctx.expect_part_pattern("corinthian_columns")
    return ctx.report()
