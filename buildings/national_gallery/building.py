"""National Gallery Singapore — Former Supreme Court + City Hall + studioMilou Golden Canopy."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_supreme_court_portico_and_dome(b: Building) -> None:
    """Former Supreme Court: 8-column Corinthian portico, pediment & green copper rotunda dome."""
    stone = SG_MATERIALS["limestone"]
    granite = SG_MATERIALS["granite_base"]
    copper = SG_MATERIALS["copper_patina"]
    sts = b.storeys_by_zone("supreme_court")
    z_top = sts[-1].ceiling_z
    sl = wall_slot(sts[0], "front", 0.5, 0.0, 17.5, z_top, "portico")

    steps = [gm.translate(gm.box(18.5 - k * 0.45, 5.0 - k * 0.42, 0.34), (0, 2.5, 0.17 + k * 0.34)) for k in range(5)]
    b.attach("portico_steps", place_into(sl, gm.merge(*steps)), granite, level=4, semantic_class="slab", storey_index=sts[0].index)

    col_h = z_top - 2.4
    cols = []
    for i in range(8):
        x = -7.3 + i * (14.6 / 7.0)
        cols.append(gm.merge(
            gm.translate(gm.box(1.10, 1.10, 0.62), (x, 4.1, 1.7 + 0.31)),
            gm.translate(gm.frustum(0.44, 0.38, col_h - 1.4, sections=14, center=False), (x, 4.1, 2.32)),
            gm.translate(gm.frustum(0.40, 0.62, 0.90, sections=14, center=False), (x, 4.1, 2.32 + col_h - 1.4)),
        ))
    b.attach("corinthian_columns", place_into(sl, gm.merge(*cols)), stone, level=4, semantic_class="column_arch")

    ent = gm.translate(gm.box(18.0, 4.8, 1.35), (0, 2.3, z_top - 0.4))
    ped = gm.rotate_x(gm.extrude([(-9.2, 0.0), (9.2, 0.0), (0.0, 4.2)], 4.4, center=True), 1.5708)
    b.attach("portico_pediment", place_into(sl, gm.merge(ent, gm.translate(ped, (0, 2.3, z_top + 0.25)))), stone, level=4, semantic_class="cornice")

    # Iconic green copper-patina Rotunda Dome & cupola lantern
    rsl = roof_slot(b, zone_name="supreme_court")
    cx, cy, z0 = rsl.center
    plinth = gm.translate(gm.box(15.2, 15.2, 2.8), (cx, cy, z0 + 1.4))
    drum = gm.translate(gm.cylinder(6.4, 4.8, sections=24, center=False), (cx, cy, z0 + 2.8))
    drum_cols = []
    import math
    for k in range(16):
        a = 2.0 * math.pi * k / 16.0
        drum_cols.append(gm.translate(gm.cylinder(0.26, 4.6, sections=8, center=False), (cx + 6.65 * math.cos(a), cy + 6.65 * math.sin(a), z0 + 2.9)))
    b.attach("rotunda_drum", gm.merge(plinth, drum, *drum_cols), stone, level=4, semantic_class="roof")
    dome = gm.translate(gm.dome(6.5, 6.4, sections=28, rings=14), (cx, cy, z0 + 7.5))
    lantern = gm.merge(
        gm.translate(gm.cylinder(1.45, 2.0, sections=14, center=False), (cx, cy, z0 + 13.7)),
        gm.translate(gm.dome(1.5, 1.55, sections=14, rings=8), (cx, cy, z0 + 15.7)),
    )
    b.attach("rotunda_copper_dome", gm.merge(dome, lantern), copper, level=4, semantic_class="roof")

    # Operable grand bronze Supreme Court entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(sts[0], "front", 0.5 + sgn * 0.045, 1.7, 1.45, 3.6, "door")
        leaf = gm.translate(gm.box(1.45, 0.14, 3.6), (-sgn * 0.725, 0.08, 1.8))
        b.attach_movable(
            f"supreme_court_door_{idx}", place_into(dsl, leaf), SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=sts[0].index,
        )


def add_city_hall_colonnade_and_golden_canopy(b: Building) -> None:
    """Former City Hall 18-column Padang colonnade + studioMilou draped golden filigree rooftop canopy."""
    stone = SG_MATERIALS["limestone"]
    granite = SG_MATERIALS["granite_base"]
    gold = SG_MATERIALS["gold_filigree"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    sts = b.storeys_by_zone("city_hall")
    z_top = sts[-1].ceiling_z
    sl = wall_slot(sts[0], "front", 0.5, 0.0, 31.0, z_top, "city_hall_portico")

    # Monumental full-width ceremonial granite steps facing the Padang
    ch_steps = [gm.translate(gm.box(31.5 - k * 0.35, 5.2 - k * 0.45, 0.34), (0, 2.6, 0.17 + k * 0.34)) for k in range(6)]
    b.attach("city_hall_grand_steps", place_into(sl, gm.merge(*ch_steps)), granite, level=4, semantic_class="slab", storey_index=sts[0].index)

    # Iconic 18 giant-order Corinthian columns across City Hall facade
    col_h = z_top - 2.8
    cols = []
    for i in range(18):
        x = -14.4 + i * (28.8 / 17.0)
        cols.append(gm.merge(
            gm.translate(gm.box(0.86, 0.86, 0.55), (x, 3.6, 2.04 + 0.275)),
            gm.translate(gm.frustum(0.36, 0.31, col_h - 1.2, sections=10, center=False), (x, 3.6, 2.58)),
            gm.translate(gm.frustum(0.33, 0.50, 0.72, sections=10, center=False), (x, 3.6, 2.58 + col_h - 1.2)),
        ))
    b.attach("city_hall_18_columns", place_into(sl, gm.merge(*cols)), stone, level=4, semantic_class="column_arch")
    b.attach("city_hall_entablature", place_into(sl, gm.translate(gm.box(31.6, 4.2, 1.45), (0, 2.0, z_top - 0.35))), stone, level=4, semantic_class="cornice")

    # studioMilou's dramatic draped golden filigree canopy uniting Supreme Court & City Hall over the Padang Atrium
    canopy_z = z_top + 2.4
    # Branching sculptural golden tree-columns inside the central gap (x = -1.5..+0.5)
    tree_cols = []
    for ty in (-9.0, -3.0, 3.0, 9.0):
        tree_cols.append(gm.translate(gm.cylinder(0.42, canopy_z, sections=10, center=False), (-1.0, ty, 0.0)))
        tree_cols.append(gm.translate(gm.frustum(0.45, 2.4, 3.8, sections=10, center=False), (-1.0, ty, canopy_z - 3.8)))
    b.attach("gallery_tree_columns", gm.merge(*tree_cols), gold, level=4, semantic_class="column_arch")
    # Draped undulating golden filigree aluminum veil + skylight glass roof + skybridge link
    veil_strips = []
    for k in range(12):
        vx = -6.5 + k * 2.2
        vz = canopy_z + (0.65 if k in (2, 3, 4, 8, 9) else 0.0)
        veil_strips.append(gm.translate(gm.box(2.05, 26.5, 0.38), (vx, 0.0, vz)))
    b.attach("gallery_golden_filigree_canopy", gm.merge(*veil_strips), gold, level=4, semantic_class="roof")
    b.attach("gallery_atrium_skylight", gm.translate(gm.box(26.0, 25.0, 0.18), (6.0, 0.0, canopy_z - 0.35)), glass, level=4, semantic_class="window")
    b.attach("gallery_skybridge", gm.translate(gm.box(5.6, 4.2, 0.65), (-1.0, 0.0, 12.2)), gold, level=4, semantic_class="balcony")
    # Rooftop reflection pool on City Hall roof deck
    b.attach("gallery_rooftop_pool", gm.translate(gm.box(14.0, 8.0, 0.25), (17.0, -2.0, z_top + 0.14)), SG_MATERIALS["pool_azure"], level=5, semantic_class="window")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for zn in ("supreme_court", "city_hall"):
        sts = b.storeys_by_zone(zn)
        sts[0].set_wall_material(SG_MATERIALS["granite_base"])
        for st in sts[1:]:
            st.set_wall_material(SG_MATERIALS["limestone"])
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=7, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.62, height=0.58, bracket_count=14, material=SG_MATERIALS["limestone"], name_prefix=f"{zn}_cornice")
    add_supreme_court_portico_and_dome(b)
    add_city_hall_colonnade_and_golden_canopy(b)
    b.add_elevator(xy=(-18.0, 4.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(8)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("rotunda_copper_dome")
    ctx.expect_part_pattern("corinthian_columns")
    ctx.expect_part_pattern("gallery_golden_filigree_canopy")
    return ctx.report()
