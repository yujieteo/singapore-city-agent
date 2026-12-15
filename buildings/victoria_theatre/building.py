"""Victoria Theatre & Concert Hall (Civic District, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_louvered_shutters, add_pitched_terracotta_roof,
)

HERE = Path(__file__).parent


def add_palladian_porticos(b: Building) -> None:
    """Matching fluted Corinthian porticos & triangular pediments on both Theatre & Concert Hall."""
    white = SG_MATERIALS["colonial_white"]
    granite = SG_MATERIALS["granite_base"]
    for zn in ("west_hall", "east_hall"):
        sts = b.storeys_by_zone(zn)
        z_top = sts[-1].ceiling_z
        sl = wall_slot(sts[0], "front", 0.5, 0.0, 12.0, z_top, f"{zn}_portico")
        steps = [gm.translate(gm.box(12.4 - k * 0.4, 3.8 - k * 0.4, 0.28), (0, 1.9, 0.14 + k * 0.28)) for k in range(4)]
        cols = []
        for i in range(6):
            x = -5.0 + i * 2.0
            cols.append(gm.merge(
                gm.translate(gm.box(0.72, 0.72, 0.48), (x, 3.1, 1.12 + 0.24)),
                gm.translate(gm.frustum(0.30, 0.26, z_top - 2.3, sections=12, center=False), (x, 3.1, 1.60)),
                gm.translate(gm.box(0.76, 0.76, 0.45), (x, 3.1, z_top - 0.55)),
            ))
        ent = gm.translate(gm.box(12.2, 3.6, 0.95), (0, 1.8, z_top - 0.15))
        ped = gm.rotate_x(gm.extrude([(-6.2, 0.0), (6.2, 0.0), (0.0, 2.8)], 3.4, center=True), 1.5708)
        b.attach(f"{zn}_portico_steps", place_into(sl, gm.merge(*steps)), granite, level=4, semantic_class="slab")
        b.attach(f"{zn}_portico_cols", place_into(sl, gm.merge(*cols, ent, gm.translate(ped, (0, 1.8, z_top + 0.30)))), white, level=4, semantic_class="column_arch")
    # Connecting classical colonnade bridge between the two halls behind the Clock Tower
    b.attach("victoria_central_bridge", gm.translate(gm.box(10.0, 11.0, 13.5), (0.0, 2.8, 6.75)), white, level=4, semantic_class="wall")


def add_clock_tower_crown(b: Building) -> None:
    """Soaring 54 m Victoria Clock Tower: corner pilasters, 4 golden clock dials, arched belfry & copper cupola."""
    rsl = roof_slot(b, zone_name="clock_tower")
    cx, cy, z0 = rsl.center
    white = SG_MATERIALS["colonial_white"]
    gold = SG_MATERIALS["gold_dome"]
    copper = SG_MATERIALS["copper_patina"]
    dark = SG_MATERIALS["steel_dark"]

    # Expressive classical corner pilasters + mid-shaft cornice bands up the tower
    pils = [
        gm.translate(gm.box(0.85, 0.85, z0), (cx + dx, cy + dy, z0 * 0.5))
        for dx in (-4.4, 4.4)
        for dy in (-4.4, 4.4)
    ]
    bands = [gm.translate(gm.box(9.8, 9.8, 0.45), (cx, cy, bz)) for bz in (15.6, 22.0, 28.4)]
    b.attach("clock_tower_pilasters", gm.merge(*pils, *bands), white, level=4, semantic_class="column_arch")

    st_top = b.storeys_by_zone("clock_tower")[-1]
    for side in ("front", "right", "back", "left"):
        sl = wall_slot(st_top, side, 0.5, st_top.floor_z + st_top.height * 0.5, 3.2, 3.2, "clock")
        ring = gm.rotate_x(gm.cylinder(1.65, 0.24, sections=24), 1.5708)
        face = gm.rotate_x(gm.cylinder(1.42, 0.28, sections=24), 1.5708)
        hand1 = gm.translate(gm.box(0.14, 0.34, 1.12), (0, 0.06, 0.38))
        hand2 = gm.translate(gm.rotate_y(gm.box(0.12, 0.34, 0.82), 1.1), (0.32, 0.06, 0.14))
        b.attach(f"clock_ring_{side}", place_into(sl, ring), gold, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_face_{side}", place_into(sl, face), white, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_hand_{side}", place_into(sl, gm.merge(hand1, hand2)), dark, level=5, semantic_class="sign", storey_index=st_top.index)

    belfry_cols = [
        gm.translate(gm.cylinder(0.32, 4.0, sections=12, center=False), (cx + dx, cy + dy, z0))
        for dx in (-2.7, 0.0, 2.7)
        for dy in (-2.7, 2.7)
        if not (dx == 0.0 and dy == 0.0)
    ]
    belfry_cap = gm.translate(gm.box(6.8, 6.8, 0.60), (cx, cy, z0 + 4.25))
    cupola = gm.translate(gm.dome(3.1, 3.6, sections=22, rings=10), (cx, cy, z0 + 4.5))
    spire = gm.translate(gm.cone(0.34, 4.2, sections=12), (cx, cy, z0 + 8.0))
    b.attach("belfry_structure", gm.merge(*belfry_cols, belfry_cap), white, level=4, semantic_class="column_arch")
    b.attach("belfry_cupola", gm.merge(cupola, spire), copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    for zn in ("west_hall", "east_hall"):
        sts = b.storeys_by_zone(zn)
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.52, bracket_count=10, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.9, eave_overhang=0.55, with_jack_roof=False, roof_material=SG_MATERIALS["roof_slate"], name_prefix=f"{zn}_roof")
    add_palladian_porticos(b)
    add_bracketed_cornice(b, storey=b.storeys_by_zone("clock_tower")[-1], side="all", projection=0.58, bracket_count=8, name_prefix="tower_cornice")
    add_clock_tower_crown(b)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(13)
    ctx.expect_articulated(min_count=16)
    ctx.expect_part_pattern("clock_face")
    ctx.expect_part_pattern("belfry_cupola")
    return ctx.report()
