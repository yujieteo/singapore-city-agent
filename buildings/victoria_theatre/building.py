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


def add_clock_tower_crown(b: Building) -> None:
    """Four-sided Victoria Clock Tower dials, open belfry cupola, and spire."""
    rsl = roof_slot(b, zone_name="clock_tower")
    cx, cy, z0 = rsl.center
    white = SG_MATERIALS["colonial_white"]
    gold = SG_MATERIALS["gold_dome"]
    copper = SG_MATERIALS["copper_patina"]
    dark = SG_MATERIALS["steel_dark"]

    # Four clock faces on the crown storey
    st_top = b.storeys_by_zone("clock_tower")[-1]
    for side in ("front", "right", "back", "left"):
        sl = wall_slot(st_top, side, 0.5, st_top.floor_z + st_top.height * 0.5, 3.0, 3.0, "clock")
        ring = gm.rotate_x(gm.cylinder(1.55, 0.22, sections=24), 1.5708)
        face = gm.rotate_x(gm.cylinder(1.35, 0.26, sections=24), 1.5708)
        hand = gm.translate(gm.box(0.14, 0.30, 1.05), (0, 0.05, 0.35))
        b.attach(f"clock_ring_{side}", place_into(sl, ring), gold, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_face_{side}", place_into(sl, face), white, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_hand_{side}", place_into(sl, hand), dark, level=5, semantic_class="sign", storey_index=st_top.index)

    # Open arched belfry pavilion + copper cupola + spire
    belfry_cols = [
        gm.translate(gm.cylinder(0.28, 3.6, sections=12, center=False), (cx + dx, cy + dy, z0))
        for dx in (-2.5, 2.5)
        for dy in (-2.5, 2.5)
    ]
    belfry_cap = gm.translate(gm.box(6.2, 6.2, 0.55), (cx, cy, z0 + 3.85))
    cupola = gm.translate(gm.dome(2.8, 3.2, sections=20, rings=10), (cx, cy, z0 + 4.1))
    spire = gm.translate(gm.cone(0.32, 3.4, sections=12), (cx, cy, z0 + 7.2))
    b.attach("belfry_structure", gm.merge(*belfry_cols, belfry_cap), white, level=4, semantic_class="column_arch")
    b.attach("belfry_cupola", gm.merge(cupola, spire), copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    for zn in ("west_hall", "east_hall"):
        sts = b.storeys_by_zone(zn)
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.5, bracket_count=10, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.8, eave_overhang=0.55, with_jack_roof=False, roof_material=SG_MATERIALS["roof_slate"], name_prefix=f"{zn}_roof")
    add_bracketed_cornice(b, storey=b.storeys_by_zone("clock_tower")[-1], side="all", projection=0.55, bracket_count=8, name_prefix="tower_cornice")
    add_clock_tower_crown(b)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(13)
    ctx.expect_articulated(min_count=16)
    ctx.expect_part_pattern("clock_face")
    ctx.expect_part_pattern("belfry_cupola")
    return ctx.report()
