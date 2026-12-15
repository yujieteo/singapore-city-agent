"""Blk 201A Tampines St 21 — Classic Singapore HDB Slab Block (Tampines)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_ac_ledge, add_hdb_corridor, add_hdb_void_deck,
    add_rooftop_water_tank, add_tropical_sunshade,
)

HERE = Path(__file__).parent


def add_hdb_heartland_refinements(b: Building) -> None:
    """Oversized HDB gable block-number mural, brushed-steel void deck letterbox bank & stairwell vent louvres."""
    st = b.storeys[-2]
    sl = wall_slot(st, "right", 0.5, st.floor_z + 0.5, 4.4, 2.5, "sign")
    b.attach("hdb_block_plaque", place_into(sl, gm.translate(gm.box(4.4, 0.12, 2.5), (0, 0.08, 1.25))), SG_MATERIALS["hdb_blue_band"], level=5, semantic_class="sign", storey_index=st.index)
    # Void deck stainless-steel HDB letterbox bank & noticeboard
    b.attach("hdb_letterbox_bank", gm.translate(gm.box(3.4, 0.65, 2.0), (-5.2, -2.6, 1.0)), SG_MATERIALS["aluminum_silver"], level=5, semantic_class="storefront", storey_index=0)
    # Recessed stairwell ventilation slits on end wall
    for s in b.storeys[1:]:
        esl = wall_slot(s, "left", 0.5, s.floor_z + 0.4, 2.2, s.height - 0.8, "vent")
        b.attach(f"stair_louvre_s{s.index}", place_into(esl, gm.translate(gm.box(2.2, 0.18, s.height - 0.8), (0, 0.08, (s.height - 0.8) * 0.5))), SG_MATERIALS["hdb_terracotta_band"], level=4, semantic_class="window", storey_index=s.index)


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_hdb_void_deck(b, column_spacing=4.8, column_size=0.58, lobby_width=4.6, accent_material=SG_MATERIALS["hdb_blue_band"])
    add_hdb_corridor(
        b,
        storeys=b.storeys[1:],
        side="front",
        corridor_depth=1.55,
        units_per_floor=5,
        parapet_material=SG_MATERIALS["hdb_concrete"],
        accent_material=SG_MATERIALS["hdb_terracotta_band"],
    )
    add_tropical_sunshade(b, storeys=b.storeys[1:], side="back", bays=6, projection=0.68, material=SG_MATERIALS["hdb_blue_band"])
    add_ac_ledge(b, storeys=b.storeys[1:], side="back", u_positions=(0.18, 0.50, 0.82), width=1.8)
    add_rooftop_water_tank(b, tank_count=2, tank_radius=1.5, tank_height=2.8, with_solar=True)
    add_hdb_heartland_refinements(b)
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(12)
    ctx.expect_articulated(min_count=25)
    ctx.expect_part_pattern("void_deck_columns")
    ctx.expect_part_pattern("hdb_corridor_slab")
    ctx.expect_part_pattern("rooftop_tank_solar_pv")
    return ctx.report()
