"""Koon Seng Road Peranakan Shophouse Terrace (Joo Chiat / Katong, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_five_foot_way, add_louvered_shutters,
    add_pitched_terracotta_roof,
)

HERE = Path(__file__).parent


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    palettes = {
        "unit_left": (SG_MATERIALS["shophouse_ochre"], SG_MATERIALS["shutter_green"]),
        "unit_mid": (SG_MATERIALS["shophouse_pink"], SG_MATERIALS["shutter_blue"]),
        "unit_right": (SG_MATERIALS["shophouse_mint"], SG_MATERIALS["shutter_green"]),
    }
    for zn, (wall_mat, shut_mat) in palettes.items():
        sts = b.storeys_by_zone(zn)
        for st in sts:
            st.set_wall_material(wall_mat)
        # Per-unit five-foot way piers & shutters
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=3, with_fanlight=True, shutter_material=shut_mat, name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="front", projection=0.38, bracket_count=7, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.4, eave_overhang=0.42, with_jack_roof=True, name_prefix=f"{zn}_roof")
        # Ground-floor ceramic tile dado and five-foot way arcade per unit
        st0 = sts[0]
        edge = st0.primary_edge("front")
        for i in range(4):
            u = 0.04 + 0.92 * (i / 3.0)
            sl = wall_slot(st0, "front", u, st0.floor_z, 0.36, st0.height - 0.2, "pier", edge=edge)
            b.attach(f"{zn}_five_foot_pier_{i}", place_into(sl, gm.translate(gm.box(0.36, 0.36, st0.height - 0.2), (0, 1.55, (st0.height - 0.2) * 0.5))), SG_MATERIALS["colonial_white"], level=4, semantic_class="column_arch", storey_index=st0.index)
        fsl = wall_slot(st0, "front", 0.5, st0.floor_z, edge.length, st0.height, "arcade", edge=edge)
        b.attach(f"{zn}_five_foot_soffit", place_into(fsl, gm.translate(gm.box(edge.length, 1.85, 0.25), (0, 0.9, st0.height - 0.12))), SG_MATERIALS["colonial_white"], level=4, semantic_class="storefront", storey_index=st0.index)
        b.attach(f"{zn}_dado", place_into(fsl, gm.translate(gm.box(edge.length - 0.2, 0.08, 0.95), (0, 0.04, 0.55))), SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st0.index)
    # Add full operable pintu pagar doors on the first unit via five-foot way
    add_five_foot_way(b, side="front", bays=3, arcade_depth=1.55, name_prefix="left_five_foot_way")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(9)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("roof")
    return ctx.report()
