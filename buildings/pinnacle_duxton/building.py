"""The Pinnacle@Duxton (Tanjong Pagar / Duxton, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_ac_ledge, add_curtain_wall_system, add_hdb_void_deck, add_tropical_sunshade,
)

HERE = Path(__file__).parent


def add_duxton_skybridges(b: Building) -> None:
    """Iconic 26th-storey and 50th-storey cantilevered landscaped skybridges."""
    concrete = SG_MATERIALS["hdb_concrete"]
    dark = SG_MATERIALS["steel_dark"]
    foliage = SG_MATERIALS["foliage_green"]
    for label, z_br in (("mid_26f", 27.2), ("crown_50f", 52.8)):
        deck = gm.translate(gm.box(46.0, 9.5, 1.4), (0.0, 0.0, z_br + 0.7))
        rail_f = gm.translate(gm.box(46.0, 0.16, 1.25), (0.0, -4.65, z_br + 1.9))
        rail_b = gm.translate(gm.box(46.0, 0.16, 1.25), (0.0, 4.65, z_br + 1.9))
        b.attach(f"skybridge_deck_{label}", deck, concrete, level=4, semantic_class="balcony")
        b.attach(f"skybridge_rail_{label}", gm.merge(rail_f, rail_b), dark, level=4, semantic_class="balcony")
        # Sky-garden planter trees along bridge
        trees = [
            gm.translate(gm.scale(gm.icosphere(1.6, subdivisions=1), (1.0, 1.0, 0.6)), (x, 0.0, z_br + 2.5))
            for x in (-12.0, -8.2, 8.2, 12.0)
        ]
        b.attach(f"skybridge_garden_{label}", gm.merge(*trees), foliage, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_hdb_void_deck(b, column_spacing=4.2, column_size=0.55, lobby_width=3.8, accent_material=SG_MATERIALS["hdb_terracotta_band"])
    for zn in ("tower_a", "tower_b", "tower_c"):
        sts = b.storeys_by_zone(zn)
        sts[0].set_open_void_deck(True)
        add_curtain_wall_system(b, storeys=sts[1:], sides=("front", "back"), mullion_spacing=2.2, fin_depth=0.32, glass_material=SG_MATERIALS["glass_curtain_emerald"], mullion_material=SG_MATERIALS["steel_dark"], name_prefix=f"{zn}_cw")
        add_tropical_sunshade(b, storeys=sts[2::3], side="front", bays=3, projection=0.85, material=SG_MATERIALS["hdb_terracotta_band"], name_prefix=f"{zn}_hood")
        add_ac_ledge(b, storeys=sts[2::4], side="back", u_positions=(0.3, 0.7), name_prefix=f"{zn}_ac")
    add_duxton_skybridges(b)
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(48)
    ctx.expect_articulated(min_count=8)
    ctx.expect_part_pattern("skybridge_deck", min_count=2)
    return ctx.report()
