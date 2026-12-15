"""The Pinnacle@Duxton — 5 Slender Linked Towers & Dual Undulating L26/L50 Skybridges."""
from __future__ import annotations
import math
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


def add_circuit_board_bays_and_skybridges(b: Building) -> None:
    """ARC Studio's staggered 'circuit-board' bay-window pixels + dual undulating L26 & L50 landscaped skybridges."""
    concrete = SG_MATERIALS["colonial_white"]
    dark = SG_MATERIALS["steel_dark"]
    terra = SG_MATERIALS["hdb_terracotta_band"]
    foliage = SG_MATERIALS["foliage_green"]
    track = SG_MATERIALS["track_red"]

    # Staggered protruding "circuit-board" bay-window boxes on all 5 slender towers
    bays = []
    for ti, tx in enumerate((-24.0, -12.0, 0.0, 12.0, 24.0)):
        for lvl in range(2, 15):
            if (ti + lvl) % 2 == 0:
                bx = tx + (-2.1 if (lvl % 3 == 0) else 2.1)
                bays.append(gm.translate(gm.box(3.4, 1.3, 2.6), (bx, -6.1, 4.8 + lvl * 3.3)))
            if (ti + lvl) % 3 == 1:
                bays.append(gm.translate(gm.box(3.6, 1.1, 2.5), (tx, 6.0, 4.8 + lvl * 3.3)))
    b.attach("duxton_circuit_bays", gm.merge(*bays), concrete, level=4, semantic_class="balcony")

    # Two continuous undulating skybridges (L26 mid-level & L50 rooftop crown) with jogging track & sky-trees
    for label, z_br in (("mid_26f", 28.0), ("crown_50f", 54.4)):
        segs = []
        rails = []
        tracks = []
        trees = []
        for s in range(12):
            x = -27.5 + s * 5.0
            dy = 1.6 * math.sin(s * 0.72)
            segs.append(gm.translate(gm.box(5.3, 9.8, 1.45), (x, dy, z_br + 0.72)))
            rails.append(gm.translate(gm.box(5.3, 0.16, 1.25), (x, dy - 4.8, z_br + 2.0)))
            rails.append(gm.translate(gm.box(5.3, 0.16, 1.25), (x, dy + 4.8, z_br + 2.0)))
            tracks.append(gm.translate(gm.box(5.2, 2.2, 0.12), (x, dy - 2.2, z_br + 1.50)))
            if s % 2 == 1:
                trees.append(gm.translate(gm.scale(gm.icosphere(1.65, subdivisions=1), (1.0, 1.0, 0.55)), (x, dy + 2.0, z_br + 2.9)))
        b.attach(f"skybridge_deck_{label}", gm.merge(*segs), concrete, level=4, semantic_class="balcony")
        b.attach(f"skybridge_rail_{label}", gm.merge(*rails), dark, level=4, semantic_class="balcony")
        b.attach(f"skybridge_track_{label}", gm.merge(*tracks), track, level=5, semantic_class="slab")
        b.attach(f"skybridge_garden_{label}", gm.merge(*trees), foliage, level=5, semantic_class="ornament")

    # Iconic sculpted white rooftop shade fins along L50 crown
    fins = [gm.translate(gm.box(1.4, 8.8, 3.6), (fx, 0.0, 56.6)) for fx in (-24.0, -12.0, 0.0, 12.0, 24.0)]
    b.attach("duxton_crown_fins", gm.merge(*fins), terra, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_hdb_void_deck(b, column_spacing=4.2, column_size=0.52, lobby_width=3.6, accent_material=SG_MATERIALS["hdb_terracotta_band"])
    for zn in ("tower_a", "tower_b", "tower_c", "tower_d", "tower_e"):
        sts = b.storeys_by_zone(zn)
        sts[0].set_open_void_deck(True)
        add_curtain_wall_system(b, storeys=sts[1::2], sides=("front", "back"), mullion_spacing=2.6, fin_depth=0.30, glass_material=SG_MATERIALS["glass_curtain_emerald"], mullion_material=SG_MATERIALS["steel_dark"], name_prefix=f"{zn}_cw")
        add_tropical_sunshade(b, storeys=sts[3::4], side="front", bays=2, projection=0.80, material=SG_MATERIALS["hdb_terracotta_band"], name_prefix=f"{zn}_hood")
        add_ac_ledge(b, storeys=sts[3::5], side="back", u_positions=(0.35, 0.65), name_prefix=f"{zn}_ac")
    add_circuit_board_bays_and_skybridges(b)
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(80)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("skybridge_deck", min_count=2)
    ctx.expect_part_pattern("duxton_circuit_bays")
    return ctx.report()
