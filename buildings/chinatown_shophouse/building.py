"""Pagoda Street Heritage Shophouse (Chinatown, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_five_foot_way, add_louvered_shutters,
    add_pitched_terracotta_roof, shape_baluster,
)

HERE = Path(__file__).parent


def add_shophouse_pilasters(b: Building) -> None:
    """Classical fluted Corinthian pilasters, ceramic majolica tile dados & curved gable parapets."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys[1:]:
        edge = st.primary_edge("front")
        for i in range(4):
            u = 0.03 + 0.94 * (i / 3.0)
            sl = wall_slot(st, "front", u, st.floor_z, 0.24, st.height, "pilaster", edge=edge)
            pil = gm.merge(
                gm.translate(gm.box(0.30, 0.16, 0.24), (0, 0.08, 0.12)),
                gm.translate(gm.box(0.20, 0.11, st.height - 0.48), (0, 0.055, st.height * 0.5)),
                gm.translate(gm.box(0.32, 0.18, 0.24), (0, 0.09, st.height - 0.12)),
            )
            b.attach(f"pilaster_s{st.index}_{i}", place_into(sl, pil), white, level=4, semantic_class="column_arch", storey_index=st.index)
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, 0.22, "stringcourse", edge=edge)
        b.attach(
            f"stringcourse_s{st.index}",
            place_into(fsl, gm.translate(gm.box(edge.length + 0.14, 0.20, 0.22), (0, 0.09, 0.11))),
            white, level=4, semantic_class="cornice", storey_index=st.index,
        )
        b.attach(
            f"dado_tile_s{st.index}",
            place_into(fsl, gm.translate(gm.box(edge.length - 0.3, 0.06, 0.62), (0, 0.035, 0.54))),
            SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st.index,
        )
    # Straits Eclectic curved parapet party-walls framing the clay roof
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center
    for idx, sx in enumerate((-3.08, 3.08)):
        pw = gm.translate(gm.box(0.26, 15.8, 0.95), (cx + sx, cy, z0 + 0.47))
        b.attach(f"party_wall_parapet_{idx}", pw, white, level=4, semantic_class="parapet")


def add_shophouse_balustrade(b: Building) -> None:
    """Second-storey front veranda balustrade with revolved Straits balusters."""
    st = b.storeys[1]
    edge = st.primary_edge("front")
    for k in range(12):
        u = 0.06 + 0.88 * (k / 11.0)
        sl = wall_slot(st, "front", u, st.floor_z + 0.16, 0.14, 0.72, "baluster", edge=edge)
        bal = gm.translate(shape_baluster(sl, radius=0.042, sections=10), (0, 1.55, 0.0))
        b.attach(f"baluster_front_{k}", place_into(sl, bal), SG_MATERIALS["colonial_white"], level=5, semantic_class="balcony", storey_index=st.index)
    rsl = wall_slot(st, "front", 0.5, st.floor_z + 0.90, edge.length, 0.12, "rail", edge=edge)
    b.attach(
        "balcony_coping",
        place_into(rsl, gm.translate(gm.box(edge.length, 0.22, 0.12), (0, 1.55, 0.06))),
        SG_MATERIALS["colonial_white"], level=4, semantic_class="balcony", storey_index=st.index,
    )


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["shophouse_teal"])
    add_five_foot_way(b, side="front", bays=3, arcade_depth=1.65, pier_material=SG_MATERIALS["colonial_white"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=3, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="back", bays=2, with_fanlight=False, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="rear_shutter")
    add_shophouse_pilasters(b)
    add_shophouse_balustrade(b)
    add_bracketed_cornice(b, storey=b.storeys[-1], side="front", projection=0.45, bracket_count=9)
    add_pitched_terracotta_roof(b, pitch_height=2.6, eave_overhang=0.55, with_jack_roof=True)
    sl = wall_slot(b.storeys[0], "front", 0.5, b.storeys[0].floor_z + 3.25, 2.4, 0.58, "sign")
    b.attach("heritage_signboard", place_into(sl, gm.translate(gm.box(2.4, 0.10, 0.58), (0, 1.72, 0.29))), SG_MATERIALS["sign_red"], level=5, semantic_class="sign", storey_index=0)
    b.attach("heritage_sign_frame", place_into(sl, gm.translate(gm.box(2.54, 0.06, 0.68), (0, 1.68, 0.29))), SG_MATERIALS["gold_dome"], level=5, semantic_class="ornament", storey_index=0)
    b.add_stairs(xy=(0.0, 2.4), width=1.1, run_length=2.8)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=18)
    ctx.expect_part_pattern("five_foot_way")
    ctx.expect_part_pattern("terracotta_roof")
    return ctx.report()
