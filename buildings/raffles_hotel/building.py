"""Raffles Hotel Singapore (Civic District, Neo-Renaissance Colonial)."""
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


def add_veranda_colonnade(b: Building) -> None:
    """Two-tier white colonial arched veranda with turned balustrades along the front facade."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys[1:]:
        edge = st.primary_edge("front")
        n_bays = 9
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, st.height, "veranda", edge=edge)
        b.attach(f"veranda_deck_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 2.4, 0.24), (0, 1.2, 0.12))), white, level=4, semantic_class="balcony", storey_index=st.index)
        cols = []
        for i in range(n_bays + 1):
            u = 0.02 + 0.96 * (i / n_bays)
            sl = wall_slot(st, "front", u, st.floor_z, 0.42, st.height - 0.2, "col", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(0.46, 0.46, 0.42), (0, 2.1, 0.21)),
                gm.translate(gm.cylinder(0.18, st.height - 0.75, sections=14, center=False), (0, 2.1, 0.42)),
                gm.translate(gm.box(0.48, 0.48, 0.25), (0, 2.1, st.height - 0.2)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"veranda_cols_s{st.index}", gm.merge(*cols), white, level=4, semantic_class="column_arch", storey_index=st.index)
        # Baluster rail
        bals = []
        for k in range(36):
            u = 0.03 + 0.94 * (k / 35.0)
            sl = wall_slot(st, "front", u, st.floor_z + 0.24, 0.12, 0.78, "bal", edge=edge)
            bals.append(place_into(sl, gm.translate(shape_baluster(sl, radius=0.04, sections=8), (0, 2.1, 0.0))))
        b.attach(f"veranda_balusters_s{st.index}", gm.merge(*bals), white, level=5, semantic_class="balcony", storey_index=st.index)
        b.attach(f"veranda_handrail_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 0.22, 0.12), (0, 2.1, 1.04))), white, level=4, semantic_class="balcony", storey_index=st.index)


def add_porte_cochere(b: Building) -> None:
    """Iconic cast-iron and white stucco porte-cochere driveway canopy."""
    st0 = b.storeys[0]
    sl = wall_slot(st0, "front", 0.5, st0.floor_z, 9.0, st0.height, "portico")
    dark = SG_MATERIALS["steel_dark"]
    white = SG_MATERIALS["colonial_white"]
    posts = [
        gm.translate(gm.cylinder(0.16, st0.height - 0.3, sections=12, center=False), (x, y, 0.0))
        for x in (-4.1, 4.1)
        for y in (2.8, 6.8)
    ]
    canopy = gm.translate(gm.box(9.4, 5.2, 0.36), (0, 4.8, st0.height - 0.2))
    ped_tri = [(-4.7, 0.0), (4.7, 0.0), (0.0, 2.1)]
    ped = gm.rotate_x(gm.extrude(ped_tri, 0.55, center=True), 1.5708)
    ped = gm.translate(ped, (0, 7.15, st0.height))
    b.attach("porte_cochere_posts", place_into(sl, gm.merge(*posts)), dark, level=4, semantic_class="column_arch", storey_index=0)
    b.attach("porte_cochere_canopy", place_into(sl, gm.merge(canopy, ped)), white, level=4, semantic_class="awning", storey_index=0)


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_five_foot_way(b, side="front", bays=9, arcade_depth=2.2, pier_material=SG_MATERIALS["colonial_white"])
    add_veranda_colonnade(b)
    add_porte_cochere(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=9, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="back", bays=7, with_fanlight=False, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="rear_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.55, bracket_count=16)
    add_pitched_terracotta_roof(b, pitch_height=3.2, eave_overhang=0.85, with_jack_roof=True)
    # Corner Neo-Renaissance turret pavilions on roof
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center
    for idx, sx in enumerate((-15.0, 15.0)):
        tur = gm.merge(
            gm.translate(gm.box(4.8, 4.8, 2.4), (cx + sx, cy - 6.2, z0 + 1.2)),
            gm.translate(gm.pyramid(5.2, 5.2, 2.6, top_scale=0.15), (cx + sx, cy - 6.2, z0 + 2.4)),
        )
        b.attach(f"corner_pavilion_{idx}", tur, SG_MATERIALS["terracotta_tile"], level=4, semantic_class="roof")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("porte_cochere")
    return ctx.report()
