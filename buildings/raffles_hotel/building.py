"""Raffles Hotel Singapore — U-Shaped Neo-Renaissance Colonial Palace & Palm Court."""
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
    """Two-tier white colonial arched verandas with turned balusters along the Main Block & Wings."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys_by_zone("main")[1:]:
        edge = st.primary_edge("front")
        n_bays = 10
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, st.height, "veranda", edge=edge)
        b.attach(f"veranda_deck_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 2.4, 0.24), (0, 1.2, 0.12))), white, level=4, semantic_class="balcony", storey_index=st.index)
        cols = []
        for i in range(n_bays + 1):
            u = 0.02 + 0.96 * (i / n_bays)
            sl = wall_slot(st, "front", u, st.floor_z, 0.44, st.height - 0.2, "col", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(0.48, 0.48, 0.42), (0, 2.1, 0.21)),
                gm.translate(gm.cylinder(0.18, st.height - 0.78, sections=14, center=False), (0, 2.1, 0.42)),
                gm.translate(gm.box(0.50, 0.50, 0.26), (0, 2.1, st.height - 0.2)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"veranda_cols_s{st.index}", gm.merge(*cols), white, level=4, semantic_class="column_arch", storey_index=st.index)
        bals = []
        for k in range(36):
            u = 0.03 + 0.94 * (k / 35.0)
            sl = wall_slot(st, "front", u, st.floor_z + 0.24, 0.12, 0.78, "bal", edge=edge)
            bals.append(place_into(sl, gm.translate(shape_baluster(sl, radius=0.04, sections=8), (0, 2.1, 0.0))))
        b.attach(f"veranda_balusters_s{st.index}", gm.merge(*bals), white, level=5, semantic_class="balcony", storey_index=st.index)
        b.attach(f"veranda_handrail_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 0.22, 0.12), (0, 2.1, 1.04))), white, level=4, semantic_class="balcony", storey_index=st.index)


def add_porte_cochere_and_palm_court(b: Building) -> None:
    """Iconic cast-iron porte-cochère, central Palladian pediment & landscaped Palm Court courtyard."""
    st0 = b.storeys_by_zone("main")[0]
    sl = wall_slot(st0, "front", 0.5, st0.floor_z, 10.0, st0.height, "portico")
    dark = SG_MATERIALS["steel_dark"]
    white = SG_MATERIALS["colonial_white"]
    posts = [
        gm.translate(gm.cylinder(0.16, st0.height - 0.3, sections=12, center=False), (x, y, 0.0))
        for x in (-4.4, 4.4)
        for y in (2.8, 7.2)
    ]
    canopy = gm.translate(gm.box(10.0, 5.4, 0.36), (0, 5.0, st0.height - 0.2))
    ped = gm.rotate_x(gm.extrude([(-5.0, 0.0), (5.0, 0.0), (0.0, 2.2)], 0.55, center=True), 1.5708)
    ped = gm.translate(ped, (0, 7.5, st0.height))
    b.attach("porte_cochere_posts", place_into(sl, gm.merge(*posts)), dark, level=4, semantic_class="column_arch", storey_index=0)
    b.attach("porte_cochere_canopy", place_into(sl, gm.merge(canopy, ped)), white, level=4, semantic_class="awning", storey_index=0)

    # Grand central rooftop Neo-Renaissance pediment above Main Block entrance
    rsl = roof_slot(b, zone_name="main")
    cx, cy, z0 = rsl.center
    main_ped = gm.rotate_x(gm.extrude([(-6.8, 0.0), (6.8, 0.0), (0.0, 3.2)], 1.2, center=True), 1.5708)
    b.attach("raffles_central_pediment", gm.translate(main_ped, (cx, cy - 6.8, z0 + 0.1)), white, level=4, semantic_class="cornice")

    # Iconic Palm Court garden framed by the U-shaped wings (lawn, central Victorian fountain & Traveller's Palms)
    b.attach("palm_court_lawn", gm.translate(gm.box(19.5, 14.5, 0.14), (0.0, 6.2, 0.07)), SG_MATERIALS["stadium_turf"], level=4, semantic_class="slab")
    b.attach("palm_court_paths", gm.merge(
        gm.translate(gm.box(19.8, 2.0, 0.18), (0.0, 6.2, 0.09)),
        gm.translate(gm.box(2.0, 14.8, 0.18), (0.0, 6.2, 0.09)),
    ), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")
    fountain_base = gm.merge(
        gm.translate(gm.cylinder(2.2, 0.65, sections=20, center=False), (0.0, 6.2, 0.12)),
        gm.translate(gm.cylinder(0.45, 2.1, sections=12, center=False), (0.0, 6.2, 0.5)),
        gm.translate(gm.cylinder(1.1, 0.25, sections=16, center=False), (0.0, 6.2, 2.0)),
    )
    b.attach("palm_court_fountain", fountain_base, white, level=5, semantic_class="ornament")
    b.attach("palm_court_water", gm.translate(gm.cylinder(1.9, 0.58, sections=20, center=False), (0.0, 6.2, 0.22)), SG_MATERIALS["pool_azure"], level=5, semantic_class="window")
    palms = []
    trunks = []
    for px, py in ((-6.8, 2.4), (6.8, 2.4), (-6.8, 10.0), (6.8, 10.0), (-6.8, 6.2), (6.8, 6.2)):
        trunks.append(gm.translate(gm.cylinder(0.22, 5.4, sections=8, center=False), (px, py, 0.14)))
        palms.append(gm.translate(gm.scale(gm.icosphere(2.0, subdivisions=1), (1.0, 1.0, 0.45)), (px, py, 5.8)))
    b.attach("palm_court_trunks", gm.merge(*trunks), SG_MATERIALS["teak_wood"], level=5, semantic_class="ornament")
    b.attach("palm_court_canopies", gm.merge(*palms), SG_MATERIALS["foliage_green"], level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    main_sts = b.storeys_by_zone("main")
    add_five_foot_way(b, side="front", bays=10, arcade_depth=2.2, pier_material=SG_MATERIALS["colonial_white"])
    add_veranda_colonnade(b)
    add_porte_cochere_and_palm_court(b)
    add_louvered_shutters(b, storeys=main_sts[1:], side="front", bays=10, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys_by_zone("west_wing")[1:], side="right", bays=4, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="west_court_win")
    add_louvered_shutters(b, storeys=b.storeys_by_zone("east_wing")[1:], side="left", bays=4, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="east_court_win")
    for zn in ("main", "west_wing", "east_wing"):
        sts = b.storeys_by_zone(zn)
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.52, bracket_count=12, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.9, eave_overhang=0.75, with_jack_roof=(zn == "main"), name_prefix=f"{zn}_roof")
    # Corner Neo-Renaissance turret pavilions on Main Block roof
    rsl = roof_slot(b, zone_name="main")
    cx, cy, z0 = rsl.center
    for idx, sx in enumerate((-18.2, 18.2)):
        tur = gm.merge(
            gm.translate(gm.box(4.8, 4.8, 2.5), (cx + sx, cy - 4.2, z0 + 1.25)),
            gm.translate(gm.pyramid(5.3, 5.3, 2.8, top_scale=0.14), (cx + sx, cy - 4.2, z0 + 2.5)),
        )
        b.attach(f"corner_pavilion_{idx}", tur, SG_MATERIALS["terracotta_tile"], level=4, semantic_class="roof")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(9)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("porte_cochere")
    ctx.expect_part_pattern("palm_court_fountain")
    return ctx.report()
