"""People's Park Complex — DP Architects' Brutalist Mixed-Use Megastructure (Chinatown)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_ac_ledge, add_hdb_corridor, add_rooftop_water_tank, add_tropical_sunshade,
)

HERE = Path(__file__).parent


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    # Iconic restored crimson-red & crisp white Brutalist architectural concrete palette
    ppc_red = SG_MATERIALS["ppc_red"]
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys_by_zone("podium"):
        st.set_wall_material(ppc_red)
    tower_sts = b.storeys_by_zone("slab_lower") + b.storeys_by_zone("slab_upper")
    for st in tower_sts:
        st.set_wall_material(white)

    podium_sts = b.storeys_by_zone("podium")
    add_tropical_sunshade(b, storeys=podium_sts[1:], side="front", bays=9, projection=1.05, material=white, name_prefix="podium_hood")
    add_hdb_corridor(b, storeys=tower_sts, side="front", corridor_depth=1.55, units_per_floor=7, parapet_material=white, accent_material=ppc_red, name_prefix="ppc_balcony")
    add_ac_ledge(b, storeys=tower_sts[::2], side="back", u_positions=(0.2, 0.5, 0.8))
    add_rooftop_water_tank(b, zone_name="slab_upper", tank_count=2, tank_radius=1.5, with_solar=False)

    # Signature Brutalist mid-tower "streets-in-the-air" open sky-corridor columns (z=30.4..33.2)
    sky_cols = [gm.translate(gm.box(0.85, 8.8, 2.8), (x, 4.5, 31.8)) for x in (-15.0, -7.5, 0.0, 7.5, 15.0)]
    b.attach("ppc_sky_corridor_cols", gm.merge(*sky_cols), ppc_red, level=4, semantic_class="column_arch")
    b.attach("ppc_sky_corridor_planters", gm.translate(gm.box(34.0, 1.4, 0.9), (0.0, -0.4, 30.85)), SG_MATERIALS["foliage_green"], level=5, semantic_class="ornament")

    # Expressive cantilevered external concrete lift/stair towers on slab flanks + vertical waffle fins
    for idx, sx in enumerate((-19.4, 19.4)):
        core = gm.translate(gm.box(3.2, 5.0, 41.0), (sx, 4.5, 14.4 + 20.5))
        b.attach(f"ppc_external_core_{idx}", core, ppc_red, level=4, semantic_class="wall")
    # Podium skylight atrium lanterns + podium rooftop community garden deck
    lanterns = [gm.translate(gm.pyramid(10.0, 6.2, 2.2, top_scale=0.32), (lx, -6.5, 14.4)) for lx in (-9.5, 9.5)]
    b.attach("ppc_atrium_skylight", gm.merge(*lanterns), SG_MATERIALS["glass_curtain_blue"], level=4, semantic_class="roof")
    b.attach("ppc_podium_roof_garden", gm.translate(gm.box(36.0, 3.4, 0.45), (0.0, -10.8, 14.62)), SG_MATERIALS["foliage_green"], level=4, semantic_class="ornament")
    b.add_elevator(xy=(0.0, 4.5), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(15)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("ppc_external_core", min_count=2)
    ctx.expect_part_pattern("ppc_sky_corridor_cols")
    return ctx.report()
