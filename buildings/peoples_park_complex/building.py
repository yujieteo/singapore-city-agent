"""People's Park Complex (Chinatown, Singapore)."""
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
    for st in b.storeys_by_zone("podium"):
        st.set_wall_material(SG_MATERIALS["shophouse_ochre"])
    for st in b.storeys_by_zone("slab_tower"):
        st.set_wall_material(SG_MATERIALS["shophouse_ochre"])

    tower_sts = b.storeys_by_zone("slab_tower")
    podium_sts = b.storeys_by_zone("podium")
    add_tropical_sunshade(b, storeys=podium_sts[1:], side="front", bays=8, projection=0.95, material=SG_MATERIALS["shutter_green"], name_prefix="podium_hood")
    add_hdb_corridor(b, storeys=tower_sts, side="front", corridor_depth=1.55, units_per_floor=6, parapet_material=SG_MATERIALS["shophouse_ochre"], accent_material=SG_MATERIALS["shutter_green"], name_prefix="ppc_balcony")
    add_ac_ledge(b, storeys=tower_sts[::2], side="back", u_positions=(0.2, 0.5, 0.8))
    add_rooftop_water_tank(b, zone_name="slab_tower", tank_count=2, tank_radius=1.5, with_solar=False)

    # Expressive Brutalist external lift cores on the slab tower flanks
    for idx, sx in enumerate((-17.2, 17.2)):
        core = gm.translate(gm.box(2.8, 4.2, 34.5), (sx, 4.0, 14.4 + 17.25))
        b.attach(f"ppc_external_core_{idx}", core, SG_MATERIALS["brutalist_concrete"], level=4, semantic_class="wall")
    # Podium skylight atrium roof
    b.attach("ppc_atrium_skylight", gm.translate(gm.pyramid(18.0, 7.2, 2.4, top_scale=0.35), (0.0, -5.5, 14.4)), SG_MATERIALS["glass_curtain_blue"], level=4, semantic_class="roof")
    b.add_elevator(xy=(0.0, 4.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(14)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("ppc_external_core", min_count=2)
    return ctx.report()
