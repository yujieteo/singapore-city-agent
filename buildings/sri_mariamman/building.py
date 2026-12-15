"""Sri Mariamman Temple (Chinatown, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm

HERE = Path(__file__).parent


def add_dravidian_gopuram(b: Building) -> None:
    """Iconic 6-tiered polychrome South Indian Dravidian gopuram entrance tower."""
    cx, cy = 0.0, -11.5
    tier_mats = [
        SG_MATERIALS["shophouse_ochre"],
        SG_MATERIALS["shophouse_pink"],
        SG_MATERIALS["shophouse_teal"],
        SG_MATERIALS["shophouse_blue"],
        SG_MATERIALS["hdb_terracotta_band"],
        SG_MATERIALS["gold_dome"],
    ]
    z = 5.4
    for t in range(6):
        w = 8.4 - t * 0.92
        d = 5.2 - t * 0.56
        h = 1.95
        tier = gm.translate(gm.pyramid(w, d, h, top_scale=0.88), (cx, cy, z))
        cornice = gm.translate(gm.box(w + 0.36, d + 0.32, 0.24), (cx, cy, z + h - 0.1))
        b.attach(f"gopuram_tier_{t}", gm.merge(tier, cornice), tier_mats[t], level=4, semantic_class="ornament")
        # Miniature kudu shrine niches along front of tier
        niches = [
            gm.translate(gm.box(0.55, 0.32, 0.95), (cx + (-w * 0.34 + k * (w * 0.68 / 3.0)), cy - d * 0.48, z + h * 0.45))
            for k in range(4)
        ]
        b.attach(f"gopuram_niches_{t}", gm.merge(*niches), SG_MATERIALS["colonial_white"], level=5, semantic_class="ornament")
        z += h
    # Barrel-vaulted sala crown + 5 golden kalasam finials
    sala = gm.rotate_y(gm.cylinder(1.15, 3.6, sections=16, center=True), 1.5708)
    b.attach("gopuram_sala_crown", gm.translate(sala, (cx, cy, z + 0.55)), SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")
    kalasams = [
        gm.translate(gm.cone(0.18, 0.95, sections=10), (cx - 1.4 + k * 0.7, cy, z + 1.65))
        for k in range(5)
    ]
    b.attach("gopuram_kalasams", gm.merge(*kalasams), SG_MATERIALS["gold_dome"], level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_dravidian_gopuram(b)
    # Compound wall terracotta-and-white stripes + inner sanctum dome
    b.attach("sanctum_vimana_dome", gm.translate(gm.dome(3.4, 4.2, sections=20, rings=10), (0.0, 4.0, 8.8)), SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")
    # Carved double wooden temple gates with revolute joints
    st_g = b.storeys_by_zone("gopuram_base")[0]
    st_g.carve_opening("front", 0.5, 0.1, 3.2, 3.8)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(st_g, "front", 0.5 + sgn * 0.18, 0.15, 1.55, 3.7, "door")
        b.attach_movable(
            f"temple_gate_{idx}",
            place_into(dsl, gm.translate(gm.box(1.55, 0.14, 3.7), (-sgn * 0.78, 0.08, 1.85))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.6,
            upper=1.6 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=st_g.index,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(4)
    ctx.expect_articulated(min_count=2)
    ctx.expect_part_pattern("gopuram_tier", min_count=6)
    return ctx.report()
