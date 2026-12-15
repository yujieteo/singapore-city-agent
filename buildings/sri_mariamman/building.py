"""Sri Mariamman Temple — Polychrome 6-Tier Dravidian Gopuram & Striped Compound (Chinatown)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm

HERE = Path(__file__).parent


def add_dravidian_gopuram_and_compound(b: Building) -> None:
    """Soaring 6-tier polychrome rajagopuram + terracotta-and-white striped compound walls with Nandi bulls."""
    cx, cy = 0.0, -11.5
    tier_mats = [
        SG_MATERIALS["shophouse_ochre"],
        SG_MATERIALS["shophouse_pink"],
        SG_MATERIALS["shophouse_teal"],
        SG_MATERIALS["shophouse_blue"],
        SG_MATERIALS["terracotta_stripe"],
        SG_MATERIALS["gold_dome"],
    ]
    z = 5.2
    for t in range(6):
        w = 8.8 - t * 0.96
        d = 5.4 - t * 0.58
        h = 2.05
        tier = gm.translate(gm.pyramid(w, d, h, top_scale=0.88), (cx, cy, z))
        cornice = gm.translate(gm.box(w + 0.38, d + 0.34, 0.24), (cx, cy, z + h - 0.1))
        b.attach(f"gopuram_tier_{t}", gm.merge(tier, cornice), tier_mats[t], level=4, semantic_class="ornament")
        # Sculpted deity niches & kudu arches on both front and back faces
        niches = []
        for sy in (-1.0, 1.0):
            for k in range(5):
                niches.append(gm.translate(gm.box(0.52, 0.34, 1.02), (cx + (-w * 0.36 + k * (w * 0.72 / 4.0)), cy + sy * d * 0.48, z + h * 0.45)))
        b.attach(f"gopuram_niches_{t}", gm.merge(*niches), SG_MATERIALS["colonial_white"], level=5, semantic_class="ornament")
        z += h

    # Barrel-vaulted golden sala crown + 5 golden kalasam finials
    sala = gm.rotate_y(gm.cylinder(1.22, 3.8, sections=16, center=True), 1.5708)
    b.attach("gopuram_sala_crown", gm.translate(sala, (cx, cy, z + 0.58)), SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")
    kalasams = [gm.translate(gm.cone(0.20, 1.05, sections=10), (cx - 1.5 + k * 0.75, cy, z + 1.72)) for k in range(5)]
    b.attach("gopuram_kalasams", gm.merge(*kalasams), SG_MATERIALS["gold_dome"], level=5, semantic_class="ornament")

    # Iconic terracotta-and-white vertically striped Dravidian perimeter compound walls + seated sacred Nandi figures
    red_stripes = []
    white_walls = []
    nandis = []
    for sx in (-10.6, 10.6):
        white_walls.append(gm.translate(gm.box(0.55, 29.0, 3.6), (sx, 0.5, 1.8)))
        for k in range(12):
            ry = -12.5 + k * 2.35
            red_stripes.append(gm.translate(gm.box(0.68, 0.85, 3.55), (sx, ry, 1.8)))
            if k % 2 == 0:
                nandis.append(gm.translate(gm.box(0.75, 1.25, 0.78), (sx, ry, 3.98)))
    for side_x in (-7.6, 7.6):
        white_walls.append(gm.translate(gm.box(6.4, 0.55, 3.6), (side_x, -13.8, 1.8)))
        for dx in (-2.0, 0.0, 2.0):
            red_stripes.append(gm.translate(gm.box(0.85, 0.68, 3.55), (side_x + dx, -13.8, 1.8)))
            nandis.append(gm.translate(gm.box(1.15, 0.72, 0.78), (side_x + dx, -13.8, 3.98)))
    b.attach("compound_wall_white", gm.merge(*white_walls), SG_MATERIALS["colonial_white"], level=4, semantic_class="parapet")
    b.attach("compound_wall_stripes", gm.merge(*red_stripes), SG_MATERIALS["terracotta_stripe"], level=5, semantic_class="ornament")
    b.attach("compound_nandi_statues", gm.merge(*nandis), SG_MATERIALS["colonial_white"], level=5, semantic_class="ornament")

    # Inner tiered gilded vimana sanctum tower
    vimana = gm.merge(
        gm.translate(gm.pyramid(6.8, 6.8, 2.4, top_scale=0.78), (0.0, 4.5, 8.8)),
        gm.translate(gm.pyramid(5.0, 5.0, 2.0, top_scale=0.72), (0.0, 4.5, 11.2)),
        gm.translate(gm.dome(2.4, 2.8, sections=18, rings=8), (0.0, 4.5, 13.2)),
    )
    b.attach("sanctum_vimana_dome", vimana, SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_dravidian_gopuram_and_compound(b)
    st_g = b.storeys_by_zone("gopuram_base")[0]
    st_g.carve_opening("front", 0.5, 0.1, 3.4, 3.8)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(st_g, "front", 0.5 + sgn * 0.18, 0.15, 1.6, 3.7, "door")
        b.attach_movable(
            f"temple_gate_{idx}",
            place_into(dsl, gm.translate(gm.box(1.6, 0.14, 3.7), (-sgn * 0.8, 0.08, 1.85))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.6, upper=1.6 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=st_g.index,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(4)
    ctx.expect_articulated(min_count=2)
    ctx.expect_part_pattern("gopuram_tier", min_count=6)
    ctx.expect_part_pattern("compound_wall_stripes")
    return ctx.report()
