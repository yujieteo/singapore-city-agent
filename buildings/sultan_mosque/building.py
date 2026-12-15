"""Masjid Sultan — Indo-Saracenic Kampong Gelam Sanctuary (Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_golden_onion_domes_portico_and_minarets(b: Building) -> None:
    """Twin massive golden onion domes with dark bottle-base rings, Muscat St entrance portico & 4 octagonal minarets."""
    gold = SG_MATERIALS["gold_dome"]
    cream = SG_MATERIALS["colonial_cream"]
    dark = SG_MATERIALS["steel_dark"]
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center

    # Twin giant golden ogee onion domes with iconic glass-bottle base ring & crescent finial
    for idx, dx in enumerate((-7.4, 7.4)):
        drum = gm.translate(gm.cylinder(5.0, 3.0, sections=24, center=False), (cx + dx, cy, z0))
        bottle_ring = gm.translate(gm.torus(5.15, 0.36, major_sections=28, minor_sections=10), (cx + dx, cy, z0 + 3.0))
        onion = gm.translate(gm.dome(5.2, 7.2, sections=28, rings=14, onion_factor=0.40), (cx + dx, cy, z0 + 3.1))
        finial = gm.merge(
            gm.translate(gm.cylinder(0.14, 2.5, sections=10, center=False), (cx + dx, cy, z0 + 10.6)),
            gm.translate(gm.rotate_x(gm.torus(0.55, 0.10, major_sections=14, minor_sections=6), 1.5708), (cx + dx, cy, z0 + 13.0)),
        )
        b.attach(f"sultan_drum_{idx}", drum, cream, level=4, semantic_class="roof")
        b.attach(f"sultan_bottle_ring_{idx}", bottle_ring, dark, level=5, semantic_class="ornament")
        b.attach(f"sultan_gold_dome_{idx}", gm.merge(onion, finial), gold, level=4, semantic_class="roof")

    # Grand projecting triple-arched Muscat Street entrance portico crowned by golden entrance cupola
    portico_piers = [
        gm.translate(gm.box(1.1, 1.1, 6.2), (px, -15.4, 3.1))
        for px in (-5.6, -2.0, 2.0, 5.6)
    ]
    portico_roof = gm.translate(gm.box(12.6, 4.4, 1.2), (0.0, -14.0, 6.6))
    b.attach("sultan_muscat_portico", gm.merge(*portico_piers, portico_roof), cream, level=4, semantic_class="column_arch")
    b.attach("sultan_portico_cupola", gm.translate(gm.dome(2.1, 3.0, sections=16, rings=8, onion_factor=0.35), (0.0, -14.0, 7.2)), gold, level=4, semantic_class="roof")

    # Four tall octagonal Indo-Saracenic corner minarets with twin balconies & golden cupolas
    for idx, (mx, my) in enumerate(((-15.2, -11.2), (15.2, -11.2), (15.2, 11.2), (-15.2, 11.2))):
        shaft = gm.translate(gm.cylinder(1.22, z0 + 9.4, sections=8, center=False), (mx, my, 0.0))
        bal1 = gm.translate(gm.cylinder(1.90, 0.60, sections=8, center=False), (mx, my, z0 + 2.8))
        bal2 = gm.translate(gm.cylinder(1.68, 0.55, sections=8, center=False), (mx, my, z0 + 7.2))
        cap = gm.translate(gm.dome(1.38, 2.6, sections=16, rings=8, onion_factor=0.36), (mx, my, z0 + 9.4))
        b.attach(f"minaret_shaft_{idx}", gm.merge(shaft, bal1, bal2), cream, level=4, semantic_class="column_arch")
        b.attach(f"minaret_cupola_{idx}", cap, gold, level=4, semantic_class="roof")

    # Crenelated Islamic parapet merlons along front & back roofline
    merlons = []
    for x in range(-13, 14, 2):
        for sy in (-11.8, 11.8):
            merlons.append(gm.translate(gm.pyramid(0.95, 0.45, 1.1, top_scale=0.15), (float(x), sy, z0)))
    b.attach("mosque_crenelations", gm.merge(*merlons), cream, level=5, semantic_class="parapet")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_golden_onion_domes_portico_and_minarets(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=7, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="right", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.48, bracket_count=14, material=SG_MATERIALS["colonial_cream"])
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.045, 0.15, 1.35, 3.4, "door")
        b.attach_movable(
            f"mosque_sanctuary_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.35, 0.12, 3.4), (-sgn * 0.68, 0.08, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=12)
    ctx.expect_part_pattern("sultan_gold_dome", min_count=2)
    ctx.expect_part_pattern("minaret_cupola", min_count=4)
    return ctx.report()
