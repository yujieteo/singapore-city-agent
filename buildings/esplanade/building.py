"""Esplanade – Theatres on the Bay (Marina Bay, Singapore)."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system

HERE = Path(__file__).parent


def add_durian_shells(b: Building) -> None:
    """Twin elongated asymmetrical geodesic 'Durian' theatre shells densely clad in triangular aluminum spikes."""
    glass = SG_MATERIALS["glass_curtain_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    z0 = 7.8

    # Concert Hall (left) & Lyric Theatre (right) — elongated ovoid shells angled outward toward Marina Bay
    specs = (
        (-12.2, 0.8, 12.6, 10.4, 13.6, 0.20),
        (12.2, -0.8, 12.6, 10.4, 13.6, -0.20),
    )
    for idx, (cx, cy, rx, ry, rz, yaw) in enumerate(specs):
        shell = gm.rotate_z(gm.scale(gm.dome(1.0, 1.0, sections=24, rings=10), (rx, ry, rz)), yaw)
        b.attach(f"esplanade_glass_dome_{idx}", gm.translate(shell, (cx, cy, z0)), glass, level=4, semantic_class="roof")

        spikes = []
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        for r_idx in range(1, 8):
            phi = (math.pi * 0.47) * (r_idx / 7.4)
            n_seg = max(8, int(round(22 * math.cos(phi))))
            for k in range(n_seg):
                th = 2.0 * math.pi * (k + 0.5 * (r_idx % 2)) / n_seg
                lx = rx * math.cos(phi) * math.cos(th)
                ly = ry * math.cos(phi) * math.sin(th)
                px = cx + lx * cyaw - ly * syaw
                py = cy + lx * syaw + ly * cyaw
                pz = z0 + rz * math.sin(phi)
                nx0 = math.cos(phi) * math.cos(th)
                ny0 = math.cos(phi) * math.sin(th)
                nx = nx0 * cyaw - ny0 * syaw
                ny = nx0 * syaw + ny0 * cyaw
                nz = math.sin(phi)
                spike = gm.pyramid(1.95, 1.95, 1.25, top_scale=0.04)
                tilt = math.acos(max(-1.0, min(1.0, nz)))
                az = math.atan2(ny, nx)
                spike = gm.rotate_z(gm.rotate_y(spike, tilt), az)
                spikes.append(gm.translate(spike, (px, py, pz)))
        b.attach(f"esplanade_durian_spikes_{idx}", gm.merge(*spikes), silver, level=5, semantic_class="ornament")

    # Bayfront scalloped Outdoor Theatre canopy & curved waterfront terrace deck
    b.attach("esplanade_waterfront_deck", gm.translate(gm.box(50.0, 7.2, 0.55), (0.0, -17.5, 0.28)), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")
    canopy = gm.merge(
        gm.translate(gm.rotate_x(gm.box(14.0, 6.4, 0.35), -0.22), (0.0, -18.2, 5.4)),
        gm.translate(gm.cylinder(0.28, 5.2, sections=10, center=False), (-5.8, -16.4, 0.3)),
        gm.translate(gm.cylinder(0.28, 5.2, sections=10, center=False), (5.8, -16.4, 0.3)),
    )
    b.attach("esplanade_outdoor_theatre_canopy", canopy, SG_MATERIALS["etfe_canopy"], level=4, semantic_class="awning")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["granite_base"])
    add_curtain_wall_system(b, storeys=b.storeys, sides=("front", "right", "left"), mullion_spacing=2.6, fin_depth=0.25)
    add_durian_shells(b)
    for idx, u in enumerate((0.28, 0.50, 0.72)):
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 1.8, 3.2, "door")
        b.attach_movable(
            f"esplanade_foyer_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.8, 0.08, 3.2), (0.9, 0.14, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0, upper=1.5, level=4, semantic_class="door", storey_index=0,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(2)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("esplanade_durian_spikes", min_count=2)
    return ctx.report()
