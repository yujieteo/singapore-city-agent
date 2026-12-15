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
    """Twin iconic geodesic rounded domes clad in triangular aluminium sunshading spikes."""
    glass = SG_MATERIALS["glass_curtain_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    z0 = 8.4

    for idx, (cx, rx, ry, rz) in enumerate(((-10.5, 10.6, 9.6, 11.2), (10.5, 10.6, 9.6, 11.2))):
        # Smooth ellipsoid glass inner shell
        shell = gm.scale(gm.dome(1.0, 1.0, sections=22, rings=10), (rx, ry, rz))
        b.attach(f"esplanade_glass_dome_{idx}", gm.translate(shell, (cx, 0.0, z0)), glass, level=4, semantic_class="roof")

        # Faceted triangular aluminium sun-shading durian spikes arranged in concentric rings
        spikes = []
        for r_idx in range(1, 7):
            phi = (math.pi * 0.46) * (r_idx / 6.5)
            n_seg = max(8, int(round(20 * math.cos(phi))))
            for k in range(n_seg):
                th = 2.0 * math.pi * (k + 0.5 * (r_idx % 2)) / n_seg
                px = cx + rx * math.cos(phi) * math.cos(th)
                py = ry * math.cos(phi) * math.sin(th)
                pz = z0 + rz * math.sin(phi)
                nx = math.cos(phi) * math.cos(th)
                ny = math.cos(phi) * math.sin(th)
                nz = math.sin(phi)
                spike = gm.pyramid(1.75, 1.75, 1.05, top_scale=0.04)
                # Orient +Z of pyramid along surface normal
                tilt = math.acos(max(-1.0, min(1.0, nz)))
                az = math.atan2(ny, nx)
                spike = gm.rotate_y(spike, tilt)
                spike = gm.rotate_z(spike, az)
                spikes.append(gm.translate(spike, (px, py, pz)))
        b.attach(f"esplanade_durian_spikes_{idx}", gm.merge(*spikes), silver, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["granite_base"])
    add_curtain_wall_system(b, storeys=b.storeys, sides=("front", "right", "left"), mullion_spacing=2.6, fin_depth=0.22)
    add_durian_shells(b)
    # Waterfront terrace canopy + operable concert foyer doors
    for idx, u in enumerate((0.28, 0.50, 0.72)):
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 1.8, 3.2, "door")
        b.attach_movable(
            f"esplanade_foyer_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.8, 0.08, 3.2), (0.9, 0.14, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0,
            upper=1.5,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(2)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("esplanade_durian_spikes", min_count=2)
    return ctx.report()
