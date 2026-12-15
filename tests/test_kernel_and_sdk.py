"""Unit tests for bsdk_v4 geometry kernel, six-level building assembly, and exporters."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from bsdk_v4 import (
    BuildingSpec,
    JointType,
    MassZone,
    SG_MATERIALS,
    SiteSpec,
    StoreyBand,
    assemble,
    export_urdf,
    export_webgl_bundle,
    geometry as gm,
    place_into,
    wall_slot,
)
from sgcity.metrics import articulation_success_rate, compute_2d_3d_iou, shape_diversity_building, shape_diversity_set


def test_geometry_kernel_primitives_and_operations() -> None:
    b = gm.box(2.0, 1.5, 3.0)
    assert len(b.faces) == 12
    c = gm.cylinder(0.5, 2.0, sections=16)
    assert len(c.faces) > 20
    d = gm.dome(1.2, 1.4, onion_factor=0.35)
    assert d.bounds[1][2] > 1.3
    f = gm.frustum(1.0, 0.5, 2.0)
    assert len(f.faces) > 20
    p = gm.pyramid(2.0, 2.0, 1.5)
    assert len(p.faces) == 6

    # Booleans via manifold3d
    cut = gm.difference(gm.box(2.0, 2.0, 2.0), gm.cylinder(0.5, 3.0))
    assert len(cut.faces) > 12

    # Moldings & sweep
    sec = gm.molding_preset("cornice_crown")
    outline = [(-4.0, -3.0), (4.0, -3.0), (4.0, 3.0), (-4.0, 3.0)]
    cornice = gm.molding_sweep(outline, sec, z=10.0, closed=True)
    assert len(cornice.faces) > 40

    # Paths & deformations
    path = gm.bezier_path([(0, 0, 0), (1, 0, 2), (2, 1, 3)], steps=10)
    t = gm.tube(path, 0.1)
    assert len(t.faces) > 40
    tw = gm.twist(gm.subdivide(gm.box(1, 1, 4), 1), math.pi * 0.25)
    assert len(tw.faces) > 12


def test_six_level_assembly_and_exports(tmp_path: Path) -> None:
    fp = [[-6.0, -4.0], [6.0, -4.0], [6.0, 4.0], [-6.0, 4.0]]
    spec = BuildingSpec(
        site=SiteSpec(
            building_id="test_shophouse",
            name="Test Shophouse",
            district="Chinatown",
            address="1 Pagoda St",
            lat=1.2837,
            lon=103.8442,
            footprint=fp,
        ),
        zones=[MassZone(name="main", polygon=fp, z_min=0.0, z_max=11.0)],
        bands=[
            StoreyBand(role="base", count=1, height=4.2, zone="main"),
            StoreyBand(role="shaft", count=2, height=3.4, zone="main"),
        ],
    )
    assert spec.check() == []
    b = assemble(spec)
    st1 = b.storeys[1]
    st1.carve_opening("front", 0.5, 0.8, 1.4, 1.8, arch=True)
    sl = wall_slot(st1, "front", 0.5, st1.floor_z + 0.8, 0.7, 1.8, "shutter")
    b.attach_movable(
        "test_shutter",
        place_into(sl, gm.box(0.7, 0.05, 1.8)),
        SG_MATERIALS["shutter_green"],
        joint_type=JointType.REVOLUTE,
        origin=sl.center,
        axis=(0.0, 0.0, 1.0),
        lower=0.0,
        upper=1.5,
    )
    b.build_shells()

    urdf_path = export_urdf(b, tmp_path / "urdf")
    assert urdf_path.exists()
    assert '<joint name="j_test_shutter" type="revolute">' in urdf_path.read_text(encoding="utf-8")

    web_path = tmp_path / "test_shophouse.bld.json.gz"
    meta = export_webgl_bundle(b, web_path)
    assert meta["joints"] == 1
    payload = json.loads(gzip.decompress(web_path.read_bytes()).decode("utf-8"))
    assert payload["stats"]["joints"] == 1
    assert len(payload["bones"]) == 2
    assert shape_diversity_building(b) > 1.0
    assert shape_diversity_set([b]) > 1.0
    assert articulation_success_rate(b) == 1.0
    iou = compute_2d_3d_iou(b, b)
    assert iou["iou_3d"] == 1.0 and iou["iou_2d"] == 1.0
