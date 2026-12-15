"""Integration tests verifying all 16 Singapore buildings, 10 skills, road layer, and 16 street objects."""

from __future__ import annotations

from pathlib import Path

from sgcity.compiler import BuildingCompiler
from sgcity.evolving import verify_skill_library
from sgcity.library.skills import EVOLVED_SKILL_CATALOG
from sgcity.streets import STREET_OBJECT_GENERATORS, RoadSegment, build_road_layer, build_street_object_asset

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_16_singapore_buildings_compile_cleanly() -> None:
    compiler = BuildingCompiler()
    programs = sorted((REPO_ROOT / "buildings").glob("*/building.py"))
    assert len(programs) == 16
    for p in programs:
        res = compiler.compile_file(p)
        assert res.ok, f"{p.parent.name} failed: {res.format_feedback()}"
        assert res.building is not None
        assert len(res.building.parts) >= 20
        assert len(res.building.movable_joints()) >= 2


def test_all_10_evolved_skills_pass_all_3_acceptance_gates() -> None:
    programs = sorted((REPO_ROOT / "buildings").glob("*/building.py"))
    skill_map = {}
    for k, meta in EVOLVED_SKILL_CATALOG.items():
        replay = next((p for p in programs if k in p.read_text(encoding="utf-8")), None)
        assert replay is not None, f"No Singapore building replays evolved skill '{k}'"
        skill_map[k] = (meta["fn"], meta["smoke_kwargs"], replay)
    results = verify_skill_library(skill_map)
    for r in results:
        assert r.accepted, f"Skill {r.skill_name} rejected: {r.details}"


def test_all_16_street_objects_and_road_layer() -> None:
    assert len(STREET_OBJECT_GENERATORS) == 16
    for cat in STREET_OBJECT_GENERATORS:
        b = build_street_object_asset(cat, variant_index=0)
        assert len(b.parts) >= 3
        assert b.total_triangles() > 10
    # Test road layer with carriageway + sidewalk + footway
    sample = build_street_object_asset("sg_bus_stop", 0)
    road_parts = build_road_layer(
        sample,
        [
            RoadSegment([(-20, 0), (20, 0)], highway="primary", width=10.0, lanes=3),
            RoadSegment([(0, -15), (0, 15)], highway="footway", width=2.5, lanes=0),
        ],
    )
    assert len(road_parts) >= 3
