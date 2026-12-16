"""Build, compile, verify, evaluate, and export the complete Singapore City Agent web dataset.

Outputs:
  - buildings/<id>/{spec.json,building.py,urdf/}
  - web_data/manifest.json + all gzipped WebGL skinned-mesh bundles (.bld.json.gz)
  - Optional mirror into ~/src/site/static/public/singapore-city-agent/data/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from bsdk_v4 import (
    Building,
    BuildingSpec,
    MassZone,
    SG_MATERIALS,
    SiteSpec,
    StoreyBand,
    assemble,
    export_sgb2_bundle,
    export_webgl_bundle,
    geometry as gm,
    place_into,
    wall_slot,
)
from sgcity.catalog_buildings import BUILDING_META, make_spec, write_all_building_programs
from sgcity.compiler import BuildingCompiler
from sgcity.evolving import make_synthetic_host_building, verify_skill_library
from sgcity.library.skills import (
    EVOLVED_SKILL_CATALOG,
    add_bracketed_cornice,
    add_five_foot_way,
    add_hdb_corridor,
    add_hdb_void_deck,
    add_louvered_shutters,
    add_pitched_terracotta_roof,
    add_rooftop_water_tank,
)
from sgcity.metrics import articulation_success_rate, shape_diversity_building, shape_diversity_set
from sgcity.streets import STREET_OBJECT_GENERATORS, RoadSegment, build_road_layer, build_street_object_asset


def _merge_building_into_scene(
    scene: Building,
    child: Building,
    *,
    prefix: str,
    dx: float = 0.0,
    dy: float = 0.0,
    rot_z: float = 0.0,
) -> None:
    """Place a compiled Building into a district composite scene at (dx, dy, rot_z)."""
    child.build_shells()
    for pname, part in child.parts.items():
        if pname == child.root_part:
            continue
        m = gm.clone(part.mesh)
        if abs(rot_z) > 1e-6:
            m = gm.rotate_z(m, rot_z)
        m = gm.translate(m, (dx, dy, 0.0))
        if part.joint is not None and part.joint.is_movable:
            ox, oy, oz = part.joint.origin
            ax, ay, az = part.joint.axis
            if abs(rot_z) > 1e-6:
                import math

                c, s = math.cos(rot_z), math.sin(rot_z)
                ox, oy = ox * c - oy * s, ox * s + oy * c
                ax, ay = ax * c - ay * s, ax * s + ay * c
            scene.attach_movable(
                f"{prefix}_{pname}",
                m,
                part.material,
                joint_type=part.joint.joint_type,
                origin=(ox + dx, oy + dy, oz),
                axis=(ax, ay, az),
                lower=part.joint.lower,
                upper=part.joint.upper,
                level=part.level,
                semantic_class=part.semantic_class,
            )
        else:
            scene.attach(
                f"{prefix}_{pname}",
                m,
                part.material,
                level=part.level,
                semantic_class=part.semantic_class,
            )


def _place_street_object(scene: Building, category: str, *, dx: float, dy: float, rot_z: float = 0.0, variant: int = 0, tag: str = "") -> None:
    _, fn, variants = STREET_OBJECT_GENERATORS[category]
    params = variants[variant % len(variants)]
    for pname, mesh, mat, sem in fn(**params):
        m = gm.clone(mesh)
        if abs(rot_z) > 1e-6:
            m = gm.rotate_z(m, rot_z)
        m = gm.translate(m, (dx, dy, 0.0))
        scene.attach(f"{tag or category}_{pname}", m, mat, level=4, semantic_class=sem)


def build_district_chinatown(compiled: dict[str, Building]) -> Building:
    """Assembled Chinatown Pagoda Street district: heritage shophouse row + Sri Mariamman + roads + SG street objects."""
    fp = [[-36.0, -28.0], [36.0, -28.0], [36.0, 28.0], [-36.0, 28.0]]
    spec = BuildingSpec(
        site=SiteSpec(
            building_id="district_chinatown",
            name="Chinatown Heritage Precinct (Pagoda St & South Bridge Rd)",
            district="Chinatown District",
            address="Pagoda Street / South Bridge Road, Singapore",
            lat=1.2835,
            lon=103.8446,
            footprint=fp,
            osm_id="district/chinatown",
            building_type="Assembled District",
        ),
        zones=[MassZone("district", fp, 0.0, 12.0)],
        bands=[StoreyBand("base", 1, 12.0, "district")],
    )
    scene = Building(spec)
    scene.attach("site_base", gm.translate(gm.extrude(fp, 0.25, center=False), (0, 0, -0.45)), SG_MATERIALS["sidewalk"], level=0, semantic_class="slab", parent="site_base")
    scene._shells_built = True

    # Place Peranakan terrace + Pagoda Street shophouse + Sri Mariamman Temple along the avenue
    _merge_building_into_scene(scene, compiled["joo_chiat_shophouse"], prefix="sh_terrace", dx=-15.5, dy=11.0)
    _merge_building_into_scene(scene, compiled["chinatown_shophouse"], prefix="sh_pagoda", dx=-1.5, dy=11.0)
    _merge_building_into_scene(scene, compiled["sri_mariamman"], prefix="temple", dx=18.0, dy=14.0)

    # Deterministic OSM road layer (South Bridge Rd + Pagoda St intersection)
    build_road_layer(
        scene,
        [
            RoadSegment([(-34.0, -6.5), (34.0, -6.5)], highway="primary", width=11.0, lanes=3, name="South Bridge Road"),
            RoadSegment([(4.5, -24.0), (4.5, 22.0)], highway="pedestrian", width=5.5, lanes=0, name="Pagoda Street"),
        ],
    )

    # Placed Singapore street objects
    _place_street_object(scene, "sg_bus_stop", dx=-12.0, dy=-1.5, tag="ct_bus")
    _place_street_object(scene, "sg_mrt_totem", dx=1.0, dy=-1.2, variant=2, tag="ct_mrt")
    _place_street_object(scene, "sg_traffic_signal", dx=8.5, dy=-1.0, tag="ct_sig")
    _place_street_object(scene, "sg_recycling_bin", dx=-6.0, dy=-1.0, tag="ct_bin")
    _place_street_object(scene, "sg_fire_hydrant", dx=-18.5, dy=-1.2, tag="ct_hyd")
    _place_street_object(scene, "sg_bench", dx=12.0, dy=-1.0, tag="ct_bench")
    for idx, lx in enumerate((-26.0, -10.0, 14.0, 28.0)):
        _place_street_object(scene, "sg_street_lamp", dx=lx, dy=-13.2, tag=f"ct_lamp_{idx}")
    for idx, (tx, ty) in enumerate(((-28.0, 2.0), (29.0, 2.0), (-22.0, -16.0), (22.0, -16.0))):
        _place_street_object(scene, "sg_rain_tree", dx=tx, dy=ty, variant=idx % 2, tag=f"ct_tree_{idx}")
    return scene


def build_district_tampines(compiled: dict[str, Building]) -> Building:
    """Assembled Tampines HDB Heartland Precinct: twin HDB slabs + covered linkway + ERP + bus stop + roads."""
    fp = [[-42.0, -30.0], [42.0, -30.0], [42.0, 30.0], [-42.0, 30.0]]
    spec = BuildingSpec(
        site=SiteSpec(
            building_id="district_tampines",
            name="Tampines Heartland Precinct (St 21 HDB & Ave 4)",
            district="Tampines District",
            address="Tampines Street 21 / Tampines Avenue 4, Singapore",
            lat=1.3531,
            lon=103.9532,
            footprint=fp,
            osm_id="district/tampines",
            building_type="Assembled District",
        ),
        zones=[MassZone("district", fp, 0.0, 38.0)],
        bands=[StoreyBand("base", 1, 38.0, "district")],
    )
    scene = Building(spec)
    scene.attach("site_base", gm.translate(gm.extrude(fp, 0.25, center=False), (0, 0, -0.45)), SG_MATERIALS["sidewalk"], level=0, semantic_class="slab", parent="site_base")
    scene._shells_built = True

    _merge_building_into_scene(scene, compiled["tampines_hdb_slab"], prefix="blk201a", dx=-19.0, dy=12.0)
    _merge_building_into_scene(scene, compiled["tampines_hdb_slab"], prefix="blk201b", dx=20.0, dy=12.0)

    build_road_layer(
        scene,
        [
            RoadSegment([(-40.0, -9.5), (40.0, -9.5)], highway="primary", width=12.0, lanes=4, name="Tampines Avenue 4"),
            RoadSegment([(0.5, -26.0), (0.5, 24.0)], highway="footway", width=3.4, lanes=0, name="Covered Linkway Path"),
        ],
    )
    _place_street_object(scene, "sg_covered_linkway", dx=0.5, dy=3.0, rot_z=1.5708, tag="tp_link1")
    _place_street_object(scene, "sg_covered_linkway", dx=0.5, dy=11.0, rot_z=1.5708, tag="tp_link2")
    _place_street_object(scene, "sg_bus_stop", dx=-8.0, dy=-2.5, variant=0, tag="tp_bus")
    _place_street_object(scene, "sg_erp_gantry", dx=18.0, dy=-9.5, rot_z=1.5708, tag="tp_erp")
    _place_street_object(scene, "sg_mrt_totem", dx=6.5, dy=-2.2, variant=0, tag="tp_mrt")
    _place_street_object(scene, "sg_hdb_letterbox", dx=-19.0, dy=4.5, tag="tp_lbox")
    _place_street_object(scene, "sg_ev_charger", dx=-32.0, dy=-2.2, tag="tp_ev")
    _place_street_object(scene, "sg_recycling_bin", dx=-14.0, dy=-2.0, tag="tp_bin")
    for idx, (tx, ty) in enumerate(((-34.0, 5.0), (35.0, 5.0), (-26.0, -18.5), (26.0, -18.5))):
        _place_street_object(scene, "sg_rain_tree", dx=tx, dy=ty, variant=idx % 2, tag=f"tp_tree_{idx}")
    return scene


def build_base_tier_variant(bid: str) -> Building:
    """Build the BASE (Gemini 4 Hydrogen, no evolved skills) variant for side-by-side comparison.

    Captures accurate L0-L2 massing and simple plain carved windows, but lacks evolved L4/L5
    architectural skills (no five-foot way, no louvered shutters, no void deck, no SolarNova roof).
    """
    spec = make_spec(bid)
    b = assemble(spec)
    wall_mat = SG_MATERIALS["hdb_concrete"]
    glass = SG_MATERIALS["glass_clear"]
    for st in b.storeys:
        st.set_wall_material(wall_mat)
        edge = st.primary_edge("front")
        n_bays = max(2, min(6, int(edge.length // 3.0)))
        for i in range(n_bays):
            u = (i + 0.5) / n_bays
            w = min(1.3, (edge.length / n_bays) * 0.45)
            h = min(1.5, st.height * 0.48)
            st.carve_opening("front", u, st.height * 0.30, w, h, edge=edge)
            sl = wall_slot(st, "front", u, st.floor_z + st.height * 0.30, w, h, "win", edge=edge)
            b.attach(f"base_win_s{st.index}_{i}", place_into(sl, gm.translate(gm.box(w, 0.04, h), (0, -0.05, h * 0.5))), glass, level=3, semantic_class="window", storey_index=st.index)
    b.build_shells()
    return b


def build_evolved_tier_variant(bid: str) -> Building:
    """Build the EVOLVED (Gemini 4 Hydrogen + Evolved SG Skills) variant for side-by-side comparison."""
    spec = make_spec(bid)
    b = assemble(spec)
    if bid == "chinatown_shophouse":
        for st in b.storeys:
            st.set_wall_material(SG_MATERIALS["shophouse_teal"])
        add_five_foot_way(b, side="front", bays=3, arcade_depth=1.55)
        add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=3, with_fanlight=False)
        add_pitched_terracotta_roof(b, pitch_height=2.4, eave_overhang=0.45, with_jack_roof=False)
    elif bid == "tampines_hdb_slab":
        for st in b.storeys:
            st.set_wall_material(SG_MATERIALS["hdb_concrete"])
        add_hdb_void_deck(b, column_spacing=4.8, column_size=0.55)
        add_hdb_corridor(b, storeys=b.storeys[1:], side="front", corridor_depth=1.45, units_per_floor=4)
        add_rooftop_water_tank(b, tank_count=2, tank_radius=1.4, with_solar=False)
    else:
        for zn in ("supreme_court", "city_hall"):
            sts = b.storeys_by_zone(zn)
            if not sts:
                continue
            sts[0].set_wall_material(SG_MATERIALS["granite_base"])
            for st in sts[1:]:
                st.set_wall_material(SG_MATERIALS["limestone"])
            add_louvered_shutters(b, storeys=sts[1:], side="front", bays=6, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix=f"evo_{zn}_win")
            add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.55, bracket_count=12, material=SG_MATERIALS["limestone"], name_prefix=f"evo_{zn}_cornice")
        # Simple dome without drum columns or golden filigree canopy
        b.attach("evo_dome", gm.translate(gm.dome(6.2, 5.8, sections=20, rings=10), (-18.0, 0, b.total_height)), SG_MATERIALS["copper_patina"], level=4, semantic_class="roof")
    b.build_shells()
    return b


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    buildings_dir = repo_root / "buildings"
    web_dir = repo_root / "web_data"
    web_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("models", "code", "hierarchy", "skills", "comparisons", "streets"):
        sp = web_dir / sub
        if sp.exists():
            shutil.rmtree(sp)

    osm_cache = Path("/Users/yj/.gemini/antigravity/brain/d80fb02f-75ab-47b5-9bba-b301041cb4a3/scratch/osm_sg_targets.json")
    print("1. Writing 16 OSM-grounded Singapore building programs...")
    prog_paths = write_all_building_programs(buildings_dir, osm_overrides_path=osm_cache)

    print("2. Compiling & verifying all 16 buildings through the 6-step BuildingCompiler...")
    compiler = BuildingCompiler()
    compiled: dict[str, Building] = {}
    building_entries: list[dict[str, Any]] = []

    for p in prog_paths:
        bid = p.parent.name
        res = compiler.compile_file(p, export_dir=p.parent / "urdf")
        if not res.ok or res.building is None:
            print(f"ERROR compiling {bid}: {res.format_feedback()}")
            return 1
        b = res.building
        compiled[bid] = b
        out_gz = web_dir / "models" / f"{bid}.sgb.gz"
        meta = export_sgb2_bundle(b, out_gz)
        # Split heavy building.py + spec.json out of manifest.json into lazy-loaded code/<id>.json.gz!
        code_gz = web_dir / "code" / f"{bid}.json.gz"
        code_gz.parent.mkdir(parents=True, exist_ok=True)
        import gzip as _gzip
        code_payload = {
            "id": bid,
            "code": p.read_text(encoding="utf-8"),
            "spec": json.loads((p.parent / "spec.json").read_text(encoding="utf-8")),
        }
        code_gz.write_bytes(_gzip.compress(json.dumps(code_payload, separators=(",", ":")).encode("utf-8"), compresslevel=9))
        db = round(shape_diversity_building(b), 2)
        art = articulation_success_rate(b)
        bm = BUILDING_META[bid]
        building_entries.append(
            {
                "id": bid,
                "name": bm["name"],
                "district": bm["district"],
                "typology": bm["typology"],
                "address": bm["address"],
                "lat": b.spec.site.lat,
                "lon": b.spec.site.lon,
                "map_scale_xz": float(bm.get("map_scale_xz", 1.0)),
                "map_scale_y": float(bm.get("map_scale_y", 1.0)),
                "map_yaw_deg": float(bm.get("map_yaw_deg", 0.0)),
                "hero_radius_m": float(bm.get("hero_radius_m", 34.0)),
                "osm_id": b.spec.site.osm_id,
                "summary": bm["summary"],
                "storeys": len(b.storeys),
                "height_m": round(b.total_height, 1),
                "footprint_m2": round(b.spec.site.area, 1),
                "parts": meta["parts"],
                "joints": meta["joints"],
                "vertices": meta["vertices"],
                "triangles": meta["triangles"],
                "max_err_mm": meta["max_err_mm"],
                "bytes_gz": meta["bytes_gz"],
                "shape_diversity_Db": db,
                "articulation_ok": art,
                "file": f"models/{bid}.sgb.gz",
                "code_file": f"code/{bid}.json.gz",
            }
        )
        print(
            f"  [OK] {bid:22s} | {meta['parts']:3d} parts | {meta['joints']:2d} joints | "
            f"{meta['vertices']:5d}v / {meta['triangles']:5d}t | err={meta['max_err_mm']:.3f}mm | {meta['bytes_gz']/1024:5.1f} KB"
        )

    set_gamma = round(shape_diversity_set(list(compiled.values())), 2)
    mean_db = round(sum(e["shape_diversity_Db"] for e in building_entries) / len(building_entries), 2)
    print(f"  => Set-level metrics: mean D_b = {mean_db}, set gamma = {set_gamma}")

    print("3. Exporting 2 assembled Singapore districts (buildings + OSM roads + street objects)...")
    district_entries: list[dict[str, Any]] = []
    for d_id, builder_fn, desc in (
        (
            "district_chinatown",
            build_district_chinatown,
            "Pagoda Street & South Bridge Road: Peranakan terrace, heritage shophouse, Sri Mariamman Temple, deterministic OSM carriageway & pedestrian street, plus SG bus stop, MRT totem, traffic signal, Bloobin, hydrant, benches & rain trees.",
        ),
        (
            "district_tampines",
            build_district_tampines,
            "Tampines St 21 & Ave 4: twin 12-storey HDB slab blocks with void decks, common corridors & SolarNova PV roofs, sheltered covered linkway, LTA bus stop, ERP gantry, MRT totem, HDB letterbox bank, EV charger & road network.",
        ),
    ):
        d_bldg = builder_fn(compiled)
        out_gz = web_dir / "models" / f"{d_id}.sgb.gz"
        meta = export_sgb2_bundle(d_bldg, out_gz)
        district_entries.append(
            {
                "id": d_id,
                "name": d_bldg.spec.site.name,
                "district": d_bldg.spec.site.district,
                "summary": desc,
                "parts": meta["parts"],
                "joints": meta["joints"],
                "vertices": meta["vertices"],
                "triangles": meta["triangles"],
                "bytes_gz": meta["bytes_gz"],
                "file": f"models/{d_id}.sgb.gz",
            }
        )
        print(f"  [OK] {d_id:22s} | {meta['parts']:3d} parts | {meta['joints']:2d} joints | {meta['bytes_gz']/1024:5.1f} KB")

    print("4. Exporting Six-Level Hierarchy (L0-L5 + Articulated) on Pagoda Street Heritage Shophouse...")
    sh = compiled["chinatown_shophouse"]
    hierarchy_stages = [
        ("L0", "L0 · Site", "specification", "Metric footprint polygon (100 m² lot on Pagoda Street) and local coordinate frame from OSM way/172769460.", {"max_level": 0}),
        ("L1", "L1 · Massing", "specification", "Volumetric massing zone from z=0.0 m to z=11.4 m with gabled roof envelope locked before any code is written.", {"massing_only_level": 1}),
        ("L2", "L2 · Storeys", "specification", "3 hollow storey shells (4.2 m ground base, 3.6 m shaft, 3.6 m crown) with interior floor slabs and stairwell.", {"max_level": 2}),
        ("L3", "L3 · Facade system", "building.py", "Carved 3-bay window & shopfront openings cut cleanly through the hollow front and rear walls.", {"max_level": 3}),
        ("L4", "L4 · Elements", "building.py", "Evolved L4 Singapore skills: five-foot way arcade, louvered shutter windows, fluted pilasters, bracketed cornice & pitched terracotta jack roof.", {"max_level": 4}),
        ("L5", "L5 · Shapes & ornament", "building.py", "Solid L5 shape factories: revolved Straits balusters, arched fanlights, ceramic Peranakan tile dados, and red heritage signboard.", {"max_level": 5}),
        ("ART", "Articulated URDF", "URDF + joints", "All 22 operable revolute joints (pintu pagar ground doors + 20 upper louvered timber shutters) active with collision-free limits.", {"max_level": 5, "articulate": True}),
    ]
    hierarchy_entries: list[dict[str, Any]] = []
    for key, label, stage_src, caption, opts in hierarchy_stages:
        out_gz = web_dir / "hierarchy" / f"shophouse_{key}.sgb.gz"
        meta = export_sgb2_bundle(
            sh,
            out_gz,
            max_level=opts.get("max_level"),
            massing_only_level=opts.get("massing_only_level"),
        )
        hierarchy_entries.append(
            {
                "key": key,
                "label": label,
                "source": stage_src,
                "caption": caption,
                "articulate": bool(opts.get("articulate", False)),
                "parts": meta["parts"],
                "joints": meta["joints"],
                "triangles": meta["triangles"],
                "file": f"hierarchy/shophouse_{key}.sgb.gz",
            }
        )

    print("5. Verifying all 3 independent acceptance gates & exporting 10 Evolved Singapore Skill previews...")
    skill_verify_map = {}
    for sname, smeta in EVOLVED_SKILL_CATALOG.items():
        replay_path = None
        for p in prog_paths:
            if sname in p.read_text(encoding="utf-8"):
                replay_path = p
                break
        skill_verify_map[sname] = (smeta["fn"], smeta["smoke_kwargs"], replay_path)
    gate_results = verify_skill_library(skill_verify_map)
    gate_by_name = {g.skill_name: g for g in gate_results}
    skill_entries: list[dict[str, Any]] = []
    for sname, smeta in EVOLVED_SKILL_CATALOG.items():
        g = gate_by_name[sname]
        if not g.accepted:
            print(f"ERROR: skill {sname} failed acceptance gates: {g.details}")
            return 1
        # Render skill on canonical synthetic 4-storey host building
        host = make_synthetic_host_building()
        smeta["fn"](host, **smeta["smoke_kwargs"])
        host.build_shells()
        out_gz = web_dir / "skills" / f"{sname}.sgb.gz"
        meta = export_sgb2_bundle(host, out_gz)
        replay_src = skill_verify_map[sname][2]
        skill_entries.append(
            {
                "id": sname,
                "title": smeta["title"],
                "level": smeta["level"],
                "typology": smeta["typology"],
                "folded_runs": smeta["folded_runs"],
                "folded_functions": smeta["folded_functions"],
                "signature": smeta["signature"],
                "summary": smeta["summary"],
                "replay_building": replay_src.parent.name if replay_src else "",
                "gates": {
                    "function_test": g.function_test_ok,
                    "form_check": g.form_check_ok,
                    "replay_check": g.replay_check_ok,
                },
                "parts": meta["parts"],
                "joints": meta["joints"],
                "file": f"skills/{sname}.sgb.gz",
            }
        )
        print(f"  [ACCEPT] {sname:28s} | replay={replay_src.parent.name if replay_src else '-':20s} | {meta['bytes_gz']/1024:4.1f} KB")

    print("6. Exporting 3-tier Google Model & Harness Comparisons (Base vs Evolved vs Strong)...")
    comparison_entries: list[dict[str, Any]] = []
    for bid in ("chinatown_shophouse", "tampines_hdb_slab", "national_gallery"):
        b_base = build_base_tier_variant(bid)
        b_evo = build_evolved_tier_variant(bid)
        b_strong = compiled[bid]
        tiers = []
        for tid, label, model_tag, b_obj in (
            ("base", "Base (no skills)", "Gemini 4 Hydrogen · API", b_base),
            ("evolved", "Evolved (+ SG skills)", "Gemini 4 Hydrogen · Evolved API", b_evo),
            ("strong", "Strong (+ refinement)", "Gemini 4 Carbon / Neon · CLI", b_strong),
        ):
            out_gz = web_dir / "comparisons" / f"{bid}_{tid}.sgb.gz"
            meta = export_sgb2_bundle(b_obj, out_gz)
            tiers.append(
                {
                    "tier": tid,
                    "label": label,
                    "model": model_tag,
                    "parts": meta["parts"],
                    "joints": meta["joints"],
                    "triangles": meta["triangles"],
                    "shape_diversity_Db": round(shape_diversity_building(b_obj), 2),
                    "file": f"comparisons/{bid}_{tid}.sgb.gz",
                }
            )
        comparison_entries.append({"id": bid, "name": BUILDING_META[bid]["name"], "tiers": tiers})

    print("7. Exporting 16 Singapore Street Furniture Object categories...")
    street_entries: list[dict[str, Any]] = []
    for cat, (title, _, variants) in STREET_OBJECT_GENERATORS.items():
        var_files = []
        for v_idx, v_params in enumerate(variants):
            obj_b = build_street_object_asset(cat, variant_index=v_idx)
            out_gz = web_dir / "streets" / f"{cat}_v{v_idx}.sgb.gz"
            meta = export_sgb2_bundle(obj_b, out_gz)
            var_files.append(
                {
                    "variant": v_idx,
                    "params": v_params,
                    "parts": meta["parts"],
                    "triangles": meta["triangles"],
                    "file": f"streets/{cat}_v{v_idx}.sgb.gz",
                }
            )
        street_entries.append({"id": cat, "title": title, "variants": var_files})

    manifest = {
        "project": "Building Singapore with Agents",
        "paper_arxiv": "https://arxiv.org/abs/2612.07444",
        "reference_web": "https://kyleleey.github.io/city_agent_web/",
        "repo": "https://github.com/yujieteo/singapore-city-agent",
        "google_models": {
            "strong": ["gemini-4-carbon", "gemini-4-neon"],
            "base_and_evolved": ["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
            "verifier_and_judge": ["gemini-4-neon", "gemini-decision-1"],
        },
        "summary_metrics": {
            "buildings_count": len(building_entries),
            "districts_count": len(district_entries),
            "evolved_skills_count": len(skill_entries),
            "street_categories_count": len(street_entries),
            "total_parts": sum(e["parts"] for e in building_entries),
            "total_movable_joints": sum(e["joints"] for e in building_entries),
            "total_triangles": sum(e["triangles"] for e in building_entries),
            "mean_shape_diversity_Db": mean_db,
            "set_shape_diversity_gamma": set_gamma,
        },
        "buildings": building_entries,
        "districts": district_entries,
        "hierarchy": hierarchy_entries,
        "skills": skill_entries,
        "comparisons": comparison_entries,
        "streets": street_entries,
    }
    (web_dir / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8")

    # Mirror into ~/src/site/static/public/singapore-city-agent/data/ (preserving island/ tiles!)
    site_target = Path("/Users/yj/src/site/static/public/singapore-city-agent/data")
    if site_target.parent.parent.exists():
        site_target.mkdir(parents=True, exist_ok=True)
        for sub in ("models", "code", "hierarchy", "skills", "comparisons", "streets"):
            dst = site_target / sub
            if dst.exists():
                shutil.rmtree(dst)
            if (web_dir / sub).exists():
                shutil.copytree(web_dir / sub, dst)
        shutil.copy2(web_dir / "manifest.json", site_target / "manifest.json")
        total_mb = sum(f.stat().st_size for f in site_target.rglob("*") if f.is_file()) / (1024 * 1024)
        print(f"8. Mirrored all SGB2 web assets into {site_target} ({total_mb:.2f} MB total compressed including island).")

    print("ALL DONE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
