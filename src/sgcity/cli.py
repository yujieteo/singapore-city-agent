"""Command-line interface for Building Singapore with Agents (sgcity)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bsdk_v4.export import export_webgl_bundle
from bsdk_v4.spec import save_spec
from sgcity.agents import GeminiBuilderAgent, MODEL_CONFIGS
from sgcity.compiler import BuildingCompiler
from sgcity.evolving import verify_skill_library
from sgcity.grounding import draft_spec_from_evidence, fetch_osm_building, revise_spec_with_gemini
from sgcity.island import build_singapore_island_dataset
from sgcity.library.skills import EVOLVED_SKILL_CATALOG
from sgcity.metrics import articulation_success_rate, shape_diversity_building, shape_diversity_set


def cmd_ground(args: argparse.Namespace) -> int:
    ev = fetch_osm_building(args.lat, args.lon, radius_m=args.radius)
    spec = draft_spec_from_evidence(ev, building_id=args.id)
    if args.revise:
        spec = revise_spec_with_gemini(spec, ev, model=args.model)
    out = Path(args.out)
    save_spec(spec, out)
    print(f"Grounded {spec.site.name} ({spec.site.osm_id}) -> {out}")
    print(f"  Footprint: {spec.site.area:.1f} m^2 | Height: {spec.total_height:.1f} m | Storeys: {spec.total_storeys}")
    issues = spec.check()
    if issues:
        print("  Spec issues:", issues)
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    compiler = BuildingCompiler()
    res = compiler.compile_file(args.program, export_dir=args.urdf_out)
    print(res.format_feedback())
    if res.ok and res.building is not None and args.web_out:
        meta = export_webgl_bundle(res.building, args.web_out)
        print(f"Exported WebGL bundle -> {args.web_out} ({meta['bytes_gz']} bytes)")
    return 0 if res.ok else 1


def cmd_build(args: argparse.Namespace) -> int:
    registry = {
        k: {"summary": v["summary"], "signature": v["signature"], "doc": v["fn"].__doc__ or ""}
        for k, v in EVOLVED_SKILL_CATALOG.items()
    }
    agent = GeminiBuilderAgent(
        config_name=args.config,
        max_turns=args.max_turns,
        skill_registry=registry if MODEL_CONFIGS[args.config].get("use_skills", True) else {},
    )
    res, trace = agent.run(args.run_dir)
    print(
        f"Run finished: ok={trace.final_ok}, turns={trace.turns}, "
        f"compiles={trace.compile_attempts} (fail={trace.compile_failures}), "
        f"cost=${trace.estimated_cost_usd:.4f}"
    )
    return 0 if res is not None and res.ok else 1


def cmd_verify_skills(args: argparse.Namespace) -> int:
    bdir = Path(args.buildings_dir) if args.buildings_dir else None
    skill_map = {}
    for k, meta in EVOLVED_SKILL_CATALOG.items():
        replay_path = None
        if bdir and bdir.exists():
            for cand in sorted(bdir.glob("*/building.py")):
                if k in cand.read_text(encoding="utf-8"):
                    replay_path = cand
                    break
        skill_map[k] = (meta["fn"], meta["smoke_kwargs"], replay_path)
    results = verify_skill_library(skill_map)
    all_ok = True
    for r in results:
        status = "ACCEPT" if r.accepted else "REJECT"
        if not r.accepted:
            all_ok = False
        print(
            f"[{status}] {r.skill_name:28s} | fn_test={r.function_test_ok} "
            f"| form={r.form_check_ok} | replay={r.replay_check_ok}"
        )
        if not r.accepted:
            print("   details:", json.dumps(r.details))
    return 0 if all_ok else 1


def cmd_eval(args: argparse.Namespace) -> int:
    compiler = BuildingCompiler()
    buildings = []
    rows = []
    for p in sorted(Path(args.buildings_dir).glob("*/building.py")):
        res = compiler.compile_file(p)
        if not res.ok or res.building is None:
            print(f"[FAIL] {p}: {res.summary}")
            continue
        b = res.building
        buildings.append(b)
        db = shape_diversity_building(b)
        art = articulation_success_rate(b)
        rows.append(
            {
                "id": b.spec.site.building_id,
                "name": b.spec.site.name,
                "district": b.spec.site.district,
                "storeys": len(b.storeys),
                "parts": len(b.parts),
                "joints": len(b.movable_joints()),
                "triangles": b.total_triangles(),
                "shape_diversity_Db": round(db, 2),
                "articulation_ok": art,
            }
        )
    gamma = round(shape_diversity_set(buildings), 2)
    mean_db = round(sum(r["shape_diversity_Db"] for r in rows) / max(len(rows), 1), 2)
    print(json.dumps({"count": len(rows), "mean_Db": mean_db, "set_gamma": gamma, "buildings": rows}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sgcity", description="Building Singapore with Agents CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_g = sub.add_parser("ground", help="Ground a Singapore lat/lon from OSM + OneMap into spec.json")
    p_g.add_argument("--lat", type=float, required=True)
    p_g.add_argument("--lon", type=float, required=True)
    p_g.add_argument("--radius", type=float, default=65.0)
    p_g.add_argument("--id", type=str, default=None)
    p_g.add_argument("--revise", action="store_true", help="Run Gemini web-grounded spec revision")
    p_g.add_argument("--model", type=str, default="gemini-4-hydrogen")
    p_g.add_argument("--out", type=str, required=True)
    p_g.set_defaults(func=cmd_ground)

    p_c = sub.add_parser("compile", help="Compile and verify a building.py program")
    p_c.add_argument("program", type=str)
    p_c.add_argument("--urdf-out", type=str, default=None)
    p_c.add_argument("--web-out", type=str, default=None)
    p_c.set_defaults(func=cmd_compile)

    p_b = sub.add_parser("build", help="Run Google Gemini Interactions API builder loop on a run directory")
    p_b.add_argument("run_dir", type=str)
    p_b.add_argument("--config", type=str, default="evolve-hydrogen", choices=sorted(MODEL_CONFIGS))
    p_b.add_argument("--max-turns", type=int, default=60)
    p_b.set_defaults(func=cmd_build)

    p_v = sub.add_parser("verify-skills", help="Run all 3 independent acceptance gates on the Singapore skill library")
    p_v.add_argument("--buildings-dir", type=str, default="buildings")
    p_v.set_defaults(func=cmd_verify_skills)

    p_e = sub.add_parser("eval", help="Evaluate shape diversity (D_b, gamma) and articulation across buildings")
    p_e.add_argument("buildings_dir", type=str)
    p_e.set_defaults(func=cmd_eval)

    p_i = sub.add_parser("island", help="Compile an OSM .pbf extract of Singapore into 3D island spatial tiles")
    p_i.add_argument("pbf", type=str, help="Path to Singapore.osm.pbf")
    p_i.add_argument("--out", type=str, default="web_data/island")
    p_i.set_defaults(func=lambda a: (build_singapore_island_dataset(a.pbf, a.out), 0)[1])

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
