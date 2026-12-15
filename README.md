# Building Singapore with Agents

An open-source implementation of [*Building New York City with Agents*](https://arxiv.org/abs/2612.07444) ([`kyleleey.github.io/city_agent_web`](https://kyleleey.github.io/city_agent_web/)) adapted for **Singapore** and powered by **Google Gemini 4 / 3.5** models over the `google-genai` Interactions API.

- **Interactive 3D web viewer**: [teoyujie.org/singapore-city-agent/](https://teoyujie.org/singapore-city-agent/)
- **All 134,489 OpenStreetMap buildings across the entire island of Singapore** (including **+4,316 real courtyard building wings** from 1,597 OSM `type=multipolygon` building relations, **836 `type=building` 3D relation parts**, **+57 synthesized wings** across 47 unmapped school/civic compounds, and **+51 recovered orphan civic landmarks** such as Woodlands Regional Library & Marine Parade Community Club, with **101,914 labelled** via exact prepared-polygon containment, parent inheritance & interior POI/address joins) compiled from raw `.osm.pbf` into a v5 4 km macro-chunked + 240-tile compact `SGT5` binary (`.sgt.gz`, 8.25 MB total) 2 km × 2 km spatial 3D pyramid (`sgcity.island`) with 2,933 coplanar `building`/`building:part` parent shells suppressed, −4 cm party-wall expansion joints, 12 exact island coastlines, **92 multipolygon reservoirs & rivers**, **2,961 stratified green reserves/parks/lawns**, **101,494 4-species 3D tropical trees** (Rain Trees, Palms, Dipterocarp rainforest emergents, and all 18 Gardens by the Bay Supertrees), **60,464 road-aligned multi-part 3D street objects across all 16 Singapore categories** (**6,501 named** LTA bus stops, MRT exits, ERP gantries, taxi stands & EV chargers), **1,723 instant overview MRT/landmark/park labels**, expressways, MRT lines, and an 89,802-entry search index (~11.8 MB gzipped total)
- **16 flagship full-articulated URDF Singapore landmarks** across the Civic District, Marina Bay, Chinatown, Kampong Gelam, Joo Chiat, Duxton, and Tampines
- **2 assembled Singapore precincts** (Chinatown Pagoda St + Tampines HDB St 21) combining buildings, deterministic OSM roads, and 16 parametric Singapore street objects
- **10 gate-verified Singapore evolved skills** (`add_five_foot_way`, `add_louvered_shutters`, `add_hdb_void_deck`, `add_hdb_corridor`, `add_tropical_sunshade`, `add_ac_ledge`, `add_curtain_wall_system`, `add_pitched_terracotta_roof`, `add_bracketed_cornice`, `add_rooftop_water_tank`)

## Google Model Stack (`google-genai >= 3.8.0`)

| Role | Google Model | Thinking Level | Instantiation |
| :--- | :--- | :--- | :--- |
| Strong builder & refinement coder | `gemini-4-carbon` / `gemini-4-neon` | `high` / `xhigh` | API (`Interactions`) or CLI |
| Visual critic & VLM ranking judge | `gemini-4-neon` | `high` | API (`Interactions`) |
| Base & evolved city-scale builder | `gemini-4-hydrogen` | `high` | API (`Interactions`) |
| High-throughput fill blocks | `gemini-3.5-flash-lite` | `medium` | API (`Interactions`) |
| Stateless judge & grounding | `gemini-4-hydrogen` + `gemini-decision-1` | `medium` | API (`store=False` / `v1beta`) |

## Quick Start

```bash
uv sync --extra dev

# 1. Run full test suite (geometry kernel, 6-step compiler, 3 acceptance gates, all 16 buildings & 16 street objects)
uv run pytest -v

# 2. Verify all 10 evolved Singapore skills against all 3 independent acceptance gates
uv run sgcity verify-skills --buildings-dir buildings

# 3. Compile any building to URDF + OBJ + gzipped WebGL bundle
uv run sgcity compile buildings/chinatown_shophouse/building.py \
  --urdf-out runs/chinatown/urdf \
  --web-out runs/chinatown/chinatown.bld.json.gz

# 4. Evaluate shape diversity (D_b, set gamma) and articulation success across all buildings
uv run sgcity eval buildings

# 5. Ground any Singapore coordinate from live OSM Overpass (+ optional Gemini Search revision)
uv run sgcity ground --lat 1.2837 --lon 103.8442 --out runs/new_bldg/spec.json
# With GEMINI_API_KEY set:
# uv run sgcity ground --lat 1.2837 --lon 103.8442 --revise --out runs/new_bldg/spec.json
# uv run sgcity build runs/new_bldg --config evolve-hydrogen

# 6. Rebuild and export all WebGL bundles + manifest
uv run python scripts/export_all_assets.py
```

## Architecture

- `src/bsdk_v4/kernel/geometry.py`: Headless 3D geometry kernel (`trimesh`, `manifold3d`, `shapely`, `numpy`) implementing all solid/flat primitives, transforms, manifold booleans, 2D profiles, classical/tropical moldings, spline paths, generators (`extrude`, `revolve`, `loft`, `sweep`, `molding_sweep`, `screw`, `tube`), modifiers, and deformations.
- `src/bsdk_v4/spec.py` & `src/bsdk_v4/building.py`: Six-level hierarchy (`L0` Site → `L1` Massing → `L2` Storeys with hollow shells & carved openings → `L3` Facade system → `L4` Element families → `L5` Shapes).
- `src/bsdk_v4/export.py`: Simulation-ready URDF + OBJ exporter and compact `int16`-quantised gzipped WebGL skinned-mesh exporter (`RGBA32F` bone-matrix texture, 2 draw calls for opaque + glass).
- `src/sgcity/grounding.py`: Live OpenStreetMap Overpass + OneMap Singapore + optional Gemini Google Search grounding into `spec.json`.
- `src/sgcity/compiler.py`: 6-step deterministic compiler (import gate, execution, structural validation, root connectivity, `run_tests()` + declared facts, URDF export) + floating-part & joint-clearance checks.
- `src/sgcity/agents.py`: Google Gemini Interactions API builder loop (with plan gate and headless 2×2 renders), two-stage Visual Refinement (Critic → Coder → stateless Judge), shuffled VLM ranking evaluator, and CLI harness orchestrator.
- `src/sgcity/evolving.py`: AST candidate extractor + all 3 independent acceptance gates (canonical 4-storey host function test, static AST form check, replay swap check).
- `src/sgcity/streets.py`: Deterministic OSM road layer generator + 16 parametric Singapore street-furniture generators.
- `web/`: Complete zero-dependency TypeScript + WebGL2 full-island 3D renderer and mobile-TBDR optimization engine (`web/src/sgcity/reticulate.ts`, `web/src/entry/sgcity-worker.ts`, `web/src/sgcity/map3d.ts`, `web/src/sgcity/webgl.ts`, `web/src/entry/sgcity.ts`, plus `web/tests/reticulate.test.ts`): 20-byte quantized tile meshes, 20-byte quantized GPU-instanced Strong+Refinement architectural & street-object kits (`-37.5%` VRAM), indexed 20-vertex cube EBO (`-33.3%` vertex invocations), adaptive `175 m` street-zoom hardware `sampler2DShadow` PCF shadows, front-to-back TBDR Early-Z sorting, parallel Web Worker pool, `SGT5` binary tile streaming, and 6 analytic `fwidth()` anti-aliased facade shaders covering all 12 Singapore building typologies.
- `buildings/`: Standalone `spec.json` + `building.py` + exported `urdf/` for all 16 Singapore buildings.

## License

MIT
