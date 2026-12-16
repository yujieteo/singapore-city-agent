// Interactive 3D web viewer for "Building Singapore with Agents" at /singapore-city-agent/.
// Combines:
//   0. Full-Island Interactive 3D Map of ALL 130,487 deduplicated OSM Singapore buildings,
//      2,961 stratified green reserves/parks, 101,476 instanced 3D tropical trees, roads,
//      coastlines, reservoirs, MRT lines & 13,863 mapped street objects (240 streamed 2 km tiles)
//   1. Interactive Articulated 3D URDF Inspector (16 flagship Singapore landmarks + 2 precincts)
//   2. Synchronised 3-Way Google Gemini Model & Harness Comparison (Base vs Evolved vs Strong)
//   3. Interactive 8-Step Pipeline Walkthrough
//   4. Six-Level Building Hierarchy Explorer (L0-L5 + Articulated) in live WebGL2
//   5. Harness Evolving: 10 Gate-Verified Singapore Architectural Skills in live WebGL2
//   6. Singapore Street Objects Gallery: 16 Parametric Categories in live WebGL2

import { applyCss } from "../css.ts";
import { escapeHtml } from "../html.ts";
import {
  SingaporeMap3D,
  TYPOLOGY_PALETTE,
  fetchGzipJson,
  type IslandOverview,
  type MapLookMode,
  type PickedBuilding,
} from "../sgcity/map3d.ts";
import { BldViewer, loadBldPayload, type BldPayload, type LookMode } from "../sgcity/webgl.ts";
import { rec2020LinearToDisplayTs } from "../sgcity/sgb2.ts";

const DATA_ROOT = "/singapore-city-agent/data";
const ASSET_VER = "v9";

interface BuildingEntry {
  id: string;
  name: string;
  district: string;
  typology: string;
  address: string;
  lat: number;
  lon: number;
  map_scale_xz?: number;
  map_scale_y?: number;
  map_yaw_deg?: number;
  hero_radius_m?: number;
  osm_id: string;
  summary: string;
  storeys: number;
  height_m: number;
  footprint_m2: number;
  parts: number;
  joints: number;
  triangles: number;
  bytes_gz: number;
  shape_diversity_Db: number;
  articulation_ok: number;
  file: string;
  code_file?: string;
  code?: string;
  spec?: Record<string, unknown>;
}

interface DistrictEntry {
  id: string;
  name: string;
  district: string;
  summary: string;
  parts: number;
  joints: number;
  triangles: number;
  bytes_gz: number;
  file: string;
}

interface HierarchyEntry {
  key: string;
  label: string;
  source: string;
  caption: string;
  articulate: boolean;
  parts: number;
  joints: number;
  triangles: number;
  file: string;
}

interface SkillEntry {
  id: string;
  title: string;
  level: string;
  typology: string;
  folded_runs: number;
  folded_functions: number;
  signature: string;
  summary: string;
  replay_building: string;
  gates: { function_test: boolean; form_check: boolean; replay_check: boolean };
  parts: number;
  joints: number;
  file: string;
}

interface ComparisonTier {
  tier: string;
  label: string;
  model: string;
  parts: number;
  joints: number;
  triangles: number;
  shape_diversity_Db: number;
  file: string;
}

interface ComparisonEntry {
  id: string;
  name: string;
  tiers: ComparisonTier[];
}

interface StreetVariant {
  variant: number;
  params: Record<string, unknown>;
  parts: number;
  triangles: number;
  file: string;
}

interface StreetEntry {
  id: string;
  title: string;
  variants: StreetVariant[];
}

interface Manifest {
  summary_metrics: {
    buildings_count: number;
    districts_count: number;
    evolved_skills_count: number;
    street_categories_count: number;
    total_parts: number;
    total_movable_joints: number;
    total_triangles: number;
    mean_shape_diversity_Db: number;
    set_shape_diversity_gamma: number;
  };
  buildings: BuildingEntry[];
  districts: DistrictEntry[];
  hierarchy: HierarchyEntry[];
  skills: SkillEntry[];
  comparisons: ComparisonEntry[];
  streets: StreetEntry[];
}

type SearchRow = [string, string, number, number, number, number, number]; // [name, addr, typ, x, z, h, osmId]

const RULES = `
.sgc { display: grid; gap: 38px; margin: 22px 0 36px; min-width: 0; }
.sgc > *, .sgc-sec > * { min-width: 0; }
.sgc-wide { width: min(1140px, calc(100vw - 2 * var(--gutter))); margin-left: 50%; transform: translateX(-50%); }
.sgc-sec { display: grid; gap: 12px; min-width: 0; }
.sgc-sec h2 { margin: 0; font-size: 1.25rem; letter-spacing: -0.015em; }
.sgc-sub { margin: 0; color: var(--muted); font-size: var(--small); }
.sgc-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.sgc-kpi { padding: 12px 14px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); }
.sgc-kpi strong { display: block; font-size: 1.25rem; font-variant-numeric: tabular-nums; line-height: 1.2; }
.sgc-kpi span { font-size: 0.78rem; color: var(--muted); }
.sgc-bar { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
.sgc-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 8px; }
.sgc-card { display: grid; gap: 3px; text-align: left; padding: 10px 12px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); cursor: pointer; transition: transform var(--press-duration) var(--ease-out), background-color var(--fade-duration), border-color var(--fade-duration); }
.sgc-card strong { font-size: 0.84rem; line-height: 1.3; color: var(--ink); }
.sgc-card span { font-size: 0.74rem; color: var(--muted); font-variant-numeric: tabular-nums; }
@media (hover: hover) and (pointer: fine) { .sgc-card:hover { background: var(--gray2); border-color: var(--gray7); } }
.sgc-card[data-active=true] { background: var(--gray3); border-color: var(--ink); }
.sgc-stage { position: relative; border: 1px solid var(--line); border-radius: var(--radius); background: #f7f7f5; overflow: hidden; }
.sgc-canvas { display: block; width: 100%; height: 480px; cursor: grab; touch-action: none; }
.sgc-canvas:active { cursor: grabbing; }
.sgc-canvas-map { height: 600px; background: #e8eff5; }
.sgc-label-canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.sgc-canvas-md { height: 340px; }
.sgc-canvas-sm { height: 265px; }
.sgc-hud { position: absolute; left: 12px; bottom: 10px; padding: 4px 10px; border-radius: 4px; background: rgba(253,253,252,0.92); border: 1px solid var(--line); font-size: 0.75rem; color: var(--ink); font-variant-numeric: tabular-nums; pointer-events: none; max-width: calc(100% - 24px); }
.sgc-map-hint { position: absolute; right: 12px; top: 10px; padding: 4px 9px; border-radius: 4px; background: rgba(253,253,252,0.88); border: 1px solid var(--line); font-size: 0.72rem; color: var(--muted); pointer-events: none; }
@media (max-width: 780px) {
  .sgc-wide { width: 100%; margin-left: 0; transform: none; }
  .sgc-map-hint { display: none; }
  .sgc-canvas-map { height: 420px; }
  .sgc-hud { left: 8px; right: 8px; bottom: 8px; max-width: none; font-size: 0.68rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .sgc-input { min-width: 0; width: 100%; }
  .sgc-search-wrap { flex: 1 1 100%; max-width: 100%; }
  .sgc-slider { width: 120px; }
  .sgc-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.sgc-controls { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; padding: 11px 14px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); }
.sgc-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.sgc-label { font-size: 0.78rem; color: var(--muted); font-weight: 500; }
.sgc-input { padding: 7px 11px; border: 1px solid var(--gray4); border-radius: var(--radius); background: var(--bg); color: var(--ink); font: var(--small)/1.4 var(--sans); min-width: 240px; flex: 1 1 240px; }
.sgc-input:focus-visible { outline: 2px solid transparent; box-shadow: var(--focus-ring); }
.sgc-search-wrap { position: relative; display: flex; flex: 1 1 260px; max-width: 420px; }
.sgc-search-list { position: absolute; left: 0; right: 0; top: calc(100% + 4px); z-index: 20; background: var(--card); border: 1px solid var(--gray7); border-radius: var(--radius); box-shadow: var(--shadow); max-height: 280px; overflow-y: auto; display: grid; }
.sgc-search-item { display: flex; justify-content: space-between; gap: 10px; text-align: left; padding: 8px 11px; background: transparent; border: 0; border-bottom: 1px solid var(--line); cursor: pointer; font: 0.8125rem/1.35 var(--sans); color: var(--ink); }
@media (hover: hover) and (pointer: fine) { .sgc-search-item:hover { background: var(--gray2); } }
.sgc-search-item span { color: var(--muted); font-size: 0.74rem; white-space: nowrap; }
.sgc-slider { width: 150px; accent-color: var(--ink); cursor: pointer; }
.sgc-check { display: inline-flex; align-items: center; gap: 6px; font-size: 0.8125rem; cursor: pointer; user-select: none; }
.sgc-legend { display: flex; flex-wrap: wrap; gap: 6px 10px; padding: 10px 14px; background: var(--chip); border: 1px solid var(--line); border-radius: var(--radius); font-size: 0.76rem; }
.sgc-leg-item { display: inline-flex; align-items: center; gap: 5px; }
.sgc-swatch { width: 11px; height: 11px; border-radius: 2px; border: 1px solid rgba(0,0,0,0.16); display: inline-block; }
.sgc-meta-box { display: grid; gap: 8px; padding: 14px 16px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); font-size: var(--small); }
.sgc-meta-row { display: flex; flex-wrap: wrap; gap: 8px 18px; color: var(--muted); font-size: 0.8rem; font-variant-numeric: tabular-nums; }
.sgc-code { margin: 8px 0 0; padding: 12px; background: var(--chip); border: 1px solid var(--line); border-radius: var(--radius); font: var(--code)/1.45 var(--mono); overflow-x: auto; max-width: 100%; max-height: 360px; white-space: pre; }
.sgc-split { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 14px; align-items: start; }
@media (max-width: 780px) { .sgc-split { grid-template-columns: 1fr; } .sgc-canvas { height: 340px; } }
.sgc-compare { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 820px) { .sgc-compare { grid-template-columns: 1fr; } }
.sgc-cmp-card { display: grid; gap: 6px; padding: 10px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); }
.sgc-cmp-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.sgc-cmp-head strong { font-size: 0.85rem; }
.sgc-cmp-head span { font-size: 0.72rem; color: var(--muted); font-family: var(--mono); }
.sgc-cmp-stats { font-size: 0.75rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.sgc-wf-card { display: grid; gap: 12px; padding: 16px; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); }
.sgc-wf-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }
.sgc-badge { display: inline-block; padding: 2px 8px; border-radius: 99px; background: var(--gray3); border: 1px solid var(--line); font-size: 0.74rem; font-family: var(--mono); color: var(--ink); }
.sgc-badge-ok { background: #e8f5ec; border-color: #b7dfc4; color: #1a5c32; }
.sgc-gates { display: flex; flex-wrap: wrap; gap: 6px; }
.sgc-hidden { display: none; }
`;

interface WorkflowStep {
  num: number;
  short: string;
  title: string;
  stage: string;
  body: string;
  artifactTitle: string;
  artifactCode: string;
}

const WORKFLOW_STEPS: readonly WorkflowStep[] = [
  {
    num: 1,
    short: "Evidence",
    title: "1. Multi-modal Singapore data retrieval",
    stage: "Grounding G",
    body: "Starting from OpenStreetMap Singapore (130,487 deduplicated building footprints, 2,961 nature reserves & parks, 101,476 3D tropical trees, 277,080 roads, and 13,863 street objects inside OSM relation 536780), OneMap Singapore metadata, and Google Gemini Search + Maps Grounding, the grounding module assembles multi-modal evidence E(x) for each building.",
    artifactTitle: "Retrieved OSM + OneMap Evidence E(x)",
    artifactCode: `{
  "osm_id": "way/172769460",
  "name": "Pagoda Street Heritage Shophouse",
  "district": "Chinatown · Outram Planning Area",
  "coordinates": [1.2837, 103.8442],
  "footprint_area_m2": 99.8,
  "tags": { "building": "shophouse", "building:levels": "3", "roof:shape": "gabled" }
}`,
  },
  {
    num: 2,
    short: "Spec (L0–L2)",
    title: "2. Coarse building specification",
    stage: "spec.json",
    body: "Before any Python code is written, raw evidence is compiled into spec.json fixing L0 (metric site footprint), L1 (vertical massing zones with base/roof heights), and L2 (storey bands). Two survey-protection rules prevent the revision agent from moving surveyed footprints or increasing spec inconsistencies.",
    artifactTitle: "spec.json (L0 Site · L1 Massing · L2 Storeys)",
    artifactCode: `{
  "zones": [{ "name": "main", "z_min": 0.0, "z_max": 11.4, "roof_shape": "gabled", "roof_height": 2.6 }],
  "bands": [
    { "role": "base",  "count": 1, "height": 4.2, "zone": "main" },
    { "role": "shaft", "count": 1, "height": 3.6, "zone": "main" },
    { "role": "crown", "count": 1, "height": 3.6, "zone": "main" }
  ]
}`,
  },
  {
    num: 3,
    short: "Plan & verify",
    title: "3. Plan gate, program synthesis, and 6-step compiler",
    stage: "Gemini API / CLI",
    body: "The coding agent (Gemini 4 Carbon / Neon for strong runs; Gemini 4 Hydrogen for city scale) must declare deterministic facts and pass submit_plan before write_file is unlocked. Every edit passes through the 6-step BuildingCompiler plus headless 2×2 renders.",
    artifactTitle: "Compiler closed-loop signal (s_geo + s_vis)",
    artifactCode: `STATUS: COMPILE OK
SUMMARY: Pagoda Street Heritage Shophouse: 3 storeys, 106 parts, 22 movable joints, 9248 tris (0 warnings)
CHECKS: [1/6] imports ✓ · [2/6] execution ✓ · [3/6] validation ✓ · [4/6] connectivity ✓ · [5/6] tests ✓ · [6/6] urdf_export ✓`,
  },
  {
    num: 4,
    short: "L3–L5 code",
    title: "4. Authoring L3 facade, L4 element families, and L5 shapes",
    stage: "building.py",
    body: "assemble(load_spec('spec.json')) constructs L0–L2 hollow shells with floor slabs. The agent authors L3 carved openings, L4 element families (five-foot way, louvered shutters, pilasters, bracketed cornice, pitched terracotta jack roof), and L5 revolved/swept solid shapes.",
    artifactTitle: "Excerpt from buildings/chinatown_shophouse/building.py",
    artifactCode: `b = assemble(load_spec(HERE / "spec.json"))
add_five_foot_way(b, side="front", bays=3, arcade_depth=1.65)
add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=3, with_fanlight=True)
add_shophouse_pilasters(b)
add_bracketed_cornice(b, storey=b.storeys[-1], side="front", projection=0.45, bracket_count=9)
add_pitched_terracotta_roof(b, pitch_height=2.6, eave_overhang=0.55, with_jack_roof=True)`,
  },
  {
    num: 5,
    short: "Refine",
    title: "5. Optional two-stage local visual refinement",
    stage: "Critic → Coder → Judge",
    body: "A VLM Critic (Gemini 4 Neon) inspects wide and close-up renders to freeze localized geometry defects; a Coder (Gemini 4 Carbon) repairs each defect as a modular reusable function; and a fresh, stateless VLM Judge (Gemini 4 Hydrogen, store=False) rates every defect as solved, improved, or unsolved.",
    artifactTitle: "Refinement Critic → Stateless Judge trace",
    artifactCode: `CRITIC DEFECTS (frozen):
  [L4] upper_facade: "Lacks turned balustrade along 2F veranda & glazed ceramic tile dado."
  [L5] window_heads: "Rectangular lintels lack Peranakan radial timber fanlight arches."
STATELESS JUDGE (Round 2): upper_facade -> "solved" | window_heads -> "solved"`,
  },
  {
    num: 6,
    short: "URDF twin",
    title: "6. Articulated simulation-ready URDF & 2-draw-call WebGL bundle",
    stage: "Export",
    body: "Every named link exports to standard URDF + OBJ meshes with exact revolute/prismatic joint origins, axes, and limits, plus an int16-quantised gzipped WebGL payload rendered in 2 draw calls via a WebGL2 RGBA32F bone-matrix texture.",
    artifactTitle: "Exported URDF joint snippet",
    artifactCode: `<joint name="j_shutter_win_shutter_s1_b1_0" type="revolute">
  <parent link="site_base"/><child link="shutter_win_shutter_s1_b1_0"/>
  <origin xyz="-0.4896 -7.8000 4.8480" rpy="0 0 0"/><axis xyz="0 0 1"/>
  <limit lower="0.0000" upper="1.8500" effort="50.0" velocity="1.0"/>
</joint>`,
  },
  {
    num: 7,
    short: "Evolving",
    title: "7. Harness evolving & 3 independent acceptance gates",
    stage: "Library L*",
    body: "An AST pre-pass extracts all top-level functions from paired strong vs. base Singapore runs and merges recurring vernacular structures into parameterised skills. No skill enters L* unless it passes all 3 automated gates (function test, static AST form check, replay swap check).",
    artifactTitle: "sgcity verify-skills — All 3 Independent Gates",
    artifactCode: `[ACCEPT] add_five_foot_way           | fn_test=True | form=True | replay=chinatown_shophouse
[ACCEPT] add_louvered_shutters       | fn_test=True | form=True | replay=chinatown_shophouse
[ACCEPT] add_hdb_void_deck           | fn_test=True | form=True | replay=pinnacle_duxton
[ACCEPT] add_hdb_corridor            | fn_test=True | form=True | replay=peoples_park_complex
[ACCEPT] add_rooftop_water_tank      | fn_test=True | form=True | replay=ocbc_centre`,
  },
  {
    num: 8,
    short: "Island deploy",
    title: "8. Island-wide deployment: all 130,487 Singapore buildings & 101,476 3D trees",
    stage: "Singapore Island",
    body: "The evolved skill library scales across all 130,487 deduplicated mapped buildings inside Singapore’s national boundary (2,511 coplanar parent shells suppressed to eliminate z-fighting; 240 spatial 2 km × 2 km tiles), rendered in a zero-flicker WebGL2 engine with 2048 px PCF directional shadows, analytic fwidth() anti-aliased facades, GPU-instanced overview buildings, 2,961 green reserves/parks, and 101,476 3D equatorial rain trees and palms.",
    artifactTitle: "Compiled Singapore Island Pyramid (v2)",
    artifactCode: `Buildings:      130,487 deduplicated (2,511 coplanar parent shells suppressed)
Greenery:       2,961 nature reserves/parks/lawns · 101,476 instanced 3D tropical trees
Spatial tiles:  240 x (2 km x 2 km) gzipped tiles (8.75 MB total)
Overview + Map: 2.01 MB overview + 1.13 MB search index (74,410 searchable entries)`,
  },
];

function fmtInt(n: number): string {
  return n.toLocaleString("en-US");
}

function injectStyles(): void {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync(RULES);
  document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
}

async function init(): Promise<void> {
  const mount = document.getElementById("sg-city-agent");
  if (!mount) return;
  injectStyles();

  mount.innerHTML = `<p class="muted">Loading Singapore island 3D map &amp; building dataset…</p>`;
  let manifest: Manifest;
  let overview: IslandOverview;
  try {
    [manifest, overview] = await Promise.all([
      fetch(`${DATA_ROOT}/manifest.json?v=${ASSET_VER}`).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<Manifest>;
      }),
      fetchGzipJson<IslandOverview>(`${DATA_ROOT}/island/overview.json.gz?v=${ASSET_VER}`),
    ]);
  } catch (err) {
    mount.innerHTML = `<p>Could not load Singapore City Agent data (${escapeHtml(String(err))}).</p>`;
    return;
  }

  const m = manifest.summary_metrics;
  const ovc = overview.counts;
  mount.innerHTML = `
<div class="sgc sgc-wide">
  <div class="sgc-metrics">
    <div class="sgc-kpi"><strong>${fmtInt(ovc.buildings)}</strong><span>Reticulated SG buildings on 3D map</span></div>
    <div class="sgc-kpi"><strong>${fmtInt(ovc.labelled_buildings ?? ovc.named_searchable)}</strong><span>Labelled buildings, blocks &amp; schools</span></div>
    <div class="sgc-kpi"><strong>${fmtInt(ovc.street_objects)}</strong><span>Road-aligned 3D street objects (16 cats)</span></div>
    <div class="sgc-kpi"><strong>${fmtInt(ovc.trees_3d ?? 0)}</strong><span>4-species 3D tropical trees &amp; Supertrees</span></div>
    <div class="sgc-kpi"><strong>${fmtInt(ovc.tiles)}</strong><span>SGT5 binary 2 km spatial tiles</span></div>
    <div class="sgc-kpi"><strong>${m.buildings_count}</strong><span>Full articulated URDF hero landmarks</span></div>
  </div>

  <section class="sgc-sec" id="island-map-sec">
    <h2>Interactive 3D Map of All Singapore Buildings, Schools, Greenery &amp; Street Objects</h2>
    <p class="sgc-sub">Every building across Singapore (${fmtInt(ovc.buildings)} footprints from OpenStreetMap ways, courtyard multipolygon relations &amp; recovered school/civic campuses, clipped to Singapore’s national boundary with ${fmtInt(ovc.suppressed_coplanar_parents ?? 0)} coplanar parent shells suppressed and −4 cm party-wall joints) placed in 3D with full Strong+Refinement L3–L5 architectural reticulation, ${fmtInt(ovc.green_zones ?? 0)} nature reserves/parks, ${fmtInt(ovc.trees_3d ?? 0)} 4-species tropical trees (Rain Trees, Palms, Dipterocarp emergents &amp; 18 Gardens by the Bay Supertrees), and ${fmtInt(ovc.street_objects)} road-aligned multi-part 3D street objects across all 16 Singapore categories (LTA bus stops, ERP gantries, MRT portals, covered linkways, traffic signals, LED streetlamps, Bloobins, hydrants, taxi stands, EV chargers, benches &amp; bollards). Runs off-thread in a parallel Web Worker pool with painter’s-order zero-z-fight basemap, hardware PCF shadows, and 4 km frustum-culled GPU chunks optimised for desktop &amp; iPhone Safari.</p>
    <div class="sgc-controls">
      <div class="sgc-search-wrap">
        <input type="search" class="sgc-input" id="sgc-map-search" placeholder="Search any SG building, HDB block, or MRT (e.g. Tampines, Raffles, MBS, Blk 201A)…" autocomplete="off" aria-label="Search Singapore buildings">
        <div class="sgc-search-list sgc-hidden" id="sgc-search-results"></div>
      </div>
      <div class="sgc-group">
        <span class="sgc-label">Look</span>
        <button type="button" class="button" data-map-look="rgb" data-active="true">RGB</button>
        <button type="button" class="button" data-map-look="geometry">Geometry</button>
        <button type="button" class="button" data-map-look="semantic">Semantic</button>
        <button type="button" class="button" data-map-look="typology">Typology</button>
      </div>
      <div class="sgc-group">
        <span class="sgc-label">Drag</span>
        <button type="button" class="button" id="sgc-nav-pan" data-active="true">Pan</button>
        <button type="button" class="button" id="sgc-nav-orbit">Orbit / Tilt</button>
        <button type="button" class="button" id="sgc-labels-toggle" data-active="true">Labels</button>
        <button type="button" class="button" id="sgc-zoom-in" aria-label="Zoom in">+</button>
        <button type="button" class="button" id="sgc-zoom-out" aria-label="Zoom out">−</button>
      </div>
    </div>
    <div class="sgc-bar" id="sgc-region-bar"></div>
    <div class="sgc-stage">
      <canvas class="sgc-canvas sgc-canvas-map" id="sgc-map-canvas" aria-label="Full-island 3D map of all Singapore buildings"></canvas>
      <canvas class="sgc-label-canvas" id="sgc-label-canvas" aria-hidden="true"></canvas>
      <div class="sgc-hud" id="sgc-map-hud">Initialising Singapore 3D map…</div>
      <div class="sgc-map-hint">Drag: pan · Shift/Right-drag or 2-finger pinch/twist: zoom, tilt &amp; orbit · Click: inspect building</div>
    </div>
    <div class="sgc-legend sgc-hidden" id="sgc-map-legend"></div>
    <div class="sgc-meta-box" id="sgc-pick-box">
      <strong>Click any building on the Singapore map to inspect its OSM footprint, height, typology &amp; evolved skills.</strong>
      <p class="sgc-sub">Orange beacons mark the ${m.buildings_count} flagship articulated URDF landmarks (clickable to open their full movable-joint digital twin below).</p>
    </div>
  </section>

  <section class="sgc-sec" id="viewer-sec">
    <h2>1. Articulated 3D URDF Landmarks &amp; Assembled Precincts</h2>
    <p class="sgc-sub">Inspect the ${m.buildings_count} flagship OSM-grounded Singapore buildings and ${m.districts_count} assembled streetscape precincts in full articulated URDF detail (${fmtInt(m.total_movable_joints)} operable revolute doors, louvered shutters, sliding sashes, and lift cabs; mean D<sub>b</sub> = ${m.mean_shape_diversity_Db}, set γ = ${m.set_shape_diversity_gamma}).</p>
    <div class="sgc-bar" id="sgc-filters"></div>
    <div class="sgc-grid" id="sgc-cards"></div>
    <div class="sgc-controls" id="sgc-controls">
      <div class="sgc-group">
        <span class="sgc-label">Look</span>
        <button type="button" class="button" data-look="rgb" data-active="true">RGB</button>
        <button type="button" class="button" data-look="geometry">Geometry</button>
        <button type="button" class="button" data-look="semantic">Semantic</button>
        <button type="button" class="button" data-look="instance">Instance</button>
      </div>
      <div class="sgc-group">
        <span class="sgc-label">Camera</span>
        <button type="button" class="button" id="sgc-autorot">Auto-rotate</button>
        <button type="button" class="button" id="sgc-reset">Reset view</button>
      </div>
      <div class="sgc-group">
        <span class="sgc-label">Articulation</span>
        <input type="range" min="0" max="1" step="0.01" value="0" class="sgc-slider" id="sgc-art-slider" aria-label="Articulation progress">
        <button type="button" class="button" id="sgc-art-play">▶ Play</button>
        <label class="sgc-check"><input type="checkbox" id="sgc-highlight"> Highlight moving parts</label>
      </div>
    </div>
    <div class="sgc-stage">
      <canvas class="sgc-canvas" id="sgc-main-canvas" aria-label="Interactive 3D Singapore building viewer"></canvas>
      <div class="sgc-hud" id="sgc-main-hud">Loading 3D geometry…</div>
    </div>
    <div class="sgc-legend sgc-hidden" id="sgc-sem-legend"></div>
    <div class="sgc-meta-box" id="sgc-meta-box"></div>
  </section>

  <section class="sgc-sec" id="compare-sec">
    <h2>2. Google Gemini Model &amp; Harness Comparison (Synchronised Viewports)</h2>
    <p class="sgc-sub">Drag any viewport to orbit all three configurations in lockstep: Base (<code>gemini-4-hydrogen</code> without skills) vs. Evolved (<code>gemini-4-hydrogen</code> + distilled Singapore skills) vs. Strong (<code>gemini-4-carbon</code> / <code>gemini-4-neon</code> + two-stage visual refinement).</p>
    <div class="sgc-bar" id="sgc-cmp-tabs"></div>
    <div class="sgc-compare" id="sgc-cmp-grid"></div>
  </section>

  <section class="sgc-sec" id="workflow-sec">
    <h2>3. How a Singapore Building Is Made</h2>
    <p class="sgc-sub">Step through the end-to-end closed-loop agent pipeline from OpenStreetMap grounding to island-wide deployment.</p>
    <div class="sgc-bar" id="sgc-wf-bar"></div>
    <div class="sgc-wf-card" id="sgc-wf-body"></div>
  </section>

  <section class="sgc-sec" id="hierarchy-sec">
    <h2>4. A Six-Level Building Hierarchy (L0–L5 + Articulated)</h2>
    <p class="sgc-sub">Inspect Pagoda Street Heritage Shophouse progressively constructed from coarse L0–L2 specification through L3 carved openings, L4 element families, L5 shapes, and active URDF joints.</p>
    <div class="sgc-bar" id="sgc-hier-tabs"></div>
    <div class="sgc-split">
      <div class="sgc-stage">
        <canvas class="sgc-canvas sgc-canvas-md" id="sgc-hier-canvas" aria-label="Six-level building hierarchy 3D preview"></canvas>
        <div class="sgc-hud" id="sgc-hier-hud">Loading hierarchy stage…</div>
      </div>
      <div class="sgc-meta-box" id="sgc-hier-info"></div>
    </div>
  </section>

  <section class="sgc-sec" id="evolving-sec">
    <h2>5. Harness Evolving: Singapore Architectural Skill Library</h2>
    <p class="sgc-sub">Recurring Singapore structures distilled from strong runs into parameterised L4 skills. Each skill below is rendered live on the canonical 4-storey synthetic host building and verified by all three independent acceptance gates.</p>
    <div class="sgc-bar" id="sgc-skill-tabs"></div>
    <div class="sgc-split">
      <div class="sgc-stage">
        <canvas class="sgc-canvas sgc-canvas-md" id="sgc-skill-canvas" aria-label="Evolved Singapore skill 3D preview"></canvas>
        <div class="sgc-hud" id="sgc-skill-hud">Loading skill preview…</div>
      </div>
      <div class="sgc-meta-box" id="sgc-skill-info"></div>
    </div>
  </section>

  <section class="sgc-sec" id="streets-sec">
    <h2>6. Singapore Street Objects (Parametric Generators)</h2>
    <p class="sgc-sub">Sixteen Singapore-specific street-furniture categories authored with <code>bsdk_v4.kernel.geometry</code> and placed alongside deterministic OSM road networks.</p>
    <div class="sgc-bar" id="sgc-street-tabs"></div>
    <div class="sgc-split">
      <div class="sgc-stage">
        <canvas class="sgc-canvas sgc-canvas-md" id="sgc-street-canvas" aria-label="Singapore street object 3D preview"></canvas>
        <div class="sgc-hud" id="sgc-street-hud">Loading street object…</div>
      </div>
      <div class="sgc-meta-box" id="sgc-street-info"></div>
    </div>
  </section>
</div>`;

  const openHeroInUrdf = setupMainViewer(manifest);
  setupIslandMap(overview, manifest, openHeroInUrdf);
  setupComparisonSection(manifest);
  setupWorkflowSection();
  setupHierarchySection(manifest);
  setupSkillSection(manifest);
  setupStreetSection(manifest);

  // Pre-warm flagship articulated URDF models during idle time so switching landmarks is instantaneous!
  setTimeout(() => {
    for (const b of manifest.buildings.slice(0, 6)) {
      void loadBldPayload(`${DATA_ROOT}/${b.file}?v=${ASSET_VER}`).catch(() => {});
    }
  }, 1500);
}

// ---------------------------------------------------------------------------
// Section 0: Full-Island Interactive 3D Map of ALL Singapore Buildings
// ---------------------------------------------------------------------------

function setupIslandMap(
  overview: IslandOverview,
  manifest: Manifest,
  openHeroInUrdf: (heroId: string) => void,
): void {
  const canvas = document.getElementById("sgc-map-canvas") as HTMLCanvasElement;
  const labelCanvas = document.getElementById("sgc-label-canvas") as HTMLCanvasElement | null;
  const hud = document.getElementById("sgc-map-hud")!;
  const regionBar = document.getElementById("sgc-region-bar")!;
  const legendEl = document.getElementById("sgc-map-legend")!;
  const pickBox = document.getElementById("sgc-pick-box")!;
  const searchInput = document.getElementById("sgc-map-search") as HTMLInputElement;
  const searchList = document.getElementById("sgc-search-results")!;
  const panBtn = document.getElementById("sgc-nav-pan") as HTMLButtonElement;
  const orbitBtn = document.getElementById("sgc-nav-orbit") as HTMLButtonElement;
  const labelsBtn = document.getElementById("sgc-labels-toggle") as HTMLButtonElement | null;
  const zoomInBtn = document.getElementById("sgc-zoom-in") as HTMLButtonElement;
  const zoomOutBtn = document.getElementById("sgc-zoom-out") as HTMLButtonElement;

  const renderPicked = (p: PickedBuilding | null) => {
    if (!p) return;
    const cliCmd = `uv run sgcity ground --lat ${p.lat.toFixed(5)} --lon ${p.lon.toFixed(5)} --revise --out runs/sg_${p.osmId || "bldg"}/spec.json && uv run sgcity build runs/sg_${p.osmId || "bldg"} --config strong-neon`;
    const heroBtn = p.heroId
      ? `<button type="button" class="button" id="sgc-open-hero" data-active="true">Inspect full articulated URDF model ↓</button>`
      : "";
    pickBox.innerHTML = `
      <div class="sgc-wf-head">
        <strong>${escapeHtml(p.name)}</strong>
        <span class="sgc-badge">${escapeHtml(p.typology.replaceAll("_", " "))}</span>
      </div>
      <div class="sgc-meta-row">
        <span>Address: ${escapeHtml(p.address)}</span>
        ${p.osmId ? `<span>OSM: <code>way/${p.osmId}</code></span>` : ""}
        <span>Coords: ${p.lat.toFixed(5)}°N, ${p.lon.toFixed(5)}°E</span>
        <span>Height: ${p.heightM.toFixed(1)} m${p.storeys ? ` (${p.storeys} storeys)` : ""}</span>
      </div>
      <div class="sgc-gates">
        ${p.skills.map((s) => `<span class="sgc-badge sgc-badge-ok">${escapeHtml(s)}</span>`).join("")}
      </div>
      <div class="sgc-bar">${heroBtn}</div>
      <details>
        <summary>Reconstruct this exact Singapore building with Gemini 4 Neon / Carbon CLI</summary>
        <pre class="sgc-code">${escapeHtml(cliCmd)}</pre>
      </details>`;
    if (p.heroId) {
      document.getElementById("sgc-open-hero")?.addEventListener("click", () => {
        openHeroInUrdf(p.heroId!);
        document.getElementById("viewer-sec")?.scrollIntoView({ behavior: "smooth" });
      });
    }
  };

  const map = new SingaporeMap3D(canvas, DATA_ROOT, {
    labelCanvas,
    onPick: renderPicked,
    onStatus: (msg) => {
      hud.textContent = msg;
    },
  });
  let labelsOn = true;
  labelsBtn?.addEventListener("click", () => {
    labelsOn = !labelsOn;
    labelsBtn.dataset.active = String(labelsOn);
    map.setLabelsVisible(labelsOn);
  });
  if (!map.isSupported()) {
    hud.textContent = "WebGL2 is unavailable in this browser.";
    return;
  }

  const heroPins = manifest.buildings.map((b) => ({
    id: b.id,
    name: b.name,
    lat: b.lat,
    lon: b.lon,
    heightM: b.height_m,
    file: b.file,
    mapScaleXZ: b.map_scale_xz ?? 1,
    mapScaleY: b.map_scale_y ?? 1,
    mapYawDeg: b.map_yaw_deg ?? 0,
    heroRadiusM: b.hero_radius_m ?? 34,
  }));
  map.initOverview(overview, heroPins);

  // Region quick-jump pills
  let activeRegion = "marina_bay";
  const renderRegions = () => {
    regionBar.innerHTML = overview.regions
      .map(
        (r) =>
          `<button type="button" class="button" data-reg="${escapeHtml(r.id)}" data-active="${r.id === activeRegion}">${escapeHtml(r.name)}</button>`,
      )
      .join("");
    for (const btn of regionBar.querySelectorAll<HTMLButtonElement>("button[data-reg]")) {
      btn.addEventListener("click", () => {
        const reg = overview.regions.find((x) => x.id === btn.dataset.reg);
        if (!reg) return;
        activeRegion = reg.id;
        renderRegions();
        map.flyToLonLat(reg.lon, reg.lat, reg.dist, reg.pitch);
      });
    }
  };
  renderRegions();

  // Look buttons + Typology legend
  const renderLegend = (look: MapLookMode) => {
    if (look !== "typology") {
      legendEl.classList.add("sgc-hidden");
      return;
    }
    legendEl.classList.remove("sgc-hidden");
    legendEl.innerHTML = overview.typologies
      .map((name, i) => {
        const c = TYPOLOGY_PALETTE[i] ?? [0.7, 0.7, 0.7];
        const cssRgb = `rgb(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)})`;
        const cnt = overview.counts.by_typology[name] ?? 0;
        return `<span class="sgc-leg-item"><span class="sgc-swatch" data-css="background:${cssRgb}"></span>${escapeHtml(name.replaceAll("_", " "))} (${fmtInt(cnt)})</span>`;
      })
      .join("");
    applyCss(legendEl);
  };

  for (const btn of document.querySelectorAll<HTMLButtonElement>("button[data-map-look]")) {
    btn.addEventListener("click", () => {
      const look = (btn.dataset.mapLook ?? "rgb") as MapLookMode;
      for (const b of document.querySelectorAll<HTMLButtonElement>("button[data-map-look]")) {
        b.dataset.active = String(b === btn);
      }
      map.setLook(look);
      renderLegend(look);
    });
  }

  panBtn.addEventListener("click", () => {
    panBtn.dataset.active = "true";
    orbitBtn.dataset.active = "false";
    map.setNavMode("pan");
  });
  orbitBtn.addEventListener("click", () => {
    orbitBtn.dataset.active = "true";
    panBtn.dataset.active = "false";
    map.setNavMode("orbit");
  });
  zoomInBtn.addEventListener("click", () => map.zoomBy(0.65));
  zoomOutBtn.addEventListener("click", () => map.zoomBy(1.54));

  // Lazy-load island-wide 75k-building search index on first input focus
  let searchRows: SearchRow[] | null = null;
  let searchLoading = false;
  const ensureSearch = async () => {
    if (searchRows || searchLoading) return;
    searchLoading = true;
    try {
      searchRows = await fetchGzipJson<SearchRow[]>(`${DATA_ROOT}/island/search.json.gz?v=${ASSET_VER}`);
    } catch {
      searchRows = [];
    }
    searchLoading = false;
  };
  searchInput.addEventListener("focus", () => {
    void ensureSearch();
  });
  searchInput.addEventListener("input", async () => {
    const q = searchInput.value.trim().toLowerCase();
    if (q.length < 2) {
      searchList.classList.add("sgc-hidden");
      return;
    }
    await ensureSearch();
    const hits: SearchRow[] = [];
    for (const row of searchRows ?? []) {
      if (row[0].toLowerCase().includes(q) || row[1].toLowerCase().includes(q)) {
        hits.push(row);
        if (hits.length >= 14) break;
      }
    }
    if (hits.length === 0) {
      searchList.classList.add("sgc-hidden");
      return;
    }
    searchList.classList.remove("sgc-hidden");
    searchList.innerHTML = hits
      .map(
        (r, i) =>
          `<button type="button" class="sgc-search-item" data-si="${i}"><strong>${escapeHtml(r[0])}</strong><span>${escapeHtml(r[1] || (overview.typologies[r[2]] ?? ""))} · ${r[5]} m</span></button>`,
      )
      .join("");
    for (const btn of searchList.querySelectorAll<HTMLButtonElement>("button[data-si]")) {
      btn.addEventListener("click", () => {
        const row = hits[Number(btn.dataset.si ?? 0)];
        if (!row) return;
        searchList.classList.add("sgc-hidden");
        searchInput.value = row[0];
        map.flyToXZ(row[3], row[4], 520, 0.48, 28);
        const [lon, lat] = map.xzToLonLat(row[3], row[4]);
        renderPicked({
          osmId: row[6],
          name: row[0],
          address: row[1] || "Singapore",
          lat,
          lon,
          heightM: row[5],
          minHeightM: 0,
          storeys: Math.max(1, Math.round(row[5] / 3.3)),
          typology: overview.typologies[row[2]] ?? "other",
          typologyId: row[2],
          skills: ["OSM grounded · evolved Singapore typology"],
          cx: row[3],
          cz: row[4],
        });
      });
    }
  });
}

// ---------------------------------------------------------------------------
// Section 1: Main Articulated 3D URDF Building & District Viewer
// ---------------------------------------------------------------------------

function setupMainViewer(manifest: Manifest): (id: string) => void {
  const canvas = document.getElementById("sgc-main-canvas") as HTMLCanvasElement;
  const hud = document.getElementById("sgc-main-hud")!;
  const legendEl = document.getElementById("sgc-sem-legend")!;
  const metaBox = document.getElementById("sgc-meta-box")!;
  const filtersEl = document.getElementById("sgc-filters")!;
  const cardsEl = document.getElementById("sgc-cards")!;
  const slider = document.getElementById("sgc-art-slider") as HTMLInputElement;
  const playBtn = document.getElementById("sgc-art-play") as HTMLButtonElement;
  const autoRotBtn = document.getElementById("sgc-autorot") as HTMLButtonElement;
  const resetBtn = document.getElementById("sgc-reset") as HTMLButtonElement;
  const highlightCb = document.getElementById("sgc-highlight") as HTMLInputElement;

  const viewer = new BldViewer(canvas, {
    onArticulationChange: (v) => {
      slider.value = v.toFixed(2);
    },
  });
  if (!viewer.isSupported()) {
    hud.textContent = "WebGL2 is unavailable in this browser.";
    return () => {};
  }

  type Selectable =
    | { kind: "building"; item: BuildingEntry; group: string }
    | { kind: "district"; item: DistrictEntry; group: string };

  const allItems: Selectable[] = [
    ...manifest.buildings.map((item) => ({
      kind: "building" as const,
      item,
      group:
        item.district.includes("Civic")
          ? "Civic District"
          : item.district.includes("Marina") || item.district.includes("Downtown")
            ? "Marina Bay & CBD"
            : item.district.includes("Chinatown") || item.district.includes("Kampong") || item.district.includes("Joo Chiat")
              ? "Heritage & Shophouses"
              : "Tampines & Duxton HDB",
    })),
    ...manifest.districts.map((item) => ({
      kind: "district" as const,
      item,
      group: "Assembled Precincts",
    })),
  ];

  const groups = ["All", "Assembled Precincts", "Civic District", "Marina Bay & CBD", "Heritage & Shophouses", "Tampines & Duxton HDB"];
  let activeGroup = "All";
  let activeId = "chinatown_shophouse";
  let currentLook: LookMode = "rgb";
  let currentPayload: BldPayload | null = null;
  let playing = false;
  let autoRot = false;

  const renderLegend = (payload: BldPayload) => {
    if (currentLook !== "semantic") {
      legendEl.classList.add("sgc-hidden");
      return;
    }
    legendEl.classList.remove("sgc-hidden");
    legendEl.innerHTML = payload.semantics
      .map((cls) => {
        const lin20 = payload.semantic_colors[cls] ?? [0.45, 0.45, 0.45];
        const rgb = rec2020LinearToDisplayTs(lin20, "srgb");
        const cssRgb = `rgb(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)})`;
        return `<span class="sgc-leg-item"><span class="sgc-swatch" data-css="background:${cssRgb}"></span>${escapeHtml(cls.replaceAll("_", " "))}</span>`;
      })
      .join("");
    applyCss(legendEl);
  };

  const renderMeta = (entry: Selectable) => {
    if (entry.kind === "district") {
      const d = entry.item;
      metaBox.innerHTML = `
        <strong>${escapeHtml(d.name)}</strong>
        <p class="sgc-sub">${escapeHtml(d.summary)}</p>
        <div class="sgc-meta-row">
          <span>Precinct: ${escapeHtml(d.district)}</span>
          <span>Parts: ${fmtInt(d.parts)}</span>
          <span>Movable joints: ${fmtInt(d.joints)}</span>
          <span>Triangles: ${fmtInt(d.triangles)}</span>
          <span>Compressed bundle: ${(d.bytes_gz / 1024).toFixed(1)} KB</span>
        </div>`;
      return;
    }
    const b = entry.item;
    metaBox.innerHTML = `
      <strong>${escapeHtml(b.name)}</strong>
      <p class="sgc-sub">${escapeHtml(b.summary)}</p>
      <div class="sgc-meta-row">
        <span>District: ${escapeHtml(b.district)}</span>
        <span>OSM: <code>${escapeHtml(b.osm_id)}</code></span>
        <span>Coords: ${b.lat.toFixed(4)}°N, ${b.lon.toFixed(4)}°E</span>
        <span>Height: ${b.height_m} m (${b.storeys} storeys)</span>
        <span>Footprint: ${b.footprint_m2} m²</span>
        <span>Parts: ${fmtInt(b.parts)}</span>
        <span>Movable joints: ${fmtInt(b.joints)}</span>
        <span>Triangles: ${fmtInt(b.triangles)}</span>
        <span>Shape diversity D<sub>b</sub>: ${b.shape_diversity_Db}</span>
      </div>
      <details data-code-file="${escapeHtml(b.code_file ?? "")}">
        <summary>Inspect executable <code>building.py</code> &amp; <code>spec.json</code></summary>
        <pre class="sgc-code">${b.code ? escapeHtml(b.code) : "Click to load building.py & spec.json…"}</pre>
        <pre class="sgc-code">${b.spec ? escapeHtml(JSON.stringify(b.spec, null, 2)) : ""}</pre>
      </details>`;
    const det = metaBox.querySelector<HTMLDetailsElement>("details[data-code-file]");
    if (det && !b.code && b.code_file) {
      let loaded = false;
      det.addEventListener("toggle", () => {
        if (!det.open || loaded) return;
        loaded = true;
        const pres = det.querySelectorAll<HTMLPreElement>("pre.sgc-code");
        void fetchGzipJson<{ code: string; spec: Record<string, unknown> }>(`${DATA_ROOT}/${b.code_file}?v=${ASSET_VER}`)
          .then((res) => {
            b.code = res.code;
            b.spec = res.spec;
            if (pres[0]) pres[0].textContent = res.code;
            if (pres[1]) pres[1].textContent = JSON.stringify(res.spec, null, 2);
          })
          .catch(() => {
            if (pres[0]) pres[0].textContent = "Could not load building source.";
          });
      });
    }
  };

  const selectById = async (id: string) => {
    const found = allItems.find((x) => x.item.id === id) ?? allItems[0]!;
    activeId = found.item.id;
    renderCards();
    renderMeta(found);
    hud.textContent = `Loading ${found.item.name}…`;
    try {
      const payload = await loadBldPayload(`${DATA_ROOT}/${found.item.file}?v=${ASSET_VER}`);
      currentPayload = payload;
      viewer.loadPayload(payload);
      viewer.setArticulation(Number(slider.value));
      renderLegend(payload);
      hud.textContent = `${payload.name} · ${fmtInt(payload.stats.parts)} parts · ${fmtInt(payload.stats.joints)} moving joints · ${fmtInt(payload.stats.triangles)} tris · ${viewer.outputGamut === "display-p3" ? "Display P3" : "sRGB"}`;
    } catch (err) {
      hud.textContent = `Failed to load ${found.item.id}: ${String(err)}`;
    }
  };

  const renderFilters = () => {
    filtersEl.innerHTML = groups
      .map(
        (g) =>
          `<button type="button" class="button" data-group="${escapeHtml(g)}" data-active="${g === activeGroup}">${escapeHtml(g)}</button>`,
      )
      .join("");
    for (const btn of filtersEl.querySelectorAll<HTMLButtonElement>("button[data-group]")) {
      btn.addEventListener("click", () => {
        activeGroup = btn.dataset.group ?? "All";
        renderFilters();
        renderCards();
      });
    }
  };

  const renderCards = () => {
    const visible = activeGroup === "All" ? allItems : allItems.filter((x) => x.group === activeGroup);
    cardsEl.innerHTML = visible
      .map((entry) => {
        const sub =
          entry.kind === "district"
            ? `District · ${fmtInt(entry.item.parts)} parts · ${entry.item.joints} joints`
            : `${entry.item.district} · ${entry.item.parts} parts · ${entry.item.joints} joints · Db ${entry.item.shape_diversity_Db}`;
        return `<button type="button" class="sgc-card" data-id="${escapeHtml(entry.item.id)}" data-active="${entry.item.id === activeId}"><strong>${escapeHtml(entry.item.name)}</strong><span>${escapeHtml(sub)}</span></button>`;
      })
      .join("");
    for (const btn of cardsEl.querySelectorAll<HTMLButtonElement>("button[data-id]")) {
      btn.addEventListener("click", () => {
        void selectById(btn.dataset.id ?? "chinatown_shophouse");
      });
    }
  };

  for (const btn of document.querySelectorAll<HTMLButtonElement>("#sgc-controls button[data-look]")) {
    btn.addEventListener("click", () => {
      currentLook = (btn.dataset.look ?? "rgb") as LookMode;
      for (const b of document.querySelectorAll<HTMLButtonElement>("#sgc-controls button[data-look]")) {
        b.dataset.active = String(b === btn);
      }
      viewer.setLook(currentLook);
      if (currentPayload) renderLegend(currentPayload);
    });
  }

  autoRotBtn.addEventListener("click", () => {
    autoRot = !autoRot;
    autoRotBtn.dataset.active = String(autoRot);
    viewer.setAutoRotate(autoRot);
  });

  resetBtn.addEventListener("click", () => viewer.resetCamera());

  slider.addEventListener("input", () => {
    if (playing) {
      playing = false;
      playBtn.textContent = "▶ Play";
      playBtn.dataset.active = "false";
      viewer.setPlayArticulation(false);
    }
    viewer.setArticulation(Number(slider.value));
  });

  playBtn.addEventListener("click", () => {
    playing = !playing;
    playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
    playBtn.dataset.active = String(playing);
    viewer.setPlayArticulation(playing);
  });

  highlightCb.addEventListener("change", () => {
    viewer.setHighlightMoving(highlightCb.checked);
  });

  renderFilters();
  renderCards();
  void selectById(activeId);

  return (id: string) => {
    activeGroup = "All";
    renderFilters();
    void selectById(id);
  };
}

// ---------------------------------------------------------------------------
// Section 2: Synchronized 3-Way Model & Harness Comparison
// ---------------------------------------------------------------------------

function setupComparisonSection(manifest: Manifest): void {
  const tabsEl = document.getElementById("sgc-cmp-tabs")!;
  const gridEl = document.getElementById("sgc-cmp-grid")!;
  let activeIdx = 0;
  let viewers: BldViewer[] = [];

  const renderTabs = () => {
    tabsEl.innerHTML =
      manifest.comparisons
        .map(
          (c, i) =>
            `<button type="button" class="button" data-idx="${i}" data-active="${i === activeIdx}">${escapeHtml(c.name)}</button>`,
        )
        .join("") + `<button type="button" class="button" id="sgc-cmp-reset">Reset all views</button>`;

    for (const btn of tabsEl.querySelectorAll<HTMLButtonElement>("button[data-idx]")) {
      btn.addEventListener("click", () => {
        activeIdx = Number(btn.dataset.idx ?? 0);
        renderTabs();
        void loadComparison();
      });
    }
    document.getElementById("sgc-cmp-reset")?.addEventListener("click", () => {
      for (const v of viewers) v.resetCamera();
    });
  };

  const loadComparison = async () => {
    for (const v of viewers) v.dispose();
    viewers = [];
    const comp = manifest.comparisons[activeIdx]!;
    gridEl.innerHTML = comp.tiers
      .map(
        (t, i) => `
      <div class="sgc-cmp-card">
        <div class="sgc-cmp-head"><strong>${escapeHtml(t.label)}</strong><span>${escapeHtml(t.model)}</span></div>
        <div class="sgc-stage">
          <canvas class="sgc-canvas sgc-canvas-sm" id="sgc-cmp-c${i}" aria-label="${escapeHtml(t.label)} 3D preview"></canvas>
        </div>
        <div class="sgc-cmp-stats">${fmtInt(t.parts)} parts · ${t.joints} joints · ${fmtInt(t.triangles)} tris · D<sub>b</sub> ${t.shape_diversity_Db}</div>
      </div>`,
      )
      .join("");

    let syncing = false;
    comp.tiers.forEach((tier, i) => {
      const c = document.getElementById(`sgc-cmp-c${i}`) as HTMLCanvasElement;
      const v = new BldViewer(c, {
        onCameraChange: (cam) => {
          if (syncing) return;
          syncing = true;
          for (const other of viewers) {
            if (other !== v) other.applyCameraAngles(cam.yaw, cam.pitch);
          }
          syncing = false;
        },
      });
      viewers.push(v);
      void loadBldPayload(`${DATA_ROOT}/${tier.file}?v=${ASSET_VER}`).then((p) => v.loadPayload(p));
    });
  };

  renderTabs();
  void loadComparison();
}

// ---------------------------------------------------------------------------
// Section 3: Interactive 8-Step Pipeline Walkthrough
// ---------------------------------------------------------------------------

function setupWorkflowSection(): void {
  const bar = document.getElementById("sgc-wf-bar")!;
  const body = document.getElementById("sgc-wf-body")!;
  let idx = 0;
  let timer: number | null = null;

  const render = () => {
    bar.innerHTML =
      `<button type="button" class="button" id="sgc-wf-prev" aria-label="Previous step">‹</button>` +
      WORKFLOW_STEPS.map(
        (st, i) =>
          `<button type="button" class="button" data-wf="${i}" data-active="${i === idx}">${st.num}. ${escapeHtml(st.short)}</button>`,
      ).join("") +
      `<button type="button" class="button" id="sgc-wf-next" aria-label="Next step">›</button>` +
      `<button type="button" class="button" id="sgc-wf-play" data-active="${timer !== null}">${timer !== null ? "❚❚ Pause" : "▶ Auto-play"}</button>`;

    const step = WORKFLOW_STEPS[idx]!;
    body.innerHTML = `
      <div class="sgc-wf-head">
        <strong>${escapeHtml(step.title)}</strong>
        <span class="sgc-badge">${escapeHtml(step.stage)}</span>
      </div>
      <p class="sgc-sub">${escapeHtml(step.body)}</p>
      <div>
        <span class="sgc-label">${escapeHtml(step.artifactTitle)}</span>
        <pre class="sgc-code">${escapeHtml(step.artifactCode)}</pre>
      </div>`;

    for (const btn of bar.querySelectorAll<HTMLButtonElement>("button[data-wf]")) {
      btn.addEventListener("click", () => {
        idx = Number(btn.dataset.wf ?? 0);
        render();
      });
    }
    document.getElementById("sgc-wf-prev")?.addEventListener("click", () => {
      idx = (idx - 1 + WORKFLOW_STEPS.length) % WORKFLOW_STEPS.length;
      render();
    });
    document.getElementById("sgc-wf-next")?.addEventListener("click", () => {
      idx = (idx + 1) % WORKFLOW_STEPS.length;
      render();
    });
    document.getElementById("sgc-wf-play")?.addEventListener("click", () => {
      if (timer !== null) {
        window.clearInterval(timer);
        timer = null;
      } else {
        timer = window.setInterval(() => {
          idx = (idx + 1) % WORKFLOW_STEPS.length;
          render();
        }, 3800);
      }
      render();
    });
  };
  render();
}

// ---------------------------------------------------------------------------
// Section 4: Six-Level Building Hierarchy Explorer (L0-L5 + Articulated)
// ---------------------------------------------------------------------------

function setupHierarchySection(manifest: Manifest): void {
  const tabsEl = document.getElementById("sgc-hier-tabs")!;
  const canvas = document.getElementById("sgc-hier-canvas") as HTMLCanvasElement;
  const hud = document.getElementById("sgc-hier-hud")!;
  const infoEl = document.getElementById("sgc-hier-info")!;
  const viewer = new BldViewer(canvas, { autoRotate: true });
  let idx = 0;

  const renderTabs = () => {
    tabsEl.innerHTML = manifest.hierarchy
      .map(
        (h, i) =>
          `<button type="button" class="button" data-hi="${i}" data-active="${i === idx}">${escapeHtml(h.label)}</button>`,
      )
      .join("");
    for (const btn of tabsEl.querySelectorAll<HTMLButtonElement>("button[data-hi]")) {
      btn.addEventListener("click", () => {
        idx = Number(btn.dataset.hi ?? 0);
        renderTabs();
        void loadStage(true);
      });
    }
  };

  const loadStage = async (preserveAngles: boolean) => {
    const h = manifest.hierarchy[idx]!;
    infoEl.innerHTML = `
      <div class="sgc-wf-head">
        <strong>${escapeHtml(h.label)}</strong>
        <span class="sgc-badge">${escapeHtml(h.source)}</span>
      </div>
      <p class="sgc-sub">${escapeHtml(h.caption)}</p>
      <div class="sgc-meta-row">
        <span>Parts: ${fmtInt(h.parts)}</span>
        <span>Movable joints: ${fmtInt(h.joints)}</span>
        <span>Triangles: ${fmtInt(h.triangles)}</span>
      </div>`;
    hud.textContent = `Loading ${h.label}…`;
    const payload = await loadBldPayload(`${DATA_ROOT}/${h.file}?v=${ASSET_VER}`);
    viewer.loadPayload(payload, { preserveAngles });
    viewer.setHighlightMoving(h.articulate);
    viewer.setPlayArticulation(h.articulate);
    if (!h.articulate) viewer.setArticulation(0);
    hud.textContent = `${h.label} · ${fmtInt(h.parts)} parts · ${h.articulate ? "Joints animating (orange)" : "Auto-rotating"}`;
  };

  renderTabs();
  void loadStage(false);
}

// ---------------------------------------------------------------------------
// Section 5: Harness Evolving — 10 Singapore Architectural Skills
// ---------------------------------------------------------------------------

function setupSkillSection(manifest: Manifest): void {
  const tabsEl = document.getElementById("sgc-skill-tabs")!;
  const canvas = document.getElementById("sgc-skill-canvas") as HTMLCanvasElement;
  const hud = document.getElementById("sgc-skill-hud")!;
  const infoEl = document.getElementById("sgc-skill-info")!;
  const viewer = new BldViewer(canvas, { autoRotate: true });
  let idx = 0;

  const renderTabs = () => {
    tabsEl.innerHTML = manifest.skills
      .map(
        (sk, i) =>
          `<button type="button" class="button" data-sk="${i}" data-active="${i === idx}">${escapeHtml(sk.title)}</button>`,
      )
      .join("");
    for (const btn of tabsEl.querySelectorAll<HTMLButtonElement>("button[data-sk]")) {
      btn.addEventListener("click", () => {
        idx = Number(btn.dataset.sk ?? 0);
        renderTabs();
        void loadSkill();
      });
    }
  };

  const loadSkill = async () => {
    const sk = manifest.skills[idx]!;
    infoEl.innerHTML = `
      <div class="sgc-wf-head">
        <strong>${escapeHtml(sk.title)}</strong>
        <span class="sgc-badge">${escapeHtml(sk.level)} · ${escapeHtml(sk.typology)}</span>
      </div>
      <p class="sgc-sub">${escapeHtml(sk.summary)}</p>
      <div class="sgc-meta-row">
        <span>Folded from ${sk.folded_runs} strong SG runs (${sk.folded_functions} functions)</span>
        <span>Replay target: <code>${escapeHtml(sk.replay_building)}</code></span>
      </div>
      <div class="sgc-gates">
        <span class="sgc-badge sgc-badge-ok">Gate 1: Function test ✓</span>
        <span class="sgc-badge sgc-badge-ok">Gate 2: AST Form check ✓</span>
        <span class="sgc-badge sgc-badge-ok">Gate 3: Replay swap ✓</span>
      </div>
      <pre class="sgc-code">${escapeHtml(sk.signature)}</pre>`;
    hud.textContent = `Loading ${sk.id} on canonical 4-storey host…`;
    const payload = await loadBldPayload(`${DATA_ROOT}/${sk.file}?v=${ASSET_VER}`);
    viewer.loadPayload(payload);
    const hasJoints = payload.stats.joints > 0;
    viewer.setHighlightMoving(hasJoints);
    viewer.setPlayArticulation(hasJoints);
    hud.textContent = `${sk.id} · ${fmtInt(payload.stats.parts)} parts · ${payload.stats.joints} moving joints`;
  };

  renderTabs();
  void loadSkill();
}

// ---------------------------------------------------------------------------
// Section 6: Singapore Street Objects Gallery
// ---------------------------------------------------------------------------

function setupStreetSection(manifest: Manifest): void {
  const tabsEl = document.getElementById("sgc-street-tabs")!;
  const canvas = document.getElementById("sgc-street-canvas") as HTMLCanvasElement;
  const hud = document.getElementById("sgc-street-hud")!;
  const infoEl = document.getElementById("sgc-street-info")!;
  const viewer = new BldViewer(canvas, { autoRotate: true });
  let catIdx = 0;
  let varIdx = 0;

  const renderTabs = () => {
    tabsEl.innerHTML = manifest.streets
      .map(
        (st, i) =>
          `<button type="button" class="button" data-st="${i}" data-active="${i === catIdx}">${escapeHtml(st.title)}</button>`,
      )
      .join("");
    for (const btn of tabsEl.querySelectorAll<HTMLButtonElement>("button[data-st]")) {
      btn.addEventListener("click", () => {
        catIdx = Number(btn.dataset.st ?? 0);
        varIdx = 0;
        renderTabs();
        void loadStreet();
      });
    }
  };

  const loadStreet = async () => {
    const st = manifest.streets[catIdx]!;
    const v = st.variants[varIdx % st.variants.length]!;
    const varBtns =
      st.variants.length > 1
        ? `<div class="sgc-bar">${st.variants
            .map(
              (item, i) =>
                `<button type="button" class="button" data-var="${i}" data-active="${i === varIdx}">Variant ${i + 1}</button>`,
            )
            .join("")}</div>`
        : "";
    infoEl.innerHTML = `
      <div class="sgc-wf-head">
        <strong>${escapeHtml(st.title)}</strong>
        <span class="sgc-badge">${escapeHtml(st.id)}</span>
      </div>
      ${varBtns}
      <div class="sgc-meta-row">
        <span>Parts: ${fmtInt(v.parts)}</span>
        <span>Triangles: ${fmtInt(v.triangles)}</span>
      </div>
      <span class="sgc-label">Parametric call arguments</span>
      <pre class="sgc-code">${escapeHtml(JSON.stringify(v.params, null, 2))}</pre>`;

    for (const btn of infoEl.querySelectorAll<HTMLButtonElement>("button[data-var]")) {
      btn.addEventListener("click", () => {
        varIdx = Number(btn.dataset.var ?? 0);
        void loadStreet();
      });
    }
    hud.textContent = `Loading ${st.title}…`;
    const payload = await loadBldPayload(`${DATA_ROOT}/${v.file}?v=${ASSET_VER}`);
    viewer.loadPayload(payload);
    hud.textContent = `${st.title} (Variant ${varIdx + 1}) · ${fmtInt(v.triangles)} tris`;
  };

  renderTabs();
  void loadStreet();
}

void init();
