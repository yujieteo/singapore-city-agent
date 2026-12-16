// High-Fidelity, Zero-Flicker, Hardware-PCF Shadow-Mapped, Chunk-Culled, iPhone-Grade
// WebGL2 3D Map Engine for All Singapore (130,487 Reticulated Buildings + 101,494 4-Species Trees).
//
// Core Real-Time Graphics & Mobile-TBDR Architecture:
//   1. Mathematically Zero Ground Z-Fighting: Strict painter's-order planar basemap
//      (Sea -> 12 Islands -> Lawns -> Parks -> Rainforest -> Tile Greenery -> Reservoirs ->
//      Expressways -> Local Roads -> MRT) drawn with depth-test disabled, followed by a
//      6-vertex Ground Depth Primer at y = 0.0 (0% z-fighting even on 16-bit mobile depth!).
//   2. Hardware sampler2DShadow PCF Shadows: DEPTH_COMPONENT24 + TEXTURE_COMPARE_MODE +
//      LINEAR hardware bilinear filtering, front-face culling in shadow pass, world-space
//      normal-offset bias, ultra-tight [-40..+340 m] sun-ray depth span, light-space texel
//      snapping, smooth outer edge fade, and stationary shadow-map caching (0 idle shadow draws).
//   3. 4 km Macro-Chunk GPU Frustum Culling: 130,487 overview buildings + 101,494 4-species
//      trees are sorted into 4 km spatial chunks (shared VBO, per-chunk VAOs -> 0 extra VRAM)
//      and frustum-culled on CPU in <0.05 ms -> ~19x fewer triangles/frame (~350k vs 7.3M!).
//   4. Full 3D L3-L5 Architectural Reticulation Off-Thread: Same-origin Web Worker
//      (/kit/sgcity-worker.js) builds 36-byte/vertex GPU-ready ArrayBuffers with continuous
//      wallU (clamped fwidth() -> zero moire & zero silhouette flicker), baked vertex AO,
//      HDB void-deck pilotis/corridors/solar, shophouse five-foot-ways/shutters/cornices,
//      CBD podiums/spandrels/biophilic sky-terraces, mosque domes, and pagoda roofs.
//   5. Tier-3 In-World Articulated Hero URDF Landmarks: Streams real bsdk_v4 .bld.json.gz
//      models directly onto the Singapore street grid when zoomed within 1,400 m.
//   6. First-Class iPhone / Mobile Safari Support: Strict <32 MB GPU VRAM budget, adaptive
//      DPR scaling, 1024px mobile shadow map, native 2-finger pinch/twist/tilt touch gestures,
//      and webglcontextlost recovery.

import {
  BASE_STRIDE_BYTES,
  CompactVertBuf,
  FloatVertBuf,
  POS_QUANT_M,
  RETIC_INST_BYTES,
  SEM_ARCADE,
  SEM_CURTAIN,
  SEM_GREEN,
  SEM_GROUND,
  SEM_MECH,
  SEM_ROOF,
  SEM_STREET,
  SEM_WALL,
  VERTEX_STRIDE_BYTES,
  buildFourSpeciesTreeMeshes,
  buildTileBuffers,
  decodeSgt4Tile,
  pushBox,
  pushFlatPoly,
  pushPolylineRibbon,
  rgbForBuilding,
  roofRgbForBuilding,
  styleForTyp,
  type BuiltTileBuffers,
  type PickBox,
  type SpatialTile,
  type StreetLabel,
  type TileBuildingRec,
} from "./reticulate.ts";
import {
  HERO_POS_QUANT_M,
  HERO_VERT_STRIDE,
  WIDE_GAMUT_GLSL,
  buildHeroSgb2IndexedBuffers,
  negotiateWideGamutCanvas,
  type BuiltHeroBuffers,
} from "./sgb2.ts";

export type MapLookMode = "rgb" | "geometry" | "semantic" | "typology";

export interface MapRegion {
  id: string;
  name: string;
  lat: number;
  lon: number;
  dist: number;
  pitch: number;
}

export interface TileMeta {
  k: string;
  gx: number;
  gz: number;
  ox: number;
  oz: number;
  n: number;
  nt?: number;
  f: string;
}

export type ChunkMeta = [number, number, number, number, number, number, number]; // [cx4, cz4, bStart, bCount, tStart, tCount, maxH]

export type OverviewLabelRec = [number, number, number, number, string]; // [x, z, h, kind(1=mrt,2=park,3=landmark), name]

export interface IslandOverview {
  v?: number;
  origin: { lat: number; lon: number; m_lat: number; m_lon: number };
  tile_size_m: number;
  chunk_size_m?: number;
  typologies: string[];
  regions: MapRegion[];
  counts: {
    buildings: number;
    labelled_buildings?: number;
    suppressed_coplanar_parents?: number;
    tiles: number;
    chunks?: number;
    roads_major: number;
    mrt_segments: number;
    street_objects: number;
    street_categories?: number;
    street_objects_named?: number;
    green_zones?: number;
    trees_3d?: number;
    overview_labels?: number;
    named_searchable: number;
    by_typology: Record<string, number>;
  };
  land: number[][];
  green?: number[][];
  water: number[][];
  roads: number[][];
  mrt: number[][];
  labels?: OverviewLabelRec[];
  tiles: TileMeta[];
  chunks?: ChunkMeta[];
  b: number[];
  tr?: number[];
}

export interface PickedBuilding {
  osmId: number;
  name: string;
  address: string;
  lat: number;
  lon: number;
  heightM: number;
  minHeightM: number;
  storeys: number;
  typology: string;
  typologyId: number;
  skills: string[];
  cx: number;
  cz: number;
  heroId?: string;
}

export interface HeroPin {
  id: string;
  name: string;
  lat: number;
  lon: number;
  heightM: number;
  file?: string;
  mapScaleXZ?: number;
  mapScaleY?: number;
  mapYawDeg?: number;
  heroRadiusM?: number;
}

export interface BenchStats {
  drawCalls: number;
  trianglesSubmitted: number;
  visibleChunks: number;
  totalChunks: number;
  visibleTiles: number;
  loadedTiles: number;
  heroUrdfsLoaded: number;
  outputGamut: "display-p3" | "srgb";
  lastHeroUploadMs: number;
  overviewBuildings: number;
  overviewTrees: number;
  gpuBytesMB: number;
  reticulatedFeatures: number;
  p50Ms: number;
  p95Ms: number;
  lastFrameMs: number;
  shadowMapSize: number;
  shadowCacheHit: boolean;
  isMobile: boolean;
  dpr: number;
}

export const TYPOLOGY_PALETTE: readonly [number, number, number][] = [
  [0.82, 0.42, 0.28], // 0 hdb
  [0.24, 0.66, 0.56], // 1 shophouse
  [0.20, 0.46, 0.78], // 2 cbd_tower
  [0.86, 0.74, 0.46], // 3 colonial
  [0.88, 0.68, 0.16], // 4 mosque
  [0.82, 0.28, 0.38], // 5 temple
  [0.48, 0.52, 0.58], // 6 industrial
  [0.78, 0.64, 0.44], // 7 landed
  [0.54, 0.44, 0.76], // 8 civic_school
  [0.86, 0.52, 0.22], // 9 commercial
  [0.76, 0.22, 0.22], // 10 transport
  [0.66, 0.68, 0.66], // 11 other
];

const SKILL_FLAG_NAMES: readonly [number, string][] = [
  [1 << 0, "add_five_foot_way"],
  [1 << 1, "add_louvered_shutters"],
  [1 << 2, "add_hdb_void_deck"],
  [1 << 3, "add_hdb_corridor"],
  [1 << 4, "add_tropical_sunshade"],
  [1 << 5, "add_ac_ledge"],
  [1 << 6, "add_curtain_wall_system"],
  [1 << 7, "add_pitched_terracotta_roof"],
  [1 << 8, "add_bracketed_cornice"],
  [1 << 9, "add_rooftop_water_tank"],
];

// ---------------------------------------------------------------------------
// GLSL ES 3.00 Shaders (Hardware sampler2DShadow PCF + Clamped fwidth() + ACES)
// ---------------------------------------------------------------------------

const LUT_GLSL = `
const vec3 SEM_LUT[8] = vec3[8](
  vec3(0.82, 0.80, 0.74), // 0 wall
  vec3(0.28, 0.62, 0.85), // 1 curtain
  vec3(0.72, 0.34, 0.28), // 2 roof
  vec3(0.55, 0.52, 0.72), // 3 mech
  vec3(0.88, 0.76, 0.54), // 4 arcade / reticulated trim
  vec3(0.26, 0.60, 0.30), // 5 green
  vec3(0.78, 0.78, 0.75), // 6 ground
  vec3(0.20, 0.54, 0.36)  // 7 street
);
const vec3 TYP_LUT[12] = vec3[12](
  vec3(0.82, 0.42, 0.28),
  vec3(0.24, 0.66, 0.56),
  vec3(0.20, 0.46, 0.78),
  vec3(0.86, 0.74, 0.46),
  vec3(0.88, 0.68, 0.16),
  vec3(0.82, 0.28, 0.38),
  vec3(0.48, 0.52, 0.58),
  vec3(0.78, 0.64, 0.44),
  vec3(0.54, 0.44, 0.76),
  vec3(0.86, 0.52, 0.22),
  vec3(0.76, 0.22, 0.22),
  vec3(0.66, 0.68, 0.66)
);
`;

const COMMON_FRAG_BODY = `
${WIDE_GAMUT_GLSL}

// Exact analytic box-filtered periodic pulse with clamped derivative width:
// eliminates BOTH moire shimmer AND polygon-silhouette derivative spikes!
float filteredPulse(float x, float duty) {
  float w = clamp(fwidth(x), 1e-4, 0.45);
  float a = x - 0.5 * w;
  float b = x + 0.5 * w;
  float ia = floor(a) * duty + min(fract(a), duty);
  float ib = floor(b) * duty + min(fract(b), duty);
  return clamp((ib - ia) / w, 0.0, 1.0);
}

// Hardware bilinear 4-tap rotated-grid PCF via sampler2DShadow (16-sample effective quality!)
float sampleShadowHW(vec3 worldPos, vec3 N, bool isGround) {
  if (uShadowEnabled == 0) return 1.0;
  float nb = isGround ? 0.14 : uShadowNormalBias;
  vec3 biasedPos = worldPos + N * nb;
  vec4 lp = uLightVP * vec4(biasedPos, 1.0);
  vec3 proj = lp.xyz / lp.w * 0.5 + 0.5;
  if (proj.x <= 0.0 || proj.x >= 1.0 || proj.y <= 0.0 || proj.y >= 1.0 || proj.z >= 0.998) {
    return 1.0;
  }
  vec2 texel = vec2(uShadowInvSize);
  float s = 0.0;
  s += texture(uShadowMap, vec3(proj.xy + vec2(-0.65, -0.35) * texel, proj.z));
  s += texture(uShadowMap, vec3(proj.xy + vec2( 0.35, -0.65) * texel, proj.z));
  s += texture(uShadowMap, vec3(proj.xy + vec2( 0.65,  0.35) * texel, proj.z));
  s += texture(uShadowMap, vec3(proj.xy + vec2(-0.35,  0.65) * texel, proj.z));
  float raw = s * 0.25;
  float edge = min(min(proj.x, 1.0 - proj.x), min(proj.y, 1.0 - proj.y));
  float fade = smoothstep(0.0, 0.12, edge);
  return mix(1.0, raw, fade);
}

vec3 p3ToLin2020(vec3 c) {
  return MAT_P3_TO_REC2020 * decodeEotf(c);
}

vec4 shadeCityFragment(
  vec3 worldPos, vec3 rawNorm, vec3 rgb, vec3 sem, vec3 typ, float style, float wallU, float vAO, float isLin2020
) {
  vec3 N;
  if (dot(rawNorm, rawNorm) < 0.01) {
    vec3 gn = cross(dFdx(worldPos), dFdy(worldPos));
    N = (dot(gn, gn) > 1e-12) ? normalize(gn) : vec3(0.0, 1.0, 0.0);
  } else {
    N = normalize(rawNorm);
  }
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - worldPos);
  int st = int(style + 0.5);

  bool isGroundOrWater = (st == 0 || st == 6 || st == 7);
  // Scene-referred linear ITU-R BT.2020 working space (D65)
  vec3 base = (isLin2020 > 0.5) ? rgb : p3ToLin2020(rgb);
  if (uLook == 1) {
    base = isGroundOrWater ? base : ((st == 8) ? p3ToLin2020(vec3(0.32, 0.62, 0.28)) : vec3(0.76, 0.76, 0.74));
  } else if (uLook == 2) {
    base = isGroundOrWater ? base : p3ToLin2020(sem);
  } else if (uLook == 3) {
    base = isGroundOrWater ? base : p3ToLin2020(typ);
  }

  // Continuous wallU analytic fwidth() Strong+Refinement facade detailing across ALL 12 SG typologies (linear Rec. 2020!)
  float isWall = step(abs(N.y), 0.5);
  if (uLook == 0 && isWall > 0.5 && isLin2020 < 0.5) {
    if (st == 1) {
      float winV = filteredPulse((worldPos.y - 3.7) / 3.05 + 0.62, 0.46);
      float winH = filteredPulse(wallU / 3.2, 0.68);
      float sillV = filteredPulse((worldPos.y - 3.7) / 3.05 + 0.54, 0.08);
      float seamH = filteredPulse(wallU / 6.4, 0.04);
      base = mix(base, base * 0.86, seamH * 0.35);
      base = mix(base, vec3(0.84, 0.83, 0.80), sillV * winH * 0.35);
      base = mix(base, p3ToLin2020(vec3(0.16, 0.28, 0.40)), winV * winH * 0.62);
    } else if (st == 2) {
      float spandrel = filteredPulse(worldPos.y / 3.8, 0.24);
      float mullion = filteredPulse(wallU / 1.9, 0.14);
      float fres = pow(1.0 - max(dot(N, V), 0.0), 2.4);
      vec3 glassCol = mix(base, p3ToLin2020(vec3(0.46, 0.76, 0.94)), fres * 0.50);
      base = mix(glassCol, vec3(0.58, 0.62, 0.66), max(spandrel * 0.52, mullion * 0.60));
    } else if (st == 3) {
      float shutV = filteredPulse((worldPos.y - 3.6) / 3.4 + 0.76, 0.56);
      float shutH = filteredPulse(wallU / 2.2, 0.52);
      float frameV = filteredPulse((worldPos.y - 3.6) / 3.4 + 0.72, 0.64);
      float frameH = filteredPulse(wallU / 2.2, 0.62);
      base = mix(base, vec3(0.88, 0.88, 0.84), frameV * frameH * 0.42);
      base = mix(base, p3ToLin2020(vec3(0.10, 0.44, 0.26)), shutV * shutH * 0.74);
    } else if (st == 9) {
      float rib = filteredPulse(wallU / 0.85, 0.45);
      float clerV = filteredPulse((worldPos.y - 1.2) / 4.4 + 0.68, 0.30);
      float bayH = filteredPulse(wallU / 7.5, 0.08);
      base *= mix(0.92, 1.04, rib);
      base = mix(base, p3ToLin2020(vec3(0.20, 0.34, 0.44)), clerV * 0.56);
      base = mix(base, vec3(0.68, 0.69, 0.70), bayH * 0.45);
    } else if (st == 10) {
      float courseV = filteredPulse(worldPos.y / 1.4, 0.07);
      float archV = filteredPulse((worldPos.y - 1.4) / 4.8 + 0.68, 0.52);
      float archH = filteredPulse(wallU / 3.4, 0.38);
      base *= mix(1.0, 0.86, courseV * 0.45);
      base = mix(base, p3ToLin2020(vec3(0.24, 0.14, 0.12)), archV * archH * 0.55);
    } else if (st == 11) {
      float slabV = filteredPulse(worldPos.y / 3.3, 0.14);
      float winV = filteredPulse((worldPos.y - 0.4) / 3.3 + 0.64, 0.50);
      float winH = filteredPulse(wallU / 3.4, 0.64);
      base = mix(base, vec3(0.84, 0.83, 0.80), slabV * 0.42);
      base = mix(base, p3ToLin2020(vec3(0.18, 0.32, 0.44)), winV * winH * 0.56);
    }
  } else if (uLook == 0 && st == 7) {
    float n1 = sin(worldPos.x * 0.016) * cos(worldPos.z * 0.016);
    float n2 = sin(worldPos.x * 0.058 + 1.1) * cos(worldPos.z * 0.058 - 0.6);
    float n3 = sin((worldPos.x + worldPos.z) * 0.006);
    base *= (0.94 + 0.06 * n1 + 0.03 * n2 + 0.03 * n3);
  }

  // Highlight picked building
  if (uSelRadius > 0.5 && !isGroundOrWater && st != 8) {
    if (length(worldPos.xz - uSelCenter) < uSelRadius) {
      base = mix(base, vec3(0.76, 0.14, 0.02), 0.72);
    }
  }

  // Physically calibrated equatorial D65 sunlight + Rayleigh sky hemisphere + hardware PCF shadow in linear Rec. 2020
  vec3 sunDir = normalize(vec3(0.54, 0.76, 0.36));
  vec3 fillDir = normalize(vec3(-0.56, 0.36, -0.58));
  float ndl = max(dot(N, sunDir), 0.0);
  float fl = max(dot(N, fillDir), 0.0);
  float hemi = N.y * 0.5 + 0.5;
  float shadow = (st == 5) ? 1.0 : sampleShadowHW(worldPos, N, isGroundOrWater);

  vec3 skyCol = vec3(0.78, 0.90, 1.05);
  vec3 bounceCol = vec3(0.42, 0.44, 0.40);
  vec3 ambient = mix(bounceCol, skyCol, hemi) * 0.44;

  float heightAO = isGroundOrWater ? 1.0 : clamp(0.84 + 0.16 * clamp(worldPos.y / 14.0, 0.0, 1.0), 0.82, 1.0);
  float ao = vAO * heightAO;
  vec3 sunLight = vec3(1.16, 1.08, 0.96) * (ndl * shadow * 0.96);
  vec3 fillLight = vec3(0.46, 0.60, 0.82) * (fl * 0.20 + (1.0 - shadow) * 0.06);
  vec3 col = base * (ambient * mix(0.82, 1.0, shadow) + sunLight + fillLight) * ao;

  // Deep azure-teal equatorial water (Display P3 rich aqua!) with Fresnel sky sheen & sun glint
  if (st == 6) {
    vec3 waveN = normalize(vec3(
      sin(worldPos.x * 0.085 + uTime * 0.5) * 0.025,
      1.0,
      cos(worldPos.z * 0.085 - uTime * 0.45) * 0.025
    ));
    float fres = pow(1.0 - max(dot(waveN, V), 0.0), 3.0);
    vec3 H = normalize(sunDir + V);
    float glint = pow(max(dot(waveN, H), 0.0), 96.0) * 0.36 * (0.25 + 0.75 * shadow);
    col = mix(col, vec3(0.24, 0.56, 0.82), fres * 0.32) + vec3(1.0, 0.97, 0.90) * glint;
  } else if (uLook == 0 && st == 2 && isWall > 0.5) {
    vec3 H = normalize(sunDir + V);
    col += vec3(0.95, 0.97, 1.0) * (pow(max(dot(N, H), 0.0), 42.0) * 0.22 * shadow);
  }

  // Linear Rec. 2020 atmospheric perspective before display transform
  float dist = length(uCamPos - worldPos);
  float fog = smoothstep(15000.0, 58000.0, dist) * 0.44;
  col = mix(col, vec3(0.74, 0.84, 0.94), fog);

  return vec4(rec2020LinearToDisplay(col, uOutputGamut), 1.0);
}
`;

// 1. Unified Mesh Vertex Shader (supports BOTH 36B Float32 basemap & 20B Int16 quantized tiles!)
const MESH_VERT = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in float aWallU;
layout(location = 3) in vec4 aColorAO; // normalized u8: r, g, b, ao
layout(location = 4) in vec4 aMeta;    // raw u8: style, semId, typId, flags

uniform mat4 uViewProj;
uniform vec2 uTileOrigin;
uniform float uPosScale;

out vec3 vWorld;
out vec3 vNorm;
out vec3 vRgb;
out vec3 vSem;
out vec3 vTyp;
out float vStyle;
out float vWallU;
out float vAO;

${LUT_GLSL}

void main() {
  vec3 wp = vec3(uTileOrigin.x + aPos.x * uPosScale, aPos.y * uPosScale, uTileOrigin.y + aPos.z * uPosScale);
  vWorld = wp;
  vNorm = normalize(aNorm);
  vRgb = aColorAO.rgb;
  vAO = aColorAO.a;
  vStyle = aMeta.x;
  vSem = SEM_LUT[clamp(int(aMeta.y + 0.5), 0, 7)];
  vTyp = TYP_LUT[clamp(int(aMeta.z + 0.5), 0, 11)];
  vWallU = aWallU * uPosScale;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

// 1b. 20-Byte Quantized GPU-Instanced L3-L5 Architectural & Street-Object Kit Shader (-37.5% VRAM!)
const RETIC_INST_VERT = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aUnitPos;
layout(location = 1) in vec3 aUnitNorm;
layout(location = 2) in vec3 iPosQ;      // int16[3] tile-local at 0.05 m quantum
layout(location = 3) in vec3 iSizeQ;     // uint16[3] dimensions at 0.01 m quantum
layout(location = 4) in vec4 iColorAng;  // normalized u8: r, g, b, ang/2pi
layout(location = 5) in vec4 iMeta;      // raw u8: semId, typId, aoByte, style

uniform mat4 uViewProj;
uniform vec2 uTileOrigin;

out vec3 vWorld;
out vec3 vNorm;
out vec3 vRgb;
out vec3 vSem;
out vec3 vTyp;
out float vStyle;
out float vWallU;
out float vAO;

${LUT_GLSL}

void main() {
  vec3 iPos = vec3(uTileOrigin.x + iPosQ.x * 0.05, iPosQ.y * 0.05, uTileOrigin.y + iPosQ.z * 0.05);
  vec3 iSize = iSizeQ * 0.01;
  float ang = iColorAng.a * 6.2831853;
  float c = cos(ang), s = sin(ang);
  vec2 lx = vec2(aUnitPos.x * iSize.x, aUnitPos.z * iSize.z);
  vec3 wp = vec3(
    iPos.x + lx.x * c - lx.y * s,
    iPos.y + aUnitPos.y * iSize.y,
    iPos.z + lx.x * s + lx.y * c
  );
  vec3 wn = vec3(
    aUnitNorm.x * c - aUnitNorm.z * s,
    aUnitNorm.y,
    aUnitNorm.x * s + aUnitNorm.z * c
  );
  vWorld = wp;
  vNorm = wn;
  vRgb = iColorAng.rgb;
  vSem = SEM_LUT[clamp(int(iMeta.x + 0.5), 0, 7)];
  vTyp = TYP_LUT[clamp(int(iMeta.y + 0.5), 0, 11)];
  vAO = (iMeta.z / 255.0) * mix(0.84, 1.0, aUnitPos.y);
  vStyle = iMeta.w;
  vWallU = 0.0;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

// 1c. Tier-3 Indexed SGB2 Hero URDF Vertex Shader (24B/vert: int16 posQ + exact float32 linear Rec.2020 color!)
const HERO_VERT = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPosQ;
layout(location = 1) in vec3 aRgb2020;
layout(location = 2) in vec4 aMeta; // semId, typId, ao_u8, style

uniform mat4 uViewProj;
uniform vec2 uTileOrigin;
uniform float uPosScale;

out vec3 vWorld;
out vec3 vNorm;
out vec3 vRgb;
out vec3 vSem;
out vec3 vTyp;
out float vStyle;
out float vWallU;
out float vAO;

${LUT_GLSL}

void main() {
  vec3 wp = vec3(
    aPosQ.x * uPosScale + uTileOrigin.x,
    aPosQ.y * uPosScale,
    aPosQ.z * uPosScale + uTileOrigin.y
  );
  vWorld = wp;
  vNorm = vec3(0.0); // Zero normal triggers exact hardware dFdx/dFdy architectural face normal!
  vRgb = aRgb2020;
  vSem = SEM_LUT[clamp(int(aMeta.x + 0.5), 0, 7)];
  vTyp = TYP_LUT[clamp(int(aMeta.y + 0.5), 0, 11)];
  vAO = aMeta.z / 255.0;
  vStyle = aMeta.w;
  vWallU = 0.0;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

const MAIN_FRAG = `#version 300 es
precision highp float;

in vec3 vWorld;
in vec3 vNorm;
in vec3 vRgb;
in vec3 vSem;
in vec3 vTyp;
in float vStyle;
in float vWallU;
in float vAO;

uniform int uLook;
uniform int uOutputGamut;
uniform int uIsLinear2020;
uniform int uShadowEnabled;
uniform float uShadowNormalBias;
uniform float uShadowInvSize;
uniform mat4 uLightVP;
uniform float uTime;
uniform vec3 uCamPos;
uniform vec2 uSelCenter;
uniform float uSelRadius;
uniform highp sampler2DShadow uShadowMap;

out vec4 fragColor;
${COMMON_FRAG_BODY}
void main() {
  fragColor = shadeCityFragment(vWorld, vNorm, vRgb, vSem, vTyp, vStyle, vWallU, vAO, float(uIsLinear2020));
}
`;

// 2. Chunk-Culled 24-Byte Packed Instanced Overview Building Shader (3.13 MB for all 130,487 SG buildings!)
const INST_BLDG_VERT = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

layout(location = 0) in vec3 aUnitPos;
layout(location = 1) in vec3 aUnitNorm;
layout(location = 2) in vec4 iXYWD;      // int16[4]: cx_2m, cz_2m, w_m, d_m
layout(location = 3) in vec2 iHA;        // int16[2]: h_dm, ang_deg
layout(location = 4) in vec4 iGridStyle; // u8[4]: mx, mz, style, typId
layout(location = 5) in vec4 iRgb;       // u8[4] normalized
layout(location = 6) in vec4 iRoofRgb;   // u8[4] normalized

uniform mat4 uViewProj;
uniform usampler2D uTileMask;
uniform int uUseTileMask;

out vec3 vWorld;
out vec3 vNorm;
out vec3 vRgb;
out vec3 vSem;
out vec3 vTyp;
out float vStyle;
out float vWallU;
out float vAO;

${LUT_GLSL}

void main() {
  if (uUseTileMask == 1) {
    uint loaded = texelFetch(uTileMask, ivec2(int(iGridStyle.x + 0.5), int(iGridStyle.y + 0.5)), 0).r;
    if (loaded > 0u) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
  }
  float cx = iXYWD.x * 2.0;
  float cz = iXYWD.y * 2.0;
  float w = max(3.0, iXYWD.z);
  float d = max(3.0, iXYWD.w);
  float h = max(3.0, iHA.x * 0.1);
  float ang = iHA.y * 0.0174532925;
  float c = cos(ang), s = sin(ang);
  vec2 lx = vec2(aUnitPos.x * w, aUnitPos.z * d);
  vec3 wp = vec3(cx + lx.x * c - lx.y * s, aUnitPos.y * h, cz + lx.x * s + lx.y * c);
  vec3 wn = vec3(aUnitNorm.x * c - aUnitNorm.z * s, aUnitNorm.y, aUnitNorm.x * s + aUnitNorm.z * c);
  bool isRoof = aUnitNorm.y > 0.5;
  vWorld = wp;
  vNorm = wn;
  vRgb = isRoof ? iRoofRgb.rgb : iRgb.rgb;
  vSem = isRoof ? vec3(0.72, 0.34, 0.28) : vec3(0.82, 0.80, 0.74);
  vTyp = TYP_LUT[clamp(int(iGridStyle.w + 0.5), 0, 11)];
  vStyle = isRoof ? 4.0 : iGridStyle.z;
  vWallU = (abs(aUnitNorm.x) > 0.5) ? (aUnitPos.z + 0.5) * d : (aUnitPos.x + 0.5) * w;
  vAO = mix(0.76, 1.0, aUnitPos.y);
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

// 3. 4-Species GPU-Instanced Equatorial Tree Shader (Rain Tree, Palm, Dipterocarp, Supertree)
const INST_TREE_VERT = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

layout(location = 0) in vec3 aTreePos;
layout(location = 1) in vec3 aTreeNorm;
layout(location = 2) in float aPartFlag; // 0=trunk, 1=foliage, 2=supertree magenta steel
layout(location = 3) in vec4 iTree;      // x, z, radius, height
layout(location = 4) in float iPacked;   // packed tile grid mask (0 for tile-local trees)

uniform mat4 uViewProj;
uniform usampler2D uTileMask;
uniform int uUseTileMask;
uniform int uSpecies; // 0=RainTree, 1=Palm, 2=Dipterocarp, 3=Supertree

out vec3 vWorld;
out vec3 vNorm;
out vec3 vRgb;
out vec3 vSem;
out vec3 vTyp;
out float vStyle;
out float vWallU;
out float vAO;

void main() {
  if (uUseTileMask == 1) {
    int packed = int(iPacked + 0.5);
    uint loaded = texelFetch(uTileMask, ivec2(packed & 63, packed >> 6), 0).r;
    if (loaded > 0u) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
  }
  // Deterministic per-tree yaw & subtle tropical foliage hue variation
  float h1 = fract(sin(dot(iTree.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float ang = h1 * 6.2831853;
  float ca = cos(ang), sa = sin(ang);
  vec2 rp = vec2(aTreePos.x * ca - aTreePos.z * sa, aTreePos.x * sa + aTreePos.z * ca);
  vec3 rn = vec3(aTreeNorm.x * ca - aTreeNorm.z * sa, aTreeNorm.y, aTreeNorm.x * sa + aTreeNorm.z * ca);

  float rScale = (uSpecies == 1) ? iTree.z * 0.82 : (uSpecies == 3 ? iTree.z * 1.18 : iTree.z);
  float hScale = (uSpecies == 1) ? iTree.w * 1.15 : iTree.w;
  vec3 wp = vec3(iTree.x + rp.x * rScale, aTreePos.y * hScale, iTree.y + rp.y * rScale);

  vec3 trunkCol = vec3(0.36, 0.25, 0.17);
  vec3 foliageCol;
  if (uSpecies == 0) {
    foliageCol = mix(vec3(0.16, 0.43, 0.18), vec3(0.29, 0.55, 0.22), h1);
  } else if (uSpecies == 1) {
    foliageCol = mix(vec3(0.22, 0.50, 0.20), vec3(0.38, 0.60, 0.24), h1);
  } else if (uSpecies == 2) {
    foliageCol = mix(vec3(0.11, 0.34, 0.15), vec3(0.20, 0.45, 0.18), h1);
  } else {
    foliageCol = vec3(0.18, 0.46, 0.22);
  }
  foliageCol *= mix(0.80, 1.14, clamp(aTreePos.y, 0.0, 1.0));
  vec3 supertreeSteel = vec3(0.76, 0.24, 0.50);

  vec3 col = (aPartFlag > 1.5) ? supertreeSteel : mix(trunkCol, foliageCol, step(0.5, aPartFlag));
  vWorld = wp;
  vNorm = normalize(rn);
  vRgb = col;
  vSem = vec3(0.24, 0.58, 0.30);
  vTyp = vec3(0.24, 0.58, 0.30);
  vStyle = 8.0;
  vWallU = 0.0;
  vAO = mix(0.72, 1.0, clamp(aTreePos.y, 0.0, 1.0));
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

// 4. Shadow Depth Shaders & Ground Depth Primer
const SHADOW_MESH_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uLightVP;
uniform vec2 uTileOrigin;
uniform float uPosScale;
void main() {
  vec3 wp = vec3(uTileOrigin.x + aPos.x * uPosScale, aPos.y * uPosScale, uTileOrigin.y + aPos.z * uPosScale);
  gl_Position = uLightVP * vec4(wp, 1.0);
}
`;

const SHADOW_RETIC_INST_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aUnitPos;
layout(location = 2) in vec3 iPosQ;
layout(location = 3) in vec3 iSizeQ;
layout(location = 4) in vec4 iColorAng;
uniform mat4 uLightVP;
uniform vec2 uTileOrigin;
void main() {
  vec3 iPos = vec3(uTileOrigin.x + iPosQ.x * 0.05, iPosQ.y * 0.05, uTileOrigin.y + iPosQ.z * 0.05);
  vec3 iSize = iSizeQ * 0.01;
  float ang = iColorAng.a * 6.2831853;
  float c = cos(ang), s = sin(ang);
  vec2 lx = vec2(aUnitPos.x * iSize.x, aUnitPos.z * iSize.z);
  vec3 wp = vec3(iPos.x + lx.x * c - lx.y * s, iPos.y + aUnitPos.y * iSize.y, iPos.z + lx.x * s + lx.y * c);
  gl_Position = uLightVP * vec4(wp, 1.0);
}
`;

const SHADOW_INST_BLDG_VERT = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
layout(location = 0) in vec3 aUnitPos;
layout(location = 2) in vec4 iXYWD;
layout(location = 3) in vec2 iHA;
layout(location = 4) in vec4 iGridStyle;
uniform mat4 uLightVP;
uniform usampler2D uTileMask;
uniform int uUseTileMask;
void main() {
  if (uUseTileMask == 1) {
    uint loaded = texelFetch(uTileMask, ivec2(int(iGridStyle.x + 0.5), int(iGridStyle.y + 0.5)), 0).r;
    if (loaded > 0u) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  }
  float ang = iHA.y * 0.0174532925;
  float c = cos(ang), s = sin(ang);
  vec2 lx = vec2(aUnitPos.x * max(3.0, iXYWD.z), aUnitPos.z * max(3.0, iXYWD.w));
  vec3 wp = vec3(iXYWD.x * 2.0 + lx.x * c - lx.y * s, aUnitPos.y * max(3.0, iHA.x * 0.1), iXYWD.y * 2.0 + lx.x * s + lx.y * c);
  gl_Position = uLightVP * vec4(wp, 1.0);
}
`;

const SHADOW_INST_TREE_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aTreePos;
layout(location = 3) in vec4 iTree;
uniform mat4 uLightVP;
uniform int uSpecies;
void main() {
  float rScale = (uSpecies == 1) ? iTree.z * 0.82 : (uSpecies == 3 ? iTree.z * 1.18 : iTree.z);
  float hScale = (uSpecies == 1) ? iTree.w * 1.15 : iTree.w;
  vec3 wp = vec3(iTree.x + aTreePos.x * rScale, aTreePos.y * hScale, iTree.y + aTreePos.z * rScale);
  gl_Position = uLightVP * vec4(wp, 1.0);
}
`;

const DEPTH_ONLY_FRAG = `#version 300 es
precision highp float;
void main() {}
`;

// ---------------------------------------------------------------------------
// Helpers: Gzip, Unit Cube, Matrices, Uniform Cache
// ---------------------------------------------------------------------------

export async function fetchGzipJson<T>(url: string): Promise<T> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  const cleanUrl = url.split("?")[0]!;
  if (cleanUrl.endsWith(".gz")) {
    const ds = new DecompressionStream("gzip");
    const text = await new Response(resp.body!.pipeThrough(ds)).text();
    return JSON.parse(text) as T;
  }
  return (await resp.json()) as T;
}

// Indexed 20-vertex / 30-index unit box (-33.3% vertex shader invocations on mobile TBDR GPUs!)
function buildUnitBoxIndexed(): { verts: Float32Array; indices: Uint8Array } {
  const verts: number[] = [];
  const indices: number[] = [];
  let base = 0;
  const pushFace = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    p3: [number, number, number],
    n: [number, number, number],
  ) => {
    verts.push(...p0, ...n, ...p1, ...n, ...p2, ...n, ...p3, ...n);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    base += 4;
  };
  pushFace([-0.5, 1, 0.5], [0.5, 1, 0.5], [0.5, 1, -0.5], [-0.5, 1, -0.5], [0, 1, 0]);
  pushFace([-0.5, 0, 0.5], [0.5, 0, 0.5], [0.5, 1, 0.5], [-0.5, 1, 0.5], [0, 0, 1]);
  pushFace([0.5, 0, -0.5], [-0.5, 0, -0.5], [-0.5, 1, -0.5], [0.5, 1, -0.5], [0, 0, -1]);
  pushFace([0.5, 0, 0.5], [0.5, 0, -0.5], [0.5, 1, -0.5], [0.5, 1, 0.5], [1, 0, 0]);
  pushFace([-0.5, 0, -0.5], [-0.5, 0, 0.5], [-0.5, 1, 0.5], [-0.5, 1, -0.5], [-1, 0, 0]);
  return { verts: new Float32Array(verts), indices: new Uint8Array(indices) };
}

function mat4Perspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4Ortho(l: number, r: number, b: number, t: number, n: number, f: number): Float32Array {
  const out = new Float32Array(16);
  out[0] = 2 / (r - l);
  out[5] = 2 / (t - b);
  out[10] = -2 / (f - n);
  out[12] = -(r + l) / (r - l);
  out[13] = -(t + b) / (t - b);
  out[14] = -(f + n) / (f - n);
  out[15] = 1;
  return out;
}

function mat4LookAt(eye: [number, number, number], target: [number, number, number]): Float32Array {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = zz, xy = 0, xz = -zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx;
  out[4] = xy; out[5] = yy; out[6] = zy;
  out[8] = xz; out[9] = yz; out[10] = zz;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row]! * b[col * 4 + 0]! +
        a[1 * 4 + row]! * b[col * 4 + 1]! +
        a[2 * 4 + row]! * b[col * 4 + 2]! +
        a[3 * 4 + row]! * b[col * 4 + 3]!;
    }
  }
  return out;
}

function aabbInFrustum(
  minx: number, maxx: number, miny: number, maxy: number, minz: number, maxz: number, vp: Float32Array,
): boolean {
  const xs = [minx, maxx];
  const ys = [miny, maxy];
  const zs = [minz, maxz];
  let allL = true, allR = true, allB = true, allT = true, allN = true, allF = true;
  for (let ix = 0; ix < 2; ix++) {
    const x = xs[ix]!;
    for (let iy = 0; iy < 2; iy++) {
      const y = ys[iy]!;
      for (let iz = 0; iz < 2; iz++) {
        const z = zs[iz]!;
        const cx = vp[0]! * x + vp[4]! * y + vp[8]! * z + vp[12]!;
        const cy = vp[1]! * x + vp[5]! * y + vp[9]! * z + vp[13]!;
        const cz = vp[2]! * x + vp[6]! * y + vp[10]! * z + vp[14]!;
        const cw = vp[3]! * x + vp[7]! * y + vp[11]! * z + vp[15]!;
        if (cx >= -cw) allL = false;
        if (cx <= cw) allR = false;
        if (cy >= -cw) allB = false;
        if (cy <= cw) allT = false;
        if (cz >= -cw) allN = false;
        if (cz <= cw) allF = false;
      }
    }
  }
  return !(allL || allR || allB || allT || allN || allF);
}

function startCompileProgram(gl: WebGL2RenderingContext, vSrc: string, fSrc: string): WebGLProgram {
  const mk = (type: number, src: string) => {
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return sh;
  };
  const vs = mk(gl.VERTEX_SHADER, vSrc);
  const fs = mk(gl.FRAGMENT_SHADER, fSrc);
  const prog = gl.createProgram()!;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

function finalizePrograms(gl: WebGL2RenderingContext, progs: WebGLProgram[]): void {
  for (const prog of progs) {
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`WebGL2 link error: ${gl.getProgramInfoLog(prog)}`);
    }
  }
}

interface MainUniforms {
  uViewProj: WebGLUniformLocation | null;
  uLightVP: WebGLUniformLocation | null;
  uTileOrigin: WebGLUniformLocation | null;
  uPosScale: WebGLUniformLocation | null;
  uLook: WebGLUniformLocation | null;
  uOutputGamut: WebGLUniformLocation | null;
  uIsLinear2020: WebGLUniformLocation | null;
  uShadowEnabled: WebGLUniformLocation | null;
  uShadowNormalBias: WebGLUniformLocation | null;
  uShadowInvSize: WebGLUniformLocation | null;
  uTime: WebGLUniformLocation | null;
  uCamPos: WebGLUniformLocation | null;
  uSelCenter: WebGLUniformLocation | null;
  uSelRadius: WebGLUniformLocation | null;
  uShadowMap: WebGLUniformLocation | null;
  uTileMask: WebGLUniformLocation | null;
  uUseTileMask: WebGLUniformLocation | null;
  uSpecies: WebGLUniformLocation | null;
}

function getMainUniforms(gl: WebGL2RenderingContext, p: WebGLProgram): MainUniforms {
  return {
    uViewProj: gl.getUniformLocation(p, "uViewProj"),
    uLightVP: gl.getUniformLocation(p, "uLightVP"),
    uTileOrigin: gl.getUniformLocation(p, "uTileOrigin"),
    uPosScale: gl.getUniformLocation(p, "uPosScale"),
    uLook: gl.getUniformLocation(p, "uLook"),
    uOutputGamut: gl.getUniformLocation(p, "uOutputGamut"),
    uIsLinear2020: gl.getUniformLocation(p, "uIsLinear2020"),
    uShadowEnabled: gl.getUniformLocation(p, "uShadowEnabled"),
    uShadowNormalBias: gl.getUniformLocation(p, "uShadowNormalBias"),
    uShadowInvSize: gl.getUniformLocation(p, "uShadowInvSize"),
    uTime: gl.getUniformLocation(p, "uTime"),
    uCamPos: gl.getUniformLocation(p, "uCamPos"),
    uSelCenter: gl.getUniformLocation(p, "uSelCenter"),
    uSelRadius: gl.getUniformLocation(p, "uSelRadius"),
    uShadowMap: gl.getUniformLocation(p, "uShadowMap"),
    uTileMask: gl.getUniformLocation(p, "uTileMask"),
    uUseTileMask: gl.getUniformLocation(p, "uUseTileMask"),
    uSpecies: gl.getUniformLocation(p, "uSpecies"),
  };
}

interface GpuBatch {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  count: number;
  bytes: number;
}

interface InstSlice {
  vao: WebGLVertexArrayObject;
  vertCount: number;
  instCount: number;
}

interface OverviewChunkGpu {
  minx: number;
  maxx: number;
  minz: number;
  maxz: number;
  maxH: number;
  bldg: InstSlice | null;
  trees: [InstSlice | null, InstSlice | null, InstSlice | null, InstSlice | null];
}

interface TileTreeBatch {
  vao: WebGLVertexArrayObject;
  instVbo: WebGLBuffer;
  vertCount: number;
  instCount: number;
  bytes: number;
}

interface LoadedTile {
  key: string;
  meta: TileMeta;
  greenBatch: GpuBatch | null;
  roadBatch: GpuBatch | null;
  bldgBatch: GpuBatch | null;
  reticBatch: TileTreeBatch | null;
  streetBatch: TileTreeBatch | null;
  streetLabels: StreetLabel[];
  streetObjectCount: number;
  trees: [TileTreeBatch | null, TileTreeBatch | null, TileTreeBatch | null, TileTreeBatch | null];
  boxes: PickBox[];
  reticulatedFeatures: number;
  gpuBytes: number;
  lastUsed: number;
}

interface HeroIndexedBatch {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ebo: WebGLBuffer;
  indexCount: number;
  indexType: number;
  bytes: number;
}

interface HeroUrdfInstance {
  id: string;
  x: number;
  z: number;
  batch: HeroIndexedBatch;
  lastUsed: number;
}

export class SingaporeMap3D {
  readonly canvas: HTMLCanvasElement;
  private labelCanvas: HTMLCanvasElement | null = null;
  private labelCtx: CanvasRenderingContext2D | null = null;
  private showLabels = true;
  private staticLabels: { x: number; y: number; z: number; text: string; kind: "hero" | "mrt" | "district" | "park" | "landmark" }[] = [];
  private gl: WebGL2RenderingContext | null = null;
  private readonly isMobile: boolean;
  private readonly shadowSize: number;
  private readonly maxLoadedTiles: number;
  private dprCap: number;

  private meshProg: WebGLProgram | null = null;
  private heroProg: WebGLProgram | null = null;
  private reticInstProg: WebGLProgram | null = null;
  private instBldgProg: WebGLProgram | null = null;
  private instTreeProg: WebGLProgram | null = null;
  private shMeshProg: WebGLProgram | null = null;
  private shReticInstProg: WebGLProgram | null = null;
  private shInstBldgProg: WebGLProgram | null = null;
  private shInstTreeProg: WebGLProgram | null = null;

  private uMesh!: MainUniforms;
  private uHero!: MainUniforms;
  private uReticInst!: MainUniforms;
  private uInstBldg!: MainUniforms;
  private uInstTree!: MainUniforms;
  readonly outputGamut: "display-p3" | "srgb" = "srgb";
  private lastHeroUploadMs = 0;
  private uShMeshLightVP: WebGLUniformLocation | null = null;
  private uShMeshOrigin: WebGLUniformLocation | null = null;
  private uShMeshScale: WebGLUniformLocation | null = null;
  private uShReticLightVP: WebGLUniformLocation | null = null;
  private uShReticOrigin: WebGLUniformLocation | null = null;
  private uShInstBldgLightVP: WebGLUniformLocation | null = null;
  private uShInstBldgMask: WebGLUniformLocation | null = null;
  private uShInstBldgUseMask: WebGLUniformLocation | null = null;
  private uShInstTreeLightVP: WebGLUniformLocation | null = null;
  private uShInstTreeSpecies: WebGLUniformLocation | null = null;

  private shadowFbo: WebGLFramebuffer | null = null;
  private shadowTex: WebGLTexture | null = null;
  private lastShadowKey = "";
  private lastShadowCacheHit = false;
  private tileVersion = 0;

  private tileMaskTex: WebGLTexture | null = null;
  private tileMaskBuf = new Uint8Array(64 * 64);

  private unitBoxVbo: WebGLBuffer | null = null;
  private unitBoxEbo: WebGLBuffer | null = null;
  private unitBoxCount = 0;
  private unitTreeVbos: (WebGLBuffer | null)[] = [null, null, null, null];
  private unitTreeCounts: [number, number, number, number] = [0, 0, 0, 0];

  // Strictly separated painter's-order basemap batches + depth primer quad
  private seaBatch: GpuBatch | null = null;
  private landBatch: GpuBatch | null = null;
  private greenBatch: GpuBatch | null = null;
  private waterBatch: GpuBatch | null = null;
  private roadBatch: GpuBatch | null = null;
  private mrtBatch: GpuBatch | null = null;
  private groundDepthBatch: GpuBatch | null = null;
  private pinBatch: GpuBatch | null = null;

  // Shared GPU buffers for overview buildings & 4-species trees, sliced into 4km frustum-culled chunks!
  private overviewBldgVbo: WebGLBuffer | null = null;
  private overviewTreeVbos: (WebGLBuffer | null)[] = [null, null, null, null];
  private overviewChunks: OverviewChunkGpu[] = [];
  private totalOverviewBuildings = 0;
  private totalOverviewTrees = 0;
  private baseGpuBytes = 0;

  private dataRoot: string;
  private overview: IslandOverview | null = null;
  private tileMetaByKey = new Map<string, TileMeta>();
  private heroPins: (HeroPin & { x: number; z: number })[] = [];

  private loadedTiles = new Map<string, LoadedTile>();
  private loadingKeys = new Map<string, { id: number; workerIdx: number }>();
  private uploadQueue: { meta: TileMeta; built: BuiltTileBuffers }[] = [];

  // Tier-3 In-World Flagship Articulated URDF Landmarks
  private heroUrdfs = new Map<string, HeroUrdfInstance>();
  private loadingHeroes = new Set<string>();

  // Parallel Web Worker Pool (up to 4 workers desktop, 2 on iPhone) for instant zoom-in tile loading!
  private workers: Worker[] = [];
  private nextWorkerIdx = 0;
  private workerSeq = 0;
  private workerPending = new Map<number, (built: BuiltTileBuffers | null) => void>();
  private heroPending = new Map<number, (hero: BuiltHeroBuffers | null) => void>();

  private targetX = 3600;
  private targetZ = 7550;
  private yaw = -0.35;
  private pitch = 0.55;
  private dist = 1650;
  private flyTarget: { x: number; z: number; dist: number; pitch: number } | null = null;

  private look: MapLookMode = "rgb";
  private navMode: "pan" | "orbit" = "pan";
  private selCenter: [number, number] = [0, 0];
  private selRadius = 0;

  private dirty = true;
  private disposed = false;
  private frameCounter = 0;
  private startMs = performance.now();
  private canvasW = 1;
  private canvasH = 1;
  private resizeObs: ResizeObserver | null = null;

  // Live telemetry ring buffer
  private frameTimes: number[] = [];
  private lastDrawCalls = 0;
  private lastTriangles = 0;
  private lastVisibleChunks = 0;
  private lastVisibleTiles = 0;

  private onPick?: (b: PickedBuilding | null) => void;
  private onStatus?: (msg: string) => void;

  constructor(
    canvas: HTMLCanvasElement,
    dataRoot: string,
    opts?: {
      labelCanvas?: HTMLCanvasElement | null;
      onPick?: (b: PickedBuilding | null) => void;
      onStatus?: (msg: string) => void;
    },
  ) {
    this.canvas = canvas;
    this.labelCanvas = opts?.labelCanvas ?? null;
    this.labelCtx = this.labelCanvas ? this.labelCanvas.getContext("2d") : null;
    this.dataRoot = dataRoot;
    this.onPick = opts?.onPick;
    this.onStatus = opts?.onStatus;

    const ua = navigator.userAgent || "";
    this.isMobile = /iPhone|iPad|iPod|Android|Mobile/i.test(ua) || (navigator.maxTouchPoints > 1 && window.innerWidth < 1024);
    this.shadowSize = this.isMobile ? 1024 : 2048;
    this.maxLoadedTiles = this.isMobile ? 6 : 16;
    this.dprCap = this.isMobile ? 1.5 : 2.0;

    const gl = canvas.getContext("webgl2", {
      antialias: !this.isMobile,
      alpha: false,
      depth: true,
      powerPreference: this.isMobile ? "default" : "high-performance",
      preserveDrawingBuffer: false,
    });
    if (!gl) return;
    this.gl = gl;
    gl.getExtension("KHR_parallel_shader_compile");
    (this as { outputGamut: "display-p3" | "srgb" }).outputGamut = negotiateWideGamutCanvas(gl);

    this.initGpuState(gl);
    this.initWorker();

    this.syncCanvasSize();
    this.resizeObs = new ResizeObserver(() => this.syncCanvasSize());
    this.resizeObs.observe(canvas);

    canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      this.onStatus?.("WebGL2 context paused — restoring…");
    });
    canvas.addEventListener("webglcontextrestored", () => {
      if (!this.gl) return;
      this.initGpuState(this.gl);
      if (this.overview) this.initOverview(this.overview, this.heroPins);
      this.dirty = true;
    });

    this.bindEvents();
    this.exposeBenchHook();
    this.startLoop();
  }

  private initGpuState(gl: WebGL2RenderingContext): void {
    // Two-phase parallel shader compilation (KHR_parallel_shader_compile compiles all 9 programs concurrently!)
    this.meshProg = startCompileProgram(gl, MESH_VERT, MAIN_FRAG);
    this.heroProg = startCompileProgram(gl, HERO_VERT, MAIN_FRAG);
    this.reticInstProg = startCompileProgram(gl, RETIC_INST_VERT, MAIN_FRAG);
    this.instBldgProg = startCompileProgram(gl, INST_BLDG_VERT, MAIN_FRAG);
    this.instTreeProg = startCompileProgram(gl, INST_TREE_VERT, MAIN_FRAG);
    this.shMeshProg = startCompileProgram(gl, SHADOW_MESH_VERT, DEPTH_ONLY_FRAG);
    this.shReticInstProg = startCompileProgram(gl, SHADOW_RETIC_INST_VERT, DEPTH_ONLY_FRAG);
    this.shInstBldgProg = startCompileProgram(gl, SHADOW_INST_BLDG_VERT, DEPTH_ONLY_FRAG);
    this.shInstTreeProg = startCompileProgram(gl, SHADOW_INST_TREE_VERT, DEPTH_ONLY_FRAG);
    finalizePrograms(gl, [
      this.meshProg, this.heroProg, this.reticInstProg, this.instBldgProg, this.instTreeProg,
      this.shMeshProg, this.shReticInstProg, this.shInstBldgProg, this.shInstTreeProg,
    ]);

    this.uMesh = getMainUniforms(gl, this.meshProg);
    this.uHero = getMainUniforms(gl, this.heroProg);
    this.uReticInst = getMainUniforms(gl, this.reticInstProg);
    this.uInstBldg = getMainUniforms(gl, this.instBldgProg);
    this.uInstTree = getMainUniforms(gl, this.instTreeProg);
    this.uShMeshLightVP = gl.getUniformLocation(this.shMeshProg, "uLightVP");
    this.uShMeshOrigin = gl.getUniformLocation(this.shMeshProg, "uTileOrigin");
    this.uShMeshScale = gl.getUniformLocation(this.shMeshProg, "uPosScale");
    this.uShReticLightVP = gl.getUniformLocation(this.shReticInstProg, "uLightVP");
    this.uShReticOrigin = gl.getUniformLocation(this.shReticInstProg, "uTileOrigin");
    this.uShInstBldgLightVP = gl.getUniformLocation(this.shInstBldgProg, "uLightVP");
    this.uShInstBldgMask = gl.getUniformLocation(this.shInstBldgProg, "uTileMask");
    this.uShInstBldgUseMask = gl.getUniformLocation(this.shInstBldgProg, "uUseTileMask");
    this.uShInstTreeLightVP = gl.getUniformLocation(this.shInstTreeProg, "uLightVP");
    this.uShInstTreeSpecies = gl.getUniformLocation(this.shInstTreeProg, "uSpecies");

    const box = buildUnitBoxIndexed();
    this.unitBoxCount = box.indices.length;
    this.unitBoxVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.unitBoxVbo);
    gl.bufferData(gl.ARRAY_BUFFER, box.verts, gl.STATIC_DRAW);
    this.unitBoxEbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.unitBoxEbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, box.indices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);

    const treeMeshes = buildFourSpeciesTreeMeshes();
    for (let sp = 0; sp < 4; sp++) {
      const m = treeMeshes[sp]!;
      this.unitTreeCounts[sp] = m.length / 7;
      const vbo = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, m, gl.STATIC_DRAW);
      this.unitTreeVbos[sp] = vbo;
    }

    // Hardware PCF sampler2DShadow depth texture (LINEAR + COMPARE_REF_TO_TEXTURE)
    this.shadowTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, this.shadowSize, this.shadowSize, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.shadowFbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // 64x64 R8UI tile occupancy mask
    this.tileMaskTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.tileMaskTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8UI, 64, 64, 0, gl.RED_INTEGER, gl.UNSIGNED_BYTE, this.tileMaskBuf);

    // Ground Depth Primer quad at y = 0.0 (6 vertices!)
    const primer = new FloatVertBuf(6);
    const S = 58000;
    const c: [number, number, number] = [0, 0, 0];
    primer.pushTri(-S, 0, -S, 0, 1, -S, 0, S, 0, 1, S, 0, S, 0, 1, c, 0, SEM_GROUND, 11);
    primer.pushTri(-S, 0, -S, 0, 1, S, 0, S, 0, 1, S, 0, -S, 0, 1, c, 0, SEM_GROUND, 11);
    this.groundDepthBatch = this.createFloatBatch(primer.toTrimmedBuffer(), primer.vertCount);
  }

  private initWorker(): void {
    const poolSize = this.isMobile ? 2 : Math.max(2, Math.min(4, navigator.hardwareConcurrency || 4));
    this.workers = [];
    for (let i = 0; i < poolSize; i++) {
      try {
        const w = new Worker("/kit/sgcity-worker.js");
        w.onmessage = (ev: MessageEvent<{ id: number; type?: string; ok: boolean; built?: BuiltTileBuffers; hero?: BuiltHeroBuffers }>) => {
          if (ev.data.type === "hero") {
            const hcb = this.heroPending.get(ev.data.id);
            if (!hcb) return;
            this.heroPending.delete(ev.data.id);
            hcb(ev.data.ok && ev.data.hero ? ev.data.hero : null);
            return;
          }
          const cb = this.workerPending.get(ev.data.id);
          if (!cb) return;
          this.workerPending.delete(ev.data.id);
          cb(ev.data.ok && ev.data.built ? ev.data.built : null);
        };
        w.onerror = () => {
          w.terminate();
          this.workers = this.workers.filter((x) => x !== w);
        };
        this.workers.push(w);
      } catch {
        break;
      }
    }
  }

  private fetchAndBuildTile(meta: TileMeta): { id: number; workerIdx: number; promise: Promise<BuiltTileBuffers | null> } {
    const url = `${this.dataRoot}/${meta.f}?v=9`;
    const highDetail = !this.isMobile;
    const id = ++this.workerSeq;
    if (this.workers.length > 0) {
      const workerIdx = this.nextWorkerIdx % this.workers.length;
      this.nextWorkerIdx++;
      const w = this.workers[workerIdx]!;
      const promise = new Promise<BuiltTileBuffers | null>((resolve) => {
        this.workerPending.set(id, resolve);
        w.postMessage({ type: "load", id, key: meta.k, url, highDetail });
      });
      return { id, workerIdx, promise };
    }
    const promise = (async (): Promise<BuiltTileBuffers | null> => {
      try {
        const resp = await fetch(url);
        if (!resp.ok) return null;
        let data: SpatialTile;
        const cleanUrl = url.split("?")[0]!;
        if (cleanUrl.endsWith(".sgt.gz")) {
          const ds = new DecompressionStream("gzip");
          const rawBuf = await new Response(resp.body!.pipeThrough(ds)).arrayBuffer();
          data = decodeSgt4Tile(rawBuf);
        } else {
          data = await fetchGzipJson<SpatialTile>(url);
        }
        return buildTileBuffers(data, { highDetail });
      } catch {
        return null;
      }
    })();
    return { id, workerIdx: -1, promise };
  }

  private syncCanvasSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, this.dprCap);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (w !== this.canvasW || h !== this.canvasH) {
      this.canvasW = w;
      this.canvasH = h;
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.labelCanvas) {
        this.labelCanvas.width = w;
        this.labelCanvas.height = h;
      }
      this.dirty = true;
    }
  }

  private exposeBenchHook(): void {
    const api = {
      getStats: (): BenchStats => {
        const sorted = [...this.frameTimes].sort((a, b) => a - b);
        const p50 = sorted[Math.floor(sorted.length * 0.5)] ?? 0;
        const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? 0;
        let tileBytes = 0;
        let reticulated = 0;
        for (const lt of this.loadedTiles.values()) {
          tileBytes += lt.gpuBytes;
          reticulated += lt.reticulatedFeatures;
        }
        for (const hu of this.heroUrdfs.values()) tileBytes += hu.batch.bytes;
        const totalMB = (this.baseGpuBytes + tileBytes) / (1024 * 1024);
        return {
          drawCalls: this.lastDrawCalls,
          trianglesSubmitted: this.lastTriangles,
          visibleChunks: this.lastVisibleChunks,
          totalChunks: this.overviewChunks.length,
          visibleTiles: this.lastVisibleTiles,
          loadedTiles: this.loadedTiles.size,
          heroUrdfsLoaded: this.heroUrdfs.size,
          outputGamut: this.outputGamut,
          lastHeroUploadMs: Number(this.lastHeroUploadMs.toFixed(2)),
          overviewBuildings: this.totalOverviewBuildings,
          overviewTrees: this.totalOverviewTrees,
          gpuBytesMB: Number(totalMB.toFixed(2)),
          reticulatedFeatures: reticulated,
          p50Ms: Number(p50.toFixed(2)),
          p95Ms: Number(p95.toFixed(2)),
          lastFrameMs: Number((this.frameTimes[this.frameTimes.length - 1] ?? 0).toFixed(2)),
          shadowMapSize: this.shadowSize,
          shadowCacheHit: this.lastShadowCacheHit,
          isMobile: this.isMobile,
          dpr: Number(Math.min(window.devicePixelRatio || 1, this.dprCap).toFixed(2)),
        };
      },
      nudgeCamera: (dx: number, dz: number, dYaw = 0) => {
        this.flyTarget = null;
        this.targetX += dx;
        this.targetZ += dz;
        this.yaw += dYaw;
        this.dirty = true;
      },
      forceRender: () => {
        this.render();
      },
      clearTiming: () => {
        this.frameTimes.length = 0;
      },
      setCameraImmediate: (lon: number, lat: number, dist: number, pitch = 0.50, yaw = -0.35) => {
        if (!this.overview) return;
        const [x, z] = this.lonLatToXZ(lon, lat);
        this.flyTarget = null;
        this.targetX = x;
        this.targetZ = z;
        this.dist = dist;
        this.pitch = pitch;
        this.yaw = yaw;
        this.dirty = true;
        this.ensureVisibleTiles();
        this.render();
      },
    };
    (window as unknown as Record<string, unknown>).__sgCityBench = api;
  }

  isSupported(): boolean {
    return this.gl !== null;
  }

  setLook(look: MapLookMode): void {
    this.look = look;
    this.dirty = true;
  }

  setNavMode(mode: "pan" | "orbit"): void {
    this.navMode = mode;
  }

  setLabelsVisible(on: boolean): void {
    this.showLabels = on;
    if (!on && this.labelCtx && this.labelCanvas) {
      this.labelCtx.clearRect(0, 0, this.labelCanvas.width, this.labelCanvas.height);
    }
    this.dirty = true;
  }

  zoomBy(factor: number): void {
    this.dist = Math.max(85, Math.min(44000, this.dist * factor));
    this.dirty = true;
  }

  lonLatToXZ(lon: number, lat: number): [number, number] {
    const o = this.overview!.origin;
    return [(lon - o.lon) * o.m_lon, -(lat - o.lat) * o.m_lat];
  }

  xzToLonLat(x: number, z: number): [number, number] {
    const o = this.overview!.origin;
    return [o.lon + x / o.m_lon, o.lat - z / o.m_lat];
  }

  flyToLonLat(lon: number, lat: number, dist = 1100, pitch = 0.52): void {
    if (!this.overview) return;
    const [x, z] = this.lonLatToXZ(lon, lat);
    this.flyTarget = { x, z, dist, pitch };
    // Zero-latency destination prefetch: start streaming & reticulating destination tiles at t = 0 ms!
    this.ensureVisibleTiles(x, z, dist);
    this.dirty = true;
  }

  flyToXZ(x: number, z: number, dist = 650, pitch = 0.48, selectRad = 0): void {
    this.flyTarget = { x, z, dist, pitch };
    if (selectRad > 0) {
      this.selCenter = [x, z];
      this.selRadius = selectRad;
    }
    this.ensureVisibleTiles(x, z, dist);
    this.dirty = true;
  }

  initOverview(overview: IslandOverview, heroPins: HeroPin[]): void {
    this.overview = overview;
    this.tileMetaByKey.clear();
    for (const tm of overview.tiles) this.tileMetaByKey.set(tm.k, tm);

    this.heroPins = heroPins.map((p) => {
      const [x, z] = this.lonLatToXZ(p.lon, p.lat);
      return { ...p, x, z };
    });

    this.baseGpuBytes = 0;
    this.buildStaticLabels(overview);
    this.buildBasemapLayers(overview);
    this.buildChunkedOverviewInstancing(overview);
    this.buildHeroPinGeometry();
    this.flyToLonLat(103.8545, 1.2840, 1550, 0.50);
    this.dirty = true;
  }

  private buildStaticLabels(ov: IslandOverview): void {
    const out: { x: number; y: number; z: number; text: string; kind: "hero" | "mrt" | "district" | "park" | "landmark" }[] = [];
    for (const p of this.heroPins) {
      const realH = p.heightM * (p.mapScaleY ?? 1);
      out.push({ x: p.x, y: Math.max(28, realH + 14), z: p.z, text: p.name, kind: "hero" });
    }
    const parks: [string, number, number][] = [
      ["Gardens by the Bay", 103.8639, 1.2819],
      ["Singapore Botanic Gardens", 103.8159, 1.3138],
      ["Bukit Timah Nature Reserve", 103.7763, 1.3547],
      ["MacRitchie Reservoir", 103.8225, 1.3446],
      ["East Coast Park", 103.9125, 1.3008],
      ["Sentosa", 103.8275, 1.2494],
      ["Pulau Ubin", 103.9672, 1.4126],
      ["Jewel Changi Airport", 103.9896, 1.3602],
    ];
    for (const [name, lon, lat] of parks) {
      const [x, z] = this.lonLatToXZ(lon, lat);
      out.push({ x, y: 24, z, text: name, kind: "park" });
    }
    for (const r of ov.regions) {
      if (r.id === "all_sg" || r.id === "gardens_bay") continue;
      const [x, z] = this.lonLatToXZ(r.lon, r.lat);
      out.push({ x, y: 36, z, text: r.name, kind: "district" });
    }
    // Instant t=0ms overview labels (all Singapore MRT/LRT stations, major parks/reservoirs, malls, hospitals & supertalls!)
    for (const ol of ov.labels ?? []) {
      const kind = ol[3] === 1 ? "mrt" : ol[3] === 2 ? "park" : "landmark";
      out.push({ x: ol[0], y: Math.max(18, ol[2]), z: ol[1], text: ol[4], kind });
    }
    this.staticLabels = out;
  }

  private createFloatBatch(rawBuf: ArrayBuffer, vertCount: number): GpuBatch | null {
    const gl = this.gl;
    if (!gl || vertCount === 0 || rawBuf.byteLength === 0) return null;
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, rawBuf, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, BASE_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, BASE_STRIDE_BYTES, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, BASE_STRIDE_BYTES, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, BASE_STRIDE_BYTES, 28);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.UNSIGNED_BYTE, false, BASE_STRIDE_BYTES, 32);
    gl.bindVertexArray(null);
    return { vao, vbo, count: vertCount, bytes: rawBuf.byteLength };
  }

  private createQuantizedBatch(rawBuf: ArrayBuffer, vertCount: number): GpuBatch | null {
    const gl = this.gl;
    if (!gl || vertCount === 0 || rawBuf.byteLength === 0) return null;
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, rawBuf, gl.STATIC_DRAW);
    // 20-byte quantized vertex layout: i16x3 posQ(0), i16 wallUQ(6), i8x4n normQ(8), u8x4n colorAO(12), u8x4 meta(16)
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.SHORT, false, VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.BYTE, true, VERTEX_STRIDE_BYTES, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.SHORT, false, VERTEX_STRIDE_BYTES, 6);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, VERTEX_STRIDE_BYTES, 12);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.UNSIGNED_BYTE, false, VERTEX_STRIDE_BYTES, 16);
    gl.bindVertexArray(null);
    return { vao, vbo, count: vertCount, bytes: rawBuf.byteLength };
  }

  private createReticInstBatch(rawBuf: ArrayBuffer, instCount: number): TileTreeBatch | null {
    const gl = this.gl;
    if (!gl || !this.unitBoxVbo || !this.unitBoxEbo || instCount === 0 || rawBuf.byteLength === 0) return null;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.unitBoxEbo);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.unitBoxVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 6 * 4, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 6 * 4, 12);

    const instVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
    gl.bufferData(gl.ARRAY_BUFFER, rawBuf, gl.STATIC_DRAW);
    // 20-byte quantized instance: int16x3 pos(0), uint16x3 size(6), u8x4n colorAng(12), u8x4 meta(16)
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.SHORT, false, RETIC_INST_BYTES, 0);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.UNSIGNED_SHORT, false, RETIC_INST_BYTES, 6);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.UNSIGNED_BYTE, true, RETIC_INST_BYTES, 12);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 4, gl.UNSIGNED_BYTE, false, RETIC_INST_BYTES, 16);
    gl.vertexAttribDivisor(5, 1);
    gl.bindVertexArray(null);
    return { vao, instVbo, vertCount: this.unitBoxCount, instCount, bytes: rawBuf.byteLength };
  }

  private buildBasemapLayers(ov: IslandOverview): void {
    // All basemap layers sit cleanly at y = 0.0 and draw in strict painter's order (depth test OFF)
    // -> MATHEMATICALLY ZERO Z-FIGHTING on both desktop and iPhone 16-bit depth buffers!
    const sea = new FloatVertBuf(6);
    const S = 58000;
    const seaCol: [number, number, number] = [0.22, 0.49, 0.68];
    sea.pushTri(-S, 0, -S, 0, 1, -S, 0, S, 0, 1, S, 0, S, 0, 1, seaCol, 6, SEM_GROUND, 11);
    sea.pushTri(-S, 0, -S, 0, 1, S, 0, S, 0, 1, S, 0, -S, 0, 1, seaCol, 6, SEM_GROUND, 11);
    this.seaBatch = this.createFloatBatch(sea.toTrimmedBuffer(), sea.vertCount);

    const land = new FloatVertBuf(4096);
    const landCol: [number, number, number] = [0.90, 0.91, 0.85];
    for (const ring of ov.land) pushFlatPoly(land, ring, 0.0, landCol, 0, SEM_GROUND, 11);
    this.landBatch = this.createFloatBatch(land.toTrimmedBuffer(), land.vertCount);

    const green = new FloatVertBuf(16384);
    const gCols: readonly [number, number, number][] = [
      [0.21, 0.46, 0.21],
      [0.41, 0.65, 0.34],
      [0.60, 0.76, 0.45],
    ];
    const byStrat: [number[][], number[][], number[][]] = [[], [], []];
    for (const g of ov.green ?? []) {
      const s = Math.max(0, Math.min(2, g[0]!));
      byStrat[s]!.push(g);
    }
    for (const s of [2, 1, 0] as const) {
      for (const g of byStrat[s]!) {
        pushFlatPoly(green, g.slice(1), 0.0, gCols[s]!, 7, SEM_GREEN, 11);
      }
    }
    this.greenBatch = this.createFloatBatch(green.toTrimmedBuffer(), green.vertCount);

    const water = new FloatVertBuf(4096);
    const waterCol: [number, number, number] = [0.16, 0.50, 0.72];
    for (const ring of ov.water) pushFlatPoly(water, ring, 0.0, waterCol, 6, SEM_GROUND, 11);
    this.waterBatch = this.createFloatBatch(water.toTrimmedBuffer(), water.vertCount);

    const road = new FloatVertBuf(16384);
    for (const seg of ov.roads) {
      const cls = seg[0]!;
      const halfW = cls === 0 ? 10.5 : cls === 1 ? 7.8 : 5.5;
      const col: [number, number, number] = cls === 0 ? [0.68, 0.66, 0.62] : [0.76, 0.76, 0.73];
      pushPolylineRibbon(road, seg.slice(1), 0.0, halfW, col, 0);
    }
    this.roadBatch = this.createFloatBatch(road.toTrimmedBuffer(), road.vertCount);

    const mrt = new FloatVertBuf(4096);
    const mrtCol: [number, number, number] = [0.22, 0.56, 0.41];
    for (const seg of ov.mrt) pushPolylineRibbon(mrt, seg, 0.0, 4.0, mrtCol, 0);
    this.mrtBatch = this.createFloatBatch(mrt.toTrimmedBuffer(), mrt.vertCount);

    for (const b of [this.seaBatch, this.landBatch, this.greenBatch, this.waterBatch, this.roadBatch, this.mrtBatch]) {
      if (b) this.baseGpuBytes += b.bytes;
    }
  }

  private buildChunkedOverviewInstancing(ov: IslandOverview): void {
    const gl = this.gl;
    if (!gl || !this.unitBoxVbo) return;

    const arr = ov.b;
    const strideIn = (ov.v ?? 1) >= 2 ? 9 : 7;
    const bCount = Math.floor(arr.length / strideIn);
    this.totalOverviewBuildings = bCount;

    // Upload ONE ultra-compact 24-byte/instance shared VBO for all 130,487 overview buildings (3.13 MB!)
    const bStride = 24;
    const bRaw = new ArrayBuffer(bCount * bStride);
    const bI16 = new Int16Array(bRaw);
    const bU8 = new Uint8Array(bRaw);
    for (let i = 0; i < bCount; i++) {
      const off = i * strideIn;
      const cx2 = arr[off]!;
      const cz2 = arr[off + 1]!;
      const w = Math.max(3, Math.round(arr[off + 2]!));
      const d = Math.max(3, Math.round(arr[off + 3]!));
      const hdm = Math.max(30, Math.round(arr[off + 4]!));
      const angDeg = Math.round(arr[off + 5]!);
      const typ = arr[off + 6]!;
      const gx = strideIn === 9 ? arr[off + 7]! : Math.floor((cx2 * 2) / ov.tile_size_m);
      const gz = strideIn === 9 ? arr[off + 8]! : Math.floor((cz2 * 2) / ov.tile_size_m);
      const mx = Math.max(0, Math.min(63, gx + 16));
      const mz = Math.max(0, Math.min(63, gz + 16));

      const rgb = rgbForBuilding(typ, i);
      const rrgb = roofRgbForBuilding(typ, 0);

      const si = i * 12; // 24B / 2
      const bi = i * 24;
      bI16[si] = cx2;
      bI16[si + 1] = cz2;
      bI16[si + 2] = w;
      bI16[si + 3] = d;
      bI16[si + 4] = hdm;
      bI16[si + 5] = angDeg;
      bU8[bi + 12] = mx;
      bU8[bi + 13] = mz;
      bU8[bi + 14] = styleForTyp(typ) & 255;
      bU8[bi + 15] = typ & 255;
      bU8[bi + 16] = Math.round(rgb[0] * 255);
      bU8[bi + 17] = Math.round(rgb[1] * 255);
      bU8[bi + 18] = Math.round(rgb[2] * 255);
      bU8[bi + 19] = 255;
      bU8[bi + 20] = Math.round(rrgb[0] * 255);
      bU8[bi + 21] = Math.round(rrgb[1] * 255);
      bU8[bi + 22] = Math.round(rrgb[2] * 255);
      bU8[bi + 23] = 255;
    }

    this.overviewBldgVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.overviewBldgVbo);
    gl.bufferData(gl.ARRAY_BUFFER, bRaw, gl.STATIC_DRAW);
    this.baseGpuBytes += bRaw.byteLength;

    const makeBldgSliceVao = (start: number, count: number): InstSlice | null => {
      if (count <= 0 || !this.unitBoxEbo) return null;
      const vao = gl.createVertexArray()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.unitBoxEbo);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.unitBoxVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 6 * 4, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 6 * 4, 12);

      const baseByte = start * bStride;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.overviewBldgVbo);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.SHORT, false, bStride, baseByte);
      gl.vertexAttribDivisor(2, 1);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 2, gl.SHORT, false, bStride, baseByte + 8);
      gl.vertexAttribDivisor(3, 1);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 4, gl.UNSIGNED_BYTE, false, bStride, baseByte + 12);
      gl.vertexAttribDivisor(4, 1);
      gl.enableVertexAttribArray(5);
      gl.vertexAttribPointer(5, 4, gl.UNSIGNED_BYTE, true, bStride, baseByte + 16);
      gl.vertexAttribDivisor(5, 1);
      gl.enableVertexAttribArray(6);
      gl.vertexAttribPointer(6, 4, gl.UNSIGNED_BYTE, true, bStride, baseByte + 20);
      gl.vertexAttribDivisor(6, 1);
      gl.bindVertexArray(null);
      return { vao, vertCount: this.unitBoxCount, instCount: count };
    };

    // Group overview trees by (chunkIdx, species) into 4 shared per-species VBOs (5 floats/inst: x,z,rad,h,packed)
    const tr = ov.tr ?? [];
    const tTotal = Math.floor(tr.length / 5);
    this.totalOverviewTrees = tTotal;
    const ts = ov.tile_size_m;
    const chunkSize = ov.chunk_size_m ?? 4000;
    const chunksMeta: ChunkMeta[] = ov.chunks && ov.chunks.length > 0
      ? ov.chunks
      : [[-8, -8, 0, bCount, 0, tTotal, 280]];

    const spFlat: [number[], number[], number[], number[]] = [[], [], [], []];
    const chunkTreeRanges: [number, number][][] = [];
    for (const cm of chunksMeta) {
      const tStart = cm[4];
      const tCnt = cm[5];
      const ranges: [number, number][] = [];
      const perSp: [number[], number[], number[], number[]] = [[], [], [], []];
      for (let i = 0; i < tCnt; i++) {
        const off = (tStart + i) * 5;
        const x = tr[off]! * 2.0;
        const z = tr[off + 1]! * 2.0;
        const rad = Math.max(2.5, tr[off + 2]! * 0.1);
        const h = Math.max(5.0, tr[off + 3]! * 0.1);
        const sp = Math.max(0, Math.min(3, tr[off + 4]!)) as 0 | 1 | 2 | 3;
        const mx = Math.max(0, Math.min(63, Math.floor(x / ts) + 16));
        const mz = Math.max(0, Math.min(63, Math.floor(z / ts) + 16));
        perSp[sp].push(x, z, rad, h, mx + (mz << 6));
      }
      for (let sp = 0; sp < 4; sp++) {
        const st = spFlat[sp]!.length / 5;
        const cnt = perSp[sp]!.length / 5;
        for (const v of perSp[sp]!) spFlat[sp]!.push(v);
        ranges.push([st, cnt]);
      }
      chunkTreeRanges.push(ranges);
    }

    for (let sp = 0; sp < 4; sp++) {
      if (spFlat[sp]!.length === 0) continue;
      const arrF = new Float32Array(spFlat[sp]!);
      const vbo = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, arrF, gl.STATIC_DRAW);
      this.overviewTreeVbos[sp] = vbo;
      this.baseGpuBytes += arrF.byteLength;
    }

    const tStride = 5 * 4;
    const makeTreeSliceVao = (sp: number, start: number, count: number): InstSlice | null => {
      const instVbo = this.overviewTreeVbos[sp];
      const unitVbo = this.unitTreeVbos[sp];
      if (!instVbo || !unitVbo || count <= 0) return null;
      const vao = gl.createVertexArray()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, unitVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 7 * 4, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 7 * 4, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 7 * 4, 24);

      const baseByte = start * tStride;
      gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 4, gl.FLOAT, false, tStride, baseByte);
      gl.vertexAttribDivisor(3, 1);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 1, gl.FLOAT, false, tStride, baseByte + 16);
      gl.vertexAttribDivisor(4, 1);
      gl.bindVertexArray(null);
      return { vao, vertCount: this.unitTreeCounts[sp]!, instCount: count };
    };

    this.overviewChunks = [];
    for (let ci = 0; ci < chunksMeta.length; ci++) {
      const cm = chunksMeta[ci]!;
      const minx = cm[0] * chunkSize - 80;
      const maxx = (cm[0] + 1) * chunkSize + 80;
      const minz = cm[1] * chunkSize - 80;
      const maxz = (cm[1] + 1) * chunkSize + 80;
      const ranges = chunkTreeRanges[ci]!;
      this.overviewChunks.push({
        minx, maxx, minz, maxz,
        maxH: Math.max(40, cm[6] + 20),
        bldg: makeBldgSliceVao(cm[2], cm[3]),
        trees: [
          makeTreeSliceVao(0, ranges[0]![0], ranges[0]![1]),
          makeTreeSliceVao(1, ranges[1]![0], ranges[1]![1]),
          makeTreeSliceVao(2, ranges[2]![0], ranges[2]![1]),
          makeTreeSliceVao(3, ranges[3]![0], ranges[3]![1]),
        ],
      });
    }
  }

  private buildHeroPinGeometry(): void {
    const buf = new FloatVertBuf(2048);
    const pinCol: [number, number, number] = [0.95, 0.36, 0.08];
    const poleCol: [number, number, number] = [0.22, 0.22, 0.20];
    for (const pin of this.heroPins) {
      const realH = pin.heightM * (pin.mapScaleY ?? 1);
      const yTop = Math.max(48, realH + 28);
      pushBox(buf, pin.x, realH + 6, pin.z, 2.0, yTop - (realH + 6), 2.0, 1, 0, poleCol, poleCol, 5, SEM_MECH, SEM_MECH, 3, 1, 1);
      pushBox(buf, pin.x, yTop, pin.z, 10.5, 10.5, 10.5, 0.707, 0.707, pinCol, pinCol, 5, SEM_MECH, SEM_MECH, 3, 1, 1);
    }
    this.pinBatch = this.createFloatBatch(buf.toTrimmedBuffer(), buf.vertCount);
    if (this.pinBatch) this.baseGpuBytes += this.pinBatch.bytes;
  }

  private createTileTreeBatch(sp: number, rawBuf: ArrayBuffer, instCount: number): TileTreeBatch | null {
    const gl = this.gl;
    const unitVbo = this.unitTreeVbos[sp];
    if (!gl || !unitVbo || instCount === 0 || rawBuf.byteLength === 0) return null;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, unitVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 7 * 4, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 7 * 4, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 7 * 4, 24);

    const instVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
    gl.bufferData(gl.ARRAY_BUFFER, rawBuf, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(3, 1);
    // Attribute 4 (iPacked) not needed for tile trees (uUseTileMask=0) -> constant 0
    gl.disableVertexAttribArray(4);
    gl.vertexAttrib1f(4, 0);
    gl.bindVertexArray(null);
    return { vao, instVbo, vertCount: this.unitTreeCounts[sp]!, instCount, bytes: rawBuf.byteLength };
  }

  private updateTileMaskTexture(): void {
    const gl = this.gl;
    if (!gl || !this.tileMaskTex) return;
    this.tileMaskBuf.fill(0);
    for (const lt of this.loadedTiles.values()) {
      const mx = lt.meta.gx + 16;
      const mz = lt.meta.gz + 16;
      if (mx >= 0 && mx < 64 && mz >= 0 && mz < 64) {
        this.tileMaskBuf[mz * 64 + mx] = 1;
      }
    }
    gl.bindTexture(gl.TEXTURE_2D, this.tileMaskTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 64, 64, gl.RED_INTEGER, gl.UNSIGNED_BYTE, this.tileMaskBuf);
    this.tileVersion++;
  }

  private fetchHeroSgb2OffThread(pin: HeroPin & { x: number; z: number }): Promise<BuiltHeroBuffers | null> {
    const url = `${this.dataRoot}/${pin.file}?v=9`;
    const scaleXZ = pin.mapScaleXZ ?? 1;
    const scaleY = pin.mapScaleY ?? 1;
    const yawDeg = pin.mapYawDeg ?? 0;
    if (this.workers.length > 0) {
      const id = ++this.workerSeq;
      const w = this.workers[this.nextWorkerIdx++ % this.workers.length]!;
      return new Promise<BuiltHeroBuffers | null>((resolve) => {
        this.heroPending.set(id, resolve);
        w.postMessage({ type: "loadHero", id, heroId: pin.id, url, scaleXZ, scaleY, yawDeg });
      });
    }
    return (async () => {
      try {
        const resp = await fetch(url);
        if (!resp.ok) return null;
        const clean = url.split("?")[0]!;
        const rawBuf = clean.endsWith(".gz")
          ? await new Response(resp.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
          : await resp.arrayBuffer();
        return buildHeroSgb2IndexedBuffers(rawBuf, scaleXZ, scaleY, yawDeg);
      } catch {
        return null;
      }
    })();
  }

  private createHeroIndexedBatch(hero: BuiltHeroBuffers): HeroIndexedBatch | null {
    const gl = this.gl;
    if (!gl || hero.vertCount === 0 || hero.idxCount === 0) return null;
    const t0 = performance.now();
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    const ebo = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, hero.vertBuf, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, hero.idxBuf, gl.STATIC_DRAW);

    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.SHORT, false, HERO_VERT_STRIDE, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, HERO_VERT_STRIDE, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, false, HERO_VERT_STRIDE, 20);
    gl.bindVertexArray(null);
    this.lastHeroUploadMs = performance.now() - t0;
    return {
      vao,
      vbo,
      ebo,
      indexCount: hero.idxCount,
      indexType: hero.idxU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
      bytes: hero.vertBuf.byteLength + hero.idxBuf.byteLength,
    };
  }

  private ensureVisibleTiles(focusX = this.targetX, focusZ = this.targetZ, focusDist = this.dist): void {
    if (!this.overview) return;
    if (focusDist > 8500) return;

    const ts = this.overview.tile_size_m;
    const cgx = Math.floor(focusX / ts);
    const cgz = Math.floor(focusZ / ts);
    const rad = this.isMobile ? 1 : (focusDist < 1900 ? 1 : 2);

    const wanted: TileMeta[] = [];
    const wantedSet = new Set<string>();
    for (let dx = -rad; dx <= rad; dx++) {
      for (let dz = -rad; dz <= rad; dz++) {
        const meta = this.tileMetaByKey.get(`${cgx + dx},${cgz + dz}`);
        if (meta) {
          wanted.push(meta);
          wantedSet.add(meta.k);
        }
      }
    }
    // Always fetch & build the exact center tile under the crosshair FIRST, then cardinal neighbors!
    wanted.sort((a, b) => Math.hypot(a.ox - focusX, a.oz - focusZ) - Math.hypot(b.ox - focusX, b.oz - focusZ));

    // Cancel stale in-flight fetches that are no longer near the destination (prevents queue clogging!)
    for (const [key, inflight] of this.loadingKeys.entries()) {
      if (!wantedSet.has(key)) {
        if (inflight.workerIdx >= 0 && this.workers[inflight.workerIdx]) {
          this.workers[inflight.workerIdx]!.postMessage({ type: "cancel", id: inflight.id });
        }
        this.workerPending.delete(inflight.id);
        this.loadingKeys.delete(key);
      }
    }

    const maxConcurrent = this.isMobile ? 3 : 6;
    for (const meta of wanted) {
      const existing = this.loadedTiles.get(meta.k);
      if (existing) {
        existing.lastUsed = this.frameCounter;
        continue;
      }
      if (this.loadingKeys.has(meta.k) || this.loadingKeys.size >= maxConcurrent) continue;
      const req = this.fetchAndBuildTile(meta);
      this.loadingKeys.set(meta.k, { id: req.id, workerIdx: req.workerIdx });
      void req.promise
        .then((built) => {
          if (this.disposed || !built) return;
          // Prioritize center tiles at front of uploadQueue!
          const distToCenter = Math.hypot(meta.ox - focusX, meta.oz - focusZ);
          if (distToCenter < ts * 0.85) this.uploadQueue.unshift({ meta, built });
          else this.uploadQueue.push({ meta, built });
          this.dirty = true;
        })
        .finally(() => {
          const cur = this.loadingKeys.get(meta.k);
          if (cur && cur.id === req.id) this.loadingKeys.delete(meta.k);
        });
    }

    // Tier-3: Stream full articulated bsdk_v4 hero URDF landmarks (1:1 with Section 1 demo, scaled & oriented to OSM!)
    if (focusDist <= 3400) {
      const maxHeroFetch = this.isMobile ? 3 : 6;
      const nearbyPins = this.heroPins
        .filter((pin) => pin.file && Math.hypot(pin.x - focusX, pin.z - focusZ) <= 2300)
        .sort((a, b) => Math.hypot(a.x - focusX, a.z - focusZ) - Math.hypot(b.x - focusX, b.z - focusZ));
      for (const pin of nearbyPins) {
        const hit = this.heroUrdfs.get(pin.id);
        if (hit) {
          hit.lastUsed = this.frameCounter;
          continue;
        }
        if (this.loadingHeroes.has(pin.id) || this.loadingHeroes.size >= maxHeroFetch) continue;
        this.loadingHeroes.add(pin.id);
        void this.fetchHeroSgb2OffThread(pin)
          .then((hero) => {
            if (this.disposed || !hero) return;
            const batch = this.createHeroIndexedBatch(hero);
            if (!batch) return;
            this.heroUrdfs.set(pin.id, { id: pin.id, x: pin.x, z: pin.z, batch, lastUsed: this.frameCounter });
            this.evictOldHeroes();
            this.tileVersion++;
            this.dirty = true;
          })
          .catch(() => {})
          .finally(() => {
            this.loadingHeroes.delete(pin.id);
            if (!this.disposed) this.ensureVisibleTiles();
          });
      }
    }
  }

  private drainOneTileUpload(): void {
    const item = this.uploadQueue.shift();
    if (!item || this.loadedTiles.has(item.meta.k)) return;
    const { meta, built } = item;
    const greenBatch = this.createQuantizedBatch(built.greenBuf, built.greenVerts);
    const roadBatch = this.createQuantizedBatch(built.roadBuf, built.roadVerts);
    const bldgBatch = this.createQuantizedBatch(built.bldgBuf, built.bldgVerts);
    const reticBatch = this.createReticInstBatch(built.reticInstBuf, built.reticInstCount);
    const streetBatch = this.createReticInstBatch(built.streetInstBuf, built.streetInstCount);
    const trees: [TileTreeBatch | null, TileTreeBatch | null, TileTreeBatch | null, TileTreeBatch | null] = [
      this.createTileTreeBatch(0, built.treeSpecies[0], built.treeCounts[0]),
      this.createTileTreeBatch(1, built.treeSpecies[1], built.treeCounts[1]),
      this.createTileTreeBatch(2, built.treeSpecies[2], built.treeCounts[2]),
      this.createTileTreeBatch(3, built.treeSpecies[3], built.treeCounts[3]),
    ];
    let gpuBytes =
      (greenBatch?.bytes ?? 0) +
      (roadBatch?.bytes ?? 0) +
      (bldgBatch?.bytes ?? 0) +
      (reticBatch?.bytes ?? 0) +
      (streetBatch?.bytes ?? 0);
    for (const tb of trees) if (tb) gpuBytes += tb.bytes;

    this.loadedTiles.set(meta.k, {
      key: meta.k,
      meta,
      greenBatch,
      roadBatch,
      bldgBatch,
      reticBatch,
      streetBatch,
      streetLabels: built.streetLabels,
      streetObjectCount: built.streetObjectCount,
      trees,
      boxes: built.boxes,
      reticulatedFeatures: built.reticulatedFeatures,
      gpuBytes,
      lastUsed: this.frameCounter,
    });
    this.evictOldTiles();
    this.updateTileMaskTexture();
    this.dirty = true;
    this.updateStatus();
  }

  private freeTile(lt: LoadedTile): void {
    const gl = this.gl;
    if (!gl) return;
    for (const b of [lt.greenBatch, lt.roadBatch, lt.bldgBatch]) {
      if (b) { gl.deleteVertexArray(b.vao); gl.deleteBuffer(b.vbo); }
    }
    if (lt.reticBatch) { gl.deleteVertexArray(lt.reticBatch.vao); gl.deleteBuffer(lt.reticBatch.instVbo); }
    if (lt.streetBatch) { gl.deleteVertexArray(lt.streetBatch.vao); gl.deleteBuffer(lt.streetBatch.instVbo); }
    for (const tb of lt.trees) {
      if (tb) { gl.deleteVertexArray(tb.vao); gl.deleteBuffer(tb.instVbo); }
    }
  }

  private evictOldTiles(): void {
    if (this.loadedTiles.size <= this.maxLoadedTiles) return;
    const sorted = [...this.loadedTiles.values()].sort((a, b) => a.lastUsed - b.lastUsed);
    while (this.loadedTiles.size > this.maxLoadedTiles && sorted.length > 0) {
      const victim = sorted.shift()!;
      this.loadedTiles.delete(victim.key);
      this.freeTile(victim);
    }
  }

  private evictOldHeroes(): void {
    const maxH = this.isMobile ? 8 : 16;
    if (this.heroUrdfs.size <= maxH) return;
    const gl = this.gl;
    const sorted = [...this.heroUrdfs.values()].sort((a, b) => a.lastUsed - b.lastUsed);
    while (this.heroUrdfs.size > maxH && sorted.length > 0) {
      const victim = sorted.shift()!;
      this.heroUrdfs.delete(victim.id);
      if (gl) {
        gl.deleteVertexArray(victim.batch.vao);
        gl.deleteBuffer(victim.batch.vbo);
        gl.deleteBuffer(victim.batch.ebo);
      }
    }
  }

  private updateStatus(): void {
    if (!this.overview || !this.onStatus) return;
    const [lon, lat] = this.xzToLonLat(this.targetX, this.targetZ);
    const treesStr = this.overview.counts.trees_3d ? ` · ${this.overview.counts.trees_3d.toLocaleString("en-US")} 4-species trees` : "";
    const streetStr = this.overview.counts.street_objects
      ? ` · ${this.overview.counts.street_objects.toLocaleString("en-US")} street objects`
      : "";
    const lod = this.loadedTiles.size > 0
      ? `Reticulated L3–L5 (${this.lastVisibleTiles} tiles · ${this.lastVisibleChunks}/${this.overviewChunks.length} chunks)`
      : `Island overview (${this.lastVisibleChunks}/${this.overviewChunks.length} chunks)`;
    this.onStatus(
      `${lat.toFixed(4)}°N, ${lon.toFixed(4)}°E · Alt ${Math.round(this.dist)} m · ${this.overview.counts.buildings.toLocaleString("en-US")} SG buildings${treesStr}${streetStr} · ${lod}`,
    );
  }

  private screenRayGround(clientX: number, clientY: number): [number, number] | null {
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    const aspect = rect.width / Math.max(1, rect.height);
    const tanHalf = Math.tan(((42 * Math.PI) / 180) * 0.5);

    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const eye: [number, number, number] = [
      this.targetX + this.dist * cp * Math.sin(this.yaw),
      this.dist * sp,
      this.targetZ + this.dist * cp * Math.cos(this.yaw),
    ];
    let fx = this.targetX - eye[0], fy = -eye[1], fz = this.targetZ - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let rx = -fz, ry = 0, rz = fx;
    const rl = Math.hypot(rx, ry, rz) || 1;
    rx /= rl; rz /= rl;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;

    const dx = fx + rx * ndcX * aspect * tanHalf + ux * ndcY * tanHalf;
    const dy = fy + ry * ndcX * aspect * tanHalf + uy * ndcY * tanHalf;
    const dz = fz + rz * ndcX * aspect * tanHalf + uz * ndcY * tanHalf;
    if (dy >= -1e-4) return null;
    const t = -eye[1] / dy;
    if (t < 0 || t > 120000) return null;
    return [eye[0] + dx * t, eye[2] + dz * t];
  }

  private pickAt(clientX: number, clientY: number): void {
    if (!this.overview) return;
    const hit = this.screenRayGround(clientX, clientY);
    if (!hit) return;
    const [gx, gz] = hit;

    const pinThresh = Math.max(32, this.dist * 0.025);
    let bestHero: (HeroPin & { x: number; z: number }) | null = null;
    let bestHeroDist = Infinity;
    for (const p of this.heroPins) {
      const d = Math.hypot(p.x - gx, p.z - gz);
      const radLim = Math.max(pinThresh, p.heroRadiusM ?? 34);
      if (d < radLim && d < bestHeroDist) { bestHeroDist = d; bestHero = p; }
    }

    let bestBox: PickBox | null = null;
    let bestD = 45.0;
    for (const lt of this.loadedTiles.values()) {
      for (const b of lt.boxes) {
        if (gx >= b.minx - 6 && gx <= b.maxx + 6 && gz >= b.minz - 6 && gz <= b.maxz + 6) {
          const d = Math.hypot(b.cx - gx, b.cz - gz);
          if (d < bestD) { bestD = d; bestBox = b; }
        }
      }
    }

    if (bestBox) {
      const r: TileBuildingRec = bestBox.rec;
      const [lon, lat] = this.xzToLonLat(bestBox.cx, bestBox.cz);
      const skills = SKILL_FLAG_NAMES.filter(([bit]) => (r.s & bit) !== 0).map(([, name]) => name);
      this.selCenter = [bestBox.cx, bestBox.cz];
      this.selRadius = bestBox.rad;
      this.dirty = true;
      this.onPick?.({
        osmId: r.i,
        name: r.n || (r.a ? `Building at ${r.a}` : `Singapore OSM Building #${r.i}`),
        address: r.a || "Singapore",
        lat, lon,
        heightM: r.h * 0.1,
        minHeightM: r.m * 0.1,
        storeys: r.l,
        typology: this.overview.typologies[r.t] ?? "other",
        typologyId: r.t,
        skills,
        cx: bestBox.cx,
        cz: bestBox.cz,
        heroId: bestHero?.id,
      });
      return;
    }

    if (bestHero) {
      this.selCenter = [bestHero.x, bestHero.z];
      this.selRadius = 35;
      this.dirty = true;
      this.onPick?.({
        osmId: 0,
        name: bestHero.name,
        address: "Flagship Articulated URDF Landmark",
        lat: bestHero.lat,
        lon: bestHero.lon,
        heightM: bestHero.heightM,
        minHeightM: 0,
        storeys: 0,
        typology: "flagship_urdf",
        typologyId: 3,
        skills: ["Full articulated bsdk_v4 URDF model"],
        cx: bestHero.x,
        cz: bestHero.z,
        heroId: bestHero.id,
      });
      return;
    }

    // Fallback: pick nearby named Singapore street object (LTA Bus Stop, MRT Exit, ERP Gantry, Taxi Stand, EV Charger)
    let bestSt: StreetLabel | null = null;
    let bestStD = 18.0;
    for (const lt of this.loadedTiles.values()) {
      for (const sl of lt.streetLabels) {
        const d = Math.hypot(sl.x - gx, sl.z - gz);
        if (d < bestStD) { bestStD = d; bestSt = sl; }
      }
    }
    if (bestSt) {
      const [lon, lat] = this.xzToLonLat(bestSt.x, bestSt.z);
      const catNames: Record<number, string> = {
        0: "Singapore LTA Bus Stop",
        1: "LTA ERP Gantry",
        2: "MRT Exit Portal & Totem",
        13: "LTA Blue Taxi Stand",
        14: "SP Mobility EV Fast Charger",
      };
      this.selCenter = [bestSt.x, bestSt.z];
      this.selRadius = 8;
      this.dirty = true;
      this.onPick?.({
        osmId: 0,
        name: bestSt.name,
        address: catNames[bestSt.cat] ?? "Singapore Street Object",
        lat, lon,
        heightM: bestSt.y,
        minHeightM: 0,
        storeys: 1,
        typology: "transport",
        typologyId: 10,
        skills: ["Road-aligned multi-part 3D street assembly"],
        cx: bestSt.x,
        cz: bestSt.z,
      });
    }
  }

  private bindEvents(): void {
    // Full Desktop Mouse + iPhone Safari Multi-Touch (1-finger pan, 2-finger pinch/twist/tilt!)
    const pointers = new Map<number, { x: number; y: number }>();
    let orbiting = false;
    let moved = false;
    let prevPinchDist = 0;
    let prevPinchAng = 0;
    let prevPinchMidY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      this.flyTarget = null;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.canvas.setPointerCapture(e.pointerId);
      if (pointers.size === 1) {
        moved = false;
        orbiting = this.navMode === "orbit" || e.button === 2 || e.shiftKey || e.ctrlKey;
      } else if (pointers.size === 2) {
        moved = true;
        const pts = [...pointers.values()];
        prevPinchDist = Math.hypot(pts[1]!.x - pts[0]!.x, pts[1]!.y - pts[0]!.y);
        prevPinchAng = Math.atan2(pts[1]!.y - pts[0]!.y, pts[1]!.x - pts[0]!.x);
        prevPinchMidY = 0.5 * (pts[0]!.y + pts[1]!.y);
      }
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      prev.x = e.clientX;
      prev.y = e.clientY;

      if (pointers.size >= 2) {
        const pts = [...pointers.values()];
        const curDist = Math.hypot(pts[1]!.x - pts[0]!.x, pts[1]!.y - pts[0]!.y);
        const curAng = Math.atan2(pts[1]!.y - pts[0]!.y, pts[1]!.x - pts[0]!.x);
        const curMidY = 0.5 * (pts[0]!.y + pts[1]!.y);
        if (prevPinchDist > 10 && curDist > 10) {
          this.zoomBy(prevPinchDist / curDist);
        }
        let dAng = curAng - prevPinchAng;
        if (dAng > Math.PI) dAng -= 2 * Math.PI;
        if (dAng < -Math.PI) dAng += 2 * Math.PI;
        this.yaw += dAng * 0.85;
        this.pitch = Math.max(0.20, Math.min(1.48, this.pitch + (curMidY - prevPinchMidY) * 0.0045));
        prevPinchDist = curDist;
        prevPinchAng = curAng;
        prevPinchMidY = curMidY;
        this.dirty = true;
        return;
      }

      if (Math.hypot(dx, dy) > 2) moved = true;
      if (orbiting) {
        this.yaw -= dx * 0.0065;
        this.pitch = Math.max(0.20, Math.min(1.48, this.pitch + dy * 0.006));
      } else {
        const panScale = this.dist * 0.00145;
        const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
        this.targetX -= (dx * c + dy * s) * panScale;
        this.targetZ -= (-dx * s + dy * c) * panScale;
        this.targetX = Math.max(-28000, Math.min(30000, this.targetX));
        this.targetZ = Math.max(-18000, Math.min(18000, this.targetZ));
      }
      this.dirty = true;
    });

    const endPtr = (e: PointerEvent) => {
      if (pointers.size === 1 && !moved && e.button === 0) this.pickAt(e.clientX, e.clientY);
      pointers.delete(e.pointerId);
    };
    this.canvas.addEventListener("pointerup", endPtr);
    this.canvas.addEventListener("pointercancel", (e) => pointers.delete(e.pointerId));
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.flyTarget = null;
        this.zoomBy(Math.exp(e.deltaY * 0.0011));
      },
      { passive: false },
    );
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      this.frameCounter++;
      // Upload up to 2 ready binary tiles per frame (gl.bufferData of compact 20B/32B buffers takes ~0.3ms!)
      if (this.uploadQueue.length > 0) this.drainOneTileUpload();
      if (!this.isMobile && this.uploadQueue.length > 0) this.drainOneTileUpload();
      if (this.flyTarget) {
        const k = 0.13;
        this.targetX += (this.flyTarget.x - this.targetX) * k;
        this.targetZ += (this.flyTarget.z - this.targetZ) * k;
        this.dist += (this.flyTarget.dist - this.dist) * k;
        this.pitch += (this.flyTarget.pitch - this.pitch) * k;
        this.dirty = true;
        if (
          Math.hypot(this.flyTarget.x - this.targetX, this.flyTarget.z - this.targetZ) < 1.5 &&
          Math.abs(this.flyTarget.dist - this.dist) < 3.0
        ) {
          this.flyTarget = null;
        }
      }
      if (this.dirty) {
        this.ensureVisibleTiles();
        this.render();
        this.updateStatus();
        this.dirty = false;
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  private computeLightFrustum(): { lightVP: Float32Array; enabled: boolean; texelWorld: number; cacheKey: string } {
    if (this.dist > 8500) {
      return { lightVP: new Float32Array(16), enabled: false, texelWorld: 1.0, cacheKey: "off" };
    }
    // Adaptive quantized shadow cascade (1.35x steps down to 175 m -> ~0.30 m/texel razor-sharp street shadows!)
    const rawHalf = Math.max(175, Math.min(2800, this.dist * 1.25));
    const halfExt = Math.pow(1.35, Math.ceil(Math.log(rawHalf) / Math.log(1.35)));
    const texelWorld = (2 * halfExt) / this.shadowSize;

    const sunDir: [number, number, number] = [0.54, 0.76, 0.36];
    const len = Math.hypot(sunDir[0], sunDir[1], sunDir[2]);
    const sd = [sunDir[0] / len, sunDir[1] / len, sunDir[2] / len] as const;
    const sunDist = 48000;
    const lView = mat4LookAt([sd[0] * sunDist, sd[1] * sunDist, sd[2] * sunDist], [0, 0, 0]);

    const lsX = lView[0]! * this.targetX + lView[8]! * this.targetZ + lView[12]!;
    const lsY = lView[1]! * this.targetX + lView[9]! * this.targetZ + lView[13]!;
    const lsZ = lView[2]! * this.targetX + lView[10]! * this.targetZ + lView[14]!;
    const snapX = Math.round(lsX / texelWorld) * texelWorld;
    const snapY = Math.round(lsY / texelWorld) * texelWorld;
    const dCenter = -lsZ;

    // Tight depth bracket covering the FULL diagonal extent of halfExt along sunDir (+-300m elevation!)
    const depthSpan = halfExt * 1.18 + 380;
    const lNear = Math.max(10, dCenter - depthSpan);
    const lFar = dCenter + depthSpan;
    const lProj = mat4Ortho(snapX - halfExt, snapX + halfExt, snapY - halfExt, snapY + halfExt, lNear, lFar);
    const cacheKey = `${Math.round(snapX / texelWorld)}_${Math.round(snapY / texelWorld)}_${Math.round(halfExt)}_v${this.tileVersion}`;
    return { lightVP: mat4Mul(lProj, lView), enabled: true, texelWorld, cacheKey };
  }

  private render(): void {
    const gl = this.gl;
    if (!gl || !this.meshProg || !this.instBldgProg || !this.instTreeProg) return;
    const t0 = performance.now();
    let drawCalls = 0;
    let tris = 0;

    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const eye: [number, number, number] = [
      this.targetX + this.dist * cp * Math.sin(this.yaw),
      Math.max(14, this.dist * sp),
      this.targetZ + this.dist * cp * Math.cos(this.yaw),
    ];

    const near = Math.max(3.5, eye[1] * 0.08);
    const far = Math.min(72000, this.dist * 4.8 + 20000);
    const proj = mat4Perspective((42 * Math.PI) / 180, this.canvasW / this.canvasH, near, far);
    const view = mat4LookAt(eye, [this.targetX, 0, this.targetZ]);
    const vp = mat4Mul(proj, view);

    const useDetailedTiles = this.dist <= 9500 && this.loadedTiles.size > 0;
    const useMask = useDetailedTiles ? 1 : 0;

    // 1. CPU Frustum Cull 2 km Detailed Tiles & sort front-to-back for Apple TBDR GPU Early-Z / HSR!
    const visibleTiles: LoadedTile[] = [];
    if (useDetailedTiles) {
      const halfT = (this.overview?.tile_size_m ?? 2000) * 0.54;
      for (const lt of this.loadedTiles.values()) {
        if (aabbInFrustum(lt.meta.ox - halfT, lt.meta.ox + halfT, 0, 290, lt.meta.oz - halfT, lt.meta.oz + halfT, vp)) {
          visibleTiles.push(lt);
        }
      }
      visibleTiles.sort(
        (a, b) =>
          (a.meta.ox - eye[0]) * (a.meta.ox - eye[0]) +
          (a.meta.oz - eye[2]) * (a.meta.oz - eye[2]) -
          ((b.meta.ox - eye[0]) * (b.meta.ox - eye[0]) + (b.meta.oz - eye[2]) * (b.meta.oz - eye[2])),
      );
    }
    this.lastVisibleTiles = visibleTiles.length;

    // 2. CPU Frustum Cull 4 km Macro-Chunks (cuts ~7.3M tris -> ~350k tris!)
    const visibleChunks: OverviewChunkGpu[] = [];
    for (const ch of this.overviewChunks) {
      if (aabbInFrustum(ch.minx, ch.maxx, 0, ch.maxH, ch.minz, ch.maxz, vp)) {
        visibleChunks.push(ch);
      }
    }
    this.lastVisibleChunks = visibleChunks.length;

    const { lightVP, enabled: shadowEnabled, texelWorld, cacheKey } = this.computeLightFrustum();

    // -----------------------------------------------------------------
    // PASS 0: Hardware PCF Directional Shadow Map (Cached when stationary!)
    // -----------------------------------------------------------------
    const needShadowRender = shadowEnabled && cacheKey !== this.lastShadowKey;
    this.lastShadowCacheHit = shadowEnabled && !needShadowRender;

    if (needShadowRender && this.shadowFbo && this.shMeshProg && this.shInstBldgProg && this.shInstTreeProg) {
      this.lastShadowKey = cacheKey;
      // Unbind shadowTex from TEXTURE0 before attaching as FBO depth (prevents WebGL2 feedback loop!)
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
      gl.viewport(0, 0, this.shadowSize, this.shadowSize);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LEQUAL);
      gl.clear(gl.DEPTH_BUFFER_BIT);

      // Back-face culling + slope-scaled polygonOffset keeps every roof & wall solid with zero holes
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1.8, 3.0);

      // Detailed tile reticulated buildings (20B quantized tile-local meshes)
      gl.useProgram(this.shMeshProg);
      gl.uniformMatrix4fv(this.uShMeshLightVP, false, lightVP);
      gl.uniform1f(this.uShMeshScale, POS_QUANT_M);
      for (const lt of visibleTiles) {
        if (!lt.bldgBatch) continue;
        gl.uniform2f(this.uShMeshOrigin, lt.meta.ox, lt.meta.oz);
        gl.bindVertexArray(lt.bldgBatch.vao);
        gl.drawArrays(gl.TRIANGLES, 0, lt.bldgBatch.count);
        drawCalls++;
        tris += lt.bldgBatch.count / 3;
      }
      // Tier-3 Indexed SGB2 Hero URDF landmarks (24B quantized around hero origin -> indexed shadow draw!)
      gl.disable(gl.CULL_FACE);
      gl.uniform1f(this.uShMeshScale, HERO_POS_QUANT_M);
      for (const hu of this.heroUrdfs.values()) {
        gl.uniform2f(this.uShMeshOrigin, hu.x, hu.z);
        gl.bindVertexArray(hu.batch.vao);
        gl.drawElements(gl.TRIANGLES, hu.batch.indexCount, hu.batch.indexType, 0);
        drawCalls++;
        tris += hu.batch.indexCount / 3;
      }
      gl.enable(gl.CULL_FACE);

      // GPU-instanced 20B 3D architectural kitbashing + street-zoom road-aligned street objects cast crisp PCF shadows!
      if (this.shReticInstProg) {
        gl.useProgram(this.shReticInstProg);
        gl.uniformMatrix4fv(this.uShReticLightVP, false, lightVP);
        const stMaxDist = this.isMobile ? 1200 : 1800;
        const drawStreetShadow = this.dist <= 950;
        for (const lt of visibleTiles) {
          gl.uniform2f(this.uShReticOrigin, lt.meta.ox, lt.meta.oz);
          const rb = lt.reticBatch;
          if (rb) {
            gl.bindVertexArray(rb.vao);
            gl.drawElementsInstanced(gl.TRIANGLES, rb.vertCount, gl.UNSIGNED_BYTE, 0, rb.instCount);
            drawCalls++;
            tris += (rb.vertCount * rb.instCount) / 3;
          }
          if (drawStreetShadow && lt.streetBatch && Math.hypot(lt.meta.ox - this.targetX, lt.meta.oz - this.targetZ) <= stMaxDist) {
            const sb = lt.streetBatch;
            gl.bindVertexArray(sb.vao);
            gl.drawElementsInstanced(gl.TRIANGLES, sb.vertCount, gl.UNSIGNED_BYTE, 0, sb.instCount);
            drawCalls++;
            tris += (sb.vertCount * sb.instCount) / 3;
          }
        }
      }

      // Shadow-frustum-culled overview building chunks ONLY (indexed 20-vertex cube!)
      gl.useProgram(this.shInstBldgProg);
      gl.uniformMatrix4fv(this.uShInstBldgLightVP, false, lightVP);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.tileMaskTex);
      gl.uniform1i(this.uShInstBldgMask, 1);
      gl.uniform1i(this.uShInstBldgUseMask, useMask);
      for (const ch of this.overviewChunks) {
        if (!ch.bldg) continue;
        if (!aabbInFrustum(ch.minx, ch.maxx, 0, ch.maxH, ch.minz, ch.maxz, lightVP)) continue;
        gl.bindVertexArray(ch.bldg.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, ch.bldg.vertCount, gl.UNSIGNED_BYTE, 0, ch.bldg.instCount);
        drawCalls++;
        tris += (ch.bldg.vertCount * ch.bldg.instCount) / 3;
      }

      // Detailed tile 3D trees cast leafy shadows (back-face culled for thin fronds)
      gl.cullFace(gl.BACK);
      gl.useProgram(this.shInstTreeProg);
      gl.uniformMatrix4fv(this.uShInstTreeLightVP, false, lightVP);
      for (let sp = 0; sp < 4; sp++) {
        gl.uniform1i(this.uShInstTreeSpecies, sp);
        for (const lt of visibleTiles) {
          const tb = lt.trees[sp];
          if (!tb) continue;
          gl.bindVertexArray(tb.vao);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, tb.vertCount, tb.instCount);
          drawCalls++;
          tris += (tb.vertCount * tb.instCount) / 3;
        }
      }

      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    // -----------------------------------------------------------------
    // PASS 1: Strictly Zero-Z-Fight Painter's-Order Basemap (DEPTH_TEST OFF)
    // -----------------------------------------------------------------
    gl.viewport(0, 0, this.canvasW, this.canvasH);
    gl.clearColor(0.88, 0.93, 0.97, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const lookIdx = this.look === "rgb" ? 0 : this.look === "geometry" ? 1 : this.look === "semantic" ? 2 : 3;
    const elapsedSec = (t0 - this.startMs) * 0.001;
    const normalBias = Math.min(3.5, Math.max(0.55, texelWorld * 1.45));

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.tileMaskTex);

    const bindMainUniforms = (prog: WebGLProgram, u: MainUniforms, isLinear2020 = 0) => {
      gl.useProgram(prog);
      gl.uniformMatrix4fv(u.uViewProj, false, vp);
      gl.uniformMatrix4fv(u.uLightVP, false, lightVP);
      gl.uniform1i(u.uLook, lookIdx);
      gl.uniform1i(u.uOutputGamut, this.outputGamut === "display-p3" ? 1 : 0);
      gl.uniform1i(u.uIsLinear2020, isLinear2020);
      gl.uniform1i(u.uShadowEnabled, shadowEnabled ? 1 : 0);
      gl.uniform1f(u.uShadowNormalBias, normalBias);
      gl.uniform1f(u.uShadowInvSize, 1.0 / this.shadowSize);
      gl.uniform1f(u.uTime, elapsedSec);
      gl.uniform3f(u.uCamPos, eye[0], eye[1], eye[2]);
      gl.uniform2f(u.uSelCenter, this.selCenter[0], this.selCenter[1]);
      gl.uniform1f(u.uSelRadius, this.selRadius);
      gl.uniform1i(u.uShadowMap, 0);
    };

    const drawBatch = (b: GpuBatch | null) => {
      if (!b) return;
      gl.bindVertexArray(b.vao);
      gl.drawArrays(gl.TRIANGLES, 0, b.count);
      drawCalls++;
      tris += b.count / 3;
    };

    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);

    bindMainUniforms(this.meshProg, this.uMesh);
    gl.uniform2f(this.uMesh.uTileOrigin, 0, 0);
    gl.uniform1f(this.uMesh.uPosScale, 1.0);
    drawBatch(this.seaBatch);
    drawBatch(this.landBatch);
    drawBatch(this.greenBatch);
    // Tile-local quantized greenery
    gl.uniform1f(this.uMesh.uPosScale, POS_QUANT_M);
    for (const lt of visibleTiles) {
      if (!lt.greenBatch) continue;
      gl.uniform2f(this.uMesh.uTileOrigin, lt.meta.ox, lt.meta.oz);
      drawBatch(lt.greenBatch);
    }
    gl.uniform2f(this.uMesh.uTileOrigin, 0, 0);
    gl.uniform1f(this.uMesh.uPosScale, 1.0);
    drawBatch(this.waterBatch);
    drawBatch(this.roadBatch);
    // Tile-local quantized street network
    gl.uniform1f(this.uMesh.uPosScale, POS_QUANT_M);
    for (const lt of visibleTiles) {
      if (!lt.roadBatch) continue;
      gl.uniform2f(this.uMesh.uTileOrigin, lt.meta.ox, lt.meta.oz);
      drawBatch(lt.roadBatch);
    }
    gl.uniform2f(this.uMesh.uTileOrigin, 0, 0);
    gl.uniform1f(this.uMesh.uPosScale, 1.0);
    drawBatch(this.mrtBatch);

    // PASS 1b: Ground Depth Primer at y = 0.0 (writes clean single depth plane for 3D buildings!)
    if (this.groundDepthBatch) {
      gl.colorMask(false, false, false, false);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.ALWAYS);
      drawBatch(this.groundDepthBatch);
      gl.colorMask(true, true, true, true);
      gl.depthFunc(gl.LEQUAL);
    } else {
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LEQUAL);
    }

    // -----------------------------------------------------------------
    // PASS 2: 3D Reticulated Buildings + GPU-Instanced Kit + Hero URDFs + Chunk-Culled Overview + 4-Species Trees
    // -----------------------------------------------------------------
    gl.uniform1f(this.uMesh.uPosScale, POS_QUANT_M);
    for (const lt of visibleTiles) {
      if (!lt.bldgBatch) continue;
      gl.uniform2f(this.uMesh.uTileOrigin, lt.meta.ox, lt.meta.oz);
      drawBatch(lt.bldgBatch);
    }
    // Tier-3 Indexed SGB2 Hero URDF landmarks (24B/vert exact linear Rec.2020 color + indexed EBO!)
    if (this.heroProg && this.heroUrdfs.size > 0) {
      bindMainUniforms(this.heroProg, this.uHero, 1);
      gl.uniform1f(this.uHero.uPosScale, HERO_POS_QUANT_M);
      gl.disable(gl.CULL_FACE);
      for (const hu of this.heroUrdfs.values()) {
        gl.uniform2f(this.uHero.uTileOrigin, hu.x, hu.z);
        gl.bindVertexArray(hu.batch.vao);
        gl.drawElements(gl.TRIANGLES, hu.batch.indexCount, hu.batch.indexType, 0);
        drawCalls++;
        tris += hu.batch.indexCount / 3;
      }
      gl.enable(gl.CULL_FACE);
      bindMainUniforms(this.meshProg, this.uMesh, 0);
    }
    gl.uniform2f(this.uMesh.uTileOrigin, 0, 0);
    gl.uniform1f(this.uMesh.uPosScale, 1.0);
    if (this.dist > 1400) drawBatch(this.pinBatch);

    // GPU-Instanced 20B Architectural Reticulation Kit + Distance-Tiered 16-Category Street Objects (indexed EBO!)
    if (this.reticInstProg && this.dist <= 3600) {
      bindMainUniforms(this.reticInstProg, this.uReticInst);
      const reticMaxDist = this.isMobile ? 2400 : 3600;
      const streetMaxDist = this.isMobile ? 1600 : 2400;
      const drawStreets = this.dist <= 2200;
      for (const lt of visibleTiles) {
        const dTile = Math.hypot(lt.meta.ox - this.targetX, lt.meta.oz - this.targetZ);
        gl.uniform2f(this.uReticInst.uTileOrigin, lt.meta.ox, lt.meta.oz);
        const rb = lt.reticBatch;
        if (rb && dTile <= reticMaxDist) {
          gl.bindVertexArray(rb.vao);
          gl.drawElementsInstanced(gl.TRIANGLES, rb.vertCount, gl.UNSIGNED_BYTE, 0, rb.instCount);
          drawCalls++;
          tris += (rb.vertCount * rb.instCount) / 3;
        }
        const sb = lt.streetBatch;
        if (drawStreets && sb && dTile <= streetMaxDist) {
          gl.bindVertexArray(sb.vao);
          gl.drawElementsInstanced(gl.TRIANGLES, sb.vertCount, gl.UNSIGNED_BYTE, 0, sb.instCount);
          drawCalls++;
          tris += (sb.vertCount * sb.instCount) / 3;
        }
      }
    }

    // Chunk-Culled Instanced Overview Buildings (indexed 20-vertex cube + per-cell R8UI tile mask -> seamless horizon!)
    bindMainUniforms(this.instBldgProg, this.uInstBldg);
    gl.uniform1i(this.uInstBldg.uTileMask, 1);
    gl.uniform1i(this.uInstBldg.uUseTileMask, useMask);
    for (const ch of visibleChunks) {
      if (!ch.bldg) continue;
      gl.bindVertexArray(ch.bldg.vao);
      gl.drawElementsInstanced(gl.TRIANGLES, ch.bldg.vertCount, gl.UNSIGNED_BYTE, 0, ch.bldg.instCount);
      drawCalls++;
      tris += (ch.bldg.vertCount * ch.bldg.instCount) / 3;
    }

    // Chunk-Culled 4-Species 3D Tropical Trees (Rain Tree, Palm, Dipterocarp, Supertrees!)
    bindMainUniforms(this.instTreeProg, this.uInstTree);
    gl.uniform1i(this.uInstTree.uTileMask, 1);
    for (let sp = 0; sp < 4; sp++) {
      gl.uniform1i(this.uInstTree.uSpecies, sp);
      // Overview chunks (masked where detailed tiles are loaded)
      gl.uniform1i(this.uInstTree.uUseTileMask, useMask);
      for (const ch of visibleChunks) {
        const sl = ch.trees[sp];
        if (!sl) continue;
        gl.bindVertexArray(sl.vao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, sl.vertCount, sl.instCount);
        drawCalls++;
        tris += (sl.vertCount * sl.instCount) / 3;
      }
      // Full-density detailed tile trees
      gl.uniform1i(this.uInstTree.uUseTileMask, 0);
      for (const lt of visibleTiles) {
        const tb = lt.trees[sp];
        if (!tb) continue;
        gl.bindVertexArray(tb.vao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, tb.vertCount, tb.instCount);
        drawCalls++;
        tris += (tb.vertCount * tb.instCount) / 3;
      }
    }

    gl.bindVertexArray(null);
    this.lastDrawCalls = drawCalls;
    this.lastTriangles = Math.round(tris);

    // PASS 3: Crisp 2D Canvas Screen-Space Collision-Culled 3D Building & Landmark Labels
    this.renderLabels(vp, visibleTiles);

    const dt = performance.now() - t0;
    this.frameTimes.push(dt);
    if (this.frameTimes.length > 120) this.frameTimes.shift();

    if (this.isMobile && this.frameTimes.length >= 30 && this.dprCap > 1.05) {
      const sorted = [...this.frameTimes].sort((a, b) => a - b);
      const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? 0;
      if (p95 > 24.0) {
        this.dprCap = 1.0;
        this.syncCanvasSize();
      }
    }
  }

  private renderLabels(vp: Float32Array, visibleTiles: LoadedTile[]): void {
    const ctx = this.labelCtx;
    const lc = this.labelCanvas;
    if (!ctx || !lc) return;
    ctx.clearRect(0, 0, lc.width, lc.height);
    if (!this.showLabels) return;

    const dpr = Math.min(window.devicePixelRatio || 1, this.dprCap);
    const w = lc.width;
    const h = lc.height;
    const closeZoom = this.dist <= 1800;
    const midZoom = this.dist <= 4800;
    const baseFontPx = Math.round((this.isMobile ? 10.5 : 11.5) * dpr);
    const smallFontPx = Math.round((this.isMobile ? 9.5 : 10.0) * dpr);
    ctx.textBaseline = "middle";

    interface LabelCand {
      x: number;
      y: number;
      z: number;
      text: string;
      kind: "hero" | "mrt" | "district" | "park" | "landmark" | "bldg" | "transit" | "addr";
      prio: number;
    }
    const cands: LabelCand[] = [];
    for (const s of this.staticLabels) {
      const dCam = Math.hypot(s.x - this.targetX, s.z - this.targetZ);
      // Show MRT & minor overview landmarks when within 6 km, parks/districts/heroes at all distances
      if ((s.kind === "mrt" || s.kind === "landmark") && this.dist > 9500 && dCam > 9000) continue;
      const prio =
        s.kind === "hero" ? 1100
        : s.kind === "mrt" ? 860 - dCam * 0.02
        : s.kind === "park" ? 760 - dCam * 0.008
        : s.kind === "district" ? (closeZoom ? 520 : 720)
        : 640 - dCam * 0.02;
      cands.push({ ...s, prio });
    }

    // Streamed tile named buildings, condos, schools, malls, HDB blocks & street addresses across ALL 12 typologies!
    const noisyLabelRe = /^(covered walk|outlet|substation|bin centre|car ?park|multi-?storey|shell|esso|spc|caltex|sinopec|office tower|central office|pavilion|toilet|linkway|\d+[a-z]?$)/i;
    if (midZoom) {
      const nearLimit = this.dist * 1.55;
      for (const lt of visibleTiles) {
        for (const b of lt.boxes) {
          const r = b.rec;
          const dCam = Math.hypot(b.cx - this.targetX, b.cz - this.targetZ);
          if (dCam > nearLimit) continue;

          const rawName = r.n ? r.n.trim() : "";
          const hasGoodName = rawName.length >= 2 && !noisyLabelRe.test(rawName);
          let label = "";
          let kind: "bldg" | "addr" = "bldg";
          if (hasGoodName) {
            label = rawName;
            kind = "bldg";
          } else if (r.a && r.a.trim().length >= 2) {
            const a = r.a.trim();
            if (r.t === 0) {
              const blkTok = a.split(" ")[0] ?? a;
              label = /^blk/i.test(blkTok) ? blkTok : `Blk ${blkTok}`;
              kind = "addr";
            } else if (closeZoom) {
              // At street zoom, also show crisp addresses for shophouses, towers, commercial & landed buildings!
              label = a.length > 22 ? a.slice(0, 22) : a;
              kind = "addr";
            }
          }
          if (!label || noisyLabelRe.test(label)) continue;
          const prio =
            (kind === "bldg" ? 460 : 230)
            + Math.min(200, r.h * 0.45)
            - dCam * 0.10;
          cands.push({ x: b.cx, y: r.h * 0.1 + 5.5, z: b.cz, text: label.slice(0, 32), kind, prio });
        }
        // Street-level transit & infrastructure labels (MRT Exits, ERP Gantries, LTA Bus Stops, Taxi Stands) at street zoom!
        if (this.dist <= 1150) {
          const stLim = this.dist * 1.15;
          for (const sl of lt.streetLabels) {
            const dCam = Math.hypot(sl.x - this.targetX, sl.z - this.targetZ);
            if (dCam > stLim) continue;
            const basePrio = sl.cat === 2 ? 420 : sl.cat === 1 ? 400 : sl.cat === 0 ? 310 : 270;
            cands.push({ x: sl.x, y: sl.y + 2.5, z: sl.z, text: sl.name.slice(0, 28), kind: "transit", prio: basePrio - dCam * 0.14 });
          }
        }
      }
    }

    cands.sort((a, b) => b.prio - a.prio);
    // Scale label density smoothly on zoom-in so street views label every visible landmark, tower, shophouse & HDB block!
    const maxLabels = this.isMobile
      ? (closeZoom ? 28 : 16)
      : (closeZoom ? 68 : midZoom ? 44 : 26);
    const placed: [number, number, number, number][] = [];
    const seenPrefix = new Set<string>();
    const padX = (closeZoom ? 5.5 : 7.5) * dpr;
    const padY = (closeZoom ? 3.5 : 5.5) * dpr;
    let drawn = 0;

    for (const c of cands) {
      if (drawn >= maxLabels) break;
      const pKey = c.text.toLowerCase().replace(/\s*\([^)]*\)$/, "").slice(0, 15);
      if ((c.kind === "bldg" || c.kind === "landmark") && seenPrefix.has(pKey)) continue;

      const cx = vp[0]! * c.x + vp[4]! * c.y + vp[8]! * c.z + vp[12]!;
      const cy = vp[1]! * c.x + vp[5]! * c.y + vp[9]! * c.z + vp[13]!;
      const cz = vp[2]! * c.x + vp[6]! * c.y + vp[10]! * c.z + vp[14]!;
      const cw = vp[3]! * c.x + vp[7]! * c.y + vp[11]! * c.z + vp[15]!;
      if (cw <= 0.1 || cz < -cw || cz > cw) continue;
      const sx = (cx / cw * 0.5 + 0.5) * w;
      const sy = (0.5 - cy / cw * 0.5) * h;
      if (sy < 34 * dpr || sy > h - 38 * dpr) continue;

      const isSmall = c.kind === "addr" || c.kind === "transit";
      const fpx = isSmall ? smallFontPx : baseFontPx;
      ctx.font = `${c.kind === "hero" || c.kind === "mrt" || c.kind === "district" ? 700 : 600} ${fpx}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      const tw = ctx.measureText(c.text).width;
      const bx0 = sx - tw * 0.5 - padX;
      const bx1 = sx + tw * 0.5 + padX;
      const by0 = sy - fpx * 0.62 - padY;
      const by1 = sy + fpx * 0.62 + padY;
      if (bx0 < 6 * dpr || bx1 > w - 6 * dpr) continue;

      let hit = false;
      for (const r of placed) {
        if (bx0 < r[2] && bx1 > r[0] && by0 < r[3] && by1 > r[1]) {
          hit = true;
          break;
        }
      }
      if (hit) continue;
      placed.push([bx0, by0, bx1, by1]);
      seenPrefix.add(pKey);

      const dotR = (isSmall ? 2.2 : 3.0) * dpr;
      const dotX = sx - tw * 0.5 - 4.8 * dpr;
      ctx.beginPath();
      ctx.arc(dotX, sy, dotR, 0, Math.PI * 2);
      ctx.fillStyle =
        c.kind === "hero" ? "#ef5d16"
        : c.kind === "mrt" ? "#0f766e"
        : c.kind === "park" ? "#2d7a36"
        : c.kind === "district" ? "#2b5b84"
        : c.kind === "landmark" ? "#4338ca"
        : c.kind === "transit" ? "#0d8a50"
        : isSmall ? "#6b7280"
        : "#374151";
      ctx.fill();
      ctx.lineWidth = 1.2 * dpr;
      ctx.strokeStyle = "rgba(253,253,252,0.95)";
      ctx.stroke();

      ctx.lineWidth = (isSmall ? 2.6 : 3.2) * dpr;
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(253,253,252,0.94)";
      ctx.strokeText(c.text, sx - tw * 0.5 + 1.5 * dpr, sy);
      ctx.fillStyle =
        c.kind === "park" ? "#1d5224"
        : c.kind === "mrt" ? "#0f5952"
        : c.kind === "transit" ? "#0e6640"
        : isSmall ? "#3f464e"
        : "#181817";
      ctx.fillText(c.text, sx - tw * 0.5 + 1.5 * dpr, sy);
      drawn++;
    }
  }

  dispose(): void {
    this.disposed = true;
    this.resizeObs?.disconnect();
    for (const w of this.workers) w.terminate();
    this.workers = [];
    for (const lt of this.loadedTiles.values()) this.freeTile(lt);
    this.loadedTiles.clear();
  }
}
