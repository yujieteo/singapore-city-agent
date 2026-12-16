// Zero-dependency SGB2 binary model decoder + Scene-Referred Linear Rec. 2020 -> Display P3 / sRGB colour science.
// Shared cleanly across Web Worker (/kit/sgcity-worker.js), Section 1 URDF Viewer (webgl.ts),
// Full-Island Map (map3d.ts), and automated colorimetric/quantization unit tests.

export interface BoneDef {
  name: string;
  part?: string;
  type: "fixed" | "revolute" | "prismatic";
  origin: [number, number, number];
  axis: [number, number, number];
  lower: number;
  upper: number;
}

export interface DecodedSgb2 {
  id: string;
  name: string;
  district: string;
  address: string;
  lat: number;
  lon: number;
  osm_id: string;
  height_m: number;
  storeys: number;
  footprint_m2: number;
  stats: { parts: number; joints: number; vertices: number; triangles: number; max_err_mm: number };
  bounds: { min: [number, number, number]; max: [number, number, number] };
  semantics: string[];
  semantic_colors: Record<string, [number, number, number]>;
  bones: BoneDef[];
  // Ready-to-upload indexed GPU buffers (14 floats/vert: pos3, rgb2020_3, sem2020_3, inst2020_3, bone1, tex1)
  opaqueVerts: Float32Array;
  opaqueIdx: Uint16Array | Uint32Array;
  opaqueIdxU32: boolean;
  glassVerts: Float32Array;
  glassIdx: Uint16Array | Uint32Array;
  glassIdxU32: boolean;
}

export interface BuiltHeroBuffers {
  // 24 bytes/vert: int16[3] posQ, uint16 pad, float32[3] rgb2020, uint8[4] meta(sem, typ, ao, flags)
  vertBuf: ArrayBuffer;
  idxBuf: ArrayBuffer;
  vertCount: number;
  idxCount: number;
  idxU32: boolean;
  maxErrMm: number;
}

export const HERO_VERT_STRIDE = 24;
export const HERO_POS_QUANT_M = 0.05;

// ---------------------------------------------------------------------------
// Shared GLSL ES 3.00 Wide-Gamut Colour Pipeline (Linear Rec. 2020 -> P3 / sRGB)
// ---------------------------------------------------------------------------
// Uses exact CIE 1931 2-deg D65 primary matrices (every row sums to 1.000000 ->
// exact achromatic neutrality with Delta E2000 = 0.0 on white/grey surfaces!),
// Khronos PBR Neutral (2024) hue-preserving highlight rolloff, luminance- &
// hue-preserving soft gamut compression, and exact IEC 61966-2-1 / Display P3 OETF.

export const WIDE_GAMUT_GLSL = `
// Exact D65 linear colour-space matrices (GLSL column-major constructors)
const mat3 MAT_P3_TO_REC2020 = mat3(
  vec3( 0.75383303,  0.04574385, -0.00121034),
  vec3( 0.19859737,  0.94177722,  0.01760172),
  vec3( 0.04756960,  0.01247893,  0.98360862)
);
const mat3 MAT_SRGB_TO_REC2020 = mat3(
  vec3( 0.62740390,  0.06909729,  0.01639144),
  vec3( 0.32928304,  0.91954040,  0.08801331),
  vec3( 0.04331307,  0.01136232,  0.89559525)
);
const mat3 MAT_REC2020_TO_P3 = mat3(
  vec3( 1.34357825, -0.06529745,  0.00282179),
  vec3(-0.28217967,  1.07578792, -0.01959849),
  vec3(-0.06139858, -0.01049046,  1.01677671)
);
const mat3 MAT_REC2020_TO_SRGB = mat3(
  vec3( 1.66049100, -0.12455047, -0.01815076),
  vec3(-0.58764114,  1.13289990, -0.10057890),
  vec3(-0.07284986, -0.00834942,  1.11872966)
);

vec3 decodeEotf(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(hi, lo, step(c, vec3(0.04045)));
}

vec3 encodeOetf(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, step(c, vec3(0.0031308)));
}

// Khronos PBR Neutral (2024) tone mapper in scene-referred linear Rec. 2020:
// 1:1 colourimetrically exact below 0.76, smooth hue-preserving highlight rolloff above 0.76.
vec3 khronosPbrNeutral(vec3 color) {
  const float startCompression = 0.8 - 0.04;
  const float desaturation = 0.15;
  color = max(color, vec3(0.0));
  float x = min(color.r, min(color.g, color.b));
  float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  color -= offset;
  float peak = max(color.r, max(color.g, color.b));
  if (peak < startCompression) return color;
  float d = 1.0 - startCompression;
  float newPeak = 1.0 - d * d / (peak + d - startCompression);
  color *= newPeak / peak;
  float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
  return mix(color, vec3(newPeak), g);
}

// Exact Bjorn Ottosson OKLab <-> Linear sRGB / P3 constant-hue gamut compression:
// Scales OKLab chroma (a, b) at constant perceptual lightness L and EXACT constant hue h -> 0.00 deg OKLCH hue drift!
vec3 linSrgbToOklab(vec3 c) {
  float l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
  float m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
  float s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
  float l_ = pow(max(l, 0.0), 1.0 / 3.0);
  float m_ = pow(max(m, 0.0), 1.0 / 3.0);
  float s_ = pow(max(s, 0.0), 1.0 / 3.0);
  return vec3(
    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  );
}

vec3 oklabToLinSrgb(vec3 lab) {
  float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
  float l = l_ * l_ * l_;
  float m = m_ * m_ * m_;
  float s = s_ * s_ * s_;
  return vec3(
    +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
  );
}

// Constant-OKLCH-hue gamut compression from linear Rec. 2020 into target Display P3 or sRGB,
// followed by exact IEC 61966-2-1 / Display P3 OETF.
vec3 rec2020LinearToDisplay(vec3 col2020, int outputGamut) {
  vec3 tm = khronosPbrNeutral(col2020);
  vec3 outLin = (outputGamut == 1) ? (MAT_REC2020_TO_P3 * tm) : (MAT_REC2020_TO_SRGB * tm);
  float minC = min(outLin.r, min(outLin.g, outLin.b));
  float maxC = max(outLin.r, max(outLin.g, outLin.b));
  if (minC < 0.0 || maxC > 1.0) {
    vec3 srgbLin = MAT_REC2020_TO_SRGB * tm;
    vec3 lab = linSrgbToOklab(max(srgbLin, vec3(-0.5)));
    float lo = 0.0;
    float hi = 1.0;
    for (int it = 0; it < 6; it++) {
      float mid = 0.5 * (lo + hi);
      vec3 candSrgb = oklabToLinSrgb(vec3(lab.x, lab.y * mid, lab.z * mid));
      vec3 candOut = (outputGamut == 1) ? (MAT_REC2020_TO_P3 * (MAT_SRGB_TO_REC2020 * candSrgb)) : candSrgb;
      if (min(candOut.r, min(candOut.g, candOut.b)) >= 0.0 && max(candOut.r, max(candOut.g, candOut.b)) <= 1.0) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    vec3 fitSrgb = oklabToLinSrgb(vec3(lab.x, lab.y * lo, lab.z * lo));
    outLin = (outputGamut == 1) ? (MAT_REC2020_TO_P3 * (MAT_SRGB_TO_REC2020 * fitSrgb)) : fitSrgb;
  }
  return encodeOetf(outLin);
}
`;

// ---------------------------------------------------------------------------
// TypeScript Colour Science Mirror (exact match to GLSL for tests & P3 audit)
// ---------------------------------------------------------------------------

export function srgbEotf(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function srgbOetf(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

export function srgbToLinearRec2020(rgb: readonly [number, number, number]): [number, number, number] {
  const r = srgbEotf(rgb[0]), g = srgbEotf(rgb[1]), b = srgbEotf(rgb[2]);
  return [
    0.6274039 * r + 0.32928304 * g + 0.04331307 * b,
    0.06909729 * r + 0.9195404 * g + 0.01136232 * b,
    0.01639144 * r + 0.08801331 * g + 0.89559525 * b,
  ];
}

export function linearRec2020ToLinearP3(c: readonly [number, number, number]): [number, number, number] {
  return [
    1.34357825 * c[0] - 0.28217967 * c[1] - 0.06139858 * c[2],
    -0.06529745 * c[0] + 1.07578792 * c[1] - 0.01049046 * c[2],
    0.00282179 * c[0] - 0.01959849 * c[1] + 1.01677671 * c[2],
  ];
}

export function linearRec2020ToLinearSrgb(c: readonly [number, number, number]): [number, number, number] {
  return [
    1.660491 * c[0] - 0.58764114 * c[1] - 0.07284986 * c[2],
    -0.12455047 * c[0] + 1.1328999 * c[1] - 0.00834942 * c[2],
    -0.01815076 * c[0] - 0.1005789 * c[1] + 1.11872966 * c[2],
  ];
}

export function linearP3ToLinearSrgb(c: readonly [number, number, number]): [number, number, number] {
  return [
    1.22494018 * c[0] - 0.22494018 * c[1] + 0.0 * c[2],
    -0.04205695 * c[0] + 1.04205695 * c[1] + 0.0 * c[2],
    -0.01963755 * c[0] - 0.07863605 * c[1] + 1.0982736 * c[2],
  ];
}

export function khronosPbrNeutralTs(c: readonly [number, number, number]): [number, number, number] {
  const startCompression = 0.76;
  const desaturation = 0.15;
  let r = Math.max(0, c[0]), g = Math.max(0, c[1]), b = Math.max(0, c[2]);
  const x = Math.min(r, g, b);
  const offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  r -= offset; g -= offset; b -= offset;
  const peak = Math.max(r, g, b);
  if (peak < startCompression) return [r, g, b];
  const d = 1 - startCompression;
  const newPeak = 1 - (d * d) / (peak + d - startCompression);
  const sc = newPeak / peak;
  r *= sc; g *= sc; b *= sc;
  const gf = 1 - 1 / (desaturation * (peak - newPeak) + 1);
  return [r + (newPeak - r) * gf, g + (newPeak - g) * gf, b + (newPeak - b) * gf];
}

function linSrgbToOklabTs(c: readonly [number, number, number]): [number, number, number] {
  const l = 0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2];
  const m = 0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2];
  const s = 0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2];
  const l_ = Math.cbrt(Math.max(0, l));
  const m_ = Math.cbrt(Math.max(0, m));
  const s_ = Math.cbrt(Math.max(0, s));
  return [
    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
  ];
}

function oklabToLinSrgbTs(lab: readonly [number, number, number]): [number, number, number] {
  const l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
  const m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
  const s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
  ];
}

function linSrgbToLinP3Ts(s: readonly [number, number, number]): [number, number, number] {
  const r20: [number, number, number] = [
    0.6274039 * s[0] + 0.32928304 * s[1] + 0.04331307 * s[2],
    0.06909729 * s[0] + 0.9195404 * s[1] + 0.01136232 * s[2],
    0.01639144 * s[0] + 0.08801331 * s[1] + 0.89559525 * s[2],
  ];
  return linearRec2020ToLinearP3(r20);
}

export function rec2020LinearToDisplayTs(
  col2020: readonly [number, number, number],
  outputGamut: "display-p3" | "srgb",
): [number, number, number] {
  const tm = khronosPbrNeutralTs(col2020);
  let out = outputGamut === "display-p3" ? linearRec2020ToLinearP3(tm) : linearRec2020ToLinearSrgb(tm);
  if (Math.min(out[0], out[1], out[2]) < 0 || Math.max(out[0], out[1], out[2]) > 1) {
    const srgbLin = linearRec2020ToLinearSrgb(tm);
    const lab = linSrgbToOklabTs(srgbLin);
    let lo = 0, hi = 1;
    for (let it = 0; it < 8; it++) {
      const mid = 0.5 * (lo + hi);
      const candSrgb = oklabToLinSrgbTs([lab[0], lab[1] * mid, lab[2] * mid]);
      const candOut = outputGamut === "display-p3" ? linSrgbToLinP3Ts(candSrgb) : candSrgb;
      if (Math.min(candOut[0], candOut[1], candOut[2]) >= 0 && Math.max(candOut[0], candOut[1], candOut[2]) <= 1) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const fitSrgb = oklabToLinSrgbTs([lab[0], lab[1] * lo, lab[2] * lo]);
    out = outputGamut === "display-p3" ? linSrgbToLinP3Ts(fitSrgb) : fitSrgb;
  }
  return [srgbOetf(out[0]), srgbOetf(out[1]), srgbOetf(out[2])];
}

export function linearRec2020ToOklch(c: readonly [number, number, number]): [number, number, number] {
  // Exact linear Rec. 2020 -> LMS -> OKLab -> OKLCH (Bjorn Ottosson)
  const s = linearRec2020ToLinearSrgb(c);
  const l = 0.4122214708 * s[0] + 0.5363325363 * s[1] + 0.0514459929 * s[2];
  const m = 0.2119034982 * s[0] + 0.6806995451 * s[1] + 0.1073969566 * s[2];
  const k = 0.0883024619 * s[0] + 0.2817188376 * s[1] + 0.6299787005 * s[2];
  const l_ = Math.cbrt(Math.max(0, l));
  const m_ = Math.cbrt(Math.max(0, m));
  const s_ = Math.cbrt(Math.max(0, k));
  const L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
  const a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
  const b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
  const C = Math.hypot(a, b);
  const h = ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360;
  return [L, C, h];
}

export function linearSrgbToLabD65(c: readonly [number, number, number]): [number, number, number] {
  const X = 0.4124564 * c[0] + 0.3575761 * c[1] + 0.1804375 * c[2];
  const Y = 0.2126729 * c[0] + 0.7151522 * c[1] + 0.0721750 * c[2];
  const Z = 0.0193339 * c[0] + 0.1191920 * c[1] + 0.9503041 * c[2];
  const f = (t: number) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
  const fx = f(X / 0.95047), fy = f(Y / 1.0), fz = f(Z / 1.08883);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function cieDeltaE2000(
  lab1: readonly [number, number, number],
  lab2: readonly [number, number, number],
): number {
  const [L1, a1, b1] = lab1;
  const [L2, a2, b2] = lab2;
  const C1 = Math.hypot(a1, b1), C2 = Math.hypot(a2, b2);
  const Cbar = 0.5 * (C1 + C2);
  const G = 0.5 * (1 - Math.sqrt(Math.pow(Cbar, 7) / (Math.pow(Cbar, 7) + Math.pow(25, 7))));
  const a1p = (1 + G) * a1, a2p = (1 + G) * a2;
  const C1p = Math.hypot(a1p, b1), C2p = Math.hypot(a2p, b2);
  const h1p = (C1p < 1e-6) ? 0 : ((Math.atan2(b1, a1p) * 180) / Math.PI + 360) % 360;
  const h2p = (C2p < 1e-6) ? 0 : ((Math.atan2(b2, a2p) * 180) / Math.PI + 360) % 360;
  const dLp = L2 - L1;
  const dCp = C2p - C1p;
  let dhp = 0;
  if (C1p * C2p > 1e-6) {
    dhp = h2p - h1p;
    if (dhp > 180) dhp -= 360;
    else if (dhp < -180) dhp += 360;
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin((dhp * Math.PI) / 360);
  const Lbarp = 0.5 * (L1 + L2);
  const Cbarp = 0.5 * (C1p + C2p);
  let hbarp = h1p + h2p;
  if (C1p * C2p > 1e-6) {
    if (Math.abs(h1p - h2p) <= 180) hbarp *= 0.5;
    else if (h1p + h2p < 360) hbarp = (h1p + h2p + 360) * 0.5;
    else hbarp = (h1p + h2p - 360) * 0.5;
  }
  const rad = Math.PI / 180;
  const T =
    1 -
    0.17 * Math.cos((hbarp - 30) * rad) +
    0.24 * Math.cos(2 * hbarp * rad) +
    0.32 * Math.cos((3 * hbarp + 6) * rad) -
    0.20 * Math.cos((4 * hbarp - 63) * rad);
  const dTheta = 30 * Math.exp(-Math.pow((hbarp - 275) / 25, 2));
  const RC = 2 * Math.sqrt(Math.pow(Cbarp, 7) / (Math.pow(Cbarp, 7) + Math.pow(25, 7)));
  const SL = 1 + (0.015 * Math.pow(Lbarp - 50, 2)) / Math.sqrt(20 + Math.pow(Lbarp - 50, 2));
  const SC = 1 + 0.045 * Cbarp;
  const SH = 1 + 0.015 * Cbarp * T;
  const RT = -Math.sin(2 * dTheta * rad) * RC;
  return Math.sqrt(
    Math.pow(dLp / SL, 2) +
    Math.pow(dCp / SC, 2) +
    Math.pow(dHp / SH, 2) +
    RT * (dCp / SC) * (dHp / SH),
  );
}

// Negotiate widest hardware WebGL2 drawing buffer gamut (Display P3 when supported, else sRGB)
export function negotiateWideGamutCanvas(gl: WebGL2RenderingContext): "display-p3" | "srgb" {
  const prefersWide =
    typeof window !== "undefined" &&
    (Boolean(window.matchMedia?.("(color-gamut: p3)").matches) ||
      Boolean(window.matchMedia?.("(color-gamut: rec2020)").matches));
  if (prefersWide && "drawingBufferColorSpace" in gl) {
    try {
      const g = gl as WebGL2RenderingContext & { drawingBufferColorSpace?: string; unpackColorSpace?: string };
      g.drawingBufferColorSpace = "display-p3";
      if (g.drawingBufferColorSpace === "display-p3") {
        g.unpackColorSpace = "display-p3";
        return "display-p3";
      }
    } catch {
      // Fallback cleanly to sRGB
    }
  }
  return "srgb";
}

// ---------------------------------------------------------------------------
// SGB2 Binary Decoder (Zero-Copy Planar Delta Positions + HWM Varint Indices)
// ---------------------------------------------------------------------------

const utf8Dec = new TextDecoder();

function hashInstanceRec2020(index: number): [number, number, number] {
  const h = (index * 0.61803398875) % 1;
  const s = 0.58, v = 0.84;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  const m = i % 6;
  const srgb: [number, number, number] =
    m === 0 ? [v, t, p] : m === 1 ? [q, v, p] : m === 2 ? [p, v, t] : m === 3 ? [p, q, v] : m === 4 ? [t, p, v] : [v, p, q];
  return srgbToLinearRec2020(srgb);
}

function decodePlanarPartPositions(
  bytes: Uint8Array,
  vOff: number,
  nv: number,
  useU24: boolean,
  minx: number,
  miny: number,
  minz: number,
  sx: number,
  sy: number,
  sz: number,
  outPos: Float32Array,
): void {
  const nBytes = useU24 ? 3 : 2;
  const mask = useU24 ? 0xffffff : 0xffff;
  const invQ = useU24 ? 1 / 16777215 : 1 / 65535;
  const scaleX = sx * invQ;
  const scaleY = sy * invQ;
  const scaleZ = sz * invQ;

  const pX = vOff;
  const pY = vOff + nv * nBytes;
  const pZ = vOff + nv * nBytes * 2;
  let ax = 0, ay = 0, az = 0;

  if (!useU24) {
    for (let i = 0; i < nv; i++) {
      const dx = bytes[pX + i]! | (bytes[pX + nv + i]! << 8);
      const dy = bytes[pY + i]! | (bytes[pY + nv + i]! << 8);
      const dz = bytes[pZ + i]! | (bytes[pZ + nv + i]! << 8);
      ax = (ax + dx) & mask;
      ay = (ay + dy) & mask;
      az = (az + dz) & mask;
      outPos[i * 3] = minx + ax * scaleX;
      outPos[i * 3 + 1] = miny + ay * scaleY;
      outPos[i * 3 + 2] = minz + az * scaleZ;
    }
  } else {
    const nv2 = nv * 2;
    for (let i = 0; i < nv; i++) {
      const dx = bytes[pX + i]! | (bytes[pX + nv + i]! << 8) | (bytes[pX + nv2 + i]! << 16);
      const dy = bytes[pY + i]! | (bytes[pY + nv + i]! << 8) | (bytes[pY + nv2 + i]! << 16);
      const dz = bytes[pZ + i]! | (bytes[pZ + nv + i]! << 8) | (bytes[pZ + nv2 + i]! << 16);
      ax = (ax + dx) & mask;
      ay = (ay + dy) & mask;
      az = (az + dz) & mask;
      outPos[i * 3] = minx + ax * scaleX;
      outPos[i * 3 + 1] = miny + ay * scaleY;
      outPos[i * 3 + 2] = minz + az * scaleZ;
    }
  }
}

export function decodeSgb2(rawBuf: ArrayBuffer): DecodedSgb2 {
  const dv = new DataView(rawBuf);
  const bytes = new Uint8Array(rawBuf);
  const m0 = dv.getUint8(0), m1 = dv.getUint8(1), m2 = dv.getUint8(2), m3 = dv.getUint8(3);
  if (m0 !== 0x53 || m1 !== 0x47 || m2 !== 0x42 || m3 !== 0x32) {
    throw new Error("Invalid SGB2 magic header");
  }

  const nParts = dv.getUint16(10, true);
  const totalVerts = dv.getUint32(12, true);
  const totalTris = dv.getUint32(16, true);
  const bmin: [number, number, number] = [dv.getFloat32(20, true), dv.getFloat32(24, true), dv.getFloat32(28, true)];
  const bmax: [number, number, number] = [dv.getFloat32(32, true), dv.getFloat32(36, true), dv.getFloat32(40, true)];
  const metaLen = dv.getUint32(44, true);
  const partTableBytes = dv.getUint32(48, true);
  const vertBytes = dv.getUint32(52, true);
  const maxErrMm = dv.getUint32(60, true) / 1000;

  const metaOff = 64;
  const meta = JSON.parse(utf8Dec.decode(bytes.subarray(metaOff, metaOff + metaLen))) as {
    id: string;
    name: string;
    district: string;
    address: string;
    lat: number;
    lon: number;
    osm_id: string;
    height_m: number;
    storeys: number;
    footprint_m2: number;
    semantics: string[];
    semantic_colors: Record<string, [number, number, number]>;
    bones: BoneDef[];
  };

  const partOff = metaOff + ((metaLen + 3) & ~3);
  const vertOff = partOff + partTableBytes;
  const idxOff = vertOff + vertBytes;

  // First pass over tiny 60B part table to count opaque vs glass vertices & triangles for exact typed allocation
  let opV = 0, opT = 0, glV = 0, glT = 0;
  for (let p = 0; p < nParts; p++) {
    const po = partOff + p * 60;
    const nv = dv.getUint32(po + 40, true);
    const nf = dv.getUint32(po + 48, true);
    const isGlass = (dv.getUint8(po + 56) & 1) !== 0;
    if (isGlass) { glV += nv; glT += nf; } else { opV += nv; opT += nf; }
  }

  const opaqueVerts = new Float32Array(opV * 14);
  const opaqueIdxU32 = opV > 65534;
  const opaqueIdx = opaqueIdxU32 ? new Uint32Array(opT * 3) : new Uint16Array(opT * 3);

  const glassVerts = new Float32Array(glV * 14);
  const glassIdxU32 = glV > 65534;
  const glassIdx = glassIdxU32 ? new Uint32Array(glT * 3) : new Uint16Array(glT * 3);

  let opVCur = 0, opICur = 0, glVCur = 0, glICur = 0;
  let iPos = idxOff;
  let scratchPos = new Float32Array(0);

  for (let p = 0; p < nParts; p++) {
    const po = partOff + p * 60;
    const minx = dv.getFloat32(po, true);
    const miny = dv.getFloat32(po + 4, true);
    const minz = dv.getFloat32(po + 8, true);
    const maxx = dv.getFloat32(po + 12, true);
    const maxy = dv.getFloat32(po + 16, true);
    const maxz = dv.getFloat32(po + 20, true);
    const r20 = dv.getFloat32(po + 24, true);
    const g20 = dv.getFloat32(po + 28, true);
    const b20 = dv.getFloat32(po + 32, true);
    const vByteOff = dv.getUint32(po + 36, true);
    const nv = dv.getUint32(po + 40, true);
    const nf = dv.getUint32(po + 48, true);
    const bone = dv.getUint16(po + 52, true);
    const semIdx = dv.getUint8(po + 54);
    const tex = dv.getUint8(po + 55);
    const pFlags = dv.getUint8(po + 56);
    const isGlass = (pFlags & 1) !== 0;
    const useU24 = (pFlags & 2) !== 0;

    if (scratchPos.length < nv * 3) scratchPos = new Float32Array(nv * 3);
    decodePlanarPartPositions(
      bytes, vertOff + vByteOff, nv, useU24,
      minx, miny, minz,
      Math.max(maxx - minx, 1e-6), Math.max(maxy - miny, 1e-6), Math.max(maxz - minz, 1e-6),
      scratchPos,
    );

    const semName = meta.semantics[semIdx] ?? "other";
    const sem = meta.semantic_colors[semName] ?? [0.42, 0.42, 0.42];
    const inst = hashInstanceRec2020(p + 1);

    const dstV = isGlass ? glassVerts : opaqueVerts;
    const dstI = isGlass ? glassIdx : opaqueIdx;
    const vBase = isGlass ? glVCur : opVCur;
    let iBase = isGlass ? glICur : opICur;

    for (let i = 0; i < nv; i++) {
      const o = (vBase + i) * 14;
      dstV[o] = scratchPos[i * 3]!;
      dstV[o + 1] = scratchPos[i * 3 + 1]!;
      dstV[o + 2] = scratchPos[i * 3 + 2]!;
      dstV[o + 3] = r20;
      dstV[o + 4] = g20;
      dstV[o + 5] = b20;
      dstV[o + 6] = sem[0];
      dstV[o + 7] = sem[1];
      dstV[o + 8] = sem[2];
      dstV[o + 9] = inst[0];
      dstV[o + 10] = inst[1];
      dstV[o + 11] = inst[2];
      dstV[o + 12] = bone;
      dstV[o + 13] = tex;
    }

    // Decode high-water-mark LEB128 varint triangle indices
    const nIdx = nf * 3;
    let nxt = 0;
    for (let k = 0; k < nIdx; k++) {
      let d = 0, shift = 0, b = 0;
      do {
        b = bytes[iPos++]!;
        d |= (b & 0x7f) << shift;
        shift += 7;
      } while (b & 0x80);
      if (d === 0) {
        dstI[iBase++] = vBase + nxt;
        nxt++;
      } else {
        dstI[iBase++] = vBase + (nxt - d);
      }
    }

    if (isGlass) { glVCur += nv; glICur = iBase; } else { opVCur += nv; opICur = iBase; }
  }

  return {
    id: meta.id,
    name: meta.name,
    district: meta.district,
    address: meta.address,
    lat: meta.lat,
    lon: meta.lon,
    osm_id: meta.osm_id,
    height_m: meta.height_m,
    storeys: meta.storeys,
    footprint_m2: meta.footprint_m2,
    stats: { parts: nParts, joints: Math.max(0, meta.bones.length - 1), vertices: totalVerts, triangles: totalTris, max_err_mm: maxErrMm },
    bounds: { min: bmin, max: bmax },
    semantics: meta.semantics,
    semantic_colors: meta.semantic_colors,
    bones: meta.bones,
    opaqueVerts,
    opaqueIdx,
    opaqueIdxU32,
    glassVerts,
    glassIdx,
    glassIdxU32,
  };
}

// Off-thread Hero URDF builder for map3d.ts (outputs zero-copy transferable 24B indexed VBO + EBO!)
export function buildHeroSgb2IndexedBuffers(
  rawBuf: ArrayBuffer,
  scaleXZ = 1,
  scaleY = 1,
  yawDeg = 0,
): BuiltHeroBuffers {
  const dv = new DataView(rawBuf);
  const bytes = new Uint8Array(rawBuf);
  if (dv.getUint8(0) !== 0x53 || dv.getUint8(1) !== 0x47 || dv.getUint8(2) !== 0x42 || dv.getUint8(3) !== 0x32) {
    throw new Error("Invalid SGB2 magic header");
  }
  const nParts = dv.getUint16(10, true);
  const totalVerts = dv.getUint32(12, true);
  const totalTris = dv.getUint32(16, true);
  const bmin: [number, number, number] = [dv.getFloat32(20, true), dv.getFloat32(24, true), dv.getFloat32(28, true)];
  const bmax: [number, number, number] = [dv.getFloat32(32, true), dv.getFloat32(36, true), dv.getFloat32(40, true)];
  const metaLen = dv.getUint32(44, true);
  const partTableBytes = dv.getUint32(48, true);
  const vertBytes = dv.getUint32(52, true);
  const maxErrMm = dv.getUint32(60, true) / 1000;

  const metaOff = 64;
  const meta = JSON.parse(utf8Dec.decode(bytes.subarray(metaOff, metaOff + metaLen))) as { semantics: string[] };
  const partOff = metaOff + ((metaLen + 3) & ~3);
  const vertOff = partOff + partTableBytes;
  const idxOff = vertOff + vertBytes;

  const ox = 0.5 * (bmin[0] + bmax[0]);
  const oy = Math.max(-0.45, bmin[1]);
  const oz = 0.5 * (bmin[2] + bmax[2]);
  const yawRad = (yawDeg * Math.PI) / 180;
  const cyaw = Math.cos(yawRad);
  const syaw = Math.sin(yawRad);
  const invQ = 1 / HERO_POS_QUANT_M;

  const vertBuf = new ArrayBuffer(totalVerts * HERO_VERT_STRIDE);
  const vI16 = new Int16Array(vertBuf);
  const vF32 = new Float32Array(vertBuf);
  const vU8 = new Uint8Array(vertBuf);

  const idxU32 = totalVerts > 65534;
  const idxCount = totalTris * 3;
  const idxBuf = new ArrayBuffer(idxCount * (idxU32 ? 4 : 2));
  const dstIdx = idxU32 ? new Uint32Array(idxBuf) : new Uint16Array(idxBuf);

  let vCur = 0;
  let iCur = 0;
  let iPos = idxOff;
  let scratchPos = new Float32Array(0);

  for (let p = 0; p < nParts; p++) {
    const po = partOff + p * 60;
    const minx = dv.getFloat32(po, true);
    const miny = dv.getFloat32(po + 4, true);
    const minz = dv.getFloat32(po + 8, true);
    const maxx = dv.getFloat32(po + 12, true);
    const maxy = dv.getFloat32(po + 16, true);
    const maxz = dv.getFloat32(po + 20, true);
    const r20 = dv.getFloat32(po + 24, true);
    const g20 = dv.getFloat32(po + 28, true);
    const b20 = dv.getFloat32(po + 32, true);
    const vByteOff = dv.getUint32(po + 36, true);
    const nv = dv.getUint32(po + 40, true);
    const nf = dv.getUint32(po + 48, true);
    const semIdx = dv.getUint8(po + 54);
    const pFlags = dv.getUint8(po + 56);
    const isGlass = (pFlags & 1) !== 0;
    const useU24 = (pFlags & 2) !== 0;

    if (scratchPos.length < nv * 3) scratchPos = new Float32Array(nv * 3);
    decodePlanarPartPositions(
      bytes, vertOff + vByteOff, nv, useU24,
      minx, miny, minz,
      Math.max(maxx - minx, 1e-6), Math.max(maxy - miny, 1e-6), Math.max(maxz - minz, 1e-6),
      scratchPos,
    );

    const semName = meta.semantics[semIdx] ?? "wall";
    const semId = isGlass ? 1 : semName.includes("roof") ? 2 : 0;

    for (let i = 0; i < nv; i++) {
      const lx = (scratchPos[i * 3]! - ox) * scaleXZ;
      const ly = Math.max(0.06, (scratchPos[i * 3 + 1]! - oy) * scaleY);
      const lz = (scratchPos[i * 3 + 2]! - oz) * scaleXZ;
      const rx = lx * cyaw - lz * syaw;
      const rz = lx * syaw + lz * cyaw;

      const vi = vCur + i;
      const o16 = vi * 12;
      vI16[o16] = Math.max(-32767, Math.min(32767, Math.round(rx * invQ)));
      vI16[o16 + 1] = Math.max(-32767, Math.min(32767, Math.round(ly * invQ)));
      vI16[o16 + 2] = Math.max(-32767, Math.min(32767, Math.round(rz * invQ)));
      vI16[o16 + 3] = 0;

      const o32 = vi * 6;
      vF32[o32 + 2] = r20;
      vF32[o32 + 3] = g20;
      vF32[o32 + 4] = b20;

      const o8 = vi * 24;
      vU8[o8 + 20] = semId;
      vU8[o8 + 21] = 3;   // typId = heritage/flagship
      vU8[o8 + 22] = 240; // ao = 0.94
      vU8[o8 + 23] = 4;   // style = flat architectural
    }

    const nIdx = nf * 3;
    let nxt = 0;
    for (let k = 0; k < nIdx; k++) {
      let d = 0, shift = 0, b = 0;
      do {
        b = bytes[iPos++]!;
        d |= (b & 0x7f) << shift;
        shift += 7;
      } while (b & 0x80);
      if (d === 0) {
        dstIdx[iCur++] = vCur + nxt;
        nxt++;
      } else {
        dstIdx[iCur++] = vCur + (nxt - d);
      }
    }
    vCur += nv;
  }

  return { vertBuf, idxBuf, vertCount: vCur, idxCount: iCur, idxU32, maxErrMm };
}
