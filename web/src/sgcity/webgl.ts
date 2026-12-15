// Zero-dependency WebGL2 2-draw-call Skinned-Mesh URDF Building Viewer.
// Decodes gzipped .bld.json.gz payloads (int16-quantized geometry + URDF revolute/prismatic
// joint hierarchy) natively via DecompressionStream("gzip"), renders opaque + glass passes
// using a WebGL2 RGBA32F bone-matrix texture (supports up to 4,096 joints per draw call),
// procedural triplanar architectural textures, and 4 looks: rgb, geometry, semantic, instance.

export type LookMode = "rgb" | "geometry" | "semantic" | "instance";

export interface BoneDef {
  name: string;
  part?: string;
  type: "fixed" | "revolute" | "prismatic";
  origin: [number, number, number];
  axis: [number, number, number];
  lower: number;
  upper: number;
}

export interface PartRecord {
  name: string;
  sem: string;
  lvl: number;
  bone: number;
  rgb: [number, number, number];
  op: number;
  glass: boolean;
  tex: number;
  rough: number;
  metal: number;
  vmin: [number, number, number];
  vmax: [number, number, number];
  nv: number;
  nf: number;
  vb64: string;
  ib64: string;
  itype: "u16" | "u32";
}

export interface BldPayload {
  v: number;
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
  stats: { parts: number; joints: number; triangles: number };
  bounds: { min: [number, number, number]; max: [number, number, number] };
  semantics: string[];
  semantic_colors: Record<string, [number, number, number]>;
  textures: string[];
  bones: BoneDef[];
  parts: PartRecord[];
}

export interface CameraState {
  yaw: number;
  pitch: number;
  dist: number;
  target: [number, number, number];
}

const VERT_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec3 aRgb;
layout(location = 3) in vec3 aSem;
layout(location = 4) in vec3 aInst;
layout(location = 5) in float aBone;
layout(location = 6) in float aTex;

uniform mat4 uViewProj;
uniform sampler2D uBoneTex;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vRgb;
out vec3 vSem;
out vec3 vInst;
out float vBone;
out float vTex;

void main() {
  int bi = int(aBone + 0.5);
  vec4 r0 = texelFetch(uBoneTex, ivec2(0, bi), 0);
  vec4 r1 = texelFetch(uBoneTex, ivec2(1, bi), 0);
  vec4 r2 = texelFetch(uBoneTex, ivec2(2, bi), 0);

  vec3 wp = vec3(
    dot(r0.xyz, aPos) + r0.w,
    dot(r1.xyz, aPos) + r1.w,
    dot(r2.xyz, aPos) + r2.w
  );
  vec3 wn = normalize(vec3(
    dot(r0.xyz, aNorm),
    dot(r1.xyz, aNorm),
    dot(r2.xyz, aNorm)
  ));

  vWorldPos = wp;
  vNormal = wn;
  vRgb = aRgb;
  vSem = aSem;
  vInst = aInst;
  vBone = aBone;
  vTex = aTex;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vRgb;
in vec3 vSem;
in vec3 vInst;
in float vBone;
in float vTex;

uniform int uLook;       // 0=rgb, 1=geometry, 2=semantic, 3=instance
uniform int uHighlight;  // 1=highlight moving bones (vBone > 0.5) in orange
uniform float uAlpha;
uniform vec3 uCamPos;

out vec4 fragColor;

// Exact analytic fwidth() box-filtered periodic pulse: zero moire on brick/panel textures
float filteredPulse(float x, float duty) {
  float w = max(fwidth(x), 1e-4);
  float a = x - 0.5 * w;
  float b = x + 0.5 * w;
  float ia = floor(a) * duty + min(fract(a), duty);
  float ib = floor(b) * duty + min(fract(b), duty);
  return clamp((ib - ia) / w, 0.0, 1.0);
}

// ACES Filmic tone mapping (Narkowicz 2015) matching map3d.ts
vec3 acesToneMap(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

// Subtle procedural triplanar surface grain at metric scale (analytic anti-aliased)
float microPattern(vec3 p, vec3 n, int tid) {
  vec3 w = abs(n);
  vec2 uv = (w.y > 0.65) ? p.xz : ((w.x > w.z) ? p.zy : p.xy);
  if (tid == 3 || tid == 4) {
    // Brick / glazed tile courses (zero-moire mortar lines)
    float row = floor(uv.y * 5.0);
    float mx = filteredPulse(uv.x * 2.5 + mod(row, 2.0) * 0.5, 0.06);
    float my = filteredPulse(uv.y * 5.0, 0.10);
    float mortar = max(mx, my);
    return mix(1.02, 0.84, mortar);
  }
  if (tid == 9 || tid == 10) {
    // Terracotta / slate roof ribs (frequency-attenuated by pixel footprint)
    float atten = 1.0 / (1.0 + fwidth(uv.x) * 16.0);
    float rib = (sin(uv.x * 24.0) * 0.06 + sin(uv.y * 12.0) * 0.04) * atten;
    return 0.98 + rib;
  }
  if (tid == 16 || tid == 17) {
    // Timber grain (frequency-attenuated)
    float atten = 1.0 / (1.0 + fwidth(uv.y) * 18.0);
    return 0.96 + 0.06 * atten * sin(uv.y * 28.0 + sin(uv.x * 6.0));
  }
  if (tid == 2 || tid == 5 || tid == 6 || tid == 7) {
    // Concrete / limestone panels
    float gx = filteredPulse(uv.x * 0.45, 0.025);
    float gy = filteredPulse(uv.y * 0.45, 0.025);
    return mix(1.01, 0.92, max(gx, gy));
  }
  // Subtle stucco / plaster variation
  float atten = 1.0 / (1.0 + (fwidth(uv.x) + fwidth(uv.y)) * 6.0);
  return 0.985 + 0.025 * atten * sin(uv.x * 9.0) * cos(uv.y * 9.0);
}

void main() {
  vec3 N = normalize(vNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vWorldPos);

  vec3 base = vRgb;
  if (uLook == 0) {
    base *= microPattern(vWorldPos, N, int(vTex + 0.5));
  } else if (uLook == 1) {
    base = vec3(0.92, 0.91, 0.88);
  } else if (uLook == 2) {
    base = vSem;
  } else {
    base = vInst;
  }

  bool isMoving = (vBone > 0.5);
  if (uHighlight == 1 && isMoving) {
    base = mix(base, vec3(0.94, 0.36, 0.08), 0.85);
  }

  // Crisp studio daylight rig: warm sun + cool sky hemisphere + ground bounce + rim
  vec3 sunDir = normalize(vec3(0.55, 0.82, 0.46));
  vec3 fillDir = normalize(vec3(-0.62, 0.35, -0.58));
  float ndl = max(dot(N, sunDir), 0.0);
  float fill = max(dot(N, fillDir), 0.0);
  float hemi = N.y * 0.5 + 0.5;
  vec3 skyCol = vec3(0.94, 0.97, 1.0);
  vec3 groundCol = vec3(0.76, 0.74, 0.70);
  vec3 ambient = mix(groundCol, skyCol, hemi) * 0.48;

  vec3 H = normalize(sunDir + V);
  float specPow = (uAlpha < 0.95) ? 48.0 : 18.0;
  float specAmt = (uAlpha < 0.95) ? 0.42 : 0.08;
  float spec = pow(max(dot(N, H), 0.0), specPow) * specAmt;

  // Soft height-based ground ambient occlusion + ACES filmic tone map
  float ao = clamp(0.84 + 0.16 * clamp(vWorldPos.y / 5.0, 0.0, 1.0), 0.82, 1.0);
  vec3 col = base * (ambient + vec3(1.12, 1.07, 0.98) * (ndl * 0.72) + vec3(0.76, 0.84, 0.94) * (fill * 0.22)) * ao;
  col += vec3(1.0, 0.99, 0.96) * spec;

  if (uAlpha < 0.95) {
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);
    col = mix(col, vec3(0.76, 0.88, 0.96), fresnel * 0.42);
  }

  fragColor = vec4(acesToneMap(col), uAlpha);
}
`;

// Cache fetched & decompressed payloads across tabs
const payloadCache = new Map<string, Promise<BldPayload>>();

export function loadBldPayload(url: string): Promise<BldPayload> {
  const hit = payloadCache.get(url);
  if (hit) return hit;
  const prom = (async () => {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
    if (url.split("?")[0]!.endsWith(".gz")) {
      const ds = new DecompressionStream("gzip");
      const stream = resp.body!.pipeThrough(ds);
      const text = await new Response(stream).text();
      return JSON.parse(text) as BldPayload;
    }
    return (await resp.json()) as BldPayload;
  })();
  payloadCache.set(url, prom);
  return prom;
}

function decodeBase64Bytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function hashInstanceColor(index: number): [number, number, number] {
  const h = (index * 0.61803398875) % 1;
  const s = 0.58;
  const v = 0.84;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  const m = i % 6;
  if (m === 0) return [v, t, p];
  if (m === 1) return [q, v, p];
  if (m === 2) return [p, v, t];
  if (m === 3) return [p, q, v];
  if (m === 4) return [t, p, v];
  return [v, p, q];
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

function mat4LookAt(eye: [number, number, number], target: [number, number, number]): Float32Array {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl;
  zy /= zl;
  zz /= zl;

  let xx = zz;
  let xy = 0;
  let xz = -zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl;
  xy /= xl;
  xz /= xl;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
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
        (a[0 * 4 + row] ?? 0) * (b[col * 4 + 0] ?? 0) +
        (a[1 * 4 + row] ?? 0) * (b[col * 4 + 1] ?? 0) +
        (a[2 * 4 + row] ?? 0) * (b[col * 4 + 2] ?? 0) +
        (a[3 * 4 + row] ?? 0) * (b[col * 4 + 3] ?? 0);
    }
  }
  return out;
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error("Failed to allocate WebGL shader");
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) ?? "unknown";
    gl.deleteShader(sh);
    throw new Error(`Shader error: ${log}`);
  }
  return sh;
}

interface DrawBatch {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  vertexCount: number;
}

export class BldViewer {
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private prog: WebGLProgram | null = null;
  private opaqueBatch: DrawBatch | null = null;
  private glassBatch: DrawBatch | null = null;
  private boneTex: WebGLTexture | null = null;
  private boneData: Float32Array = new Float32Array(12);
  private bones: BoneDef[] = [];
  private defaultCam: CameraState = { yaw: -0.62, pitch: 0.34, dist: 38, target: [0, 6, 0] };
  private cam: CameraState = { yaw: -0.62, pitch: 0.34, dist: 38, target: [0, 6, 0] };
  private look: LookMode = "rgb";
  private highlightMoving = false;
  private articulation = 0;
  private autoRotate = false;
  private playArticulation = false;
  private playPhase = 0;
  private rafId = 0;
  private lastTs = 0;
  private dirty = true;
  private disposed = false;
  private canvasW = 1;
  private canvasH = 1;
  private resizeObs: ResizeObserver | null = null;
  private onCameraChange?: (cam: CameraState) => void;
  private onArticulationChange?: (val: number) => void;

  private uViewProj: WebGLUniformLocation | null = null;
  private uBoneTex: WebGLUniformLocation | null = null;
  private uLook: WebGLUniformLocation | null = null;
  private uHighlight: WebGLUniformLocation | null = null;
  private uAlpha: WebGLUniformLocation | null = null;
  private uCamPos: WebGLUniformLocation | null = null;

  constructor(
    canvas: HTMLCanvasElement,
    opts?: {
      autoRotate?: boolean;
      onCameraChange?: (cam: CameraState) => void;
      onArticulationChange?: (val: number) => void;
    },
  ) {
    this.canvas = canvas;
    this.autoRotate = Boolean(opts?.autoRotate);
    this.onCameraChange = opts?.onCameraChange;
    this.onArticulationChange = opts?.onArticulationChange;

    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) return;
    this.gl = gl;

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Program link failed: ${gl.getProgramInfoLog(prog)}`);
    }
    this.prog = prog;
    this.uViewProj = gl.getUniformLocation(prog, "uViewProj");
    this.uBoneTex = gl.getUniformLocation(prog, "uBoneTex");
    this.uLook = gl.getUniformLocation(prog, "uLook");
    this.uHighlight = gl.getUniformLocation(prog, "uHighlight");
    this.uAlpha = gl.getUniformLocation(prog, "uAlpha");
    this.uCamPos = gl.getUniformLocation(prog, "uCamPos");

    this.boneTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.syncCanvasSize();
    this.resizeObs = new ResizeObserver(() => this.syncCanvasSize());
    this.resizeObs.observe(canvas);

    this.bindPointerEvents();
    this.startLoop();
  }

  private syncCanvasSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (w !== this.canvasW || h !== this.canvasH) {
      this.canvasW = w;
      this.canvasH = h;
      this.canvas.width = w;
      this.canvas.height = h;
      this.dirty = true;
    }
  }

  isSupported(): boolean {
    return this.gl !== null;
  }

  setLook(mode: LookMode): void {
    this.look = mode;
    this.dirty = true;
  }

  setHighlightMoving(on: boolean): void {
    this.highlightMoving = on;
    this.dirty = true;
  }

  setAutoRotate(on: boolean): void {
    this.autoRotate = on;
    this.dirty = true;
  }

  setPlayArticulation(on: boolean): void {
    this.playArticulation = on;
    this.dirty = true;
  }

  setArticulation(t: number): void {
    this.articulation = Math.max(0, Math.min(1, t));
    this.uploadBones();
    this.dirty = true;
  }

  resetCamera(): void {
    this.cam = {
      yaw: this.defaultCam.yaw,
      pitch: this.defaultCam.pitch,
      dist: this.defaultCam.dist,
      target: [...this.defaultCam.target] as [number, number, number],
    };
    this.dirty = true;
    this.onCameraChange?.(this.getCamera());
  }

  getCamera(): CameraState {
    return {
      yaw: this.cam.yaw,
      pitch: this.cam.pitch,
      dist: this.cam.dist,
      target: [...this.cam.target] as [number, number, number],
    };
  }

  applyCameraAngles(yaw: number, pitch: number, zoomRatio?: number): void {
    this.cam.yaw = yaw;
    this.cam.pitch = Math.max(-0.15, Math.min(1.45, pitch));
    if (zoomRatio !== undefined) {
      this.cam.dist = Math.max(3, this.defaultCam.dist * zoomRatio);
    }
    this.dirty = true;
  }

  loadPayload(payload: BldPayload, opts?: { preserveAngles?: boolean }): void {
    const gl = this.gl;
    if (!gl) return;
    this.freeBatches();

    this.bones = payload.bones;
    const opaqueFloats: number[] = [];
    const glassFloats: number[] = [];

    for (let pIdx = 0; pIdx < payload.parts.length; pIdx++) {
      const part = payload.parts[pIdx]!;
      const vb = decodeBase64Bytes(part.vb64);
      const qv = new Int16Array(vb.buffer, vb.byteOffset, part.nv * 3);
      const ib = decodeBase64Bytes(part.ib64);
      const indices =
        part.itype === "u16"
          ? new Uint16Array(ib.buffer, ib.byteOffset, part.nf * 3)
          : new Uint32Array(ib.buffer, ib.byteOffset, part.nf * 3);

      const [minx, miny, minz] = part.vmin;
      const sx = (part.vmax[0] - minx) / 65534;
      const sy = (part.vmax[1] - miny) / 65534;
      const sz = (part.vmax[2] - minz) / 65534;

      const verts = new Float32Array(part.nv * 3);
      for (let i = 0; i < part.nv; i++) {
        verts[i * 3] = minx + ((qv[i * 3] ?? 0) + 32767) * sx;
        verts[i * 3 + 1] = miny + ((qv[i * 3 + 1] ?? 0) + 32767) * sy;
        verts[i * 3 + 2] = minz + ((qv[i * 3 + 2] ?? 0) + 32767) * sz;
      }

      const rgb = part.rgb;
      const sem = payload.semantic_colors[part.sem] ?? [0.7, 0.7, 0.7];
      const inst = hashInstanceColor(pIdx + 1);
      const dst = part.glass ? glassFloats : opaqueFloats;

      for (let f = 0; f < part.nf; f++) {
        const i0 = indices[f * 3]! * 3;
        const i1 = indices[f * 3 + 1]! * 3;
        const i2 = indices[f * 3 + 2]! * 3;
        const x0 = verts[i0]!, y0 = verts[i0 + 1]!, z0 = verts[i0 + 2]!;
        const x1 = verts[i1]!, y1 = verts[i1 + 1]!, z1 = verts[i1 + 2]!;
        const x2 = verts[i2]!, y2 = verts[i2 + 1]!, z2 = verts[i2 + 2]!;

        const ux = x1 - x0, uy = y1 - y0, uz = z1 - z0;
        const vx = x2 - x0, vy = y2 - y0, vz = z2 - z0;
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl;
        ny /= nl;
        nz /= nl;

        // 17 floats per vertex: pos(3) norm(3) rgb(3) sem(3) inst(3) bone(1) tex(1)
        dst.push(
          x0, y0, z0, nx, ny, nz, rgb[0], rgb[1], rgb[2], sem[0], sem[1], sem[2], inst[0], inst[1], inst[2], part.bone, part.tex,
          x1, y1, z1, nx, ny, nz, rgb[0], rgb[1], rgb[2], sem[0], sem[1], sem[2], inst[0], inst[1], inst[2], part.bone, part.tex,
          x2, y2, z2, nx, ny, nz, rgb[0], rgb[1], rgb[2], sem[0], sem[1], sem[2], inst[0], inst[1], inst[2], part.bone, part.tex,
        );
      }
    }

    this.opaqueBatch = this.createBatch(opaqueFloats);
    this.glassBatch = this.createBatch(glassFloats);

    const bmin = payload.bounds.min;
    const bmax = payload.bounds.max;
    const cx = 0.5 * (bmin[0] + bmax[0]);
    const cy = 0.5 * (bmin[1] + bmax[1]);
    const cz = 0.5 * (bmin[2] + bmax[2]);
    const radius = Math.max(2.2, 0.5 * Math.hypot(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]));
    this.defaultCam = { yaw: -0.58, pitch: 0.34, dist: radius * 2.45, target: [cx, cy, cz] };
    if (opts?.preserveAngles) {
      this.cam = { yaw: this.cam.yaw, pitch: this.cam.pitch, dist: this.defaultCam.dist, target: [cx, cy, cz] };
    } else {
      this.resetCamera();
    }

    this.uploadBones();
    this.dirty = true;
  }

  private createBatch(floats: number[]): DrawBatch | null {
    const gl = this.gl;
    if (!gl || floats.length === 0) return null;
    const stride = 17 * 4;
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(floats), gl.STATIC_DRAW);

    const attrs: [number, number, number][] = [
      [0, 3, 0],
      [1, 3, 3 * 4],
      [2, 3, 6 * 4],
      [3, 3, 9 * 4],
      [4, 3, 12 * 4],
      [5, 1, 15 * 4],
      [6, 1, 16 * 4],
    ];
    for (const [loc, size, offset] of attrs) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
    }
    gl.bindVertexArray(null);
    return { vao, vbo, vertexCount: floats.length / 17 };
  }

  private uploadBones(): void {
    const gl = this.gl;
    if (!gl || !this.boneTex) return;
    const n = Math.max(1, this.bones.length);
    if (this.boneData.length !== n * 12) this.boneData = new Float32Array(n * 12);
    const t = this.articulation;

    for (let i = 0; i < n; i++) {
      const b = this.bones[i];
      const off = i * 12;
      if (!b || b.type === "fixed") {
        // Identity 3x4 affine rows
        this.boneData.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], off);
        continue;
      }
      const val = b.lower + (b.upper - b.lower) * t;
      const [ax, ay, az] = b.axis;
      const al = Math.hypot(ax, ay, az) || 1;
      const ux = ax / al, uy = ay / al, uz = az / al;

      if (b.type === "prismatic") {
        this.boneData.set([1, 0, 0, ux * val, 0, 1, 0, uy * val, 0, 0, 1, uz * val], off);
      } else {
        // Rodrigues rotation around b.origin
        const c = Math.cos(val);
        const s = Math.sin(val);
        const omc = 1 - c;
        const r00 = c + ux * ux * omc, r01 = ux * uy * omc - uz * s, r02 = ux * uz * omc + uy * s;
        const r10 = uy * ux * omc + uz * s, r11 = c + uy * uy * omc, r12 = uy * uz * omc - ux * s;
        const r20 = uz * ux * omc - uy * s, r21 = uz * uy * omc + ux * s, r22 = c + uz * uz * omc;
        const [ox, oy, oz] = b.origin;
        const tx = ox - (r00 * ox + r01 * oy + r02 * oz);
        const ty = oy - (r10 * ox + r11 * oy + r12 * oz);
        const tz = oz - (r20 * ox + r21 * oy + r22 * oz);
        this.boneData.set([r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz], off);
      }
    }

    gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    // width=3 (rows 0..2), height=n (bones), RGBA32F
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 3, n, 0, gl.RGBA, gl.FLOAT, this.boneData);
  }

  private bindPointerEvents(): void {
    let dragging = false;
    let panning = false;
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      panning = e.button === 2 || e.shiftKey;
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (panning) {
        const panScale = this.cam.dist * 0.0018;
        const rx = Math.cos(this.cam.yaw);
        const rz = -Math.sin(this.cam.yaw);
        this.cam.target[0] -= dx * rx * panScale;
        this.cam.target[2] -= dx * rz * panScale;
        this.cam.target[1] += dy * panScale;
      } else {
        this.cam.yaw -= dx * 0.0075;
        this.cam.pitch = Math.max(-0.12, Math.min(1.42, this.cam.pitch + dy * 0.007));
      }
      this.dirty = true;
      this.onCameraChange?.(this.getCamera());
    });
    const endDrag = () => {
      dragging = false;
      panning = false;
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        this.cam.dist = Math.max(2.0, Math.min(350.0, this.cam.dist * factor));
        this.dirty = true;
        this.onCameraChange?.(this.getCamera());
      },
      { passive: false },
    );
  }

  private startLoop(): void {
    const step = (ts: number) => {
      if (this.disposed) return;
      const dt = this.lastTs ? Math.min(0.05, (ts - this.lastTs) / 1000) : 0;
      this.lastTs = ts;
      if (this.autoRotate) {
        this.cam.yaw += dt * 0.38;
        this.dirty = true;
      }
      if (this.playArticulation) {
        this.playPhase += dt * 1.4;
        const val = 0.5 - 0.5 * Math.cos(this.playPhase);
        this.articulation = val;
        this.uploadBones();
        this.onArticulationChange?.(val);
        this.dirty = true;
      }
      if (this.dirty) {
        this.render();
        this.dirty = false;
      }
      this.rafId = requestAnimationFrame(step);
    };
    this.rafId = requestAnimationFrame(step);
  }

  private render(): void {
    const gl = this.gl;
    if (!gl || !this.prog) return;
    const w = this.canvasW;
    const h = this.canvasH;

    gl.viewport(0, 0, w, h);
    // Warm architectural paper backdrop matching teoyujie.org (#f7f7f5)
    gl.clearColor(0.969, 0.969, 0.961, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const cp = Math.cos(this.cam.pitch);
    const sp = Math.sin(this.cam.pitch);
    const eye: [number, number, number] = [
      this.cam.target[0] + this.cam.dist * cp * Math.sin(this.cam.yaw),
      this.cam.target[1] + this.cam.dist * sp,
      this.cam.target[2] + this.cam.dist * cp * Math.cos(this.cam.yaw),
    ];

    const proj = mat4Perspective((40 * Math.PI) / 180, w / h, Math.max(0.1, this.cam.dist * 0.01), this.cam.dist * 15);
    const view = mat4LookAt(eye, this.cam.target);
    const vp = mat4Mul(proj, view);

    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.uViewProj, false, vp);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    gl.uniform1i(this.uBoneTex, 0);
    const lookIdx = this.look === "rgb" ? 0 : this.look === "geometry" ? 1 : this.look === "semantic" ? 2 : 3;
    gl.uniform1i(this.uLook, lookIdx);
    gl.uniform1i(this.uHighlight, this.highlightMoving ? 1 : 0);
    gl.uniform3f(this.uCamPos, eye[0], eye[1], eye[2]);

    // Draw call 1: Opaque geometry
    if (this.opaqueBatch) {
      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.uniform1f(this.uAlpha, 1.0);
      gl.bindVertexArray(this.opaqueBatch.vao);
      gl.drawArrays(gl.TRIANGLES, 0, this.opaqueBatch.vertexCount);
    }

    // Draw call 2: Translucent glass geometry
    if (this.glassBatch) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.uniform1f(this.uAlpha, this.look === "rgb" ? 0.56 : 0.82);
      gl.bindVertexArray(this.glassBatch.vao);
      gl.drawArrays(gl.TRIANGLES, 0, this.glassBatch.vertexCount);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
  }

  private freeBatches(): void {
    const gl = this.gl;
    if (!gl) return;
    for (const b of [this.opaqueBatch, this.glassBatch]) {
      if (b) {
        gl.deleteVertexArray(b.vao);
        gl.deleteBuffer(b.vbo);
      }
    }
    this.opaqueBatch = null;
    this.glassBatch = null;
  }

  dispose(): void {
    this.disposed = true;
    this.resizeObs?.disconnect();
    cancelAnimationFrame(this.rafId);
    this.freeBatches();
    if (this.gl && this.boneTex) this.gl.deleteTexture(this.boneTex);
    if (this.gl && this.prog) this.gl.deleteProgram(this.prog);
  }
}
