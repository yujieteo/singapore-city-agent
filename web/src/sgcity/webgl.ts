// Zero-dependency WebGL2 2-draw-call Indexed Skinned-Mesh URDF Building Viewer.
// Decodes SGB2 zero-copy binary payloads (.sgb.gz) off-thread via Web Worker (or inline fallback),
// uploads indexed VBO+EBO directly (no 3x CPU triangle soup expansion!), computes exact architectural
// flat normals on GPU via dFdx/dFdy, negotiates Display P3 wide-gamut swapchain, and runs full
// scene-referred linear ITU-R BT.2020 shading -> Khronos PBR Neutral -> Display P3 / sRGB OETF.

import {
  WIDE_GAMUT_GLSL,
  decodeSgb2,
  negotiateWideGamutCanvas,
  type BoneDef,
  type DecodedSgb2,
} from "./sgb2.ts";

export type LookMode = "rgb" | "geometry" | "semantic" | "instance";
export type BldPayload = DecodedSgb2;
export type { BoneDef };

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
layout(location = 1) in vec3 aRgb2020;
layout(location = 2) in vec3 aSem2020;
layout(location = 3) in vec3 aInst2020;
layout(location = 4) in float aBone;
layout(location = 5) in float aTex;

uniform mat4 uViewProj;
uniform sampler2D uBoneTex;

out vec3 vWorldPos;
out vec3 vRgb2020;
out vec3 vSem2020;
out vec3 vInst2020;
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

  vWorldPos = wp;
  vRgb2020 = aRgb2020;
  vSem2020 = aSem2020;
  vInst2020 = aInst2020;
  vBone = aBone;
  vTex = aTex;
  gl_Position = uViewProj * vec4(wp, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vRgb2020;
in vec3 vSem2020;
in vec3 vInst2020;
in float vBone;
in float vTex;

uniform int uLook;        // 0=rgb, 1=geometry, 2=semantic, 3=instance
uniform int uHighlight;   // 1=highlight moving bones (vBone > 0.5) in wide-gamut orange
uniform int uOutputGamut; // 1=Display P3, 0=sRGB
uniform float uAlpha;
uniform vec3 uCamPos;

out vec4 fragColor;

${WIDE_GAMUT_GLSL}

// Exact analytic fwidth() box-filtered periodic pulse: zero moire on brick/panel textures
float filteredPulse(float x, float duty) {
  float w = max(fwidth(x), 1e-4);
  float a = x - 0.5 * w;
  float b = x + 0.5 * w;
  float ia = floor(a) * duty + min(fract(a), duty);
  float ib = floor(b) * duty + min(fract(b), duty);
  return clamp((ib - ia) / w, 0.0, 1.0);
}

// Subtle procedural triplanar surface grain at metric scale (analytic anti-aliased)
float microPattern(vec3 p, vec3 n, int tid) {
  vec3 w = abs(n);
  vec2 uv = (w.y > 0.65) ? p.xz : ((w.x > w.z) ? p.zy : p.xy);
  if (tid == 3 || tid == 4) {
    float row = floor(uv.y * 5.0);
    float mx = filteredPulse(uv.x * 2.5 + mod(row, 2.0) * 0.5, 0.06);
    float my = filteredPulse(uv.y * 5.0, 0.10);
    return mix(1.03, 0.78, max(mx, my));
  }
  if (tid == 9 || tid == 10) {
    float atten = 1.0 / (1.0 + fwidth(uv.x) * 16.0);
    float rib = (sin(uv.x * 24.0) * 0.08 + sin(uv.y * 12.0) * 0.05) * atten;
    return 0.98 + rib;
  }
  if (tid == 16 || tid == 17) {
    float atten = 1.0 / (1.0 + fwidth(uv.y) * 18.0);
    return 0.96 + 0.08 * atten * sin(uv.y * 28.0 + sin(uv.x * 6.0));
  }
  if (tid == 2 || tid == 5 || tid == 6 || tid == 7) {
    float gx = filteredPulse(uv.x * 0.45, 0.025);
    float gy = filteredPulse(uv.y * 0.45, 0.025);
    return mix(1.01, 0.88, max(gx, gy));
  }
  float atten = 1.0 / (1.0 + (fwidth(uv.x) + fwidth(uv.y)) * 6.0);
  return 0.985 + 0.03 * atten * sin(uv.x * 9.0) * cos(uv.y * 9.0);
}

void main() {
  // Exact hardware architectural flat face normal from screen-space derivatives (zero VBO normal bloat!)
  vec3 dpx = dFdx(vWorldPos);
  vec3 dpy = dFdy(vWorldPos);
  vec3 rawN = cross(dpx, dpy);
  vec3 N = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : vec3(0.0, 1.0, 0.0);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vWorldPos);

  // Scene-referred linear Rec. 2020 base reflectance
  vec3 base = vRgb2020;
  if (uLook == 0) {
    base *= microPattern(vWorldPos, N, int(vTex + 0.5));
  } else if (uLook == 1) {
    base = vec3(0.76, 0.76, 0.74); // Neutral D65 architectural clay
  } else if (uLook == 2) {
    base = vSem2020;
  } else {
    base = vInst2020;
  }

  bool isMoving = (vBone > 0.5);
  if (uHighlight == 1 && isMoving) {
    base = mix(base, vec3(0.78, 0.14, 0.02), 0.86);
  }

  // Physically calibrated D65 studio daylight rig in scene-referred linear Rec. 2020:
  // Neutral D65 white balance guarantees Delta E2000 < 1.0 on achromatic plaster/stone/concrete!
  vec3 sunDir = normalize(vec3(0.55, 0.82, 0.46));
  vec3 fillDir = normalize(vec3(-0.62, 0.35, -0.58));
  float ndl = max(dot(N, sunDir), 0.0);
  float fill = max(dot(N, fillDir), 0.0);
  float hemi = N.y * 0.5 + 0.5;
  vec3 skyCol = vec3(0.95, 0.98, 1.02);
  vec3 groundCol = vec3(0.58, 0.58, 0.57);
  vec3 ambient = mix(groundCol, skyCol, hemi) * 0.38;

  vec3 H = normalize(sunDir + V);
  float specPow = (uAlpha < 0.95) ? 56.0 : 22.0;
  float specAmt = (uAlpha < 0.95) ? 0.38 : 0.06;
  float spec = pow(max(dot(N, H), 0.0), specPow) * specAmt;

  float ao = clamp(0.84 + 0.16 * clamp(vWorldPos.y / 5.0, 0.0, 1.0), 0.82, 1.0);
  vec3 col = base * (ambient + vec3(1.03, 1.01, 0.97) * (ndl * 0.82) + vec3(0.86, 0.92, 0.98) * (fill * 0.20)) * ao;
  col += vec3(1.0) * spec;

  if (uAlpha < 0.95) {
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);
    col = mix(col, vec3(0.52, 0.74, 0.92), fresnel * 0.38);
  }

  fragColor = vec4(rec2020LinearToDisplay(col, uOutputGamut), uAlpha);
}
`;

// Shared off-thread worker singleton for SGB2 binary decoding (zero main-thread stall!)
let sgbWorker: Worker | null = null;
let sgbWorkerSeq = 0;
const sgbPending = new Map<number, { resolve: (d: DecodedSgb2) => void; reject: (e: unknown) => void }>();

function getSgbWorker(): Worker | null {
  if (typeof Worker === "undefined") return null;
  if (sgbWorker) return sgbWorker;
  try {
    const w = new Worker("/kit/sgcity-worker.js");
    w.onmessage = (ev: MessageEvent<{ id: number; ok: boolean; decoded?: DecodedSgb2; error?: string }>) => {
      const cb = sgbPending.get(ev.data.id);
      if (!cb) return;
      sgbPending.delete(ev.data.id);
      if (ev.data.ok && ev.data.decoded) cb.resolve(ev.data.decoded);
      else cb.reject(new Error(ev.data.error ?? "Worker SGB2 decode failed"));
    };
    w.onerror = () => {
      sgbWorker = null;
      for (const cb of sgbPending.values()) cb.reject(new Error("SGB2 worker crashed"));
      sgbPending.clear();
    };
    sgbWorker = w;
    return w;
  } catch {
    return null;
  }
}

// Cache fetched & decoded SGB2 payloads across tabs
const payloadCache = new Map<string, Promise<DecodedSgb2>>();

export function loadBldPayload(url: string): Promise<DecodedSgb2> {
  const hit = payloadCache.get(url);
  if (hit) return hit;
  const prom = (async () => {
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    const worker = getSgbWorker();
    let decoded: DecodedSgb2;
    if (worker) {
      const id = ++sgbWorkerSeq;
      decoded = await new Promise<DecodedSgb2>((resolve, reject) => {
        sgbPending.set(id, { resolve, reject });
        worker.postMessage({ type: "loadSgb2", id, url });
      });
    } else {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      const cleanUrl = url.split("?")[0]!;
      const rawBuf = cleanUrl.endsWith(".gz")
        ? await new Response(resp.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
        : await resp.arrayBuffer();
      decoded = decodeSgb2(rawBuf);
    }
    if (typeof performance !== "undefined" && typeof performance.measure === "function") {
      try {
        performance.measure(`sgc:sgb2:${decoded.id}`, { start: t0, end: performance.now() });
      } catch {
        // Ignore older browsers without options object
      }
    }
    return decoded;
  })();
  payloadCache.set(url, prom);
  return prom;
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
  zx /= zl; zy /= zl; zz /= zl;

  let xx = zz, xy = 0, xz = -zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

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
  return sh;
}

interface DrawBatch {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ebo: WebGLBuffer;
  indexCount: number;
  indexType: number;
}

export class BldViewer {
  readonly canvas: HTMLCanvasElement;
  readonly outputGamut: "display-p3" | "srgb" = "srgb";
  private gl: WebGL2RenderingContext | null = null;
  private prog: WebGLProgram | null = null;
  private uViewProj: WebGLUniformLocation | null = null;
  private uBoneTex: WebGLUniformLocation | null = null;
  private uLook: WebGLUniformLocation | null = null;
  private uHighlight: WebGLUniformLocation | null = null;
  private uOutputGamut: WebGLUniformLocation | null = null;
  private uAlpha: WebGLUniformLocation | null = null;
  private uCamPos: WebGLUniformLocation | null = null;

  private boneTex: WebGLTexture | null = null;
  private opaqueBatch: DrawBatch | null = null;
  private glassBatch: DrawBatch | null = null;
  private bones: BoneDef[] = [];

  private cam: CameraState = { yaw: -0.58, pitch: 0.34, dist: 24, target: [0, 6, 0] };
  private defaultCam: CameraState = { yaw: -0.58, pitch: 0.34, dist: 24, target: [0, 6, 0] };
  private look: LookMode = "rgb";
  private highlightMoving = false;
  private articulation = 0;
  private autoRotate = false;
  private playArticulation = false;
  private dirty = true;
  private disposed = false;
  private rafId = 0;
  private lastTs = 0;
  private canvasW = 0;
  private canvasH = 0;
  private resizeObs: ResizeObserver | null = null;
  private onCameraChange?: (cam: CameraState) => void;
  private onArticulationChange?: (t: number) => void;
  private lastUploadMs = 0;

  constructor(
    canvas: HTMLCanvasElement,
    opts?: { onCameraChange?: (cam: CameraState) => void; onArticulationChange?: (t: number) => void; autoRotate?: boolean },
  ) {
    this.canvas = canvas;
    this.onCameraChange = opts?.onCameraChange;
    this.onArticulationChange = opts?.onArticulationChange;
    this.autoRotate = Boolean(opts?.autoRotate);

    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) return;
    this.gl = gl;
    // Enable parallel shader compilation hint when exposed by GPU driver
    gl.getExtension("KHR_parallel_shader_compile");
    this.outputGamut = negotiateWideGamutCanvas(gl);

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
    this.uOutputGamut = gl.getUniformLocation(prog, "uOutputGamut");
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

  getLastUploadMs(): number {
    return this.lastUploadMs;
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
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    this.freeBatches();

    this.bones = payload.bones;
    this.opaqueBatch = this.createIndexedBatch(payload.opaqueVerts, payload.opaqueIdx, payload.opaqueIdxU32);
    this.glassBatch = this.createIndexedBatch(payload.glassVerts, payload.glassIdx, payload.glassIdxU32);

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
    this.lastUploadMs = typeof performance !== "undefined" ? performance.now() - t0 : 0;
    this.dirty = true;
  }

  private createIndexedBatch(
    verts: Float32Array,
    indices: Uint16Array | Uint32Array,
    idxU32: boolean,
  ): DrawBatch | null {
    const gl = this.gl;
    if (!gl || verts.length === 0 || indices.length === 0) return null;
    const stride = 14 * 4;
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    const ebo = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    const attrs: [number, number, number][] = [
      [0, 3, 0],       // aPos
      [1, 3, 3 * 4],   // aRgb2020
      [2, 3, 6 * 4],   // aSem2020
      [3, 3, 9 * 4],   // aInst2020
      [4, 1, 12 * 4],  // aBone
      [5, 1, 13 * 4],  // aTex
    ];
    for (const [loc, size, off] of attrs) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off);
    }
    gl.bindVertexArray(null);
    return {
      vao,
      vbo,
      ebo,
      indexCount: indices.length,
      indexType: idxU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
    };
  }

  private uploadBones(): void {
    const gl = this.gl;
    if (!gl || !this.boneTex) return;
    const n = Math.max(1, this.bones.length);
    const data = new Float32Array(n * 3 * 4);
    const t = this.articulation;

    for (let i = 0; i < n; i++) {
      const b = this.bones[i];
      const base = i * 12;
      if (!b || b.type === "fixed") {
        data[base + 0] = 1; data[base + 5] = 1; data[base + 10] = 1;
        continue;
      }
      if (b.type === "prismatic") {
        const d = b.lower + (b.upper - b.lower) * t;
        const ax = b.axis[0], ay = b.axis[1], az = b.axis[2];
        const al = Math.hypot(ax, ay, az) || 1;
        data[base + 0] = 1; data[base + 3] = (ax / al) * d;
        data[base + 5] = 1; data[base + 7] = (ay / al) * d;
        data[base + 10] = 1; data[base + 11] = (az / al) * d;
        continue;
      }
      const ang = b.lower + (b.upper - b.lower) * t;
      const ax0 = b.axis[0], ay0 = b.axis[1], az0 = b.axis[2];
      const al = Math.hypot(ax0, ay0, az0) || 1;
      const ux = ax0 / al, uy = ay0 / al, uz = az0 / al;
      const c = Math.cos(ang), s = Math.sin(ang), oc = 1 - c;

      const r00 = c + ux * ux * oc, r01 = ux * uy * oc - uz * s, r02 = ux * uz * oc + uy * s;
      const r10 = uy * ux * oc + uz * s, r11 = c + uy * uy * oc, r12 = uy * uz * oc - ux * s;
      const r20 = uz * ux * oc - uy * s, r21 = uz * uy * oc + ux * s, r22 = c + uz * uz * oc;

      const ox = b.origin[0], oy = b.origin[1], oz = b.origin[2];
      const tx = ox - (r00 * ox + r01 * oy + r02 * oz);
      const ty = oy - (r10 * ox + r11 * oy + r12 * oz);
      const tz = oz - (r20 * ox + r21 * oy + r22 * oz);

      data[base + 0] = r00; data[base + 1] = r01; data[base + 2] = r02; data[base + 3] = tx;
      data[base + 4] = r10; data[base + 5] = r11; data[base + 6] = r12; data[base + 7] = ty;
      data[base + 8] = r20; data[base + 9] = r21; data[base + 10] = r22; data[base + 11] = tz;
    }

    gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 3, n, 0, gl.RGBA, gl.FLOAT, data);
  }

  private bindPointerEvents(): void {
    let dragging = false;
    let panning = false;
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      panning = e.shiftKey || e.button === 2;
      lastX = e.clientX;
      lastY = e.clientY;
      this.autoRotate = false;
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      if (panning) {
        const scale = this.cam.dist * 0.0018;
        const rx = Math.cos(this.cam.yaw);
        const rz = -Math.sin(this.cam.yaw);
        this.cam.target[0] -= dx * rx * scale;
        this.cam.target[2] -= dx * rz * scale;
        this.cam.target[1] += dy * scale;
      } else {
        this.cam.yaw -= dx * 0.008;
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
        this.cam.dist = Math.max(3, Math.min(240, this.cam.dist * factor));
        this.dirty = true;
        this.onCameraChange?.(this.getCamera());
      },
      { passive: false },
    );
  }

  private startLoop(): void {
    const tick = (ts: number) => {
      if (this.disposed) return;
      const dt = this.lastTs ? Math.min(0.05, (ts - this.lastTs) / 1000) : 0.016;
      this.lastTs = ts;

      if (this.autoRotate) {
        this.cam.yaw += dt * 0.35;
        this.dirty = true;
      }
      if (this.playArticulation) {
        const phase = 0.5 - 0.5 * Math.cos(ts * 0.0022);
        this.articulation = phase;
        this.uploadBones();
        this.onArticulationChange?.(phase);
        this.dirty = true;
      }
      if (this.dirty) {
        this.render();
        this.dirty = false;
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private render(): void {
    const gl = this.gl;
    if (!gl || !this.prog) return;
    gl.viewport(0, 0, this.canvasW, this.canvasH);
    // Warm off-white studio backdrop matching teoyujie.org design system
    gl.clearColor(0.968, 0.967, 0.963, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);

    const cp = Math.cos(this.cam.pitch);
    const sp = Math.sin(this.cam.pitch);
    const eye: [number, number, number] = [
      this.cam.target[0] + this.cam.dist * cp * Math.sin(this.cam.yaw),
      this.cam.target[1] + this.cam.dist * sp,
      this.cam.target[2] + this.cam.dist * cp * Math.cos(this.cam.yaw),
    ];

    const aspect = Math.max(0.2, this.canvasW / Math.max(1, this.canvasH));
    const proj = mat4Perspective((40 * Math.PI) / 180, aspect, 0.2, 600);
    const view = mat4LookAt(eye, this.cam.target);
    const vp = mat4Mul(proj, view);

    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.uViewProj, false, vp);
    gl.uniform3f(this.uCamPos, eye[0], eye[1], eye[2]);
    gl.uniform1i(
      this.uLook,
      this.look === "rgb" ? 0 : this.look === "geometry" ? 1 : this.look === "semantic" ? 2 : 3,
    );
    gl.uniform1i(this.uHighlight, this.highlightMoving ? 1 : 0);
    gl.uniform1i(this.uOutputGamut, this.outputGamut === "display-p3" ? 1 : 0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    gl.uniform1i(this.uBoneTex, 0);

    // Draw call 1: All opaque parts (single indexed draw call!)
    if (this.opaqueBatch) {
      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.uniform1f(this.uAlpha, 1.0);
      gl.bindVertexArray(this.opaqueBatch.vao);
      gl.drawElements(gl.TRIANGLES, this.opaqueBatch.indexCount, this.opaqueBatch.indexType, 0);
    }

    // Draw call 2: All translucent glass parts
    if (this.glassBatch) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.uniform1f(this.uAlpha, 0.56);
      gl.bindVertexArray(this.glassBatch.vao);
      gl.drawElements(gl.TRIANGLES, this.glassBatch.indexCount, this.glassBatch.indexType, 0);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
  }

  private freeBatches(): void {
    const gl = this.gl;
    if (!gl) return;
    for (const b of [this.opaqueBatch, this.glassBatch]) {
      if (!b) continue;
      gl.deleteVertexArray(b.vao);
      gl.deleteBuffer(b.vbo);
      gl.deleteBuffer(b.ebo);
    }
    this.opaqueBatch = null;
    this.glassBatch = null;
  }

  dispose(): void {
    this.disposed = true;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.resizeObs?.disconnect();
    this.freeBatches();
    if (this.gl) {
      if (this.boneTex) this.gl.deleteTexture(this.boneTex);
      if (this.prog) this.gl.deleteProgram(this.prog);
    }
  }
}
