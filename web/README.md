# WebGL2 Full-Island Singapore 3D Engine & Mobile-TBDR Optimizations (`web/`)

Zero-dependency TypeScript + WebGL2 engine powering [teoyujie.org/singapore-city-agent/](https://teoyujie.org/singapore-city-agent/) across desktop browsers and iPhone Safari.

## Source Files

- `src/sgcity/reticulate.ts` — Pure zero-DOM `SGT5` binary tile decoder, 20-byte quantized tile-mesh writer (`CompactVertBuf`), 20-byte quantized GPU-instance writer (`ReticInstBuf`), full Strong+Refinement L3–L5 reticulator across all 12 Singapore building typologies, road-aligned multi-part 3D builder for all 16 Singapore street-object categories, and 4-species outward-CCW 3D tropical tree meshes.
- `src/entry/sgcity-worker.ts` — Same-origin CSP-compliant Web Worker with `AbortController` stale-fetch cancellation and zero-copy `ArrayBuffer` transfer.
- `src/sgcity/map3d.ts` — Full-island WebGL2 renderer: painter's-order zero-z-fight basemap (`DEPTH_TEST` OFF + ground depth primer at `y=0`), indexed 20-vertex / 30-`Uint8`-index unit cube EBO (`-33.3%` vertex invocations), adaptive `175 m` street-zoom hardware `sampler2DShadow` 4-tap PCF shadow cascade with stationary caching, front-to-back TBDR Early-Z tile sorting, 4 km frustum-culled GPU macro-chunks, parallel Web Worker pool with `t=0 ms` destination prefetch, 6 analytic `fwidth()` anti-aliased facade shaders, collision-culled multi-tier 3D labels, and native iPhone Safari 2-finger pinch/twist/tilt controls.
- `src/sgcity/webgl.ts` — Skinned articulated URDF landmark viewer (`RGBA32F` bone-matrix texture, ACES tone mapping, analytic `fwidth()` shading).
- `src/entry/sgcity.ts` — Full interactive UI shell (island map, articulated landmark inspector, 3-way Gemini model comparison, 8-step pipeline, 6-level hierarchy explorer, 10 evolved skills, and 16 street objects).

## Key Performance Budgets (iPhone Safari)

- **20 B/vertex** tile-local `Int16` meshes (`0.05 m` quantum)
- **20 B/instance** tile-local `Int16` pos + `Uint16` size (`0.01 m` quantum) GPU-instanced architectural trim & street-object kits (`-37.5%` VRAM vs 32 B float instances)
- **24 B/instance** overview buildings (`3.8 MB` for all 134,489 Singapore buildings + 50k overview trees)
- **Typical 6-tile iPhone Safari GPU VRAM:** `~30.0 MB` (`< 32 MB` enforced by `tests/reticulate.test.ts`)
- **`SGT5` binary decode:** `3–5 ms` per 2 km tile off-thread (`8.25 MB` gzipped across all 240 tiles)

## Run Tests, Typecheck & Build

```bash
cd web
bun test
bun run typecheck
bun run build
```
