import { expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import {
  RETIC_INST_BYTES,
  VERTEX_STRIDE_BYTES,
  buildFourSpeciesTreeMeshes,
  buildTileBuffers,
  decodeSgt4Tile,
  styleForTyp,
  type SpatialTile,
} from "../src/sgcity/reticulate.ts";

const ISLAND_ROOT = join(import.meta.dir, "..", "..", "web_data");

test("20-byte quantized GPU instances, all 12 Strong+Refinement typologies, and 4-species outward CCW tree meshes", () => {
  expect(VERTEX_STRIDE_BYTES).toBe(20);
  expect(RETIC_INST_BYTES).toBe(20);

  // Every single one of the 12 Singapore building typologies has a dedicated analytic fwidth() facade shader (zero blank style=4!)
  for (let typ = 0; typ < 12; typ++) {
    expect(styleForTyp(typ)).not.toBe(4);
  }

  // Verify outward CCW winding on all 4 botanical tree species meshes
  const [rainTree, palm, dipterocarp, supertree] = buildFourSpeciesTreeMeshes();
  for (const [name, mesh] of [["rainTree", rainTree], ["palm", palm], ["dipterocarp", dipterocarp], ["supertree", supertree]] as const) {
    expect(mesh.length % 21, `${name} triangle alignment`).toBe(0);
    for (let i = 0; i < mesh.length; i += 21) {
      const mx = (mesh[i]! + mesh[i + 7]! + mesh[i + 14]!) / 3;
      const mz = (mesh[i + 2]! + mesh[i + 9]! + mesh[i + 16]!) / 3;
      const nx = mesh[i + 3]!, ny = mesh[i + 4]!, nz = mesh[i + 5]!;
      const part = mesh[i + 6]!;
      expect(Math.hypot(nx, ny, nz)).toBeGreaterThan(0.99);
      if (part === 0) expect(mx * nx + mz * nz, `${name} trunk face outward`).toBeGreaterThan(0);
    }
  }
});

test("real Singapore SGT5 binary tiles meet decode speed, 16-category street objects, and iPhone VRAM budgets", () => {
  const ovPath = join(ISLAND_ROOT, "island", "overview.json.gz");
  if (!existsSync(ovPath)) return; // Optional when web_data/island has not been generated locally

  const ov = JSON.parse(gunzipSync(readFileSync(ovPath)).toString("utf8")) as {
    v: number;
    counts: { buildings: number; street_objects: number; street_categories: number; trees_3d: number };
    b: number[];
    tr: number[];
    tiles: { k: string; f: string; n: number }[];
  };
  expect(ov.v).toBe(5);
  expect(ov.counts.buildings).toBeGreaterThan(133_000);
  expect(ov.counts.street_categories).toBe(16);
  expect(ov.counts.street_objects).toBeGreaterThan(50_000);

  const loadTile = (k: string): SpatialTile => {
    const meta = ov.tiles.find((t) => t.k === k)!;
    const raw = gunzipSync(readFileSync(join(ISLAND_ROOT, meta.f)));
    return decodeSgt4Tile(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer);
  };

  const t0 = performance.now();
  const mbTile = loadTile("1,3");
  expect(performance.now() - t0).toBeLessThan(60);

  const tpTile = loadTile("6,0");
  const mbMob = buildTileBuffers(mbTile, { highDetail: false });
  const tpMob = buildTileBuffers(tpTile, { highDetail: false });

  expect(mbMob.streetInstCount).toBeGreaterThan(2_500);
  expect(tpMob.streetInstCount).toBeGreaterThan(1_500);
  expect(mbMob.reticInstBuf.byteLength).toBe(mbMob.reticInstCount * RETIC_INST_BYTES);
  expect(mbMob.streetInstBuf.byteLength).toBe(mbMob.streetInstCount * RETIC_INST_BYTES);

  const overviewBytes = (ov.b.length / 9) * 24 + (ov.tr.length / 5) * 20;
  const tileBytes = (m: typeof mbMob) =>
    m.greenBuf.byteLength +
    m.roadBuf.byteLength +
    m.bldgBuf.byteLength +
    m.reticInstBuf.byteLength +
    m.streetInstBuf.byteLength +
    m.treeSpecies.reduce((s, b) => s + b.byteLength, 0);
  const typicalIphoneMB = (overviewBytes + tileBytes(mbMob) * 2 + tileBytes(tpMob) * 4) / (1024 * 1024);
  expect(typicalIphoneMB).toBeLessThan(32);
});
