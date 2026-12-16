// Same-origin Web Worker (/kit/sgcity-worker.js) for ultra-fast parallel Singapore tile
// streaming (SGT5 binary decoding + L3-L5 reticulation) AND off-thread SGB2 Hero URDF
// binary decoding (zero-copy transferable indexed VBO + EBO + linear Rec. 2020 colors!).
// Supports AbortController cancellation so rapid zoom/pan never stalls on stale tiles.

import { buildTileBuffers, decodeSgt4Tile, type SpatialTile } from "../sgcity/reticulate.ts";
import { buildHeroSgb2IndexedBuffers, decodeSgb2 } from "../sgcity/sgb2.ts";

type WorkerMsg =
  | { type?: "load"; id: number; key: string; url: string; highDetail: boolean }
  | { type: "loadHero"; id: number; heroId: string; url: string; scaleXZ: number; scaleY: number; yawDeg: number }
  | { type: "loadSgb2"; id: number; url: string }
  | { type: "cancel"; id: number };

const active = new Map<number, AbortController>();

async function fetchDecompressedArrayBuffer(url: string, signal: AbortSignal): Promise<ArrayBuffer> {
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const cleanUrl = url.split("?")[0]!;
  if (cleanUrl.endsWith(".gz")) {
    const ds = new DecompressionStream("gzip");
    return await new Response(resp.body!.pipeThrough(ds)).arrayBuffer();
  }
  return await resp.arrayBuffer();
}

self.onmessage = async (ev: MessageEvent<WorkerMsg>) => {
  const msg = ev.data;
  if (msg.type === "cancel") {
    active.get(msg.id)?.abort();
    active.delete(msg.id);
    return;
  }

  const ctrl = new AbortController();
  active.set(msg.id, ctrl);
  try {
    if (msg.type === "loadHero") {
      const rawBuf = await fetchDecompressedArrayBuffer(msg.url, ctrl.signal);
      if (ctrl.signal.aborted) return;
      const hero = buildHeroSgb2IndexedBuffers(rawBuf, msg.scaleXZ, msg.scaleY, msg.yawDeg);
      if (ctrl.signal.aborted) return;
      (self as unknown as { postMessage: (m: unknown, t: Transferable[]) => void }).postMessage(
        { id: msg.id, type: "hero", heroId: msg.heroId, ok: true, hero },
        [hero.vertBuf, hero.idxBuf],
      );
      return;
    }

    if (msg.type === "loadSgb2") {
      const rawBuf = await fetchDecompressedArrayBuffer(msg.url, ctrl.signal);
      if (ctrl.signal.aborted) return;
      const decoded = decodeSgb2(rawBuf);
      if (ctrl.signal.aborted) return;
      const transfers: Transferable[] = [
        decoded.opaqueVerts.buffer,
        decoded.opaqueIdx.buffer,
        decoded.glassVerts.buffer,
        decoded.glassIdx.buffer,
      ];
      (self as unknown as { postMessage: (m: unknown, t: Transferable[]) => void }).postMessage(
        { id: msg.id, type: "sgb2", ok: true, decoded },
        transfers,
      );
      return;
    }

    const { id, key, url, highDetail } = msg;
    const resp = await fetch(url, { signal: ctrl.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

    let data: SpatialTile;
    const cleanUrl = url.split("?")[0]!;
    if (cleanUrl.endsWith(".sgt.gz")) {
      const ds = new DecompressionStream("gzip");
      const rawBuf = await new Response(resp.body!.pipeThrough(ds)).arrayBuffer();
      data = decodeSgt4Tile(rawBuf);
    } else if (cleanUrl.endsWith(".json.gz")) {
      const ds = new DecompressionStream("gzip");
      const text = await new Response(resp.body!.pipeThrough(ds)).text();
      data = JSON.parse(text) as SpatialTile;
    } else {
      data = (await resp.json()) as SpatialTile;
    }

    if (ctrl.signal.aborted) return;
    const built = buildTileBuffers(data, { highDetail });
    if (ctrl.signal.aborted) return;

    const transfers: Transferable[] = [
      built.greenBuf,
      built.roadBuf,
      built.bldgBuf,
      built.reticInstBuf,
      built.streetInstBuf,
      built.treeSpecies[0],
      built.treeSpecies[1],
      built.treeSpecies[2],
      built.treeSpecies[3],
    ];
    (self as unknown as { postMessage: (m: unknown, t: Transferable[]) => void }).postMessage(
      { id, key, ok: true, built },
      transfers,
    );
  } catch (err) {
    if (!ctrl.signal.aborted) {
      (self as unknown as { postMessage: (m: unknown) => void }).postMessage({
        id: msg.id,
        ok: false,
        error: String(err),
      });
    }
  } finally {
    active.delete(msg.id);
  }
};
