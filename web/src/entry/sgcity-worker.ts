// Same-origin Web Worker (/kit/sgcity-worker.js) for ultra-fast parallel Singapore tile
// streaming, SGT4 binary decoding, and L3-L5 architectural reticulation.
// Supports AbortController cancellation so rapid zoom/pan across the island never stalls on stale tiles.

import { buildTileBuffers, decodeSgt4Tile, type SpatialTile } from "../sgcity/reticulate.ts";

type WorkerMsg =
  | { type?: "load"; id: number; key: string; url: string; highDetail: boolean }
  | { type: "cancel"; id: number };

const active = new Map<number, AbortController>();

self.onmessage = async (ev: MessageEvent<WorkerMsg>) => {
  const msg = ev.data;
  if (msg.type === "cancel") {
    active.get(msg.id)?.abort();
    active.delete(msg.id);
    return;
  }

  const { id, key, url, highDetail } = msg;
  const ctrl = new AbortController();
  active.set(id, ctrl);
  try {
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
        id,
        key,
        ok: false,
        error: String(err),
      });
    }
  } finally {
    active.delete(id);
  }
};
