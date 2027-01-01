// packages/lyricsync/web/src/lib/hits.worker.ts
// Finds the hits of a mix off the main thread: one request, one reply (see NewSongWizard.tsx).
import { findHits, type Hit } from "./hits";

export interface HitsRequest {
  samples: Float32Array<ArrayBuffer>;
  sampleRate: number;
}

self.onmessage = (e: MessageEvent<HitsRequest>) => {
  const hits: Hit[] = findHits(e.data.samples, e.data.sampleRate);
  self.postMessage(hits);
};
