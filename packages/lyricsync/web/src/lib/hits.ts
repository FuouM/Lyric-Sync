// packages/lyricsync/web/src/lib/hits.ts
// The hits of a mix for the wizard's tap tempo: beatsync's detector with the FFT of the spectrogram.
import { findHits as find } from "../../../../beatsync/src/hits.ts";
import type { Hit } from "../../../../beatsync/src/tap.ts";
import { createFft } from "./spectrogram.ts";

export type { Hit };

/** The hits of mono samples, in time order. Times are seconds. */
export function findHits(x: Float32Array, sampleRate: number): Hit[] {
  return find(x, sampleRate, (size) => {
    const fft = createFft(size);
    const re = new Float32Array(size);
    const im = new Float32Array(size);
    return { re, im, run: () => fft(re, im) };
  });
}
