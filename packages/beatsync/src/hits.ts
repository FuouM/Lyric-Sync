// packages/beatsync/src/hits.ts
// Where notes and drum hits start in a full mix, for taps (tap.ts puts them on the hits). A drum under a loud chord hardly changes the
// level, so this looks for new energy in any part of the spectrum (spectral flux), not for a louder sum.
// Shared with Probable Audio Editor: no imports but the type, and each app brings its own FFT.
import type { Hit } from './tap.ts';

/** An FFT with its own buffers: `run` transforms `re` and `im` in place. */
export interface Transform {
  re: Float32Array | Float64Array;
  im: Float32Array | Float64Array;
  run(): void;
}

const HOP_S = 0.005;

/** The hits of mono samples in time order, in seconds. `createFft` makes an FFT of a power of two (1024 at 44.1 and 48 kHz). */
export function findHits(x: Float32Array, sampleRate: number, createFft: (size: number) => Transform): Hit[] {
  const size = 2 ** Math.round(Math.log2(sampleRate * 0.0213));
  const bins = size / 2;
  const { re, im, run } = createFft(size);
  const window = Float64Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size));
  /** Low bins are few, so a kick counts as much as a cymbal. */
  const weight = Float32Array.from({ length: bins }, (_, k) => 1 / Math.sqrt(k + 1));
  const hop = Math.max(1, Math.round(sampleRate * HOP_S));
  const columns = Math.ceil(x.length / hop) + 1; // column c is centred on sample c * hop
  const flux = new Float32Array(columns);
  // Each column is compared with the one two back, which overlaps it less.
  const past = [new Float32Array(bins), new Float32Array(bins)];
  for (let c = 0; c < columns; c++) {
    const from = c * hop - bins;
    for (let i = 0; i < size; i++) re[i] = (x[from + i] ?? 0) * window[i]!;
    im.fill(0);
    run();
    const old = past[c % 2]!;
    let sum = 0;
    for (let k = 1; k < bins; k++) {
      const level = Math.log1p((400 * Math.hypot(re[k]!, im[k]!)) / size);
      if (level > old[k]!) sum += (level - old[k]!) * weight[k]!;
      old[k] = level;
    }
    flux[c] = c < 2 ? 0 : sum;
  }

  const near = Math.round(0.03 / HOP_S);
  const around = Math.round(0.4 / HOP_S);
  const total = new Float64Array(columns + 1);
  for (let c = 0; c < columns; c++) total[c + 1] = total[c]! + flux[c]!;
  const found: Hit[] = [];
  for (let c = 1; c < columns - 1; c++) {
    const v = flux[c]!;
    if (v < 0.5) continue;
    const a = Math.max(0, c - around);
    const b = Math.min(columns, c + around);
    if (v < ((total[b]! - total[a]!) / (b - a)) * 1.6) continue;
    let peak = true;
    for (let i = Math.max(0, c - near); peak && i <= Math.min(columns - 1, c + near); i++) peak = i < c ? flux[i]! < v : flux[i]! <= v;
    if (!peak) continue;
    // The top of the parabola through the peak and its neighbours
    const l = flux[c - 1]!;
    const r = flux[c + 1]!;
    const bend = l - 2 * v + r;
    const at = c + (bend < 0 ? (0.5 * (l - r)) / bend : 0);
    found.push({ at: Math.max(0, (at * hop) / sampleRate), strength: v });
  }

  // Quiet parts of a song have strong beats too: strength is relative to the hits within 2 s. Below 0.1 it is noise and vibrato.
  let lo = 0;
  let hi = 0;
  return found
    .map(({ at, strength }) => {
      while (found[lo]!.at < at - 2) lo++;
      while (hi < found.length && found[hi]!.at <= at + 2) hi++;
      let top = 0;
      for (let i = lo; i < hi; i++) top = Math.max(top, found[i]!.strength);
      return { at, strength: strength / top };
    })
    .filter((h) => h.strength >= 0.1);
}
