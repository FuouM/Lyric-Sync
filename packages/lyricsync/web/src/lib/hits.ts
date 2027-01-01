// packages/lyricsync/web/src/lib/hits.ts
// Where notes and drum hits start in a full mix, for the wizard's tap tempo (tap-tempo.ts puts the taps on them). A drum under a loud
// chord hardly changes the level, so this looks for new energy in any part of the spectrum (spectral flux), not for a louder sum.
import { createFft } from "./spectrogram.ts";

/** The start of a note or a drum hit: seconds, and its strength (1 = the strongest hit within 2 s). */
export interface Hit {
  at: number;
  strength: number;
}

const SIZE = 1024;
const BINS = SIZE / 2;
const fft = createFft(SIZE);
const HOP_S = 0.005;
const WINDOW = Float32Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));
/** Low bins are few, so a kick counts as much as a cymbal. */
const WEIGHT = Float32Array.from({ length: BINS }, (_, k) => 1 / Math.sqrt(k + 1));

/** The hits of mono samples at 44.1 or 48 kHz, in time order. */
export function findHits(x: Float32Array, sampleRate: number): Hit[] {
  const hop = Math.round(sampleRate * HOP_S);
  const columns = Math.ceil(x.length / hop) + 1; // column c is centred on sample c * hop
  const re = new Float32Array(SIZE);
  const im = new Float32Array(SIZE);
  const flux = new Float32Array(columns);
  // Each column is compared with the one two back, which overlaps it less.
  const past = [new Float32Array(BINS), new Float32Array(BINS)];
  for (let c = 0; c < columns; c++) {
    const from = c * hop - BINS;
    for (let i = 0; i < SIZE; i++) re[i] = (x[from + i] ?? 0) * WINDOW[i]!;
    im.fill(0);
    fft(re, im);
    const old = past[c % 2]!;
    let sum = 0;
    for (let k = 1; k < BINS; k++) {
      const level = Math.log1p((400 * Math.hypot(re[k]!, im[k]!)) / SIZE);
      if (level > old[k]!) sum += (level - old[k]!) * WEIGHT[k]!;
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
