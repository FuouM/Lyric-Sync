// packages/lyricsync/web/src/lib/spectrogram.ts
// Mel spectrogram for the timeline (display only; the pitch model has its own in src/audio/spectrogram.ts). Pure code, no DOM: it runs in
// spectrogram.worker.ts.

export interface Spectrogram {
  /** Level by frame, then band (low to high): 0 = RANGE_DB or more below the loudest cell, 255 = the loudest cell. */
  data: Uint8Array;
  frames: number;
  bands: number;
  /** Frames per second; frame i covers [i, i + 1) / fps, centred on its middle. */
  fps: number;
}

export const SPECTROGRAM_FPS = 100;
export const SPECTROGRAM_BANDS = 128;
const MIN_HZ = 60;
const MAX_HZ = 11000;
const RANGE_DB = 65;
/** Voices and music fall off toward the treble; this lift keeps consonants visible next to the vowels. */
const TILT_DB_PER_OCTAVE = 3;

const mel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
const melToHz = (m: number) => 700 * (10 ** (m / 2595) - 1);
const MEL_LO = mel(MIN_HZ);
const MEL_HI = mel(MAX_HZ);

/** Height of `hz` on the spectrogram's frequency axis: 0 = bottom edge, 1 = top edge. */
export const spectrogramY = (hz: number): number => (mel(hz) - MEL_LO) / (MEL_HI - MEL_LO);

/** In-place radix-2 FFT of a fixed power-of-two size. */
export function createFft(n: number): (re: Float32Array, im: Float32Array) => void {
  const rev = new Uint32Array(n);
  for (let i = 1; i < n; i++) rev[i] = (rev[i >> 1]! >> 1) | (i & 1 ? n >> 1 : 0);
  const cos = Float32Array.from({ length: n / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / n));
  const sin = Float32Array.from({ length: n / 2 }, (_, i) => -Math.sin((2 * Math.PI * i) / n));
  return (re, im) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i]!;
      if (j <= i) continue;
      const r = re[i]!;
      re[i] = re[j]!;
      re[j] = r;
      const m = im[i]!;
      im[i] = im[j]!;
      im[j] = m;
    }
    for (let half = 1; half < n; half <<= 1) {
      const step = n / (half * 2);
      for (let start = 0; start < n; start += half * 2) {
        for (let k = 0; k < half; k++) {
          const wr = cos[k * step]!;
          const wi = sin[k * step]!;
          const a = start + k;
          const b = a + half;
          const tr = wr * re[b]! - wi * im[b]!;
          const ti = wr * im[b]! + wi * re[b]!;
          re[b] = re[a]! - tr;
          im[b] = im[a]! - ti;
          re[a] = re[a]! + tr;
          im[a] = im[a]! + ti;
        }
      }
    }
  };
}

/** Bin weights of every band: triangles between the neighbour bands' centres, at least one bin wide on each side, normalised to sum 1. */
function bandWeights(size: number, sampleRate: number): { from: number; weights: Float32Array }[] {
  const toBin = (m: number) => (melToHz(m) * size) / sampleRate;
  const step = (MEL_HI - MEL_LO) / SPECTROGRAM_BANDS;
  return Array.from({ length: SPECTROGRAM_BANDS }, (_, b) => {
    const m = MEL_LO + (b + 0.5) * step;
    const mid = toBin(m);
    const left = Math.max(1, mid - toBin(m - step));
    const right = Math.max(1, toBin(m + step) - mid);
    const from = Math.max(0, Math.ceil(mid - left));
    // Bands above the Nyquist frequency of a low sample rate stay empty.
    const to = Math.min(size / 2, Math.floor(mid + right));
    const weights = new Float32Array(Math.max(0, to - from + 1));
    let sum = 0;
    for (let k = 0; k < weights.length; k++) {
      const d = from + k - mid;
      weights[k] = Math.max(0, 1 - Math.abs(d) / (d < 0 ? left : right));
      sum += weights[k]!;
    }
    if (sum > 0) for (let k = 0; k < weights.length; k++) weights[k]! /= sum;
    return { from, weights };
  });
}

/** The spectrogram of mono samples. The window is about 43 ms (2048 samples at 44.1 and 48 kHz). */
export function computeSpectrogram(samples: Float32Array, sampleRate: number): Spectrogram {
  const size = 2 ** Math.round(Math.log2(sampleRate * 0.043));
  const fft = createFft(size);
  const window = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size));
  const filters = bandWeights(size, sampleRate);
  const step = (MEL_HI - MEL_LO) / SPECTROGRAM_BANDS;
  const tilt = filters.map((_, b) => TILT_DB_PER_OCTAVE * Math.log2(melToHz(MEL_LO + (b + 0.5) * step) / 1000));

  const bands = SPECTROGRAM_BANDS;
  const frames = Math.ceil((samples.length / sampleRate) * SPECTROGRAM_FPS);
  const db = new Float32Array(frames * bands);
  const re = new Float32Array(size);
  const im = new Float32Array(size);
  const power = new Float32Array(size / 2 + 1);
  let max = -Infinity;
  for (let f = 0; f < frames; f++) {
    const first = Math.round(((f + 0.5) * sampleRate) / SPECTROGRAM_FPS) - size / 2;
    for (let i = 0; i < size; i++) re[i] = (samples[first + i] ?? 0) * window[i]!;
    im.fill(0);
    fft(re, im);
    for (let k = 0; k < power.length; k++) power[k] = re[k]! * re[k]! + im[k]! * im[k]!;
    for (let b = 0; b < bands; b++) {
      const { from, weights } = filters[b]!;
      let p = 0;
      for (let k = 0; k < weights.length; k++) p += weights[k]! * power[from + k]!;
      const v = p > 0 ? 10 * Math.log10(p) + tilt[b]! : -Infinity;
      db[f * bands + b] = v;
      if (v > max) max = v;
    }
  }

  const data = new Uint8Array(frames * bands);
  // Silence (or a peak around -100 dBFS: only noise) stays empty.
  const floorDb = 20 * Math.log10(size / 4) - 100;
  if (max > floorDb) for (let i = 0; i < data.length; i++) data[i] = Math.max(0, Math.round((1 + (db[i]! - max) / RANGE_DB) * 255));
  return { data, frames, bands, fps: SPECTROGRAM_FPS };
}
