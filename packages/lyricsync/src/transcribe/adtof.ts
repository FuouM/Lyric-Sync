// src/transcribe/adtof.ts
// The hits of a drum stem with ADTOF (https://github.com/MZehren/ADTOF, weights CC BY-NC-SA 4.0): how likely each of five drums is hit in
// every 10 ms. A port of the spectrogram and the peak picking of its PyTorch version (https://github.com/xavriley/ADTOF-pytorch);
// scripts/transcribe/export_adtof.py exports the network. drums.ts turns the hits into the part.
import * as ort from 'onnxruntime-node';
import { modelFile } from '../paths.ts';
import { LEVELS_SIZE as SIZE, spectrumLevels } from './fft.ts';

export const ADTOF_SAMPLE_RATE = 44100;
/** The drums of the network, in the order of its outputs. It does not tell a crash from a ride: both are `cymbal`. */
export const ADTOF_DRUMS = ['kick', 'snare', 'tom', 'hat', 'cymbal'] as const;
export type AdtofDrum = (typeof ADTOF_DRUMS)[number];
export interface AdtofHit {
  time: number;
  drum: AdtofDrum;
}

const HALF = SIZE / 2;
const HOP = 441;
const FPS = ADTOF_SAMPLE_RATE / HOP;
/** Its own peak limits, one per drum. Tuning them on other songs changed nothing clear. */
const LIMITS = [0.22, 0.24, 0.32, 0.22, 0.3];

/** Triangular filters a semitone apart from 20 Hz to 20 kHz, each with a sum of 1, as [first bin, weights]. Low filters that would share a bin are left out. */
const FILTERS: ReadonlyArray<readonly [number, Float32Array]> = (() => {
  const bins: number[] = [];
  for (let hz = 20; hz <= 20000 * (1 + 1e-12); hz *= 2 ** (1 / 12)) {
    const bin = Math.min(HALF - 1, Math.ceil((hz * SIZE) / ADTOF_SAMPLE_RATE - 0.5));
    if (bin > (bins.at(-1) ?? -1)) bins.push(bin);
  }
  return bins.slice(2).map((right, i) => {
    const [left, centre] = [bins[i]!, bins[i + 1]!];
    if (right - left < 2) return [left, Float32Array.of(1)] as const;
    const weights = Float32Array.from({ length: right - left }, (_, k) => (k <= centre - left ? k / (centre - left) : (right - left - k) / (right - centre)));
    const sum = weights.reduce((s, v) => s + v, 0);
    return [left, weights.map((v) => v / sum)] as const;
  });
})();
export const ADTOF_BANDS = FILTERS.length;

/** log10(1 + level) of each filter in each frame, [frame][band]. Frame i is centred on sample i * 441. */
export function adtofSpectrogram(x: Float32Array): Float32Array {
  const frames = 1 + Math.floor(x.length / HOP);
  const out = new Float32Array(frames * ADTOF_BANDS);
  const window = Float32Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (SIZE - 1)));
  const level = new Float32Array(HALF);
  for (let i = 0; i < frames; i++) {
    spectrumLevels(x, i * HOP - HALF, window, level);
    FILTERS.forEach(([first, weights], b) => {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k]! * level[first + k]!;
      out[i * ADTOF_BANDS + b] = Math.log10(1 + sum);
    });
  }
  return out;
}

/** The frames where one output of the network peaks: above the mean around it by `limit`, highest within 20 ms before and 10 ms after, one per 20 ms run. */
export function pickPeaks(x: ArrayLike<number>, limit: number): number[] {
  const n = x.length;
  const clamped = (list: ArrayLike<number>, i: number): number => list[Math.min(n - 1, Math.max(0, i))]!;
  const over = Float32Array.from({ length: n }, (_, i) => {
    let sum = 0;
    for (let k = i - 10; k <= i + 1; k++) sum += clamped(x, k);
    return Math.max(0, x[i]! - sum / 12);
  });
  const out: number[] = [];
  let last = -Infinity; // the peak before this one, also when a higher one of its run was kept
  for (let i = 0; i < n; i++) {
    const v = over[i]!;
    if (v < limit || clamped(over, i - 2) > v || clamped(over, i - 1) > v || clamped(over, i + 1) > v) continue;
    if (i - last > 2) out.push(i);
    else if (v > over[out.at(-1)!]!) out[out.length - 1] = i;
    last = i;
  }
  return out;
}

/** The hits of a mono drum stem at 44.1 kHz, drum by drum. It runs on the CPU, where a song takes about two seconds. */
export async function adtofHits(x: Float32Array): Promise<AdtofHit[]> {
  const session = await ort.InferenceSession.create(modelFile('adtof', 'adtof.onnx'), { executionProviders: ['cpu'], graphOptimizationLevel: 'all' });
  const spectrogram = adtofSpectrogram(x);
  const frames = spectrogram.length / ADTOF_BANDS;
  const { activations } = await session.run({ spectrogram: new ort.Tensor('float32', spectrogram, [1, frames, ADTOF_BANDS, 1]) });
  const values = activations!.data as Float32Array;
  await session.release();
  return ADTOF_DRUMS.flatMap((drum, d) =>
    pickPeaks(
      Float32Array.from({ length: frames }, (_, i) => values[i * ADTOF_DRUMS.length + d]!),
      LIMITS[d]!,
    ).map((i) => ({ time: i / FPS, drum })),
  );
}
