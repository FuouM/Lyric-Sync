// src/transcribe/adt-str.ts
// The hits of a drum stem with ADT_STR (https://github.com/pier-maker92/ADT_STR, CC BY-SA 4.0): a transformer that writes the hits of
// 2.56 s of audio as tokens, a time, a drum and a velocity for each. A port of its spectrogram, its greedy search and the reading of its
// tokens; scripts/transcribe/export_adt_str.py exports the network. drums.ts turns the hits into the part.
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as ort from 'onnxruntime-node';
import { fft1024 } from 'beatsync';
import { resampleBandLimited } from '../audio/audio.ts';
import { packageRoot } from '../paths.ts';

export const ADT_STR_SAMPLE_RATE = 24000;
/** The drums that are read. The network also names percussion (tambourine, cowbell, congas, ...), which is left out. */
export type AdtStrDrum = 'kick' | 'snare' | 'tom' | 'hat' | 'crash' | 'cymbal';
export interface AdtStrHit {
  time: number;
  drum: AdtStrDrum;
}

/** Samples of one window. */
export const ADT_STR_WINDOW = 61440;
const SIZE = 2048;
const HALF = SIZE / 2;
const HOP = 240;
export const ADT_STR_BANDS = 128;
/** The network does not get the first 5 and the last 6 of the 257 frames of a window. */
const SKIP = 5;
export const ADT_STR_FRAMES = ADT_STR_WINDOW / HOP + 1 - SKIP - (SKIP + 1);

const [BOS, EOS] = [2, 3];
/** First token of each kind: hundredths of a second, drums, velocities. */
const [TIME, DRUM, VELOCITY] = [4, 300, 400];
/** A window has at most this many tokens: 85 hits. */
const MAX_TOKENS = 256;
/** Windows that run together. */
const BATCH = 8;
/** Every window is scaled to a peak of 1, as in training. One that is this much softer than the loudest is taken as empty (-40 dB). */
const EMPTY = 0.01;

/** Its drum numbers (its own list, not General MIDI). 46 crash, 49 china, 51 splash; 48 is a ride. */
const DRUMS: ReadonlyMap<number, AdtStrDrum> = new Map(
  (
    [
      ['kick', [35, 36]],
      ['snare', [37, 38, 39, 40]],
      ['tom', [41, 45, 47]],
      ['hat', [42, 43, 44]],
      ['crash', [46, 49, 51]],
      ['cymbal', [48]],
    ] as const
  ).flatMap(([drum, keys]) => keys.map((k) => [k, drum] as const)),
);

/** Triangular filters evenly spaced on the mel scale (2595 log10(1 + f / 700)) from 20 Hz to 12 kHz, as [first bin, weights]. */
const FILTERS: ReadonlyArray<readonly [number, Float64Array]> = (() => {
  const mel = (hz: number): number => 2595 * Math.log10(1 + hz / 700);
  const [low, high] = [mel(20), mel(ADT_STR_SAMPLE_RATE / 2)];
  const edges = Array.from({ length: ADT_STR_BANDS + 2 }, (_, i) => 700 * (10 ** ((low + ((high - low) * i) / (ADT_STR_BANDS + 1)) / 2595) - 1));
  const hzOfBin = ADT_STR_SAMPLE_RATE / SIZE;
  return edges.slice(2).map((right, i) => {
    const [left, centre] = [edges[i]!, edges[i + 1]!];
    const first = Math.ceil(left / hzOfBin);
    const count = Math.max(0, Math.min(HALF, Math.floor(right / hzOfBin)) - first + 1);
    return [first, Float64Array.from({ length: count }, (_, k) => Math.max(0, Math.min(((first + k) * hzOfBin - left) / (centre - left), (right - (first + k) * hzOfBin) / (right - centre))))] as const;
  });
})();
const WINDOW = Float64Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));
const [COS, SIN] = [Math.cos, Math.sin].map((f) => Float64Array.from({ length: HALF }, (_, k) => f((2 * Math.PI * k) / SIZE))) as [Float64Array, Float64Array];

/** The log mel spectrogram of one window, scaled to 0..1, [frame][band]. */
export function adtStrSpectrogram(x: Float32Array): Float32Array {
  if (x.length !== ADT_STR_WINDOW) throw new Error(`ADT_STR reads windows of ${ADT_STR_WINDOW} samples, got ${x.length}.`);
  const out = new Float32Array(ADT_STR_FRAMES * ADT_STR_BANDS);
  const re = new Float32Array(HALF);
  const im = new Float32Array(HALF);
  const power = new Float64Array(HALF + 1);
  // Every frame that the network gets lies inside the window, so nothing is padded.
  for (let i = 0; i < ADT_STR_FRAMES; i++) {
    // The FFT of 2048 real samples from one of 1024 complex ones: the even samples are its real part, the odd ones its imaginary part.
    const at = (i + SKIP) * HOP - HALF;
    for (let k = 0; k < HALF; k++) {
      re[k] = x[at + 2 * k]! * WINDOW[2 * k]!;
      im[k] = x[at + 2 * k + 1]! * WINDOW[2 * k + 1]!;
    }
    fft1024(re, im);
    for (let k = 0; k < HALF; k++) {
      const m = (HALF - k) % HALF;
      const [evenRe, evenIm] = [(re[k]! + re[m]!) / 2, (im[k]! - im[m]!) / 2];
      const [oddRe, oddIm] = [(im[k]! + im[m]!) / 2, (re[m]! - re[k]!) / 2];
      power[k] = (evenRe + oddRe * COS[k]! + oddIm * SIN[k]!) ** 2 + (evenIm + oddIm * COS[k]! - oddRe * SIN[k]!) ** 2;
    }
    power[HALF] = (re[0]! - im[0]!) ** 2;
    FILTERS.forEach(([first, weights], b) => {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k]! * power[first + k]!;
      out[i * ADT_STR_BANDS + b] = (Math.min(12, Math.max(-23, Math.log(sum + 1e-10))) + 23) / 35;
    });
  }
  return out;
}

/** The hits in the tokens of one window, in seconds from its start. The times are rounded down to 10 ms, so each is put in the middle of its step. */
export function readTokens(tokens: ArrayLike<number>): AdtStrHit[] {
  const hits: AdtStrHit[] = [];
  for (let i = 0; i + 1 < tokens.length && tokens[i] !== EOS; i++) {
    const [time, drum] = [tokens[i]!, tokens[i + 1]!];
    if (time < TIME || time >= DRUM || drum < DRUM || drum >= VELOCITY) continue;
    const name = DRUMS.get(drum - DRUM);
    if (name) hits.push({ time: (time - TIME + 0.5) / 100, drum: name });
  }
  return hits;
}

/** The tokens of each window of a batch: always the likeliest next one. */
export async function adtStrTokens(encoder: ort.InferenceSession, decoder: ort.InferenceSession, windows: readonly Float32Array[], maxTokens = MAX_TOKENS): Promise<number[][]> {
  const n = windows.length;
  const mel = new Float32Array(n * ADT_STR_FRAMES * ADT_STR_BANDS);
  windows.forEach((w, i) => mel.set(adtStrSpectrogram(w), i * ADT_STR_FRAMES * ADT_STR_BANDS));
  const { cross_k, cross_v } = await encoder.run({ mel: new ort.Tensor('float32', mel, [n, ADT_STR_FRAMES, ADT_STR_BANDS]) });
  const [layers, , heads, , size] = cross_k!.dims as [number, number, number, number, number];
  const nothing = (): ort.Tensor => new ort.Tensor('float32', new Float32Array(0), [layers, n, heads, 0, size]);
  let [past_k, past_v] = [nothing(), nothing()];
  const out = windows.map(() => [BOS]);
  const going = new Set(windows.keys());
  for (let position = 0; position < maxTokens - 1 && going.size > 0; position++) {
    const token = new ort.Tensor('int64', BigInt64Array.from(out, (t) => BigInt(t.at(-1)!)), [n, 1]);
    const r = await decoder.run({ token, position: new ort.Tensor('int64', BigInt64Array.of(BigInt(position)), [1]), cross_k: cross_k!, cross_v: cross_v!, past_k, past_v });
    [past_k, past_v] = [r.present_k!, r.present_v!];
    const next = r.next!.data as BigInt64Array;
    out.forEach((tokens, i) => {
      tokens.push(going.has(i) ? Number(next[i]) : EOS);
      if (tokens.at(-1) === EOS) going.delete(i);
    });
  }
  return out;
}

const MODEL_FILES = ['encoder.onnx', 'decoder.onnx'] as const;

/** The two files of the network. They are not in models.json: see docs/transcribe.md. */
function modelFiles(): string[] {
  const files = MODEL_FILES.map((f) => path.join(packageRoot(), 'models', 'adt-str', f));
  const missing = files.find((f) => !fs.existsSync(f));
  if (missing) throw new Error(`Model file is missing: ${missing}. The ADT_STR model is not part of "fetch-models": export it once with scripts/transcribe/export_adt_str.py (docs/transcribe.md).`);
  return files;
}

/** The hits of a mono drum stem, sorted by time. It runs on the CPU. */
export async function adtStrHits(stem: Float32Array, sampleRate: number): Promise<AdtStrHit[]> {
  const files = modelFiles();
  const x = resampleBandLimited(stem, sampleRate, ADT_STR_SAMPLE_RATE);
  const peakOf = (w: Float32Array): number => w.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const loudest = peakOf(x);
  const windows: Array<{ at: number; samples: Float32Array }> = [];
  for (let at = 0; at < x.length; at += ADT_STR_WINDOW) {
    const samples = new Float32Array(ADT_STR_WINDOW);
    samples.set(x.subarray(at, at + ADT_STR_WINDOW));
    const peak = peakOf(samples);
    if (peak > loudest * EMPTY) windows.push({ at: at / ADT_STR_SAMPLE_RATE, samples: samples.map((v) => v / peak) });
  }
  if (windows.length === 0) return [];
  const [encoder, decoder] = await Promise.all(files.map((f) => ort.InferenceSession.create(f, { executionProviders: ['cpu'], graphOptimizationLevel: 'all' })));
  const hits: AdtStrHit[] = [];
  for (let i = 0; i < windows.length; i += BATCH) {
    const batch = windows.slice(i, i + BATCH);
    const tokens = await adtStrTokens(encoder!, decoder!, batch.map((w) => w.samples));
    batch.forEach((w, j) => hits.push(...readTokens(tokens[j]!).map((h) => ({ ...h, time: h.time + w.at }))));
  }
  await Promise.all([encoder!.release(), decoder!.release()]);
  const seconds = stem.length / sampleRate;
  return hits.filter((h) => h.time <= seconds).sort((a, b) => a.time - b.time);
}
