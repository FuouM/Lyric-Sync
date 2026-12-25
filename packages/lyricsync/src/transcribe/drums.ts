// src/transcribe/drums.ts
// The hits of a drum stem. The methods:
//   adtof   (default) the network of adtof.ts finds the hits, and the band levels below give their velocity. Non-commercial weights.
//   adt-str the network of adt-str.ts finds the hits, with the same velocities. Better on toms, worse on hats and cymbals.
//   combined  the toms of adt-str, everything else of adtof.
//   bands   no model: the rules below. For commercial use, or without the model file. It finds clearly less on kits other than the one it
//           was tuned on (docs/transcribe.md).
//
// The rules:
// 1. The stem is scaled so that its usual loud hit has a fixed level: every limit below is relative to that, not to the file.
// 2. A 1024-point FFT every 5 ms gives the level in dB of 11 bands (EDGES).
// 3. An attack is a local maximum (45 ms either side) of the mean rise of the bands over 20 ms, of at least 4 dB.
// 4. Each attack is one or more drums, by the levels just after it: a crash still rings above 7 kHz after 70 and 200 ms; a snare is loud
//    between 1 and 4 kHz and still rings there after 70 ms (the click of a kick does not), or is all low middle; a kick is loud below
//    120 Hz; a ghost note is a soft snare stroke; a hat is loud above 7 kHz.
// A hat under a snare or a crash is not listed: the louder drum covers it.
import { fft1024, HANN_WINDOW } from 'beatsync';
import { adtStrHits, type AdtStrDrum } from './adt-str.ts';
import { adtofHits, type AdtofDrum } from './adtof.ts';
import type { DrumHit, DrumKind, DrumMethod } from './types.ts';

export const DRUMS_SAMPLE_RATE = 44100;
const SIZE = 1024;
const HOP = 220;
const EDGES = [30, 70, 120, 200, 350, 600, 1000, 2000, 4000, 7000, 11000, 16000];
/** RMS over one FFT window that the usual loud hit is scaled to: its level in the stem that the limits below were tuned on. */
const LOUD_HIT = 0.33;

const db = (power: number): number => 10 * Math.log10(power + 1e-7);

/** RMS of the usual loud hit: the upper quartile of the local maxima (50 ms either side) within 40 dB of the loudest. 0 for silence. */
export function loudHitLevel(x: Float32Array): number {
  const frames = Math.floor(x.length / HOP);
  const level = new Float64Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    const end = Math.min(x.length, i * HOP + SIZE);
    for (let k = i * HOP; k < end; k++) sum += x[k]! ** 2;
    level[i] = Math.sqrt(sum / SIZE);
  }
  const floor = level.reduce((m, v) => Math.max(m, v), 0) / 100;
  if (floor === 0) return 0;
  const peaks: number[] = [];
  for (let i = 0; i < frames; i++) {
    const v = level[i]!;
    if (v < floor) continue;
    let top = true;
    for (let k = Math.max(0, i - 10); k <= Math.min(frames - 1, i + 10) && top; k++) if (level[k]! > v || (k < i && level[k] === v)) top = false;
    if (top) peaks.push(v);
  }
  peaks.sort((a, b) => a - b);
  return peaks[Math.floor(peaks.length * 0.75)] ?? 0;
}

/** Level in dB of each band per frame; frame i is centred on sample i * HOP. */
function bandLevels(x: Float32Array, gain: number): Float32Array[] {
  const frames = Math.ceil(x.length / HOP);
  const bins = EDGES.map((hz) => Math.ceil((hz * SIZE) / DRUMS_SAMPLE_RATE));
  const out = EDGES.slice(1).map(() => new Float32Array(frames));
  const re = new Float32Array(SIZE);
  const im = new Float32Array(SIZE);
  for (let i = 0; i < frames; i++) {
    for (let k = 0; k < SIZE; k++) {
      re[k] = (x[i * HOP - SIZE / 2 + k] ?? 0) * gain * HANN_WINDOW[k]!;
      im[k] = 0;
    }
    fft1024(re, im);
    out.forEach((band, j) => {
      let power = 0;
      for (let k = bins[j]!; k < bins[j + 1]!; k++) power += re[k]! ** 2 + im[k]! ** 2;
      band[i] = db(power / (SIZE / 2) ** 2);
    });
  }
  return out;
}

/** The band levels of a stem whose usual loud hit is `loud`, with 0.3 s of silence after the end so that a hit there can be judged too. */
function stemLevels(x: Float32Array, loud: number): Float32Array[] {
  const padded = new Float32Array(x.length + Math.round(0.3 * DRUMS_SAMPLE_RATE));
  padded.set(x);
  return bandLevels(padded, LOUD_HIT / loud);
}

/** The bands that a drum is loud in, and the level in dB of a full stroke there. */
const STROKE: Record<AdtofDrum | AdtStrDrum, { bands: readonly number[]; full: number }> = {
  kick: { bands: [0, 1], full: -16 },
  snare: { bands: [3, 6, 7], full: -21 },
  tom: { bands: [1, 2, 3], full: -16 },
  hat: { bands: [9, 10], full: -33 },
  crash: { bands: [9, 10], full: -28 },
  cymbal: { bands: [9, 10], full: -28 },
};
/** ADTOF hears less in a soft stem (F1 0.90 on real drummers falls to 0.58 when it is 20 dB softer), so its input has this usual loud hit. */
const ADTOF_LOUD_HIT = 0.2;
/** A hat or a cymbal must make the bands above 7 kHz rise by this much (dB). Without it the network goes on with a steady hat where none is played. */
const AIR_RISE = 2;

const loudestIn = (band: Float32Array, from: number, to: number): number => band.subarray(Math.max(0, from), Math.max(1, to)).reduce((m, v) => Math.max(m, v), -Infinity);
/** The velocity of a stroke, from the level in the bands of its drum around frame `at`. */
function strokeVelocity(bands: readonly Float32Array[], drum: keyof typeof STROKE, at: number): number {
  const { bands: own, full } = STROKE[drum];
  return Math.min(1, 10 ** ((Math.max(...own.map((j) => loudestIn(bands[j]!, at - 4, at + 7))) - full) / 20));
}

/** The hits that ADTOF finds in a mono drum stem at 44.1 kHz, sorted by time. */
export async function drumsByAdtof(x: Float32Array): Promise<DrumHit[]> {
  const loud = loudHitLevel(x);
  if (loud === 0) return [];
  const bands = stemLevels(x, loud);
  const hits = (await adtofHits(x.map((v) => (v * ADTOF_LOUD_HIT) / loud))).flatMap(({ time, drum }): DrumHit[] => {
    const at = Math.round((time * DRUMS_SAMPLE_RATE) / HOP);
    if (drum === 'hat' || drum === 'cymbal') {
      const rise = [9, 10].map((j) => loudestIn(bands[j]!, at - 6, at + 11) - bands[j]!.subarray(Math.max(0, at - 16), Math.max(1, at - 5)).reduce((m, v) => Math.min(m, v), Infinity));
      if (Math.max(...rise) < AIR_RISE) return [];
    }
    return [{ time, drum, velocity: strokeVelocity(bands, drum, at) }];
  });
  return hits.sort((a, b) => a.time - b.time);
}

/** Two strokes of one drum closer than this are one: ADT_STR can name one stroke twice, as two kinds of kick for example. */
const SAME_STROKE = 0.025;

/** The hits without the ones that follow a hit of the same drum within 25 ms. They must be sorted by time. */
export function withoutRepeats<T extends { time: number; drum: DrumKind }>(hits: readonly T[]): T[] {
  const last = new Map<DrumKind, number>();
  return hits.filter(({ time, drum }) => {
    if (time - (last.get(drum) ?? -Infinity) < SAME_STROKE) return false;
    last.set(drum, time);
    return true;
  });
}

/** The hits that ADT_STR finds in a mono drum stem at 44.1 kHz, sorted by time. */
export async function drumsByAdtStr(x: Float32Array): Promise<DrumHit[]> {
  const loud = loudHitLevel(x);
  if (loud === 0) return [];
  const bands = stemLevels(x, loud);
  return withoutRepeats(await adtStrHits(x, DRUMS_SAMPLE_RATE)).map(({ time, drum }) => ({ time, drum, velocity: strokeVelocity(bands, drum, Math.round((time * DRUMS_SAMPLE_RATE) / HOP)) }));
}

/** The toms of the second list and everything else of the first, sorted by time. */
export const withTomsOf = (hits: readonly DrumHit[], toms: readonly DrumHit[]): DrumHit[] =>
  [...hits.filter((h) => h.drum !== 'tom'), ...toms.filter((h) => h.drum === 'tom')].sort((a, b) => a.time - b.time);

/** The hits of a mono drum stem at 44.1 kHz, sorted by time. */
export async function transcribeDrums(x: Float32Array, method: DrumMethod = 'adtof'): Promise<DrumHit[]> {
  switch (method) {
    case 'adtof':
      return drumsByAdtof(x);
    case 'adt-str':
      return drumsByAdtStr(x);
    case 'combined': {
      // ADT_STR first: without its files this fails before any work is done.
      const toms = await drumsByAdtStr(x);
      return withTomsOf(await drumsByAdtof(x), toms);
    }
    case 'bands':
      return drumsByBands(x);
  }
}

/** The hits that the rules find in a mono drum stem at 44.1 kHz, sorted by time. */
export function drumsByBands(x: Float32Array): DrumHit[] {
  const loud = loudHitLevel(x);
  if (loud === 0) return [];
  const bands = stemLevels(x, loud);
  const frames = bands[0]!.length;
  const rise = new Float32Array(frames);
  for (let i = 0; i < frames - 2; i++) {
    let sum = 0;
    for (const b of bands) sum += Math.max(0, b[i + 2]! - (b[i - 2] ?? -70));
    rise[i] = sum / bands.length;
  }
  const hits: DrumHit[] = [];
  for (let i = 0; i < frames - 45; i++) {
    const r = rise[i]!;
    let attack = r >= 4;
    for (let k = -9; k <= 9 && attack; k++) if ((rise[i + k] ?? 0) > r || (k < 0 && rise[i + k] === r)) attack = false;
    if (!attack) continue;
    /** Level of band j, d frames (5 ms) after the attack. */
    const at = (j: number, d: number): number => bands[j]![i + d]!;
    const sub = Math.max(at(0, 4), at(1, 4));
    const crack = Math.max(at(6, 1), at(7, 1));
    const air = Math.max(at(9, 4), at(10, 4));
    const crash = at(9, 14) > -34 && at(9, 40) > -40;
    const snare = (!crash && crack > -27 && at(7, 14) > -35) || (at(3, 4) > -26 && at(0, 4) < -45);
    const kick = sub > (snare ? -20 : -26);
    const add = (drum: DrumKind, level: number, full: number): void => void hits.push({ time: (i * HOP) / DRUMS_SAMPLE_RATE, drum, velocity: Math.min(1, 10 ** ((level - full) / 20)) });
    if (kick) add('kick', sub, -16);
    if (snare) add('snare', Math.max(crack, at(3, 4)), -21);
    if (crash) add('crash', at(9, 14), -28);
    if (!kick && !snare && !crash && crack > -31) add('ghost', crack, -21);
    if (!snare && !crash && air > -41) add('hat', air, -33);
  }
  return hits;
}
